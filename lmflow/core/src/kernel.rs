//! 算子:vtable 抽象、全局注册表、端口表与契约。

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::block::BlockRuntime;
use crate::config::{parse_port_spec, RouteConfig, RouteMode};
use crate::context::Context;
use crate::lifecycle::RunTermination;
use crate::runtime;
use crate::status::{Error, Result};

/// 算子的函数指针表(布局与 `include/flow.h` 的 `LMFlowKernelVTable` 一致)。
/// `ctx`/`contract` 参数在 C 侧是 `LMFlowContext*`/`LMFlowContract*`,此处用 `*mut c_void`
/// 以免模块间循环依赖;ffi 层负责转换。
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KernelVTable {
    /// Allocate one instance. `None` selects the stateless representation; `Some` must return a
    /// non-null instance pointer, or instance construction fails before lifecycle callbacks.
    pub create: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
    pub get_contract: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub initialize: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
    pub begin_run: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
    pub process: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
    /// Immutable termination snapshot. `error` is borrowed UTF-8 for Error, null otherwise.
    pub end_run:
        Option<unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *const std::ffi::c_char) -> i32>,
    pub shutdown: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
    pub destroy: Option<unsafe extern "C" fn(*mut c_void)>,
}

/// Additive optional hooks attached to a registered kernel (Core ABI v6 extension).
#[derive(Clone, Copy, Default)]
pub struct KernelHooks {
    pub on_options_updated: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
}

#[derive(Clone, Copy)]
pub struct KernelReg {
    pub vtable: KernelVTable,
    pub factory: *mut c_void,
    pub language: KernelLanguage,
    pub hooks: KernelHooks,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum KernelLanguage {
    Unknown = 0,
    Rust = 1,
    Cpp = 2,
    Python = 3,
    C = 4,
}

impl KernelLanguage {
    pub fn label(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Rust => "Rust",
            Self::Cpp => "C++",
            Self::Python => "Python",
            Self::C => "C",
        }
    }
}

// 安全性:factory 由注册方提供、要求指向静态存储或长生命周期对象;
// 注册表只在 init 阶段读取,不做解引用以外的操作。
unsafe impl Send for KernelReg {}
unsafe impl Sync for KernelReg {}

/// 全局算子注册表。用 BTreeMap 以保证枚举顺序确定(便于诊断输出可复现)。
// Serializes cross-registry publication with all registry readers/writers. The lock order
// is always REGISTRY_GATE -> TYPE_REGISTRY -> REGISTRY.
static REGISTRY_GATE: LazyLock<RwLock<()>> = LazyLock::new(|| RwLock::new(()));

pub(crate) fn registry_read_guard() -> RwLockReadGuard<'static, ()> {
    REGISTRY_GATE.read().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn registry_write_guard() -> RwLockWriteGuard<'static, ()> {
    REGISTRY_GATE.write().unwrap_or_else(|e| e.into_inner())
}

static REGISTRY: LazyLock<Mutex<BTreeMap<String, KernelReg>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

/// Register a raw C-ABI kernel vtable under `name`.
///
/// The vtable is copied into the registry. Prefer
/// [`kernel_api::register_kernel`](crate::kernel_api::register_kernel) for Rust kernels.
///
/// # Safety
/// - The callback code referenced by `vtable` must remain loaded and valid for as long as the
///   registration can be used (currently the process lifetime).
/// - `factory` must be null or point to storage that remains valid, and is not mutated in a way
///   that violates callback expectations, for as long as the registration can be used.
/// - Callbacks must obey the C ABI, must not unwind across the FFI boundary, and must only use
///   instance, factory and context pointers according to the engine's callback contract.
/// - If `create` is present, it must return a non-null instance pointer accepted by the other
///   callbacks. Returning null reports construction failure; the engine rejects the instance
///   before invoking any lifecycle callback and does not call `destroy`. Stateless kernels must
///   set `create` to `None`. A non-null instance must be released exactly once by `destroy` when
///   that callback is present; otherwise it must require no engine-owned destruction.
/// - Callbacks must be safe for the concurrency the engine may use. In particular, a shared
///   factory or an instance executed with `max_in_flight > 1` can be accessed concurrently.
///
/// # Examples
/// Raw registration requires an explicit unsafe block:
/// ```compile_fail,E0133
/// use lmflow::kernel::{register_kernel, KernelLanguage, KernelVTable};
/// # fn main() {
/// let vtable = KernelVTable {
///     create: None, get_contract: None, initialize: None, begin_run: None,
///     process: None, end_run: None, shutdown: None, destroy: None,
/// };
/// register_kernel("raw", vtable, std::ptr::null_mut(), KernelLanguage::C);
/// # }
/// ```
pub unsafe fn register_kernel(
    name: &str,
    vtable: KernelVTable,
    factory: *mut c_void,
    language: KernelLanguage,
) -> Result<()> {
    unsafe { register_kernel_with_hooks(name, vtable, factory, language, KernelHooks::default()) }
}

pub(crate) unsafe fn register_kernel_with_hooks(
    name: &str,
    vtable: KernelVTable,
    factory: *mut c_void,
    language: KernelLanguage,
    hooks: KernelHooks,
) -> Result<()> {
    if name.is_empty() {
        return Err(Error::InvalidArg("kernel name must not be empty".into()));
    }
    if vtable.process.is_none() {
        return Err(Error::InvalidArg(format!(
            "kernel `{name}` vtable is missing process (the only required callback)"
        )));
    }
    let _gate = registry_write_guard();
    let mut registry = REGISTRY.lock().expect("registry lock poisoned");
    if registry.contains_key(name) {
        return Err(Error::InvalidArg(format!(
            "kernel `{name}` already registered"
        )));
    }
    registry.insert(
        name.to_string(),
        KernelReg {
            vtable,
            factory,
            language,
            hooks,
        },
    );
    Ok(())
}

/// Attach optional additive Core ABI v6 hooks to an already-registered kernel.
///
/// # Safety
/// Every non-null callback pointer in `hooks` must obey the same ABI, lifetime,
/// and non-unwinding requirements as [`register_kernel`].
pub unsafe fn register_kernel_hooks(name: &str, hooks: KernelHooks) -> Result<()> {
    if name.is_empty() {
        return Err(Error::InvalidArg("kernel name must not be empty".into()));
    }
    let _gate = registry_write_guard();
    let mut registry = REGISTRY.lock().expect("registry lock poisoned");
    let Some(entry) = registry.get_mut(name) else {
        return Err(Error::NotFound(format!(
            "kernel `{name}` is not registered"
        )));
    };
    entry.hooks = hooks;
    Ok(())
}

/// Register a raw kernel with unknown implementation language.
///
/// # Safety
/// See [`register_kernel`].
///
/// ```compile_fail,E0133
/// use lmflow::kernel::{register, KernelVTable};
/// # fn main() {
/// let vtable = KernelVTable {
///     create: None, get_contract: None, initialize: None, begin_run: None,
///     process: None, end_run: None, shutdown: None, destroy: None,
/// };
/// register("raw", vtable, std::ptr::null_mut());
/// # }
/// ```
pub unsafe fn register(name: &str, vtable: KernelVTable, factory: *mut c_void) -> Result<()> {
    unsafe { register_kernel(name, vtable, factory, KernelLanguage::Unknown) }
}

/// Register a raw kernel with an explicit implementation language.
///
/// # Safety
/// See [`register_kernel`].
///
/// ```compile_fail,E0133
/// use lmflow::kernel::{register_with_language, KernelLanguage, KernelVTable};
/// # fn main() {
/// let vtable = KernelVTable {
///     create: None, get_contract: None, initialize: None, begin_run: None,
///     process: None, end_run: None, shutdown: None, destroy: None,
/// };
/// register_with_language("raw", vtable, std::ptr::null_mut(), KernelLanguage::C);
/// # }
/// ```
pub unsafe fn register_with_language(
    name: &str,
    vtable: KernelVTable,
    factory: *mut c_void,
    language: KernelLanguage,
) -> Result<()> {
    unsafe { register_kernel(name, vtable, factory, language) }
}

/// Atomically publish a plugin's kernel and custom-type registrations.
///
/// The type registry lock is acquired before the kernel registry lock. All descriptors and
/// kernel names are validated before either registry is mutated, so a failed batch is invisible.
///
/// # Safety
/// Every entry must satisfy the callback-code, factory, instance-ownership, ABI and concurrency
/// requirements of [`register_kernel`]. Type names and descriptors are copied by this call.
///
/// ```compile_fail,E0133
/// use lmflow::kernel::register_plugin_batch;
/// # fn main() {
/// register_plugin_batch(Vec::new(), Vec::new());
/// # }
/// ```
pub unsafe fn register_plugin_batch(
    kernels: Vec<(String, KernelVTable, *mut c_void, KernelLanguage)>,
    types: Vec<(u64, String, usize, usize)>,
) -> Result<()> {
    unsafe { register_plugin_batch_with_hooks(kernels, types, Vec::new()) }
}

/// Atomically publish a plugin's kernels, custom types, and optional additive hooks.
///
/// # Safety
/// Every kernel and hook entry must satisfy the callback-code, factory, lifetime,
/// and non-unwinding requirements of [`register_kernel`].
pub unsafe fn register_plugin_batch_with_hooks(
    kernels: Vec<(String, KernelVTable, *mut c_void, KernelLanguage)>,
    types: Vec<(u64, String, usize, usize)>,
    hooks: Vec<(String, KernelHooks)>,
) -> Result<()> {
    let descriptors: Vec<_> = types
        .into_iter()
        .map(|(id, name, size, align)| (id, crate::packet::TypeDescriptor { name, size, align }))
        .collect();
    let _gate = registry_write_guard();
    crate::packet::register_type_descriptors_with(&descriptors, || {
        let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let mut staged_names = std::collections::BTreeSet::new();
        for (name, vtable, _, _) in &kernels {
            if name.is_empty() {
                return Err(Error::InvalidArg("kernel name must not be empty".into()));
            }
            if vtable.process.is_none() {
                return Err(Error::InvalidArg(format!(
                    "kernel {name} vtable is missing process (the only required callback)"
                )));
            }
            if !staged_names.insert(name.as_str()) || registry.contains_key(name) {
                return Err(Error::InvalidArg(format!(
                    "kernel {name} already registered or duplicated in plugin batch"
                )));
            }
        }
        let mut hook_map = BTreeMap::new();
        for (name, hook) in hooks {
            if name.is_empty() {
                return Err(Error::InvalidArg(
                    "kernel hook name must not be empty".into(),
                ));
            }
            if !staged_names.contains(name.as_str()) {
                return Err(Error::InvalidArg(format!(
                    "kernel hook target `{name}` is not registered in this plugin batch"
                )));
            }
            hook_map.insert(name, hook);
        }
        for (name, vtable, factory, language) in kernels {
            let hooks = hook_map.remove(&name).unwrap_or_default();
            registry.insert(
                name,
                KernelReg {
                    vtable,
                    factory,
                    language,
                    hooks,
                },
            );
        }
        Ok(())
    })
}

pub fn lookup(name: &str) -> Option<KernelReg> {
    let _gate = registry_read_guard();
    REGISTRY
        .lock()
        .expect("registry lock poisoned")
        .get(name)
        .copied()
}

pub fn registered_names() -> Vec<String> {
    let _gate = registry_read_guard();
    REGISTRY
        .lock()
        .expect("registry lock poisoned")
        .keys()
        .cloned()
        .collect()
}

/// 「算子未注册」的统一报错 —— 必须列出可用名字,否则用户无从下手
/// (常见原因是对应 kernel 组件尚未注册，或算子名拼错)。
fn not_registered(name: &str) -> Error {
    let registered = registered_names();
    let suggestion = crate::diagnostic::did_you_mean(name, registered.iter().map(String::as_str));
    Error::NotFound(format!(
        "kernel `{name}` not registered{suggestion}. registered: [{}]",
        registered.join(", ")
    ))
}

/// 一个节点持有的算子实例。Drop 时回调 C 侧 `destroy`(RAII)。
pub struct KernelInstance {
    self_ptr: *mut c_void,
    vtable: KernelVTable,
    hooks: KernelHooks,
    kernel_name: String,
    language: KernelLanguage,
    graph_id: Option<runtime::GraphId>,
    internal: Option<InternalRuntime>,
}

enum InternalRuntime {
    Route(RouteRuntime),
    Block(BlockRuntime),
}

struct RouteRuleStats {
    evaluated: AtomicU64,
    matched: AtomicU64,
    emitted: AtomicU64,
}

/// Immutable per-update generation of a `type: route` node's rules and per-rule stats.
///
/// Pinned per invocation on `Context::route_generation` so concurrent `max_in_flight > 1`
/// evaluations never race with live rule updates and always match their exact timestamp boundary.
pub(crate) struct RouteGeneration {
    pub(crate) config: RouteConfig,
    rules: Vec<RouteRuleStats>,
}

impl RouteGeneration {
    fn new(config: RouteConfig) -> Self {
        let rules = config
            .routes
            .iter()
            .map(|_| RouteRuleStats {
                evaluated: AtomicU64::new(0),
                matched: AtomicU64::new(0),
                emitted: AtomicU64::new(0),
            })
            .collect();
        Self { config, rules }
    }
}

struct RouteRuntime {
    current: RwLock<Arc<RouteGeneration>>,
    default_emitted: AtomicU64,
    unmatched: AtomicU64,
    dropped: AtomicU64,
    errors: AtomicU64,
    missing_metadata: AtomicU64,
    evaluation_errors: AtomicU64,
}

impl RouteRuntime {
    fn current(&self) -> Arc<RouteGeneration> {
        Arc::clone(
            &self
                .current
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }

    fn swap(&self, config: RouteConfig) -> Arc<RouteGeneration> {
        let next = Arc::new(RouteGeneration::new(config));
        let mut guard = self
            .current
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Arc::clone(&next);
        next
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RouteStatsSnapshot {
    pub config: RouteConfig,
    pub rules: Vec<(u64, u64, u64)>,
    pub default_emitted: u64,
    pub unmatched: u64,
    pub dropped: u64,
    pub errors: u64,
    pub missing_metadata: u64,
    pub evaluation_errors: u64,
}

// 安全性:每个 Context 槽由 R3 独占令牌保护;max_in_flight > 1 时不同槽可并发访问
// 共享 self_ptr,因此外部 kernel 必须保证其回调对共享实例是线程安全的。安全 Rust adapter
// 使用 &mut self,建图时会拒绝 max_in_flight > 1,故其回调始终串行(docs/design.md §7.0 R3)。
unsafe impl Send for KernelInstance {}
unsafe impl Sync for KernelInstance {}

impl KernelInstance {
    pub fn create(kernel_name: &str) -> Result<Self> {
        Self::create_with_graph_id(kernel_name, None)
    }

    pub(crate) fn create_with_graph_id(
        kernel_name: &str,
        graph_id: Option<runtime::GraphId>,
    ) -> Result<Self> {
        let reg = lookup(kernel_name).ok_or_else(|| not_registered(kernel_name))?;
        let self_ptr = match reg.vtable.create {
            // 安全性:create 由算子侧提供,契约是返回可传给其它回调的实例指针。
            Some(f) => {
                let self_ptr = unsafe { f(reg.factory) };
                if self_ptr.is_null() {
                    return Err(Error::Kernel(format!(
                        "kernel `{kernel_name}` create callback returned null"
                    )));
                }
                self_ptr
            }
            None => std::ptr::null_mut(), // 无状态算子
        };
        Ok(Self {
            self_ptr,
            vtable: reg.vtable,
            hooks: reg.hooks,
            kernel_name: kernel_name.to_string(),
            language: reg.language,
            graph_id,
            internal: None,
        })
    }

    pub fn create_route(config: RouteConfig) -> Self {
        Self {
            self_ptr: std::ptr::null_mut(),
            vtable: empty_table(),
            hooks: KernelHooks::default(),
            kernel_name: "__lmflow.route".into(),
            language: KernelLanguage::Rust,
            graph_id: None,
            internal: Some(InternalRuntime::Route(RouteRuntime {
                current: RwLock::new(Arc::new(RouteGeneration::new(config))),
                default_emitted: AtomicU64::new(0),
                unmatched: AtomicU64::new(0),
                dropped: AtomicU64::new(0),
                errors: AtomicU64::new(0),
                missing_metadata: AtomicU64::new(0),
                evaluation_errors: AtomicU64::new(0),
            })),
        }
    }

    pub(crate) fn create_block(runtime: BlockRuntime) -> Self {
        Self {
            self_ptr: std::ptr::null_mut(),
            vtable: empty_table(),
            hooks: KernelHooks::default(),
            kernel_name: "__lmflow.block".into(),
            language: KernelLanguage::Rust,
            graph_id: None,
            internal: Some(InternalRuntime::Block(runtime)),
        }
    }

    pub(crate) fn is_route(&self) -> bool {
        matches!(self.internal, Some(InternalRuntime::Route(_)))
    }

    pub(crate) fn route_generation(&self) -> Option<Arc<RouteGeneration>> {
        let InternalRuntime::Route(route) = self.internal.as_ref()? else {
            return None;
        };
        Some(route.current())
    }

    pub(crate) fn swap_route_config(&self, config: RouteConfig) -> Option<Arc<RouteGeneration>> {
        let InternalRuntime::Route(route) = self.internal.as_ref()? else {
            return None;
        };
        Some(route.swap(config))
    }

    pub(crate) fn block_runtime(&self) -> Option<&BlockRuntime> {
        let InternalRuntime::Block(block) = self.internal.as_ref()? else {
            return None;
        };
        Some(block)
    }

    pub(crate) fn has_options_hook(&self) -> bool {
        self.internal.is_none() && self.hooks.on_options_updated.is_some()
    }

    /// Invoke the kernel's optional additive `on_options_updated` hook without holding locks.
    ///
    /// # Safety
    /// `ctx` must point to a live [`Context`] and the caller must hold exclusive access to
    /// the kernel instance (no concurrent `process` or lifecycle callbacks).
    pub unsafe fn on_options_updated(&self, ctx: *mut c_void) -> i32 {
        if self.internal.is_some() {
            return 0;
        }
        let status = match self.hooks.on_options_updated {
            Some(f) => unsafe { f(self.self_ptr, ctx) },
            None => 0,
        };
        unsafe { &mut *(ctx as *mut Context) }.callback_status(status)
    }

    pub(crate) fn route_stats(&self) -> Option<RouteStatsSnapshot> {
        let InternalRuntime::Route(route) = self.internal.as_ref()? else {
            return None;
        };
        let gen = route.current();
        Some(RouteStatsSnapshot {
            config: gen.config.clone(),
            rules: gen
                .rules
                .iter()
                .map(|stats| {
                    (
                        stats.evaluated.load(Ordering::Relaxed),
                        stats.matched.load(Ordering::Relaxed),
                        stats.emitted.load(Ordering::Relaxed),
                    )
                })
                .collect(),
            default_emitted: route.default_emitted.load(Ordering::Relaxed),
            unmatched: route.unmatched.load(Ordering::Relaxed),
            dropped: route.dropped.load(Ordering::Relaxed),
            errors: route.errors.load(Ordering::Relaxed),
            missing_metadata: route.missing_metadata.load(Ordering::Relaxed),
            evaluation_errors: route.evaluation_errors.load(Ordering::Relaxed),
        })
    }

    pub(crate) fn reset_stats(&self) {
        let Some(InternalRuntime::Route(route)) = &self.internal else {
            return;
        };
        let gen = route.current();
        for stats in &gen.rules {
            stats.evaluated.store(0, Ordering::Relaxed);
            stats.matched.store(0, Ordering::Relaxed);
            stats.emitted.store(0, Ordering::Relaxed);
        }
        route.default_emitted.store(0, Ordering::Relaxed);
        route.unmatched.store(0, Ordering::Relaxed);
        route.dropped.store(0, Ordering::Relaxed);
        route.errors.store(0, Ordering::Relaxed);
        route.missing_metadata.store(0, Ordering::Relaxed);
        route.evaluation_errors.store(0, Ordering::Relaxed);
    }

    pub fn kernel_name(&self) -> &str {
        &self.kernel_name
    }

    pub fn language(&self) -> KernelLanguage {
        self.language
    }

    /// Whether callbacks on the shared kernel instance must not overlap.
    ///
    /// The safe Rust adapter invokes user code through `&mut self`; unlike internal route/block
    /// runtimes it has no synchronisation of its own. Graph construction uses this to reject
    /// parallel invocation before any callback can run.
    pub(crate) fn requires_serial_callbacks(&self) -> bool {
        self.internal.is_none() && self.language == KernelLanguage::Rust
    }

    /// 调 C 侧 `get_contract` 填充契约。
    ///
    /// # Safety
    /// `contract` 必须是指向存活 [`Contract`] 的有效指针,且在本调用期间不被其它代码访问。
    pub unsafe fn fill_contract(kernel_name: &str, contract: *mut c_void) -> Result<()> {
        let reg = lookup(kernel_name).ok_or_else(|| not_registered(kernel_name))?;
        if let Some(f) = reg.vtable.get_contract {
            // 安全性:contract 指向存活的 Contract;回调期内不会被别处访问。
            unsafe { f(reg.factory, contract) };
        }
        Ok(())
    }

    /// Initialise instance-owned resources once for the lifetime of this KernelInstance.
    /// # Safety
    /// The caller must hold the node's exclusive invocation token.
    pub unsafe fn initialize(&self, ctx: *mut c_void) -> i32 {
        if let Some(InternalRuntime::Block(block)) = &self.internal {
            let context = unsafe { &mut *(ctx as *mut Context) };
            return match block.initialize(context) {
                Ok(()) => 0,
                Err(error) => {
                    context.set_error(&error.to_string());
                    -1
                }
            };
        }
        if self.internal.is_some() {
            return 0;
        }
        let status = match self.vtable.initialize {
            Some(f) => unsafe { f(self.self_ptr, ctx) },
            None => 0,
        };
        unsafe { &mut *(ctx as *mut Context) }.callback_status(status)
    }

    /// Begin one run after successful instance initialization.
    /// # Safety
    /// The caller must hold the node's exclusive invocation token.
    pub unsafe fn begin_run(&self, ctx: *mut c_void) -> i32 {
        if let Some(InternalRuntime::Block(block)) = &self.internal {
            let context = unsafe { &mut *(ctx as *mut Context) };
            return match block.begin_run(context) {
                Ok(()) => 0,
                Err(error) => {
                    context.set_error(&error.to_string());
                    -1
                }
            };
        }
        if self.internal.is_some() {
            return 0;
        }
        let status = match self.vtable.begin_run {
            Some(f) => unsafe { f(self.self_ptr, ctx) },
            None => 0,
        };
        unsafe { &mut *(ctx as *mut Context) }.callback_status(status)
    }

    /// End one run with the immutable termination snapshot.
    /// # Safety
    /// The caller must hold the node's exclusive invocation token.
    pub unsafe fn end_run(&self, ctx: *mut c_void, termination: &RunTermination) -> i32 {
        if let Some(InternalRuntime::Block(block)) = &self.internal {
            let context = unsafe { &mut *(ctx as *mut Context) };
            context.termination_kind = termination.termination_kind();
            return match block.end_run(context, termination.clone()) {
                Ok(()) => 0,
                Err(error) => {
                    context.set_error(&error.to_string());
                    -1
                }
            };
        }
        if self.internal.is_some() {
            return 0;
        }
        // Do not hold a `&mut Context` across the vtable call: Rust trampolines
        // reborrow the same context while handling the callback.
        let context = ctx as *mut Context;
        unsafe { (*context).termination_kind = termination.termination_kind() };
        let error = termination
            .message()
            .map(|message| runtime::diagnostic_cstring(&message));
        let kind = match termination {
            RunTermination::Normal => 0,
            RunTermination::Error(_) => 1,
            RunTermination::Cancelled => 2,
        };
        let status = match self.vtable.end_run {
            Some(f) => unsafe {
                f(
                    self.self_ptr,
                    ctx,
                    kind,
                    error
                        .as_ref()
                        .map_or(std::ptr::null(), |text| text.as_ptr()),
                )
            },
            None => 0,
        };
        unsafe { &mut *context }.callback_status(status)
    }

    /// Release instance-owned resources after every run has ended.
    /// # Safety
    /// The caller must hold the node's exclusive invocation token.
    pub unsafe fn shutdown(&self, ctx: *mut c_void) -> i32 {
        if let Some(InternalRuntime::Block(block)) = &self.internal {
            let context = unsafe { &mut *(ctx as *mut Context) };
            return match block.shutdown(context) {
                Ok(()) => 0,
                Err(error) => {
                    context.set_error(&error.to_string());
                    -1
                }
            };
        }
        if self.internal.is_some() {
            return 0;
        }
        let status = match self.vtable.shutdown {
            Some(f) => unsafe { f(self.self_ptr, ctx) },
            None => 0,
        };
        unsafe { &mut *(ctx as *mut Context) }.callback_status(status)
    }

    /// Invoke one processing callback without holding engine locks.
    ///
    /// # Safety
    /// `ctx` must point to a live [`Context`] and the caller must hold the node's exclusive
    /// invocation token.
    pub unsafe fn process(&self, ctx: *mut c_void) -> i32 {
        if let Some(internal) = &self.internal {
            let context = unsafe { &mut *(ctx as *mut Context) };
            let result = match internal {
                InternalRuntime::Route(route) => route_process(route, context),
                InternalRuntime::Block(block) => block.process(context),
            };
            return match result {
                Ok(()) => 0,
                Err(error) => {
                    context.set_error(&error.to_string());
                    -1
                }
            };
        }
        let status = match self.vtable.process {
            Some(f) => unsafe { f(self.self_ptr, ctx) },
            None => 0,
        };
        unsafe { &mut *(ctx as *mut Context) }.callback_status(status)
    }
}

fn route_process(route: &RouteRuntime, context: &mut Context) -> Result<()> {
    let gen = context
        .route_generation
        .clone()
        .unwrap_or_else(|| route.current());
    let packet = context.input(0).cloned().unwrap_or_default();
    let mut matched = false;
    let mut default_output = None;
    for (index, rule) in gen.config.routes.iter().enumerate() {
        if rule.default {
            default_output = Some(rule.to.as_str());
            continue;
        }
        gen.rules[index].evaluated.fetch_add(1, Ordering::Relaxed);
        let predicate = rule
            .when
            .as_ref()
            .ok_or_else(|| Error::InvalidArg("route rule missing condition".into()))?;
        route.missing_metadata.fetch_add(
            predicate.missing_metadata_count(packet.metadata()),
            Ordering::Relaxed,
        );
        let hit = match predicate.evaluate(packet.metadata(), packet.timestamp()) {
            Ok(hit) => hit,
            Err(error) => {
                route.evaluation_errors.fetch_add(1, Ordering::Relaxed);
                return Err(error);
            }
        };
        if hit {
            gen.rules[index].matched.fetch_add(1, Ordering::Relaxed);
            let out = context
                .out_ports
                .index_by_name(&rule.to)
                .ok_or_else(|| Error::InvalidArg(format!("unknown route output `{}`", rule.to)))?;
            context.emit(out, packet.clone())?;
            gen.rules[index].emitted.fetch_add(1, Ordering::Relaxed);
            context.shared.counter_add(
                &format!("route.{}.matched.{}", context.node_name, rule.to),
                1,
            );
            context.shared.counter_add(
                &format!("route.{}.emitted.{}", context.node_name, rule.to),
                1,
            );
            matched = true;
            if gen.config.mode == RouteMode::First {
                break;
            }
        }
    }
    if !matched {
        if let Some(port) = default_output {
            let out = context
                .out_ports
                .index_by_name(port)
                .ok_or_else(|| Error::InvalidArg(format!("unknown default output `{port}`")))?;
            context.emit(out, packet)?;
            route.default_emitted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        route.unmatched.fetch_add(1, Ordering::Relaxed);
        match gen.config.unmatched.as_str() {
            "drop" => {
                route.dropped.fetch_add(1, Ordering::Relaxed);
                context
                    .shared
                    .counter_add(&format!("route.{}.dropped", context.node_name), 1);
                Ok(())
            }
            "error" => {
                route.errors.fetch_add(1, Ordering::Relaxed);
                Err(Error::Kernel("route packet did not match any rule".into()))
            }
            port => {
                let out = context.out_ports.index_by_name(port).ok_or_else(|| {
                    Error::InvalidArg(format!("unknown unmatched output `{port}`"))
                })?;
                context
                    .shared
                    .counter_add(&format!("route.{}.emitted.{}", context.node_name, port), 1);
                context.emit(out, packet)?;
                Ok(())
            }
        }
    } else {
        Ok(())
    }
}

fn empty_table() -> KernelVTable {
    KernelVTable {
        create: None,
        get_contract: None,
        initialize: None,
        begin_run: None,
        process: None,
        end_run: None,
        shutdown: None,
        destroy: None,
    }
}

impl std::fmt::Debug for KernelInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KernelInstance{{`{}`}}", self.kernel_name)
    }
}

impl Drop for KernelInstance {
    fn drop(&mut self) {
        if let Some(f) = self.vtable.destroy {
            if !self.self_ptr.is_null() {
                let destroy = || unsafe { f(self.self_ptr) };
                if let Some(graph_id) = self.graph_id {
                    runtime::with_graph_callback(graph_id, destroy);
                } else {
                    destroy();
                }
            }
        }
        self.self_ptr = std::ptr::null_mut();
    }
}

/// 端口表:把 YAML 的端口声明整理成「序号 ↔ 名字 ↔ (tag,index)」三向查询。
///
/// **扁平序号 = 声明顺序**(ADR #17)。
#[derive(Debug, Default, Clone)]
pub struct PortTable {
    names: Vec<String>,
    tags: Vec<(String, usize)>,
    by_name: BTreeMap<String, usize>,
    by_tag: BTreeMap<(String, usize), usize>,
}

impl PortTable {
    pub fn build(decls: &[String], what: &str) -> Result<Self> {
        let mut t = PortTable::default();
        // 每个 tag 下自动编号的游标
        let mut auto: BTreeMap<String, usize> = BTreeMap::new();
        for decl in decls {
            let spec = parse_port_spec(decl)?;
            let idx = match spec.index {
                Some(i) => i,
                None => {
                    let c = auto.entry(spec.tag.clone()).or_insert(0);
                    let i = *c;
                    *c += 1;
                    i
                }
            };
            let flat = t.names.len();
            let key = (spec.tag.clone(), idx);
            if t.by_tag.contains_key(&key) {
                return Err(Error::InvalidArg(format!(
                    "{what}: port `{decl}` (tag=`{}`, index={idx}) is a duplicate",
                    spec.tag
                )));
            }
            if t.by_name.contains_key(&spec.name) {
                return Err(Error::InvalidArg(format!(
                    "{what}: port name `{}` is duplicated within the same kernel",
                    spec.name
                )));
            }
            t.by_tag.insert(key, flat);
            t.by_name.insert(spec.name.clone(), flat);
            t.names.push(spec.name);
            t.tags.push((spec.tag, idx));
        }
        t.check_tag_index_continuity(what)?;
        Ok(t)
    }

    /// 同一 tag 下的 index 必须从 0 连续(否则 `InputId(tag, i)` 会出现空洞)。
    fn check_tag_index_continuity(&self, what: &str) -> Result<()> {
        let mut per_tag: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (tag, idx) in &self.tags {
            per_tag.entry(tag.as_str()).or_default().push(*idx);
        }
        for (tag, mut idxs) in per_tag {
            idxs.sort_unstable();
            for (expect, got) in idxs.iter().enumerate() {
                if expect != *got {
                    return Err(Error::InvalidArg(format!(
                        "{what}: tag `{tag}` index must be contiguous from 0, got {idxs:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
    pub fn name(&self, flat: usize) -> Option<&str> {
        self.names.get(flat).map(|s| s.as_str())
    }
    pub fn names(&self) -> &[String] {
        &self.names
    }
    pub fn id_by_tag(&self, tag: &str, index: usize) -> Option<usize> {
        self.by_tag.get(&(tag.to_string(), index)).copied()
    }
    pub fn index_by_name(&self, name: &str) -> Option<usize> {
        self.by_name.get(name).copied()
    }
}

const PROBE_MAX_POSITIONAL_INDEX: usize = 1024;
const PROBE_TAG_ID_BASE: usize = 0x4000_0000;
const PROBE_TAG_ID_LIMIT: usize = 0x4000_1000;
const PROBE_MAX_TAG_VARIADIC_INDEX: usize = 16;

#[derive(Debug)]
struct ContractProbe {
    virtual_inputs: usize,
    virtual_outputs: usize,
    queried_num_inputs: bool,
    queried_num_outputs: bool,
    queried_input_names: bool,
    queried_output_names: bool,
    input_positional: BTreeMap<usize, u64>,
    output_positional: BTreeMap<usize, u64>,
    input_tag_ids: BTreeMap<(String, usize), usize>,
    output_tag_ids: BTreeMap<(String, usize), usize>,
    input_id_to_tag: BTreeMap<usize, (String, usize)>,
    output_id_to_tag: BTreeMap<usize, (String, usize)>,
    input_tagged_types: BTreeMap<(String, usize), u64>,
    output_tagged_types: BTreeMap<(String, usize), u64>,
    input_variadic_tags: BTreeSet<String>,
    output_variadic_tags: BTreeSet<String>,
    input_untagged_variadic: bool,
    output_untagged_variadic: bool,
}

impl ContractProbe {
    fn new(virtual_inputs: usize, virtual_outputs: usize) -> Self {
        Self {
            virtual_inputs,
            virtual_outputs,
            queried_num_inputs: false,
            queried_num_outputs: false,
            queried_input_names: false,
            queried_output_names: false,
            input_positional: BTreeMap::new(),
            output_positional: BTreeMap::new(),
            input_tag_ids: BTreeMap::new(),
            output_tag_ids: BTreeMap::new(),
            input_id_to_tag: BTreeMap::new(),
            output_id_to_tag: BTreeMap::new(),
            input_tagged_types: BTreeMap::new(),
            output_tagged_types: BTreeMap::new(),
            input_variadic_tags: BTreeSet::new(),
            output_variadic_tags: BTreeSet::new(),
            input_untagged_variadic: false,
            output_untagged_variadic: false,
        }
    }

    fn alloc_tag_id(
        tag: &str,
        index: usize,
        tag_ids: &mut BTreeMap<(String, usize), usize>,
        id_to_tag: &mut BTreeMap<usize, (String, usize)>,
        variadic_tags: &mut BTreeSet<String>,
        untagged_variadic: &mut bool,
    ) -> Option<usize> {
        if tag.is_empty() {
            if index >= PROBE_MAX_TAG_VARIADIC_INDEX {
                *untagged_variadic = true;
                return None;
            }
            return Some(index);
        }
        if index >= PROBE_MAX_TAG_VARIADIC_INDEX {
            variadic_tags.insert(tag.to_string());
            return None;
        }
        let key = (tag.to_string(), index);
        if let Some(&existing) = tag_ids.get(&key) {
            return Some(existing);
        }
        let next_id = PROBE_TAG_ID_BASE + id_to_tag.len();
        if next_id >= PROBE_TAG_ID_LIMIT {
            return None;
        }
        tag_ids.insert(key.clone(), next_id);
        id_to_tag.insert(next_id, key);
        Some(next_id)
    }
}

/// A kernel's port contract: payload-type constraints plus required side packets.
///
/// Port counts and names come from YAML and are already known when the contract is built; the
/// kernel only fills in the types. During static introspection ([`probe_kernel_contract`]), a
/// read-only probing mode records port declarations without a graph or kernel instance.
#[derive(Debug)]
pub struct Contract {
    pub inputs: std::sync::Arc<PortTable>,
    pub outputs: std::sync::Arc<PortTable>,
    /// 0 = 未声明(接受任意类型)
    pub input_types: Vec<u64>,
    pub output_types: Vec<u64>,
    pub required_side_packets: Vec<String>,
    error: Option<String>,
    probe: Option<Mutex<ContractProbe>>,
}

impl Contract {
    pub fn new(inputs: std::sync::Arc<PortTable>, outputs: std::sync::Arc<PortTable>) -> Self {
        let ni = inputs.len();
        let no = outputs.len();
        Self {
            inputs,
            outputs,
            input_types: vec![0; ni],
            output_types: vec![0; no],
            required_side_packets: Vec::new(),
            error: None,
            probe: None,
        }
    }

    /// Construct a contract in read-only probing mode for static introspection.
    ///
    /// No graph edges or kernel instances are required. Read-only accessors report
    /// `virtual_inputs` / `virtual_outputs` and synthesize tagged port handles, while
    /// type setters record declared port contracts instead of rejecting out-of-range indices.
    pub(crate) fn new_probe(virtual_inputs: usize, virtual_outputs: usize) -> Self {
        Self {
            inputs: std::sync::Arc::new(PortTable::default()),
            outputs: std::sync::Arc::new(PortTable::default()),
            input_types: Vec::new(),
            output_types: Vec::new(),
            required_side_packets: Vec::new(),
            error: None,
            probe: Some(Mutex::new(ContractProbe::new(
                virtual_inputs,
                virtual_outputs,
            ))),
        }
    }

    pub fn is_probing(&self) -> bool {
        self.probe.is_some()
    }

    pub(crate) fn num_inputs(&self) -> usize {
        if let Some(probe) = &self.probe {
            let mut state = probe.lock().unwrap_or_else(|e| e.into_inner());
            state.queried_num_inputs = true;
            return state.virtual_inputs;
        }
        self.inputs.len()
    }

    pub(crate) fn num_outputs(&self) -> usize {
        if let Some(probe) = &self.probe {
            let mut state = probe.lock().unwrap_or_else(|e| e.into_inner());
            state.queried_num_outputs = true;
            return state.virtual_outputs;
        }
        self.outputs.len()
    }

    pub(crate) fn input_id(&self, tag: &str, index: usize) -> Option<usize> {
        if let Some(probe) = &self.probe {
            let mut state = probe.lock().unwrap_or_else(|e| e.into_inner());
            let s = &mut *state;
            return ContractProbe::alloc_tag_id(
                tag,
                index,
                &mut s.input_tag_ids,
                &mut s.input_id_to_tag,
                &mut s.input_variadic_tags,
                &mut s.input_untagged_variadic,
            );
        }
        self.inputs.id_by_tag(tag, index)
    }

    pub(crate) fn output_id(&self, tag: &str, index: usize) -> Option<usize> {
        if let Some(probe) = &self.probe {
            let mut state = probe.lock().unwrap_or_else(|e| e.into_inner());
            let s = &mut *state;
            return ContractProbe::alloc_tag_id(
                tag,
                index,
                &mut s.output_tag_ids,
                &mut s.output_id_to_tag,
                &mut s.output_variadic_tags,
                &mut s.output_untagged_variadic,
            );
        }
        self.outputs.id_by_tag(tag, index)
    }

    pub(crate) fn input_index_by_name(&self, name: &str) -> Option<usize> {
        if let Some(probe) = &self.probe {
            let mut state = probe.lock().unwrap_or_else(|e| e.into_inner());
            state.queried_input_names = true;
            return None;
        }
        self.inputs.index_by_name(name)
    }

    pub(crate) fn output_index_by_name(&self, name: &str) -> Option<usize> {
        if let Some(probe) = &self.probe {
            let mut state = probe.lock().unwrap_or_else(|e| e.into_inner());
            state.queried_output_names = true;
            return None;
        }
        self.outputs.index_by_name(name)
    }

    pub(crate) fn input_name(&self, idx: usize) -> Option<&str> {
        if let Some(probe) = &self.probe {
            let mut state = probe.lock().unwrap_or_else(|e| e.into_inner());
            state.queried_input_names = true;
            return None;
        }
        self.inputs.name(idx)
    }

    pub(crate) fn output_name(&self, idx: usize) -> Option<&str> {
        if let Some(probe) = &self.probe {
            let mut state = probe.lock().unwrap_or_else(|e| e.into_inner());
            state.queried_output_names = true;
            return None;
        }
        self.outputs.name(idx)
    }

    pub(crate) fn set_input_type(&mut self, idx: usize, type_id: u64) {
        if let Some(probe) = &mut self.probe {
            let state = probe.get_mut().unwrap_or_else(|e| e.into_inner());
            if let Some(tag_key) = state.input_id_to_tag.get(&idx).cloned() {
                state.input_tagged_types.insert(tag_key, type_id);
            } else if idx < PROBE_MAX_POSITIONAL_INDEX {
                state.input_positional.insert(idx, type_id);
            } else {
                self.record_error(format!(
                    "input port index {idx} is out of range during contract probe"
                ));
            }
            return;
        }
        if let Some(slot) = self.input_types.get_mut(idx) {
            *slot = type_id;
        } else {
            self.record_error(format!(
                "input port index {idx} is out of range (num_inputs={})",
                self.input_types.len()
            ));
        }
    }

    pub(crate) fn set_output_type(&mut self, idx: usize, type_id: u64) {
        if let Some(probe) = &mut self.probe {
            let state = probe.get_mut().unwrap_or_else(|e| e.into_inner());
            if let Some(tag_key) = state.output_id_to_tag.get(&idx).cloned() {
                state.output_tagged_types.insert(tag_key, type_id);
            } else if idx < PROBE_MAX_POSITIONAL_INDEX {
                state.output_positional.insert(idx, type_id);
            } else {
                self.record_error(format!(
                    "output port index {idx} is out of range during contract probe"
                ));
            }
            return;
        }
        if let Some(slot) = self.output_types.get_mut(idx) {
            *slot = type_id;
        } else {
            self.record_error(format!(
                "output port index {idx} is out of range (num_outputs={})",
                self.output_types.len()
            ));
        }
    }

    pub(crate) fn require_side_packet(&mut self, name: &str) {
        if name.is_empty() {
            self.record_error("required side packet name must not be empty");
        } else {
            self.required_side_packets.push(name.to_string());
        }
    }

    pub(crate) fn record_error(&mut self, message: impl Into<String>) {
        if self.error.is_none() {
            self.error = Some(message.into());
        }
    }

    pub(crate) fn take_error(&mut self) -> Option<String> {
        self.error.take()
    }

    fn into_probe_state(self) -> Option<(ContractProbe, Vec<String>, Option<String>)> {
        let probe = self.probe?.into_inner().unwrap_or_else(|e| e.into_inner());
        Some((probe, self.required_side_packets, self.error))
    }
}

/// Classification of a static [`probe_kernel_contract`] result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContractProbeStatus {
    /// Static `get_contract` declared a fixed set of ports and/or required side packets.
    Declared,
    /// Kernel has no `get_contract` callback or its callback declared no ports/side packets.
    Undeclared,
    /// `get_contract` inspected port counts/names or looped over variadic ports; reported
    /// entries reflect probed signatures and `inputs_dynamic`/`outputs_dynamic` flags.
    Dynamic,
    /// `get_contract` reported an error (or declared an invalid type id / side packet).
    Error,
}

impl ContractProbeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Declared => "declared",
            Self::Undeclared => "undeclared",
            Self::Dynamic => "dynamic",
            Self::Error => "error",
        }
    }
}

/// One declared input or output port discovered by [`probe_kernel_contract`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractPortInfo {
    /// Positional port index when declared by flat index (`None` for tag-addressed ports).
    pub index: Option<usize>,
    /// Port tag when addressed via `input_id(tag, index)` / `output_id(tag, index)`.
    pub tag: Option<String>,
    /// Tag-local index (0-based) when `tag` is `Some`.
    pub tag_index: Option<usize>,
    /// Declared payload type id (`0` = any).
    pub type_id: u64,
    /// Human-readable payload type name (`"any"`, `"I64"`, `"Buffer"`, or registered custom name).
    pub type_name: String,
    /// True when the port was observed to be optional (absent at the minimum accepted arity).
    pub optional: bool,
    /// True when the port represents a repeating/variadic pattern (`i..N` or `TAG:0..N`).
    pub variadic: bool,
}

/// Static contract metadata probed from a registered kernel without instantiating it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelContractInfo {
    pub kernel: String,
    pub language: KernelLanguage,
    pub status: ContractProbeStatus,
    pub inputs: Vec<ContractPortInfo>,
    pub outputs: Vec<ContractPortInfo>,
    pub inputs_dynamic: bool,
    pub outputs_dynamic: bool,
    pub required_side_packets: Vec<String>,
    pub error: Option<String>,
}

struct SingleProbeOutcome {
    probe: ContractProbe,
    required_side_packets: Vec<String>,
    error: Option<String>,
}

impl SingleProbeOutcome {
    fn validate(&self) -> std::result::Result<(), String> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        for (&idx, &type_id) in &self.probe.input_positional {
            crate::packet::validate_type_id(type_id)
                .map_err(|error| format!("input port {idx} declares an invalid type: {error}"))?;
        }
        for ((tag, idx), &type_id) in &self.probe.input_tagged_types {
            crate::packet::validate_type_id(type_id).map_err(|error| {
                format!("input port `{tag}:{idx}` declares an invalid type: {error}")
            })?;
        }
        for (&idx, &type_id) in &self.probe.output_positional {
            crate::packet::validate_type_id(type_id)
                .map_err(|error| format!("output port {idx} declares an invalid type: {error}"))?;
        }
        for ((tag, idx), &type_id) in &self.probe.output_tagged_types {
            crate::packet::validate_type_id(type_id).map_err(|error| {
                format!("output port `{tag}:{idx}` declares an invalid type: {error}")
            })?;
        }
        let mut seen = BTreeSet::new();
        for side_packet in &self.required_side_packets {
            if side_packet.is_empty() {
                return Err("GetContract declares an empty required side packet name".into());
            }
            if !seen.insert(side_packet.as_str()) {
                return Err(format!(
                    "GetContract declares required side packet `{side_packet}` more than once"
                ));
            }
        }
        Ok(())
    }
}

fn contract_type_name(type_id: u64) -> String {
    if type_id == crate::packet::type_id::NONE {
        "any".to_string()
    } else {
        crate::packet::type_name(type_id)
    }
}

fn run_single_contract_probe(
    kernel_name: &str,
    virtual_inputs: usize,
    virtual_outputs: usize,
) -> Result<SingleProbeOutcome> {
    let mut contract = Contract::new_probe(virtual_inputs, virtual_outputs);
    // SAFETY: contract is alive and exclusively borrowed during the static callback.
    unsafe {
        KernelInstance::fill_contract(kernel_name, &mut contract as *mut Contract as *mut c_void)
    }?;
    let (probe, required_side_packets, error) = contract
        .into_probe_state()
        .expect("probe contract must hold probe state");
    Ok(SingleProbeOutcome {
        probe,
        required_side_packets,
        error,
    })
}

fn build_tagged_ports(
    tag_ids: &BTreeMap<(String, usize), usize>,
    tagged_types: &BTreeMap<(String, usize), u64>,
    variadic_tags: &BTreeSet<String>,
) -> Vec<ContractPortInfo> {
    let mut ports = Vec::new();
    let mut emitted_variadic_tags = BTreeSet::new();
    for (tag, index) in tag_ids.keys() {
        if variadic_tags.contains(tag) {
            if !emitted_variadic_tags.insert(tag.clone()) {
                continue;
            }
            let type_id = tagged_types
                .get(&(tag.clone(), 0))
                .copied()
                .unwrap_or(crate::packet::type_id::NONE);
            ports.push(ContractPortInfo {
                index: None,
                tag: Some(tag.clone()),
                tag_index: Some(0),
                type_id,
                type_name: contract_type_name(type_id),
                optional: false,
                variadic: true,
            });
            continue;
        }
        let type_id = tagged_types
            .get(&(tag.clone(), *index))
            .copied()
            .unwrap_or(crate::packet::type_id::NONE);
        ports.push(ContractPortInfo {
            index: None,
            tag: Some(tag.clone()),
            tag_index: Some(*index),
            type_id,
            type_name: contract_type_name(type_id),
            optional: false,
            variadic: false,
        });
    }
    ports
}

fn build_positional_ports_single(
    positional: &BTreeMap<usize, u64>,
    untagged_variadic: bool,
) -> Vec<ContractPortInfo> {
    if untagged_variadic && !positional.is_empty() {
        let first_type = positional
            .get(&0)
            .copied()
            .unwrap_or(crate::packet::type_id::NONE);
        if positional.values().all(|&t| t == first_type) {
            return vec![ContractPortInfo {
                index: Some(0),
                tag: None,
                tag_index: None,
                type_id: first_type,
                type_name: contract_type_name(first_type),
                optional: false,
                variadic: true,
            }];
        }
    }
    positional
        .iter()
        .map(|(&index, &type_id)| ContractPortInfo {
            index: Some(index),
            tag: None,
            tag_index: None,
            type_id,
            type_name: contract_type_name(type_id),
            optional: false,
            variadic: false,
        })
        .collect()
}

/// Synthesize positional ports for one axis across a chain of succeeding arity probes
/// `[base, step1, step2, ...]` where each step increases that axis's virtual count by 1.
fn synthesize_dynamic_positional_ports(
    chain: &[&BTreeMap<usize, u64>],
    untagged_variadic: bool,
) -> Vec<ContractPortInfo> {
    let Some(&base) = chain.first() else {
        return Vec::new();
    };
    if chain.len() == 1 {
        return build_positional_ports_single(base, untagged_variadic);
    }

    let mut added: Vec<Vec<(usize, u64)>> = Vec::new();
    for pair in chain.windows(2) {
        let prev = pair[0];
        let next = pair[1];
        let new_ports: Vec<(usize, u64)> = next
            .iter()
            .filter(|(idx, _)| !prev.contains_key(idx))
            .map(|(&idx, &ty)| (idx, ty))
            .collect();
        added.push(new_ports);
    }

    let mut variadic_tail: Option<(usize, u64, bool)> = None;
    for pair in added.windows(2) {
        if pair[0].len() == 1 && pair[1].len() == 1 {
            let (idx0, ty0) = pair[0][0];
            let (idx1, ty1) = pair[1][0];
            if idx1 == idx0 + 1 && ty0 == ty1 {
                if idx0 > 0
                    && !base.contains_key(&idx0)
                    && base.get(&(idx0 - 1)) == Some(&ty0)
                    && base.keys().next_back() == Some(&(idx0 - 1))
                {
                    variadic_tail = Some((idx0 - 1, ty0, false));
                } else {
                    variadic_tail = Some((idx0, ty0, !base.contains_key(&idx0)));
                }
                break;
            }
        }
    }

    if let Some((start_idx, tail_type, tail_optional)) = variadic_tail {
        let mut ports = Vec::new();
        for (&idx, &ty) in base {
            if idx < start_idx {
                ports.push(ContractPortInfo {
                    index: Some(idx),
                    tag: None,
                    tag_index: None,
                    type_id: ty,
                    type_name: contract_type_name(ty),
                    optional: false,
                    variadic: false,
                });
            }
        }
        for step_added in &added {
            for &(idx, ty) in step_added {
                if idx < start_idx && !ports.iter().any(|p| p.index == Some(idx)) {
                    ports.push(ContractPortInfo {
                        index: Some(idx),
                        tag: None,
                        tag_index: None,
                        type_id: ty,
                        type_name: contract_type_name(ty),
                        optional: true,
                        variadic: false,
                    });
                }
            }
        }
        ports.sort_by_key(|p| p.index.unwrap_or(usize::MAX));
        ports.push(ContractPortInfo {
            index: Some(start_idx),
            tag: None,
            tag_index: None,
            type_id: tail_type,
            type_name: contract_type_name(tail_type),
            optional: tail_optional,
            variadic: true,
        });
        return ports;
    }

    let mut merged = base.clone();
    for step in &chain[1..] {
        for (&idx, &ty) in *step {
            merged.entry(idx).or_insert(ty);
        }
    }
    merged
        .into_iter()
        .map(|(index, type_id)| ContractPortInfo {
            index: Some(index),
            tag: None,
            tag_index: None,
            type_id,
            type_name: contract_type_name(type_id),
            optional: !base.contains_key(&index),
            variadic: false,
        })
        .collect()
}

/// Statically probe a registered kernel's port contract without instantiating it.
///
/// Invokes the kernel's existing static `get_contract` vtable entry against a read-only
/// probing [`Contract`]. No kernel instances are created and no C ABI v6 / Plugin ABI v3
/// extensions are required.
///
/// Returns `Err(Error::NotFound)` if `kernel_name` is not registered. Errors reported by
/// the kernel's `get_contract` callback itself are returned as
/// `Ok(KernelContractInfo { status: ContractProbeStatus::Error, .. })`.
pub fn probe_kernel_contract(kernel_name: &str) -> Result<KernelContractInfo> {
    let reg = lookup(kernel_name).ok_or_else(|| not_registered(kernel_name))?;
    if reg.vtable.get_contract.is_none() {
        return Ok(KernelContractInfo {
            kernel: kernel_name.to_string(),
            language: reg.language,
            status: ContractProbeStatus::Undeclared,
            inputs: Vec::new(),
            outputs: Vec::new(),
            inputs_dynamic: false,
            outputs_dynamic: false,
            required_side_packets: Vec::new(),
            error: None,
        });
    }

    let p0 = run_single_contract_probe(kernel_name, 0, 0)?;

    // Fast path: static contract that never inspected port counts.
    if !p0.probe.queried_num_inputs && !p0.probe.queried_num_outputs {
        if let Err(error) = p0.validate() {
            return Ok(KernelContractInfo {
                kernel: kernel_name.to_string(),
                language: reg.language,
                status: ContractProbeStatus::Error,
                inputs: Vec::new(),
                outputs: Vec::new(),
                inputs_dynamic: p0.probe.input_untagged_variadic
                    || !p0.probe.input_variadic_tags.is_empty()
                    || p0.probe.queried_input_names,
                outputs_dynamic: p0.probe.output_untagged_variadic
                    || !p0.probe.output_variadic_tags.is_empty()
                    || p0.probe.queried_output_names,
                required_side_packets: Vec::new(),
                error: Some(error),
            });
        }

        let mut inputs = build_positional_ports_single(
            &p0.probe.input_positional,
            p0.probe.input_untagged_variadic,
        );
        inputs.extend(build_tagged_ports(
            &p0.probe.input_tag_ids,
            &p0.probe.input_tagged_types,
            &p0.probe.input_variadic_tags,
        ));

        let mut outputs = build_positional_ports_single(
            &p0.probe.output_positional,
            p0.probe.output_untagged_variadic,
        );
        outputs.extend(build_tagged_ports(
            &p0.probe.output_tag_ids,
            &p0.probe.output_tagged_types,
            &p0.probe.output_variadic_tags,
        ));

        let inputs_dynamic = p0.probe.input_untagged_variadic
            || !p0.probe.input_variadic_tags.is_empty()
            || p0.probe.queried_input_names;
        let outputs_dynamic = p0.probe.output_untagged_variadic
            || !p0.probe.output_variadic_tags.is_empty()
            || p0.probe.queried_output_names;

        let status = if inputs.is_empty()
            && outputs.is_empty()
            && p0.required_side_packets.is_empty()
            && !inputs_dynamic
            && !outputs_dynamic
        {
            ContractProbeStatus::Undeclared
        } else if inputs_dynamic || outputs_dynamic {
            ContractProbeStatus::Dynamic
        } else {
            ContractProbeStatus::Declared
        };

        return Ok(KernelContractInfo {
            kernel: kernel_name.to_string(),
            language: reg.language,
            status,
            inputs,
            outputs,
            inputs_dynamic,
            outputs_dynamic,
            required_side_packets: p0.required_side_packets,
            error: None,
        });
    }

    // Dynamic-arity path: get_contract queried num_inputs() and/or num_outputs().
    let q_in0 = p0.probe.queried_num_inputs;
    let q_out0 = p0.probe.queried_num_outputs;

    let (base_in, base_out, base) = if p0.validate().is_ok() {
        (0usize, 0usize, p0)
    } else {
        let initial_error = p0.validate().unwrap_err();
        let mut seen_in = q_in0;
        let mut seen_out = q_out0;
        let mut tried = BTreeSet::new();
        tried.insert((0usize, 0usize));
        let mut queue: std::collections::VecDeque<(usize, usize)> = match (q_in0, q_out0) {
            (true, false) => [(1, 0), (2, 0), (3, 0), (4, 0)].into(),
            (false, true) => [(0, 1), (0, 2), (0, 3), (0, 4)].into(),
            _ => [
                (1, 1),
                (1, 0),
                (0, 1),
                (2, 1),
                (1, 2),
                (2, 2),
                (3, 1),
                (1, 3),
                (3, 3),
                (4, 1),
                (1, 4),
                (4, 4),
            ]
            .into(),
        };
        let mut found = None;
        while let Some((ni, no)) = queue.pop_front() {
            if !tried.insert((ni, no)) {
                continue;
            }
            let trial = run_single_contract_probe(kernel_name, ni, no)?;
            if trial.validate().is_ok() {
                found = Some((ni, no, trial));
                break;
            }
            // A short-circuit guard (e.g. `num_inputs() == 0 || num_inputs() != num_outputs()`)
            // may only reach the second axis once the first axis is non-zero.
            let newly_in = trial.probe.queried_num_inputs && !seen_in;
            let newly_out = trial.probe.queried_num_outputs && !seen_out;
            seen_in |= trial.probe.queried_num_inputs;
            seen_out |= trial.probe.queried_num_outputs;
            if newly_in || newly_out {
                for pair in [
                    (1, 1),
                    (2, 1),
                    (1, 2),
                    (2, 2),
                    (3, 1),
                    (1, 3),
                    (3, 3),
                    (4, 1),
                    (1, 4),
                    (4, 4),
                ] {
                    if !tried.contains(&pair) {
                        queue.push_back(pair);
                    }
                }
            }
        }
        let Some(hit) = found else {
            return Ok(KernelContractInfo {
                kernel: kernel_name.to_string(),
                language: reg.language,
                status: ContractProbeStatus::Error,
                inputs: Vec::new(),
                outputs: Vec::new(),
                inputs_dynamic: q_in0,
                outputs_dynamic: q_out0,
                required_side_packets: Vec::new(),
                error: Some(initial_error),
            });
        };
        hit
    };

    let q_in = q_in0 || base.probe.queried_num_inputs;
    let q_out = q_out0 || base.probe.queried_num_outputs;

    let mut in_steps: Vec<SingleProbeOutcome> = Vec::new();
    let mut out_steps: Vec<SingleProbeOutcome> = Vec::new();
    let mut diag_steps: Vec<SingleProbeOutcome> = Vec::new();

    if q_in {
        for delta in 1..=3 {
            let trial = run_single_contract_probe(kernel_name, base_in + delta, base_out)?;
            if trial.validate().is_ok() {
                in_steps.push(trial);
            } else {
                break;
            }
        }
    }
    if q_out {
        for delta in 1..=3 {
            let trial = run_single_contract_probe(kernel_name, base_in, base_out + delta)?;
            if trial.validate().is_ok() {
                out_steps.push(trial);
            } else {
                break;
            }
        }
    }
    if q_in && q_out && in_steps.is_empty() && out_steps.is_empty() {
        for delta in 1..=3 {
            let trial = run_single_contract_probe(kernel_name, base_in + delta, base_out + delta)?;
            if trial.validate().is_ok() {
                diag_steps.push(trial);
            } else {
                break;
            }
        }
    }

    let mut in_chain: Vec<&BTreeMap<usize, u64>> = vec![&base.probe.input_positional];
    if !in_steps.is_empty() {
        in_chain.extend(in_steps.iter().map(|s| &s.probe.input_positional));
    } else if !diag_steps.is_empty() {
        in_chain.extend(diag_steps.iter().map(|s| &s.probe.input_positional));
    }

    let mut out_chain: Vec<&BTreeMap<usize, u64>> = vec![&base.probe.output_positional];
    if !out_steps.is_empty() {
        out_chain.extend(out_steps.iter().map(|s| &s.probe.output_positional));
    } else if !diag_steps.is_empty() {
        out_chain.extend(diag_steps.iter().map(|s| &s.probe.output_positional));
    }

    let mut inputs =
        synthesize_dynamic_positional_ports(&in_chain, base.probe.input_untagged_variadic);
    inputs.extend(build_tagged_ports(
        &base.probe.input_tag_ids,
        &base.probe.input_tagged_types,
        &base.probe.input_variadic_tags,
    ));

    let mut outputs =
        synthesize_dynamic_positional_ports(&out_chain, base.probe.output_untagged_variadic);
    outputs.extend(build_tagged_ports(
        &base.probe.output_tag_ids,
        &base.probe.output_tagged_types,
        &base.probe.output_variadic_tags,
    ));

    let inputs_dynamic = q_in
        || base.probe.input_untagged_variadic
        || !base.probe.input_variadic_tags.is_empty()
        || base.probe.queried_input_names;
    let outputs_dynamic = q_out
        || base.probe.output_untagged_variadic
        || !base.probe.output_variadic_tags.is_empty()
        || base.probe.queried_output_names;

    Ok(KernelContractInfo {
        kernel: kernel_name.to_string(),
        language: reg.language,
        status: ContractProbeStatus::Dynamic,
        inputs,
        outputs,
        inputs_dynamic,
        outputs_dynamic,
        required_side_packets: base.required_side_packets,
        error: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decls(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn flat_index_follows_declaration_order() {
        // ADR #17:扁平序号就是 YAML 里的书写顺序,不按 tag 排序
        let t = PortTable::build(&decls(&["ZZZ:z", "plain", "AAA:a"]), "test").unwrap();
        assert_eq!(t.name(0), Some("z"));
        assert_eq!(t.name(1), Some("plain"));
        assert_eq!(t.name(2), Some("a"));
    }

    #[test]
    fn lookup_by_tag_and_by_name() {
        let t = PortTable::build(
            &decls(&["frames", "VIDEO:cam0", "MASK:0:m0", "MASK:1:m1"]),
            "test",
        )
        .unwrap();
        assert_eq!(t.id_by_tag("VIDEO", 0), Some(1));
        assert_eq!(t.id_by_tag("MASK", 1), Some(3));
        assert_eq!(t.id_by_tag("MASK", 5), None);
        assert_eq!(t.index_by_name("frames"), Some(0));
        assert_eq!(t.index_by_name("nope"), None);
        // 无 tag 的归入空 tag,自动编号
        assert_eq!(t.id_by_tag("", 0), Some(0));
    }

    #[test]
    fn auto_index_per_tag() {
        let t = PortTable::build(&decls(&["A:x", "A:y", "B:z"]), "test").unwrap();
        assert_eq!(t.id_by_tag("A", 0), Some(0));
        assert_eq!(t.id_by_tag("A", 1), Some(1));
        assert_eq!(t.id_by_tag("B", 0), Some(2));
    }

    #[test]
    fn rejects_duplicate_and_discontinuous() {
        assert!(
            PortTable::build(&decls(&["A:0:x", "A:0:y"]), "t").is_err(),
            "same tag and index duplicated"
        );
        assert!(
            PortTable::build(&decls(&["a", "a"]), "t").is_err(),
            "duplicate port name"
        );
        let err = PortTable::build(&decls(&["A:1:x"]), "t").unwrap_err();
        assert!(
            err.to_string().contains("contiguous"),
            "index has a gap: {err}"
        );
    }

    #[test]
    fn register_rejects_vtable_without_process() {
        let vt = KernelVTable {
            create: None,
            get_contract: None,
            initialize: None,
            begin_run: None,
            process: None,
            end_run: None,
            shutdown: None,
            destroy: None,
        };
        // SAFETY: the vtable has no callbacks and the factory is null.
        let err = unsafe { register("__no_process__", vt, std::ptr::null_mut()) }.unwrap_err();
        assert!(err.to_string().contains("process"), "{err}");
    }

    #[test]
    fn lookup_missing_kernel_lists_available() {
        let err = KernelInstance::create("__definitely_missing__").unwrap_err();
        // 报错要能指导用户 —— 列出可用名字
        assert!(err.to_string().contains("registered"), "{err}");
    }

    unsafe extern "C" fn batch_test_process(_instance: *mut c_void, _context: *mut c_void) -> i32 {
        0
    }

    fn batch_test_vtable() -> KernelVTable {
        KernelVTable {
            create: None,
            get_contract: None,
            initialize: None,
            begin_run: None,
            process: Some(batch_test_process),
            end_run: None,
            shutdown: None,
            destroy: None,
        }
    }

    #[test]
    fn plugin_batch_publishes_kernel_and_type_together() {
        let kernel_name = "__plugin_batch_atomic_success_test__";
        let type_name = "lmflow.test.PluginBatchAtomicSuccess";
        let type_id = crate::packet::fnv1a_type_id(type_name);

        // SAFETY: the vtable contains only a static callback and the factory is null.
        unsafe {
            register_plugin_batch(
                vec![(
                    kernel_name.to_string(),
                    batch_test_vtable(),
                    std::ptr::null_mut(),
                    KernelLanguage::Cpp,
                )],
                vec![(type_id, type_name.to_string(), 8, 8)],
            )
        }
        .unwrap();

        assert!(lookup(kernel_name).is_some());
        assert_eq!(
            crate::packet::type_descriptor(type_id).map(|d| d.name),
            Some(type_name.to_string())
        );
    }

    #[test]
    fn plugin_batch_validation_failure_publishes_neither_registry() {
        let existing_name = "__plugin_batch_atomic_existing_test__";
        let staged_type_name = "lmflow.test.PluginBatchAtomicRollback";
        let staged_type_id = crate::packet::fnv1a_type_id(staged_type_name);
        // SAFETY: the vtable contains only a static callback and the factory is null.
        unsafe {
            register_with_language(
                existing_name,
                batch_test_vtable(),
                std::ptr::null_mut(),
                KernelLanguage::Cpp,
            )
        }
        .unwrap();

        // SAFETY: the vtable contains only a static callback and the factory is null.
        let error = unsafe {
            register_plugin_batch(
                vec![(
                    existing_name.to_string(),
                    batch_test_vtable(),
                    std::ptr::null_mut(),
                    KernelLanguage::Cpp,
                )],
                vec![(staged_type_id, staged_type_name.to_string(), 8, 8)],
            )
        }
        .unwrap_err();

        assert!(error.to_string().contains("already registered"));
        assert!(lookup(existing_name).is_some());
        assert!(crate::packet::type_descriptor(staged_type_id).is_none());
    }

    #[test]
    fn plugin_batch_impossible_layout_publishes_neither_registry() {
        let kernel_name = "__plugin_batch_invalid_layout_test__";
        let valid_type_name = "lmflow.test.PluginBatchInvalidLayoutValid";
        let invalid_type_name = "lmflow.test.PluginBatchInvalidLayoutInvalid";
        let valid_type_id = crate::packet::fnv1a_type_id(valid_type_name);
        let invalid_type_id = crate::packet::fnv1a_type_id(invalid_type_name);

        // SAFETY: the vtable contains only a static callback and the factory is null.
        let register_batch = |invalid_size| unsafe {
            register_plugin_batch(
                vec![(
                    kernel_name.to_string(),
                    batch_test_vtable(),
                    std::ptr::null_mut(),
                    KernelLanguage::Cpp,
                )],
                vec![
                    (valid_type_id, valid_type_name.to_string(), 8, 8),
                    (
                        invalid_type_id,
                        invalid_type_name.to_string(),
                        invalid_size,
                        8,
                    ),
                ],
            )
        };

        let error = register_batch(9).unwrap_err();
        let message = error.to_string();
        assert!(message.contains(invalid_type_name), "{message}");
        assert!(message.contains("size=9"), "{message}");
        assert!(message.contains("align=8"), "{message}");
        assert!(message.contains("multiple of alignment"), "{message}");
        assert!(crate::packet::type_descriptor(valid_type_id).is_none());
        assert!(crate::packet::type_descriptor(invalid_type_id).is_none());
        assert!(lookup(kernel_name).is_none());

        register_batch(16).unwrap();
        assert_eq!(
            crate::packet::type_descriptor(valid_type_id).unwrap().size,
            8
        );
        assert_eq!(
            crate::packet::type_descriptor(invalid_type_id)
                .unwrap()
                .size,
            16
        );
        assert!(lookup(kernel_name).is_some());
    }
}
