//! 算子:vtable 抽象、全局注册表、端口表与契约。

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, LazyLock, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::block::BlockRuntime;
use crate::config::{parse_port_spec, RouteConfig};
use crate::context::Context;
use crate::contract_probe::ContractProbe;
use crate::lifecycle::RunTermination;
use crate::route::RouteRuntime;
use crate::runtime;
use crate::status::{Error, Result};

pub use crate::contract_probe::{
    probe_kernel_contract, ContractPortInfo, ContractProbeStatus, KernelContractInfo,
};
pub(crate) use crate::route::{RouteGeneration, RouteStatsSnapshot};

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
pub(crate) fn not_registered(name: &str) -> Error {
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
            internal: Some(InternalRuntime::Route(RouteRuntime::new(config))),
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
        Some(route.stats())
    }

    pub(crate) fn reset_stats(&self) {
        let Some(InternalRuntime::Route(route)) = &self.internal else {
            return;
        };
        route.reset_stats();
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
                InternalRuntime::Route(route) => route.process(context),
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
            return probe
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .query_num_inputs();
        }
        self.inputs.len()
    }

    pub(crate) fn num_outputs(&self) -> usize {
        if let Some(probe) = &self.probe {
            return probe
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .query_num_outputs();
        }
        self.outputs.len()
    }

    pub(crate) fn input_id(&self, tag: &str, index: usize) -> Option<usize> {
        if let Some(probe) = &self.probe {
            return probe
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .alloc_input_tag_id(tag, index);
        }
        self.inputs.id_by_tag(tag, index)
    }

    pub(crate) fn output_id(&self, tag: &str, index: usize) -> Option<usize> {
        if let Some(probe) = &self.probe {
            return probe
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .alloc_output_tag_id(tag, index);
        }
        self.outputs.id_by_tag(tag, index)
    }

    pub(crate) fn input_index_by_name(&self, name: &str) -> Option<usize> {
        if let Some(probe) = &self.probe {
            probe
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_input_name_query();
            return None;
        }
        self.inputs.index_by_name(name)
    }

    pub(crate) fn output_index_by_name(&self, name: &str) -> Option<usize> {
        if let Some(probe) = &self.probe {
            probe
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_output_name_query();
            return None;
        }
        self.outputs.index_by_name(name)
    }

    pub(crate) fn input_name(&self, idx: usize) -> Option<&str> {
        if let Some(probe) = &self.probe {
            probe
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_input_name_query();
            return None;
        }
        self.inputs.name(idx)
    }

    pub(crate) fn output_name(&self, idx: usize) -> Option<&str> {
        if let Some(probe) = &self.probe {
            probe
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_output_name_query();
            return None;
        }
        self.outputs.name(idx)
    }

    pub(crate) fn set_input_type(&mut self, idx: usize, type_id: u64) {
        if let Some(probe) = &mut self.probe {
            let result = probe
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .record_input_type(idx, type_id);
            if let Err(message) = result {
                self.record_error(message);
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
            let result = probe
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .record_output_type(idx, type_id);
            if let Err(message) = result {
                self.record_error(message);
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

    pub(crate) fn into_probe_state(self) -> Option<(ContractProbe, Vec<String>, Option<String>)> {
        let probe = self.probe?.into_inner().unwrap_or_else(|e| e.into_inner());
        Some((probe, self.required_side_packets, self.error))
    }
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
