//! 算子:vtable 抽象、全局注册表、端口表与契约。

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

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
    pub create: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
    pub get_contract: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub open: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
    pub process: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
    pub close: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
    pub destroy: Option<unsafe extern "C" fn(*mut c_void)>,
}

/// Version 5 instance/run lifecycle table. This is deliberately separate from the frozen v4
/// [`KernelVTable`]; v4 callbacks keep their original open/close semantics.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KernelV5Table {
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

#[derive(Clone, Copy)]
pub struct KernelRegV5 {
    pub vtable: KernelV5Table,
    pub factory: *mut c_void,
    pub language: KernelLanguage,
}

unsafe impl Send for KernelRegV5 {}
unsafe impl Sync for KernelRegV5 {}

#[derive(Clone, Copy)]
pub struct KernelReg {
    pub vtable: KernelVTable,
    pub factory: *mut c_void,
    pub language: KernelLanguage,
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

static REGISTRY_V5: LazyLock<Mutex<BTreeMap<String, KernelRegV5>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

pub fn register_kernel_v5(
    name: &str,
    vtable: KernelV5Table,
    factory: *mut c_void,
    language: KernelLanguage,
) -> Result<()> {
    if name.is_empty() {
        return Err(Error::InvalidArg("kernel name must not be empty".into()));
    }
    if vtable.process.is_none() {
        return Err(Error::InvalidArg(format!(
            "kernel `{name}` v5 vtable is missing process (the only required callback)"
        )));
    }
    let _gate = registry_write_guard();
    let mut reg = REGISTRY_V5.lock().expect("v5 registry lock poisoned");
    let old = REGISTRY.lock().expect("registry lock poisoned");
    if reg.contains_key(name) || old.contains_key(name) {
        return Err(Error::InvalidArg(format!(
            "kernel `{name}` already registered"
        )));
    }
    reg.insert(
        name.to_string(),
        KernelRegV5 {
            vtable,
            factory,
            language,
        },
    );
    Ok(())
}

pub fn lookup_v5(name: &str) -> Option<KernelRegV5> {
    let _gate = registry_read_guard();
    REGISTRY_V5
        .lock()
        .expect("v5 registry lock poisoned")
        .get(name)
        .copied()
}

pub fn register(name: &str, vtable: KernelVTable, factory: *mut c_void) -> Result<()> {
    register_with_language(name, vtable, factory, KernelLanguage::Unknown)
}

pub fn register_with_language(
    name: &str,
    vtable: KernelVTable,
    factory: *mut c_void,
    language: KernelLanguage,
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
    let mut reg = REGISTRY.lock().expect("registry lock poisoned");
    let v5 = REGISTRY_V5.lock().expect("v5 registry lock poisoned");
    if reg.contains_key(name) || v5.contains_key(name) {
        return Err(Error::InvalidArg(format!(
            "kernel `{name}` already registered"
        )));
    }
    reg.insert(
        name.to_string(),
        KernelReg {
            vtable,
            factory,
            language,
        },
    );
    Ok(())
}

/// Atomically publish a plugin's kernel and custom-type registrations.
///
/// The type registry lock is acquired before the kernel registry lock. All descriptors and
/// kernel names are validated before either registry is mutated, so a failed batch is invisible.
pub fn register_plugin_batch(
    kernels: Vec<(String, KernelVTable, *mut c_void, KernelLanguage)>,
    types: Vec<(u64, String, usize, usize)>,
) -> Result<()> {
    let descriptors: Vec<_> = types
        .into_iter()
        .map(|(id, name, size, align)| (id, crate::packet::TypeDescriptor { name, size, align }))
        .collect();

    let _gate = registry_write_guard();
    crate::packet::register_type_descriptors_with(&descriptors, || {
        let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let v5 = REGISTRY_V5.lock().unwrap_or_else(|e| e.into_inner());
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
            if !staged_names.insert(name) || registry.contains_key(name) || v5.contains_key(name) {
                return Err(Error::InvalidArg(format!(
                    "kernel {name} already registered or duplicated in plugin batch"
                )));
            }
        }

        for (name, vtable, factory, language) in kernels {
            registry.insert(
                name,
                KernelReg {
                    vtable,
                    factory,
                    language,
                },
            );
        }
        Ok(())
    })
}

/// Atomically publish a v5 plugin batch. No v4 entry can share a staged name.
pub fn register_plugin_batch_v5(
    kernels: Vec<(String, KernelV5Table, *mut c_void, KernelLanguage)>,
    types: Vec<(u64, String, usize, usize)>,
) -> Result<()> {
    let descriptors: Vec<_> = types
        .into_iter()
        .map(|(id, name, size, align)| (id, crate::packet::TypeDescriptor { name, size, align }))
        .collect();
    let _gate = registry_write_guard();
    crate::packet::register_type_descriptors_with(&descriptors, || {
        let registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let mut v5 = REGISTRY_V5.lock().unwrap_or_else(|e| e.into_inner());
        let mut staged_names = std::collections::BTreeSet::new();
        for (name, vtable, _, _) in &kernels {
            if name.is_empty() {
                return Err(Error::InvalidArg("kernel name must not be empty".into()));
            }
            if vtable.process.is_none() {
                return Err(Error::InvalidArg(format!(
                    "kernel {name} v5 vtable is missing process (the only required callback)"
                )));
            }
            if !staged_names.insert(name) || registry.contains_key(name) || v5.contains_key(name) {
                return Err(Error::InvalidArg(format!(
                    "kernel {name} already registered or duplicated in plugin batch"
                )));
            }
        }
        for (name, vtable, factory, language) in kernels {
            v5.insert(
                name,
                KernelRegV5 {
                    vtable,
                    factory,
                    language,
                },
            );
        }
        Ok(())
    })
}

/// Atomically publish one plugin batch spanning frozen-v4 and v5 kernels.
///
/// A v3 plugin may use both registration callbacks. Neither family nor the shared type
/// registry may become partially visible when any descriptor/name is invalid.
pub fn register_plugin_batch_mixed(
    kernels: Vec<(String, KernelVTable, *mut c_void, KernelLanguage)>,
    kernels_v5: Vec<(String, KernelV5Table, *mut c_void, KernelLanguage)>,
    types: Vec<(u64, String, usize, usize)>,
) -> Result<()> {
    let descriptors: Vec<_> = types
        .into_iter()
        .map(|(id, name, size, align)| (id, crate::packet::TypeDescriptor { name, size, align }))
        .collect();
    let _gate = registry_write_guard();
    crate::packet::register_type_descriptors_with(&descriptors, || {
        let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let mut v5 = REGISTRY_V5.lock().unwrap_or_else(|e| e.into_inner());
        let mut staged_names = std::collections::BTreeSet::new();
        for (name, vtable, _, _) in &kernels {
            if name.is_empty() || vtable.process.is_none() {
                return Err(Error::InvalidArg(format!(
                    "kernel {name} has an empty name or missing process callback"
                )));
            }
            if !staged_names.insert(name) || registry.contains_key(name) || v5.contains_key(name) {
                return Err(Error::InvalidArg(format!(
                    "kernel {name} already registered or duplicated in plugin batch"
                )));
            }
        }
        for (name, vtable, _, _) in &kernels_v5 {
            if name.is_empty() || vtable.process.is_none() {
                return Err(Error::InvalidArg(format!(
                    "kernel {name} has an empty name or missing v5 process callback"
                )));
            }
            if !staged_names.insert(name) || registry.contains_key(name) || v5.contains_key(name) {
                return Err(Error::InvalidArg(format!(
                    "kernel {name} already registered or duplicated in plugin batch"
                )));
            }
        }
        for (name, vtable, factory, language) in kernels {
            registry.insert(
                name,
                KernelReg {
                    vtable,
                    factory,
                    language,
                },
            );
        }
        for (name, vtable, factory, language) in kernels_v5 {
            v5.insert(
                name,
                KernelRegV5 {
                    vtable,
                    factory,
                    language,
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
    let mut names: std::collections::BTreeSet<String> = REGISTRY
        .lock()
        .expect("registry lock poisoned")
        .keys()
        .cloned()
        .collect();
    names.extend(
        REGISTRY_V5
            .lock()
            .expect("v5 registry lock poisoned")
            .keys()
            .cloned(),
    );
    names.into_iter().collect()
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
    v5: Option<KernelV5Table>,
    v4_opened: std::sync::atomic::AtomicBool,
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

struct RouteRuntime {
    config: RouteConfig,
    rules: Vec<RouteRuleStats>,
    default_emitted: AtomicU64,
    unmatched: AtomicU64,
    dropped: AtomicU64,
    errors: AtomicU64,
    missing_metadata: AtomicU64,
    evaluation_errors: AtomicU64,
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
        if let Some(reg) = lookup_v5(kernel_name) {
            let self_ptr = match reg.vtable.create {
                Some(f) => unsafe { f(reg.factory) },
                None => std::ptr::null_mut(),
            };
            return Ok(Self {
                self_ptr,
                vtable: empty_v4_table(),
                v5: Some(reg.vtable),
                v4_opened: std::sync::atomic::AtomicBool::new(false),
                kernel_name: kernel_name.to_string(),
                language: reg.language,
                graph_id,
                internal: None,
            });
        }
        let reg = lookup(kernel_name).ok_or_else(|| not_registered(kernel_name))?;
        let self_ptr = match reg.vtable.create {
            // 安全性:create 由算子侧提供,契约是返回可传给其它回调的实例指针。
            Some(f) => unsafe { f(reg.factory) },
            None => std::ptr::null_mut(), // 无状态算子
        };
        Ok(Self {
            self_ptr,
            vtable: reg.vtable,
            v5: None,
            v4_opened: std::sync::atomic::AtomicBool::new(false),
            kernel_name: kernel_name.to_string(),
            language: reg.language,
            graph_id,
            internal: None,
        })
    }

    pub fn create_route(config: RouteConfig) -> Self {
        let rules = config
            .routes
            .iter()
            .map(|_| RouteRuleStats {
                evaluated: AtomicU64::new(0),
                matched: AtomicU64::new(0),
                emitted: AtomicU64::new(0),
            })
            .collect();
        Self {
            self_ptr: std::ptr::null_mut(),
            vtable: empty_v4_table(),
            v5: None,
            v4_opened: std::sync::atomic::AtomicBool::new(false),
            kernel_name: "__lmflow.route".into(),
            language: KernelLanguage::Rust,
            graph_id: None,
            internal: Some(InternalRuntime::Route(RouteRuntime {
                config,
                rules,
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
            vtable: empty_v4_table(),
            v5: None,
            v4_opened: std::sync::atomic::AtomicBool::new(false),
            kernel_name: "__lmflow.block".into(),
            language: KernelLanguage::Rust,
            graph_id: None,
            internal: Some(InternalRuntime::Block(runtime)),
        }
    }

    pub(crate) fn route_stats(&self) -> Option<RouteStatsSnapshot> {
        let InternalRuntime::Route(route) = self.internal.as_ref()? else {
            return None;
        };
        Some(RouteStatsSnapshot {
            config: route.config.clone(),
            rules: route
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
        for stats in &route.rules {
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
        self.internal.is_none() && (self.language == KernelLanguage::Rust || self.v5.is_some())
    }

    pub(crate) fn is_v5(&self) -> bool {
        self.v5.is_some()
    }

    /// 调 C 侧 `get_contract` 填充契约。
    ///
    /// # Safety
    /// `contract` 必须是指向存活 [`Contract`] 的有效指针,且在本调用期间不被其它代码访问。
    pub unsafe fn fill_contract(kernel_name: &str, contract: *mut c_void) -> Result<()> {
        if let Some(reg) = lookup_v5(kernel_name) {
            if let Some(f) = reg.vtable.get_contract {
                unsafe { f(reg.factory, contract) };
            }
            return Ok(());
        }
        let reg = lookup(kernel_name).ok_or_else(|| not_registered(kernel_name))?;
        if let Some(f) = reg.vtable.get_contract {
            // 安全性:contract 指向存活的 Contract;回调期内不会被别处访问。
            unsafe { f(reg.factory, contract) };
        }
        Ok(())
    }

    /// Initialise instance-owned resources once for the lifetime of this KernelInstance.
    /// Frozen-v4 callbacks are not invoked here: their Open remains per-run.
    /// # Safety
    /// Same exclusivity requirements as [`Self::open`].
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
        if let Some(v5) = self.v5 {
            let status = match v5.initialize {
                Some(f) => unsafe { f(self.self_ptr, ctx) },
                None => 0,
            };
            return unsafe { &mut *(ctx as *mut Context) }.callback_status(status);
        }
        0
    }

    /// Begin one run after successful instance initialization.
    /// A v4 instance invokes its unchanged legacy Open callback here, on every run.
    /// # Safety
    /// Same exclusivity requirements as [`Self::open`].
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
        let Some(v5) = self.v5 else {
            return self.open_v4(ctx);
        };
        let status = match v5.begin_run {
            Some(f) => unsafe { f(self.self_ptr, ctx) },
            None => 0,
        };
        unsafe { &mut *(ctx as *mut Context) }.callback_status(status)
    }

    /// End one run with the immutable termination snapshot. A v4 instance invokes its
    /// unchanged legacy Close callback only if that run's Open succeeded.
    /// # Safety
    /// Same exclusivity requirements as [`Self::open`].
    pub unsafe fn end_run(&self, ctx: *mut c_void, termination: &RunTermination) -> i32 {
        if let Some(InternalRuntime::Block(block)) = &self.internal {
            let context = unsafe { &mut *(ctx as *mut Context) };
            context.close_reason = termination.close_reason();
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
        let Some(v5) = self.v5 else {
            return self.close_v4(ctx);
        };
        let error = termination.message().map(|error| {
            std::ffi::CString::new(error)
                .unwrap_or_else(|_| std::ffi::CString::new("invalid error text").unwrap())
        });
        let kind = match termination {
            RunTermination::Normal => 0,
            RunTermination::Error(_) => 1,
            RunTermination::Cancelled => 2,
        };
        let status = match v5.end_run {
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
        unsafe { &mut *(ctx as *mut Context) }.callback_status(status)
    }

    /// Release instance-owned resources after every run has ended.
    /// # Safety
    /// Same exclusivity requirements as [`Self::open`].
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
        let Some(v5) = self.v5 else {
            return 0;
        };
        let status = match v5.shutdown {
            Some(f) => unsafe { f(self.self_ptr, ctx) },
            None => 0,
        };
        unsafe { &mut *(ctx as *mut Context) }.callback_status(status)
    }

    /// 以下三者传入的 `ctx` 是 `*mut Context` 的擦除形式。
    /// 调用期间**不持有任何引擎锁**(docs/design.md §7.0 R1)。
    ///
    /// # Safety
    /// `ctx` 必须是指向存活 [`crate::context::Context`] 的有效指针,且调用方持有
    /// 本节点的**独占令牌**(docs/design.md §7.0 R3)—— 否则算子回调可能与引擎
    /// 对同一 Context 的访问竞争。
    pub unsafe fn open(&self, ctx: *mut c_void) -> i32 {
        self.initialize(ctx)
    }

    #[allow(dead_code)]
    unsafe fn open_v4(&self, ctx: *mut c_void) -> i32 {
        if let Some(InternalRuntime::Block(block)) = &self.internal {
            let context = unsafe { &mut *(ctx as *mut Context) };
            return match block.open(context) {
                Ok(()) => 0,
                Err(error) => {
                    context.set_error(&error.to_string());
                    -1
                }
            };
        }
        if self.v4_opened.load(std::sync::atomic::Ordering::Acquire) {
            return 0;
        }
        let status = match self.vtable.open {
            Some(f) => unsafe { f(self.self_ptr, ctx) },
            None => 0,
        };
        let status = unsafe { &mut *(ctx as *mut Context) }.callback_status(status);
        if status == 0 {
            self.v4_opened
                .store(true, std::sync::atomic::Ordering::Release);
        }
        status
    }

    unsafe fn close_v4(&self, ctx: *mut c_void) -> i32 {
        if !self
            .v4_opened
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            return 0;
        }
        self.close(ctx)
    }
    /// # Safety
    /// 同 [`Self::open`]。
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
        if let Some(v5) = self.v5 {
            let status = match v5.process {
                Some(f) => unsafe { f(self.self_ptr, ctx) },
                None => 0,
            };
            return unsafe { &mut *(ctx as *mut Context) }.callback_status(status);
        }
        let status = match self.vtable.process {
            Some(f) => unsafe { f(self.self_ptr, ctx) },
            None => 0,
        };
        unsafe { &mut *(ctx as *mut Context) }.callback_status(status)
    }
    /// # Safety
    /// 同 [`Self::open`]。
    pub unsafe fn close(&self, ctx: *mut c_void) -> i32 {
        if let Some(InternalRuntime::Block(block)) = &self.internal {
            let context = unsafe { &mut *(ctx as *mut Context) };
            return match block.close(context) {
                Ok(()) => 0,
                Err(error) => {
                    context.set_error(&error.to_string());
                    -1
                }
            };
        }
        let status = match self.vtable.close {
            Some(f) => unsafe { f(self.self_ptr, ctx) },
            None => 0,
        };
        unsafe { &mut *(ctx as *mut Context) }.callback_status(status)
    }
}

fn route_process(route: &RouteRuntime, context: &mut Context) -> Result<()> {
    let packet = context.input(0).cloned().unwrap_or_default();
    let mut matched = false;
    let mut default_output = None;
    for (index, rule) in route.config.routes.iter().enumerate() {
        if rule.default {
            default_output = Some(rule.to.as_str());
            continue;
        }
        route.rules[index].evaluated.fetch_add(1, Ordering::Relaxed);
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
            route.rules[index].matched.fetch_add(1, Ordering::Relaxed);
            let out = context
                .out_ports
                .index_by_name(&rule.to)
                .ok_or_else(|| Error::InvalidArg(format!("unknown route output `{}`", rule.to)))?;
            context.emit(out, packet.clone())?;
            route.rules[index].emitted.fetch_add(1, Ordering::Relaxed);
            context.shared.counter_add(
                &format!("route.{}.matched.{}", context.node_name, rule.to),
                1,
            );
            context.shared.counter_add(
                &format!("route.{}.emitted.{}", context.node_name, rule.to),
                1,
            );
            matched = true;
            if route.config.mode == RouteMode::First {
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
        match route.config.unmatched.as_str() {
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

fn empty_v4_table() -> KernelVTable {
    KernelVTable {
        create: None,
        get_contract: None,
        open: None,
        process: None,
        close: None,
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
        if let Some(v5) = self.v5 {
            if let Some(f) = v5.destroy {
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
            return;
        }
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
/// kernel only fills in the types.
#[derive(Debug)]
pub struct Contract {
    pub inputs: std::sync::Arc<PortTable>,
    pub outputs: std::sync::Arc<PortTable>,
    /// 0 = 未声明(接受任意类型)
    pub input_types: Vec<u64>,
    pub output_types: Vec<u64>,
    pub required_side_packets: Vec<String>,
    error: Option<String>,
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
            open: None,
            process: None,
            close: None,
            destroy: None,
        };
        let err = register("__no_process__", vt, std::ptr::null_mut()).unwrap_err();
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
            open: None,
            process: Some(batch_test_process),
            close: None,
            destroy: None,
        }
    }

    #[test]
    fn plugin_batch_publishes_kernel_and_type_together() {
        let kernel_name = "__plugin_batch_atomic_success_test__";
        let type_name = "lmflow.test.PluginBatchAtomicSuccess";
        let type_id = crate::packet::fnv1a_type_id(type_name);

        register_plugin_batch(
            vec![(
                kernel_name.to_string(),
                batch_test_vtable(),
                std::ptr::null_mut(),
                KernelLanguage::Cpp,
            )],
            vec![(type_id, type_name.to_string(), 8, 8)],
        )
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
        register_with_language(
            existing_name,
            batch_test_vtable(),
            std::ptr::null_mut(),
            KernelLanguage::Cpp,
        )
        .unwrap();

        let error = register_plugin_batch(
            vec![(
                existing_name.to_string(),
                batch_test_vtable(),
                std::ptr::null_mut(),
                KernelLanguage::Cpp,
            )],
            vec![(staged_type_id, staged_type_name.to_string(), 8, 8)],
        )
        .unwrap_err();

        assert!(error.to_string().contains("already registered"));
        assert!(lookup(existing_name).is_some());
        assert!(crate::packet::type_descriptor(staged_type_id).is_none());
    }
}
