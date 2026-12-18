//! 算子:vtable 抽象、全局注册表、端口表与契约。

use std::any::Any;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use crate::block::BlockRuntime;
use crate::config::{parse_port_spec, RouteConfig, RouteMode};
use crate::context::Context;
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

/// Registered kernel handle returned by [`lookup`].
///
/// Holding or cloning a `KernelReg` keeps any attached owner lifetime guard
/// (for example a dynamically loaded plugin library handle) alive so backing
/// code cannot unload while the handle exists. Function pointers read from
/// [`Self::vtable`] or [`Self::factory`] must not be invoked after this handle
/// (and any other handle retaining the registration, such as a
/// [`KernelInstance`]) has been dropped.
#[derive(Clone)]
pub struct KernelReg {
    vtable: KernelVTable,
    factory: *mut c_void,
    language: KernelLanguage,
    /// Optional lifetime keeper (for example `Arc<LoadedLibraries>`) retained
    /// alongside the vtable/factory pointers in the registry, in returned
    /// `KernelReg` handles, and in live [`KernelInstance`]s so backing code
    /// cannot unload while vtables are still reachable or in use.
    owner_lifetime: Option<Arc<dyn Any + Send + Sync>>,
}

impl KernelReg {
    /// Borrow the kernel's callback vtable.
    ///
    /// Any callback pointers copied from the returned table are only valid
    /// while this `KernelReg` (or another lifetime-retaining handle to the same
    /// registration) remains alive.
    pub fn vtable(&self) -> &KernelVTable {
        &self.vtable
    }

    /// Return the opaque factory pointer associated with this registration.
    ///
    /// The returned pointer is only valid while this `KernelReg` (or another
    /// lifetime-retaining handle to the same registration) remains alive.
    pub fn factory(&self) -> *mut c_void {
        self.factory
    }

    /// Return the implementation language recorded for this kernel.
    pub fn language(&self) -> KernelLanguage {
        self.language
    }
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

/// Opaque identifier associating a set of kernel registrations with their owner
/// (for example a dynamically loaded plugin library batch).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegistrationOwnerId(u64);

impl RegistrationOwnerId {
    pub fn raw(self) -> u64 {
        self.0
    }

    pub fn from_raw(raw: u64) -> Option<Self> {
        (raw != 0).then_some(Self(raw))
    }
}

static NEXT_OWNER_ID: AtomicU64 = AtomicU64::new(1);

fn next_owner_id() -> RegistrationOwnerId {
    let id = NEXT_OWNER_ID.fetch_add(1, Ordering::Relaxed);
    assert!(id != 0, "registration owner id overflow");
    RegistrationOwnerId(id)
}

#[derive(Clone)]
struct RegistryEntry {
    reg: KernelReg,
    owner: Option<RegistrationOwnerId>,
}

/// 全局算子注册表。用 BTreeMap 以保证枚举顺序确定(便于诊断输出可复现)。
static REGISTRY: LazyLock<Mutex<BTreeMap<String, RegistryEntry>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

#[derive(Default)]
struct StagedRegistration {
    types: crate::packet::TypeRegistry,
    kernels: BTreeMap<String, KernelReg>,
}

thread_local! {
    static ACTIVE_TRANSACTION: RefCell<Option<StagedRegistration>> = const { RefCell::new(None) };
}

/// RAII owner handle for a committed batch of kernel registrations.
///
/// Dropping this guard removes every kernel owned by this registration batch
/// from the global registry before any attached library handle can be unloaded.
#[derive(Debug)]
pub struct KernelRegistrationGuard {
    owner: RegistrationOwnerId,
    active: bool,
}

impl KernelRegistrationGuard {
    pub fn owner_id(&self) -> RegistrationOwnerId {
        self.owner
    }

    /// Explicitly unregister every kernel associated with this handle.
    pub fn unregister(mut self) -> usize {
        self.active = false;
        unregister_owner(self.owner)
    }

    /// Release the guard without unregistering its kernels (for process-lifetime
    /// registrations whose backing library stays loaded until exit).
    pub fn leak(mut self) -> RegistrationOwnerId {
        self.active = false;
        self.owner
    }
}

impl Drop for KernelRegistrationGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            unregister_owner(self.owner);
        }
    }
}

/// Thread-scoped staging transaction for kernel and custom type registrations.
///
/// While active on the current thread, [`register`], [`register_with_language`],
/// and [`crate::packet::register_type_descriptor`] validate and stage entries
/// instead of publishing them to the global registries. Calling [`Self::commit`]
/// or [`Self::commit_with_lifetime`] validates and publishes all staged entries
/// atomically; calling [`Self::abort`] or dropping the transaction discards all
/// staged entries without modifying the global registries.
#[derive(Debug)]
pub struct RegistrationTransaction {
    active: bool,
    _not_send: PhantomData<*mut ()>,
}

impl RegistrationTransaction {
    pub fn begin() -> Result<Self> {
        begin_registration_transaction()?;
        Ok(Self {
            active: true,
            _not_send: PhantomData,
        })
    }

    pub fn commit(self) -> Result<KernelRegistrationGuard> {
        self.commit_impl(None)
    }

    pub fn commit_with_lifetime(
        self,
        lifetime: Arc<dyn Any + Send + Sync>,
    ) -> Result<KernelRegistrationGuard> {
        self.commit_impl(Some(lifetime))
    }

    fn commit_impl(
        mut self,
        lifetime: Option<Arc<dyn Any + Send + Sync>>,
    ) -> Result<KernelRegistrationGuard> {
        self.active = false;
        let owner = commit_registration_transaction(lifetime)?;
        Ok(KernelRegistrationGuard {
            owner,
            active: true,
        })
    }

    pub fn abort(mut self) {
        if self.active {
            self.active = false;
            abort_registration_transaction();
        }
    }
}

impl Drop for RegistrationTransaction {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            abort_registration_transaction();
        }
    }
}

pub(crate) fn begin_registration_transaction() -> Result<()> {
    ACTIVE_TRANSACTION.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_some() {
            return Err(Error::State(
                "a kernel registration transaction is already active on this thread".into(),
            ));
        }
        *slot = Some(StagedRegistration::default());
        Ok(())
    })
}

pub(crate) fn abort_registration_transaction() {
    ACTIVE_TRANSACTION.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

pub(crate) fn commit_registration_transaction(
    lifetime: Option<Arc<dyn Any + Send + Sync>>,
) -> Result<RegistrationOwnerId> {
    let staged = ACTIVE_TRANSACTION
        .with(|cell| cell.borrow_mut().take())
        .ok_or_else(|| {
            Error::State("no kernel registration transaction is active on this thread".into())
        })?;

    let result = {
        // Fixed global lock order: TYPE_REGISTRY -> REGISTRY.
        let mut type_registry = crate::packet::lock_type_registry();
        let mut kernel_registry = REGISTRY.lock().expect("registry lock poisoned");

        // Phase 1: validate every staged type and kernel before mutating global state.
        let mut types_to_insert = Vec::new();
        for (id, descriptor) in staged.types.iter() {
            match type_registry.check_insert(*id, descriptor) {
                Ok(true) => types_to_insert.push((*id, descriptor.clone())),
                Ok(false) => {}
                Err(error) => return Err(error),
            }
        }
        for name in staged.kernels.keys() {
            if kernel_registry.contains_key(name) {
                return Err(Error::InvalidArg(format!(
                    "kernel `{name}` already registered"
                )));
            }
        }

        // Phase 2: all validations succeeded; publish atomically.
        for (id, descriptor) in types_to_insert {
            type_registry.insert_checked(id, descriptor);
        }
        let owner_id = next_owner_id();
        for (name, mut reg) in staged.kernels {
            reg.owner_lifetime = lifetime.clone();
            kernel_registry.insert(
                name,
                RegistryEntry {
                    reg,
                    owner: Some(owner_id),
                },
            );
        }
        Ok(owner_id)
    };
    drop(lifetime);
    result
}

pub(crate) fn try_stage_type_descriptor(
    id: u64,
    descriptor: &crate::packet::TypeDescriptor,
) -> Option<Result<()>> {
    let has_tx = ACTIVE_TRANSACTION.with(|cell| cell.borrow().is_some());
    if !has_tx {
        return None;
    }

    let needs_global_insert = {
        let registry = crate::packet::lock_type_registry();
        match registry.check_insert(id, descriptor) {
            Ok(needs_insert) => needs_insert,
            Err(error) => return Some(Err(error)),
        }
    };

    Some(ACTIVE_TRANSACTION.with(|cell| {
        let mut slot = cell.borrow_mut();
        let staged = slot
            .as_mut()
            .expect("active transaction disappeared on current thread");
        if staged.types.check_insert(id, descriptor)? && needs_global_insert {
            staged.types.insert_checked(id, descriptor.clone());
        }
        Ok(())
    }))
}

/// Remove every kernel registration owned by `owner` from the global registry.
///
/// Any attached lifetime handles are dropped strictly outside the registry lock
/// so unloading a library cannot deadlock on re-entrant registry access.
/// Existing [`KernelInstance`]s and [`KernelReg`] handles obtained before
/// unregistration keep their own cloned lifetime handle alive until dropped.
pub fn unregister_owner(owner: RegistrationOwnerId) -> usize {
    let mut removed_lifetimes = Vec::new();
    let removed_count = {
        let mut reg = REGISTRY.lock().expect("registry lock poisoned");
        let mut count = 0usize;
        reg.retain(|_, entry| {
            if entry.owner == Some(owner) {
                count += 1;
                if let Some(lifetime) = entry.reg.owner_lifetime.take() {
                    removed_lifetimes.push(lifetime);
                }
                false
            } else {
                true
            }
        });
        count
    };
    drop(removed_lifetimes);
    removed_count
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
    let entry_reg = KernelReg {
        vtable,
        factory,
        language,
        owner_lifetime: None,
    };

    let has_tx = ACTIVE_TRANSACTION.with(|cell| cell.borrow().is_some());
    if has_tx {
        {
            let reg = REGISTRY.lock().expect("registry lock poisoned");
            if reg.contains_key(name) {
                return Err(Error::InvalidArg(format!(
                    "kernel `{name}` already registered"
                )));
            }
        }
        return ACTIVE_TRANSACTION.with(|cell| {
            let mut slot = cell.borrow_mut();
            let staged = slot
                .as_mut()
                .expect("active transaction disappeared on current thread");
            if staged.kernels.contains_key(name) {
                return Err(Error::InvalidArg(format!(
                    "kernel `{name}` already registered"
                )));
            }
            staged.kernels.insert(name.to_string(), entry_reg);
            Ok(())
        });
    }

    let mut reg = REGISTRY.lock().expect("registry lock poisoned");
    if reg.contains_key(name) {
        return Err(Error::InvalidArg(format!(
            "kernel `{name}` already registered"
        )));
    }
    reg.insert(
        name.to_string(),
        RegistryEntry {
            reg: entry_reg,
            owner: None,
        },
    );
    Ok(())
}

/// Look up a registered kernel by name.
///
/// The returned [`KernelReg`] clones any attached owner lifetime guard, keeping
/// dynamically loaded plugin code alive until the handle is dropped.
pub fn lookup(name: &str) -> Option<KernelReg> {
    REGISTRY
        .lock()
        .expect("registry lock poisoned")
        .get(name)
        .map(|entry| entry.reg.clone())
}

pub fn registered_names() -> Vec<String> {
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
    kernel_name: String,
    language: KernelLanguage,
    graph_id: Option<runtime::GraphId>,
    internal: Option<InternalRuntime>,
    // Retained until after Drop invokes `vtable.destroy(self_ptr)` (Rust runs
    // Drop::drop before dropping struct fields).
    _owner_lifetime: Option<Arc<dyn Any + Send + Sync>>,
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
        let reg = lookup(kernel_name).ok_or_else(|| not_registered(kernel_name))?;
        let self_ptr = match reg.vtable.create {
            // 安全性:create 由算子侧提供,契约是返回可传给其它回调的实例指针。
            Some(f) => unsafe { f(reg.factory) },
            None => std::ptr::null_mut(), // 无状态算子
        };
        Ok(Self {
            self_ptr,
            vtable: reg.vtable,
            kernel_name: kernel_name.to_string(),
            language: reg.language,
            graph_id,
            internal: None,
            _owner_lifetime: reg.owner_lifetime,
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
            vtable: KernelVTable {
                create: None,
                get_contract: None,
                open: None,
                process: None,
                close: None,
                destroy: None,
            },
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
            _owner_lifetime: None,
        }
    }

    pub(crate) fn create_block(runtime: BlockRuntime) -> Self {
        Self {
            self_ptr: std::ptr::null_mut(),
            vtable: KernelVTable {
                create: None,
                get_contract: None,
                open: None,
                process: None,
                close: None,
                destroy: None,
            },
            kernel_name: "__lmflow.block".into(),
            language: KernelLanguage::Rust,
            graph_id: None,
            internal: Some(InternalRuntime::Block(runtime)),
            _owner_lifetime: None,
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
        self.internal.is_none() && self.language == KernelLanguage::Rust
    }

    /// 调 C 侧 `get_contract` 填充契约。
    ///
    /// # Safety
    /// `contract` 必须是指向存活 [`Contract`] 的有效指针,且在本调用期间不被其它代码访问。
    pub unsafe fn fill_contract(kernel_name: &str, contract: *mut c_void) -> Result<()> {
        let reg = lookup(kernel_name).ok_or_else(|| not_registered(kernel_name))?;
        if let Some(f) = reg.vtable.get_contract {
            // 安全性:contract 指向存活的 Contract;回调期内不会被别处访问,reg 持有
            // owner_lifetime 句柄确保插件动态库在回调返回前不会被卸载。
            unsafe { f(reg.factory, contract) };
        }
        Ok(())
    }

    /// 以下三者传入的 `ctx` 是 `*mut Context` 的擦除形式。
    /// 调用期间**不持有任何引擎锁**(docs/design.md §7.0 R1)。
    ///
    /// # Safety
    /// `ctx` 必须是指向存活 [`crate::context::Context`] 的有效指针,且调用方持有
    /// 本节点的**独占令牌**(docs/design.md §7.0 R3)—— 否则算子回调可能与引擎
    /// 对同一 Context 的访问竞争。
    pub unsafe fn open(&self, ctx: *mut c_void) -> i32 {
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
        let status = match self.vtable.open {
            Some(f) => unsafe { f(self.self_ptr, ctx) },
            None => 0,
        };
        unsafe { &mut *(ctx as *mut Context) }.callback_status(status)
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

    unsafe extern "C" fn noop_process(_self_ptr: *mut c_void, _ctx: *mut c_void) -> i32 {
        0
    }

    fn noop_vtable() -> KernelVTable {
        KernelVTable {
            create: None,
            get_contract: None,
            open: None,
            process: Some(noop_process),
            close: None,
            destroy: None,
        }
    }

    struct EventTracker {
        events: Arc<Mutex<Vec<String>>>,
        label: &'static str,
    }

    impl Drop for EventTracker {
        fn drop(&mut self) {
            self.events.lock().unwrap().push(self.label.to_string());
        }
    }

    #[test]
    fn registration_transaction_stages_and_commits_atomically() {
        let kernel_name = "__tx_atomic_commit_kernel__";
        let type_name = "lmflow.test.tx.atomic_commit";
        let type_id = crate::packet::fnv1a_type_id(type_name);

        let tx = RegistrationTransaction::begin().unwrap();
        crate::packet::register_type_descriptor(type_id, type_name, 16, 8).unwrap();
        register_with_language(
            kernel_name,
            noop_vtable(),
            std::ptr::null_mut(),
            KernelLanguage::Cpp,
        )
        .unwrap();

        // Neither type nor kernel is visible before commit.
        assert!(crate::packet::type_descriptor(type_id).is_none());
        assert!(lookup(kernel_name).is_none());

        let guard = tx.commit().unwrap();
        assert!(crate::packet::type_descriptor(type_id).is_some());
        assert!(lookup(kernel_name).is_some());

        assert_eq!(guard.unregister(), 1);
        assert!(lookup(kernel_name).is_none());
    }

    #[test]
    fn registration_transaction_abort_rolls_back_partial_registrations() {
        let existing_name = "__tx_partial_existing__";
        let first_name = "__tx_partial_first__";
        let type_name = "lmflow.test.tx.partial_abort";
        let type_id = crate::packet::fnv1a_type_id(type_name);

        let existing_tx = RegistrationTransaction::begin().unwrap();
        register(existing_name, noop_vtable(), std::ptr::null_mut()).unwrap();
        let _existing_guard = existing_tx.commit().unwrap();

        let tx = RegistrationTransaction::begin().unwrap();
        crate::packet::register_type_descriptor(type_id, type_name, 8, 8).unwrap();
        register(first_name, noop_vtable(), std::ptr::null_mut()).unwrap();
        // Second kernel collides with existing kernel (Trigger A).
        let err = register(existing_name, noop_vtable(), std::ptr::null_mut()).unwrap_err();
        assert!(err.to_string().contains("already registered"), "{err}");
        tx.abort();

        // Nothing from the failed transaction became visible.
        assert!(lookup(first_name).is_none());
        assert!(crate::packet::type_descriptor(type_id).is_none());
        assert!(lookup(existing_name).is_some());

        // Subsequent valid registration of the same kernel and type succeeds cleanly.
        let retry = RegistrationTransaction::begin().unwrap();
        crate::packet::register_type_descriptor(type_id, type_name, 8, 8).unwrap();
        register(first_name, noop_vtable(), std::ptr::null_mut()).unwrap();
        let retry_guard = retry.commit().unwrap();
        assert!(lookup(first_name).is_some());
        assert!(crate::packet::type_descriptor(type_id).is_some());
        drop(retry_guard);
        assert!(lookup(first_name).is_none());
    }

    #[test]
    fn registration_transaction_commit_collision_publishes_nothing() {
        let first_name = "__tx_race_first__";
        let raced_name = "__tx_race_second__";
        let type_name = "lmflow.test.tx.race_commit";
        let type_id = crate::packet::fnv1a_type_id(type_name);

        let tx = RegistrationTransaction::begin().unwrap();
        crate::packet::register_type_descriptor(type_id, type_name, 32, 8).unwrap();
        register(first_name, noop_vtable(), std::ptr::null_mut()).unwrap();
        register(raced_name, noop_vtable(), std::ptr::null_mut()).unwrap();

        // Another thread commits `raced_name` before our transaction commits.
        let other_guard = std::thread::spawn(move || {
            let other_tx = RegistrationTransaction::begin().unwrap();
            register(raced_name, noop_vtable(), std::ptr::null_mut()).unwrap();
            other_tx.commit().unwrap()
        })
        .join()
        .unwrap();

        let err = tx.commit().unwrap_err();
        assert!(err.to_string().contains("already registered"), "{err}");
        // Commit failed atomically: neither `first_name` nor `type_name` was published.
        assert!(lookup(first_name).is_none());
        assert!(crate::packet::type_descriptor(type_id).is_none());
        assert!(lookup(raced_name).is_some());

        drop(other_guard);
        assert!(lookup(raced_name).is_none());
    }

    #[test]
    fn nested_registration_transaction_is_rejected_without_corrupting_outer() {
        let name = "__tx_nested_outer__";
        let tx = RegistrationTransaction::begin().unwrap();
        register(name, noop_vtable(), std::ptr::null_mut()).unwrap();

        let err = RegistrationTransaction::begin().unwrap_err();
        assert!(matches!(err, Error::State(_)), "{err}");

        let guard = tx.commit().unwrap();
        assert!(lookup(name).is_some());
        drop(guard);
        assert!(lookup(name).is_none());
    }

    #[test]
    fn guard_unregisters_before_lifetime_drops_and_live_instance_retains_lifetime() {
        static DESTROY_EVENTS: Mutex<Option<Arc<Mutex<Vec<String>>>>> = Mutex::new(None);

        unsafe extern "C" fn create_dummy(_factory: *mut c_void) -> *mut c_void {
            std::ptr::dangling_mut::<c_void>()
        }
        unsafe extern "C" fn destroy_record(_self_ptr: *mut c_void) {
            if let Some(events) = DESTROY_EVENTS.lock().unwrap().as_ref() {
                events.lock().unwrap().push("destroy".to_string());
            }
        }

        let events = Arc::new(Mutex::new(Vec::new()));
        *DESTROY_EVENTS.lock().unwrap() = Some(Arc::clone(&events));

        let name = "__tx_lifetime_ordered__";
        let lifetime = Arc::new(EventTracker {
            events: Arc::clone(&events),
            label: "library_unloaded",
        });
        let tx = RegistrationTransaction::begin().unwrap();
        let vt = KernelVTable {
            create: Some(create_dummy),
            get_contract: None,
            open: None,
            process: Some(noop_process),
            close: None,
            destroy: Some(destroy_record),
        };
        register(name, vt, std::ptr::null_mut()).unwrap();
        let guard = tx.commit_with_lifetime(lifetime).unwrap();

        let instance = KernelInstance::create(name).unwrap();
        // Dropping the registration guard removes the kernel from REGISTRY,
        // while the live KernelInstance keeps the backing library alive.
        drop(guard);
        assert!(lookup(name).is_none());
        assert!(events.lock().unwrap().is_empty());

        // Dropping the instance runs `vtable.destroy` strictly before unloading.
        drop(instance);
        let recorded = events.lock().unwrap().clone();
        *DESTROY_EVENTS.lock().unwrap() = None;
        assert_eq!(
            recorded,
            vec!["destroy".to_string(), "library_unloaded".to_string()]
        );
    }

    #[test]
    fn fill_contract_retains_lifetime_during_callback() {
        struct ContractState {
            guard: Mutex<Option<KernelRegistrationGuard>>,
            events: Arc<Mutex<Vec<String>>>,
        }

        unsafe extern "C" fn get_contract_check(factory: *mut c_void, _contract: *mut c_void) {
            let state = &*(factory as *const ContractState);
            // Unregister while `fill_contract` is executing: the library lifetime
            // must remain alive until `get_contract` returns.
            let guard = state.guard.lock().unwrap().take();
            drop(guard);
            state
                .events
                .lock()
                .unwrap()
                .push("in_get_contract".to_string());
        }

        let events = Arc::new(Mutex::new(Vec::new()));
        let lifetime = Arc::new(EventTracker {
            events: Arc::clone(&events),
            label: "library_unloaded",
        });
        let state = Box::new(ContractState {
            guard: Mutex::new(None),
            events: Arc::clone(&events),
        });
        let state_ptr = (&*state as *const ContractState) as *mut c_void;

        let name = "__tx_contract_lifetime__";
        let tx = RegistrationTransaction::begin().unwrap();
        let vt = KernelVTable {
            create: None,
            get_contract: Some(get_contract_check),
            open: None,
            process: Some(noop_process),
            close: None,
            destroy: None,
        };
        register(name, vt, state_ptr).unwrap();
        let guard = tx.commit_with_lifetime(lifetime).unwrap();
        *state.guard.lock().unwrap() = Some(guard);

        let empty = Arc::new(PortTable::build(&[], "test").unwrap());
        let mut contract = Contract::new(Arc::clone(&empty), empty);
        unsafe {
            KernelInstance::fill_contract(name, (&mut contract as *mut Contract).cast()).unwrap();
        }
        assert!(lookup(name).is_none());
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                "in_get_contract".to_string(),
                "library_unloaded".to_string()
            ]
        );
    }

    #[test]
    fn lookup_retains_owner_lifetime_after_unregister() {
        unsafe extern "C" fn record_process(self_ptr: *mut c_void, _ctx: *mut c_void) -> i32 {
            let events = &*(self_ptr as *const Mutex<Vec<String>>);
            events.lock().unwrap().push("in_process".to_string());
            0
        }

        let events = Arc::new(Mutex::new(Vec::new()));
        let lifetime = Arc::new(EventTracker {
            events: Arc::clone(&events),
            label: "library_unloaded",
        });
        let name = "__tx_lookup_lifetime__";

        let tx = RegistrationTransaction::begin().unwrap();
        let vt = KernelVTable {
            create: None,
            get_contract: None,
            open: None,
            process: Some(record_process),
            close: None,
            destroy: None,
        };
        let factory = Arc::as_ptr(&events) as *mut c_void;
        register_with_language(name, vt, factory, KernelLanguage::C).unwrap();
        let guard = tx.commit_with_lifetime(lifetime).unwrap();

        let reg = lookup(name).expect("kernel should be registered");
        let reg_clone = reg.clone();
        assert_eq!(reg.language(), KernelLanguage::C);
        assert_eq!(reg.factory(), factory);

        // Unregistering removes the kernel from REGISTRY, while both cloned
        // KernelReg handles keep the owner's lifetime guard alive.
        drop(guard);
        assert!(lookup(name).is_none());
        assert!(events.lock().unwrap().is_empty());

        let process = reg.vtable().process.expect("process callback present");
        let status = unsafe { process(reg.factory(), std::ptr::null_mut()) };
        assert_eq!(status, 0);
        assert_eq!(*events.lock().unwrap(), vec!["in_process".to_string()]);

        // Dropping one handle must not unload code while another clone remains.
        drop(reg);
        assert_eq!(*events.lock().unwrap(), vec!["in_process".to_string()]);
        drop(reg_clone);
        assert_eq!(
            *events.lock().unwrap(),
            vec!["in_process".to_string(), "library_unloaded".to_string()]
        );
    }

    #[test]
    fn internal_ffi_plugin_transaction_roundtrip() {
        let name = "__tx_internal_ffi_kernel__";
        unsafe {
            assert_eq!(
                crate::ffi::lmflow_internal_plugin_tx_begin(),
                crate::status::code::OK
            );
            register(name, noop_vtable(), std::ptr::null_mut()).unwrap();
            assert!(lookup(name).is_none());
            crate::ffi::lmflow_internal_plugin_tx_abort();
            assert!(lookup(name).is_none());

            assert_eq!(
                crate::ffi::lmflow_internal_plugin_tx_begin(),
                crate::status::code::OK
            );
            register(name, noop_vtable(), std::ptr::null_mut()).unwrap();
            let mut owner_id: u64 = 0;
            assert_eq!(
                crate::ffi::lmflow_internal_plugin_tx_commit(&mut owner_id),
                crate::status::code::OK
            );
            assert_ne!(owner_id, 0);
            assert!(lookup(name).is_some());
            assert_eq!(
                crate::ffi::lmflow_internal_unregister_kernel_owner(owner_id),
                1
            );
            assert!(lookup(name).is_none());
        }
    }
}
