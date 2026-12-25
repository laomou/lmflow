//! 建图与建图期校验:把 `GraphConfig` 变成可执行的 [`GraphInner`]。
//!
//! 与 [`super::dot`] / [`super::introspect`] 同理,单独成模块是为了让 `mod.rs` 只剩
//! **运行期并发核心**(调度 / 派发 / 终止 / 锁序)。这里跑的都是**一次性**逻辑:
//! 端口解析、契约询问、拓扑校验 —— 出错就建图失败,不涉及任何并发。
//! 本模块是 `graph` 的子模块,故可访问私有字段。
//!
//! 注意:**逐包**的运行期校验(`check_input_types` / `check_input_monotonic`)留在
//! `mod.rs`,它们在派发路径上,属于并发核心的一部分。

use std::cell::UnsafeCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use crate::config::{diagnostic_node_path, planned_node_name, GraphConfig, GraphPlan, StatsLevel};
use crate::context::{Context, Options};
use crate::executor::{DelegatingExecutor, Executor, ThreadPool, DEFAULT_EXECUTOR_NAME};
use crate::kernel::{Contract, KernelInstance, PortTable};
use crate::runtime::{self, GraphShared};
use crate::status::{Error, Result};
use crate::time::Instant;

use super::{
    Activity, Edge, EdgeId, GraphInner, InputPolicy, InputPort, Node, NodeSched, NodeStats,
    OnError, SourcePacer, State,
};

// ---------------------------------------------------------------- 构建与校验

impl GraphInner {
    pub(super) fn build_with_graph_id(
        cfg: GraphConfig,
        graph_id: runtime::GraphId,
    ) -> Result<Self> {
        let plan = GraphPlan::build(cfg)?;
        let diagnostics = plan.diagnostics();
        let cfg = plan.config;
        let stats_level = cfg.effective_stats_level();
        let edges: Vec<Edge> = plan
            .edges
            .iter()
            .map(|planned| {
                let mut edge = Edge::new(planned.name.clone());
                edge.is_graph_input = planned.graph_input;
                edge.is_graph_output = planned.graph_output;
                edge.producer = planned.producer;
                edge.consumers = planned.consumer_ports.clone();
                edge
            })
            .collect();
        let edge_by_name: BTreeMap<String, EdgeId> = plan.edge_by_name.clone();
        let graph_inputs = plan.graph_inputs.clone();
        let graph_outputs = plan.graph_outputs.clone();
        let input_by_name = plan.input_by_name.clone();
        let output_by_name = plan.output_by_name.clone();
        let node_port_tables: Vec<(Arc<PortTable>, Arc<PortTable>)> = plan
            .nodes
            .iter()
            .map(|node| (node.input_ports.clone(), node.output_ports.clone()))
            .collect();

        for diagnostic in diagnostics {
            runtime::log_warn(&diagnostic.message);
        }

        // 每节点每输入口是否为 back-edge(按口名匹配 config.back_edges)。反馈寄存器口不参与
        // 拓扑成环判定 / 就绪 / 终止 / 对齐。
        let back_edge_mask = plan.back_edge_mask.clone();
        let sticky_input_mask = plan.sticky_input_mask.clone();

        // ---- 按计划创建执行器 ----
        //
        // `executors` 里写的**一律是宿主自己的执行器**,必须有名字 —— 节点靠名字引用它。
        // 默认执行器则完全由引擎持有:按 CPU 核数开的线程池,恒在下标 0,YAML 无从干涉。
        // 因此 `default` 是**保留名**,写了报错;否则图里会同时出现两个 `default`。
        // 节点侧 `executor` 留空即归默认执行器,归一化到同一个名字。于是默认执行器和
        // 其它执行器完全同构 —— 有名字、可索引、可提交任务,派任务时无需为它开特例。
        let mut executors: Vec<Executor> = vec![Executor::Pool(default_thread_pool(stats_level))];
        for e in &cfg.executors {
            executors.push(build_executor(&e.name, e, stats_level));
        }
        // ---- 收集契约 + 静态类型检查 ----
        //
        // 所有节点的端口表此时都已确定,先一次性询问契约,才能沿每条边同时看到
        // producer.output_type 与 consumer.input_type。能静态证明不兼容的连接在建图期
        // 直接拒绝;任一侧为 ANY/NONE(0)则保留运行期逐包检查。
        let shared = Arc::new(GraphShared::new_with_id(cfg.clone(), graph_id));
        let mut contracts = Vec::with_capacity(cfg.nodes.len());
        let mut kernels = Vec::with_capacity(cfg.nodes.len());
        for (idx, n) in cfg.nodes.iter().enumerate() {
            let name = node_label(n, idx);
            let node_path = diagnostic_node_path(n, idx);
            let (ins, outs) = node_port_tables[idx].clone();
            let (mut contract, kernel) = if let Some(block) = &n.block {
                let (runtime, contract) = crate::block::BlockRuntime::compile(
                    &name,
                    block,
                    ins,
                    outs,
                    shared.clone(),
                    &node_path,
                )?;
                (contract, KernelInstance::create_block(runtime))
            } else {
                let mut contract = Contract::new(ins, outs);
                if n.r#type != "route" {
                    // SAFETY: contract is alive and exclusively borrowed during the callback.
                    unsafe {
                        KernelInstance::fill_contract(
                            &n.kernel,
                            &mut contract as *mut Contract as *mut c_void,
                        )
                    }
                    .map_err(|error| error.context(format!("{node_path}.kernel")))?;
                }
                let kernel = if n.r#type == "route" {
                    KernelInstance::create_route(
                        n.route
                            .clone()
                            .expect("validated route node has route configuration"),
                    )
                } else {
                    KernelInstance::create_with_graph_id(&n.kernel, Some(graph_id))
                        .map_err(|error| error.context(format!("{node_path}.kernel")))?
                };
                (contract, kernel)
            };
            if let Some(error) = contract.take_error() {
                return Err(Error::InvalidArg(format!(
                    "{node_path}.kernel (node `{name}`): GetContract failed: {error}"
                )));
            }
            crate::invocation::validate_contract(
                &format!("{node_path}.kernel (node `{name}`)"),
                &contract,
            )?;
            if n.max_in_flight > 1 && kernel.requires_serial_callbacks() {
                return Err(Error::InvalidArg(format!(
                    "{node_path}.kernel (node `{name}`): Rust kernel `{}` uses `&mut self` callbacks and cannot run with max_in_flight > 1 (got {}); set max_in_flight: 1 or use a kernel whose shared-instance callbacks are safe for concurrent invocation",
                    kernel.kernel_name(),
                    n.max_in_flight
                )));
            }
            contracts.push(contract);
            kernels.push(kernel);
        }
        check_edge_type_compatibility(&cfg, &edges, &contracts)?;

        // ---- 建节点 ----
        let mut nodes = Vec::new();
        let mut node_by_name: BTreeMap<String, super::options::OptionTarget> = BTreeMap::new();
        let mut required: Vec<(String, String)> = Vec::new();
        for ((idx, n), (contract, kernel)) in cfg
            .nodes
            .iter()
            .enumerate()
            .zip(contracts.into_iter().zip(kernels))
        {
            let name = node_label(n, idx);
            let (ins, outs) = node_port_tables[idx].clone();

            let planned = &plan.nodes[idx];
            let input_edges = planned.input_edges.clone();
            let output_edges = planned.output_edges.clone();

            // 0 视作 1。max_in_flight 个并行调用各需一个 context 槽。
            let mif = n.max_in_flight.max(1);
            let initial_raw_options = if n.r#type == "route" {
                n.route
                    .as_ref()
                    .expect("validated route node has route configuration")
                    .to_yaml_value()
            } else {
                n.options.clone()
            };
            let options = Arc::new(Options::new(initial_raw_options.clone()));
            let kernel_name = if n.block.is_some() {
                "__lmflow.block".to_string()
            } else if n.r#type == "route" {
                "__lmflow.route".to_string()
            } else {
                n.kernel.clone()
            };
            let make_ctx = || {
                Context::new(
                    name.clone(),
                    kernel_name.clone(),
                    ins.clone(),
                    outs.clone(),
                    options.clone(),
                    Arc::new(BTreeMap::new()), // start 时替换为真实 side packets
                    shared.clone(),
                )
            };
            let ctxs: Vec<UnsafeCell<Context>> =
                (0..mif).map(|_| UnsafeCell::new(make_ctx())).collect();

            // 上面已校验过名字存在(节点侧留空归一化到默认执行器),故必有下标。
            let executor = planned.executor_index;

            let input_ports = input_edges
                .into_iter()
                .zip(ins.names().iter())
                .zip(back_edge_mask[idx].iter().copied())
                .zip(sticky_input_mask[idx].iter().copied())
                .map(|(((edge, port_name), is_back_edge), sticky_flag)| {
                    let (is_sticky, sticky_require_initial) = match sticky_flag {
                        Some(require_initial) => (true, require_initial),
                        None => (false, false),
                    };
                    InputPort::new(
                        edge,
                        n.input_queues.effective_capacity(port_name),
                        is_back_edge,
                        is_sticky,
                        sticky_require_initial,
                    )
                })
                .collect();
            let min_period = if n.rate > 0.0 {
                Some(crate::config::source_rate_period(n.rate).map_err(|error| {
                    error.context(format!("{}.rate", diagnostic_node_path(n, idx)))
                })?)
            } else {
                None
            };
            let node_id = nodes.len();
            let block_stage_options: Vec<crate::options_control::NodeOptionsState> = if let Some(
                block,
            ) =
                kernel.block_runtime()
            {
                let mut stages = Vec::new();
                for (stage_idx, (stage_name, stage_raw, stage_opts)) in
                    block.stage_descriptors().into_iter().enumerate()
                {
                    if node_by_name
                        .insert(
                            stage_name.clone(),
                            super::options::OptionTarget::BlockStage {
                                node: node_id,
                                stage: stage_idx,
                            },
                        )
                        .is_some()
                    {
                        return Err(Error::InvalidArg(format!(
                                "block stage name `{stage_name}` collides with another node or block stage name"
                            )));
                    }
                    stages.push(crate::options_control::NodeOptionsState::new(
                        stage_raw, stage_opts,
                    ));
                }
                stages
            } else {
                Vec::new()
            };
            if node_by_name
                .insert(name.clone(), super::options::OptionTarget::Node(node_id))
                .is_some()
            {
                return Err(Error::InvalidArg(format!(
                    "node name `{name}` collides with an existing node or block stage name"
                )));
            }
            let node_options_state =
                crate::options_control::NodeOptionsState::new(initial_raw_options, options);
            nodes.push(Node {
                name,
                kernel_name,
                outputs: output_edges,
                in_ports: ins.clone(),
                out_ports: outs.clone(),
                executor,
                policy: InputPolicy::from_config(
                    &n.input_policy,
                    &ins,
                    &n.back_edges,
                    &n.sticky_inputs,
                )?,
                input_types: contract.input_types.clone(),
                output_types: contract.output_types.clone(),
                kernel,
                ctxs,
                slot_transport: (0..mif)
                    .map(|_| UnsafeCell::new(super::node::SlotTransport::default()))
                    .collect(),
                max_in_flight: mif,
                sched: Mutex::new(NodeSched::new(mif, node_options_state, block_stage_options)),
                close_ready: AtomicBool::new(false),
                stats: NodeStats::default(),
                input_ports,
                on_error: OnError::from_config(&n.on_error),
                source: SourcePacer::new(min_period),
                batch_wake_gen: AtomicU64::new(0),
            });
            // 记录该算子声明的必需 side packet,start 时校验
            for name in &contract.required_side_packets {
                required.push((
                    name.clone(),
                    nodes.last().expect("just inserted").name.clone(),
                ));
            }
        }

        // watchdog 与 trace 都依赖每次回调的计时,故都会把 stats 强制提升为 full。
        // 覆盖了就必须说清是**哪个**触发的 —— 否则宿主只看到自己配的 `stats` 悄悄失效。
        if let Some(reason) = shared.config.stats_override_reason() {
            runtime::log_info(&format!(
                "stats is overridden to full because {reason} (per-call timing is required)"
            ));
        } else if stats_level != StatsLevel::Full {
            runtime::log_info(
                "stats is not full: per-call timing, latency percentiles, CoW copies, and executor timing are disabled",
            );
        }

        let forward_topo = compute_forward_topo(&nodes, &edges);

        Ok(Self {
            shared,
            nodes,
            forward_topo,
            edges,
            graph_inputs,
            graph_outputs,
            input_by_name,
            output_by_name,
            edge_by_name,
            node_by_name,
            state: Mutex::new(State::Initialized),
            lifecycle: RwLock::new(()),
            admission: super::Admission::default(),
            executors,
            in_flight: AtomicUsize::new(0),
            delegated_cursor: AtomicUsize::new(0),
            delegated_running: AtomicBool::new(false),
            closing_cursor: AtomicUsize::new(0),
            close_ready_count: AtomicUsize::new(0),
            activity: (Mutex::new(Activity::default()), Condvar::new()),
            host_signal: super::HostSignal::default(),
            paused: AtomicBool::new(false),
            blocked_flush_nodes: Mutex::new(BTreeSet::new()),
            blocked_flush_generation: AtomicU64::new(0),
            deferred_input_closes: Mutex::new(BTreeSet::new()),
            side_packets: Mutex::new(BTreeMap::new()),
            side_packets_frozen: AtomicBool::new(false),
            lifecycle_failed: AtomicBool::new(false),
            instance_shutdown: AtomicBool::new(false),
            required_side_packets: required,
            epoch: Instant::now(),
            run_started_us: AtomicI64::new(0),
            dot_intervals: Mutex::new(super::dot::DotIntervalBaselines::default()),
            stats_level,
            e2e_stats: super::node::E2eStats::default(),
        })
    }
}

/// Compute a deterministic topological ordering of nodes over forward edges.
/// Back-edges are ignored because forward edges are validated acyclic by `GraphPlan`.
fn compute_forward_topo(nodes: &[Node], edges: &[Edge]) -> Vec<super::NodeId> {
    let n = nodes.len();
    let mut indegree = vec![0usize; n];
    let mut forward_adj = vec![Vec::<super::NodeId>::new(); n];
    for (producer, node) in nodes.iter().enumerate() {
        for &edge_id in &node.outputs {
            for &(consumer, port) in &edges[edge_id].consumers {
                if !nodes[consumer].input_ports[port].is_back_edge {
                    forward_adj[producer].push(consumer);
                    indegree[consumer] += 1;
                }
            }
        }
    }
    let mut queue = std::collections::VecDeque::new();
    for (id, &deg) in indegree.iter().enumerate() {
        if deg == 0 {
            queue.push_back(id);
        }
    }
    let mut order = Vec::with_capacity(n);
    while let Some(id) = queue.pop_front() {
        order.push(id);
        for &next in &forward_adj[id] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                queue.push_back(next);
            }
        }
    }
    if order.len() < n {
        for (id, &deg) in indegree.iter().enumerate() {
            if deg > 0 {
                order.push(id);
            }
        }
    }
    order
}

/// 引擎隐式的默认执行器:按 CPU 核数开线程的线程池。
///
/// 不绑核、不设实时优先级,也不可配 —— 那些是场景相关的调优,宿主想控制就自己声明一个
/// 具名池(或具名 `DelegatingExecutor`),把节点用 `executor:` 指过去。
fn default_thread_pool(stats_level: StatsLevel) -> ThreadPool {
    let n = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    ThreadPool::new(DEFAULT_EXECUTOR_NAME, n, Vec::new(), 0, stats_level)
}

/// 按 `type` 建一个执行器。执行器类型与字段合法性已在 `GraphPlan::build` 校验完成。
fn build_executor(
    name: &str,
    e: &crate::config::ExecutorConfig,
    stats_level: StatsLevel,
) -> Executor {
    if e.r#type == "DelegatingExecutor" {
        return Executor::Delegating(DelegatingExecutor::new(name, stats_level));
    }
    Executor::Pool(ThreadPool::new(
        name,
        e.num_threads,
        e.affinity.clone(),
        e.priority,
        stats_level,
    ))
}

fn check_edge_type_compatibility(
    cfg: &GraphConfig,
    edges: &[Edge],
    contracts: &[Contract],
) -> Result<()> {
    for edge in edges {
        let Some(producer) = edge.producer else {
            continue; // 图输入的实际类型由宿主逐包决定,只能运行期检查。
        };
        let producer_port = contracts[producer]
            .outputs
            .index_by_name(&edge.name)
            .expect("edge producer output must exist");
        let produced = contracts[producer].output_types[producer_port];
        if produced == crate::packet::type_id::NONE {
            continue; // producer 声明 ANY:无法静态证明,保留运行期检查。
        }
        for &(consumer, consumer_port) in &edge.consumers {
            let wanted = contracts[consumer].input_types[consumer_port];
            if wanted == crate::packet::type_id::NONE || wanted == produced {
                continue;
            }
            return Err(Error::InvalidArg(format!(
                "nodes[{consumer}].input_ports[{consumer_port}]: type mismatch on edge `{}`: \
                 nodes[{producer}] `{}` output port `{}` declares {}, but node `{}` input port `{}` declares {}",
                edge.name,
                node_label(&cfg.nodes[producer], producer),
                contracts[producer]
                    .outputs
                    .name(producer_port)
                    .unwrap_or("?"),
                crate::packet::type_name(produced),
                node_label(&cfg.nodes[consumer], consumer),
                contracts[consumer]
                    .inputs
                    .name(consumer_port)
                    .unwrap_or("?"),
                crate::packet::type_name(wanted),
            )));
        }
    }
    Ok(())
}

fn node_label(n: &crate::config::NodeConfig, idx: usize) -> String {
    planned_node_name(n, idx)
}
