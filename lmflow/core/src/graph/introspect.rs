//! 内省:队列深度、节点统计快照、人读 dump。
//!
//! 与 [`super::dot`] 同理 —— 纯「读快照 + 格式化」,不参与调度、不碰锁序,
//! 单独成模块让 `mod.rs` 只剩并发核心。本模块是 `graph` 的子模块,故仍可访问私有字段。

use std::sync::atomic::Ordering;

use crate::config::StatsLevel;

use super::dot::latency_percentile_us;
use super::node::LATENCY_BUCKETS;
use super::{
    E2eDiagnosticsSnapshot, EdgeDiagnosticsSnapshot, EdgeId, ExecutorDiagnosticsSnapshot,
    ExecutorStatsSnapshot, GraphDiagnosticsSnapshot, GraphInner, InputQueueDiagnosticsSnapshot,
    InputQueueStatsSnapshot, NodeDiagnosticsSnapshot, NodeId, NodeStatsSnapshot,
    RouteDiagnosticsSnapshot, RouteRuleDiagnosticsSnapshot, WatermarkBackpressureStatsSnapshot,
};

impl GraphInner {
    pub(super) fn queue_depth(&self, edge: EdgeId) -> usize {
        self.edges[edge]
            .consumers
            .iter()
            .map(|&(n, p)| self.nodes[n].queue_len(p))
            .sum()
    }

    pub(super) fn node_stats(&self, i: usize) -> Option<NodeStatsSnapshot> {
        let node = self.nodes.get(i)?;
        let st = &node.stats;
        // 先看 in_flight 再用 started_us —— 后者归零时不清,只在「在跑」时有意义。
        let running = st.in_flight.load(Ordering::Relaxed) > 0;
        let running_for_us = if running && self.stats_level == StatsLevel::Full {
            let now_us = self.epoch.elapsed().as_micros() as i64;
            (now_us - st.started_us.load(Ordering::Relaxed)).max(0)
        } else {
            0
        };
        Some(NodeStatsSnapshot {
            node_name: node.name.clone(),
            kernel_name: node.kernel_name.clone(),
            running,
            running_for_us,
            processed: st.processed.load(Ordering::Relaxed),
            errors: st.errors.load(Ordering::Relaxed),
            total_process_us: st.total_us.load(Ordering::Relaxed),
            max_process_us: st.max_us.load(Ordering::Relaxed),
            packets_in: st.packets_in.load(Ordering::Relaxed),
            packets_out: st.packets_out.load(Ordering::Relaxed),
            peak_queue_depth: st.peak_queue_depth.load(Ordering::Relaxed),
            queued: node
                .input_ports
                .iter()
                .map(super::InputPort::queue_len)
                .sum(),
        })
    }

    /// 导出当前 trace 环内容为 Chrome Trace Event Format 的 JSON(chrome://tracing /
    /// perfetto 可直接打开)。未开启 trace(`trace_capacity == 0`)时返回一个合法的空
    /// trace(`{"traceEvents":[],...}`)。多次调用返回环的当前快照,互不影响。
    pub(super) fn to_chrome_trace(&self) -> String {
        let events = self.shared.trace_snapshot();
        let labels: Vec<(String, String)> = self
            .nodes
            .iter()
            .map(|n| (n.name.clone(), n.kernel_name.clone()))
            .collect();
        crate::trace::to_chrome_trace_json(&events, &labels)
    }

    pub(super) fn watermark_backpressure_stats(
        &self,
        edge: EdgeId,
    ) -> WatermarkBackpressureStatsSnapshot {
        let edge = &self.edges[edge];
        let stats = edge.watermark_backpressure.snapshot(self.epoch_us());
        WatermarkBackpressureStatsSnapshot {
            port_name: edge.name.clone(),
            packet_limit: self.shared.config.max_queued_packets,
            total_queued_packets: self.shared.total_queued(),
            blocked: stats.blocked,
            active_waiters: stats.active_waiters,
            blocked_for_us: stats.blocked_for_us,
            block_events: stats.block_events,
            total_blocked_us: stats.total_blocked_us,
        }
    }

    pub(super) fn executor_stats(&self, name: &str) -> Option<ExecutorStatsSnapshot> {
        let executor = self
            .executors
            .iter()
            .find(|executor| executor.name() == name)?;
        let stats = executor.stats();
        let capacity = if executor.is_delegating() {
            1
        } else {
            executor.num_threads()
        };
        let mut queued_counts = std::collections::BTreeMap::<NodeId, usize>::new();
        for node in executor.queued_nodes() {
            *queued_counts.entry(node).or_default() += 1;
        }
        let mut queued_nodes = queued_counts.into_iter().collect::<Vec<_>>();
        queued_nodes.sort_by(|(left_node, left_count), (right_node, right_count)| {
            right_count.cmp(left_count).then_with(|| {
                self.nodes[*left_node]
                    .name
                    .cmp(&self.nodes[*right_node].name)
            })
        });
        Some(ExecutorStatsSnapshot {
            queued: stats.queued,
            running: stats.running,
            peak_queued: stats.peak_queued,
            completed: stats.completed,
            total_wait_us: stats.total_wait_us,
            total_execution_us: stats.total_execution_us,
            queued_for_us: stats.queued_for_us,
            saturated: stats.queued > 0 && stats.running >= capacity,
            queued_nodes: queued_nodes
                .into_iter()
                .take(5)
                .map(|(node, count)| format!("{} ({count})", self.nodes[node].name))
                .collect(),
        })
    }

    pub(super) fn input_queue_stats(
        &self,
        node_id: usize,
        port: usize,
    ) -> Option<InputQueueStatsSnapshot> {
        self.input_queue_stats_at(node_id, port, self.epoch_us())
    }

    pub(super) fn input_queue_stats_at(
        &self,
        node_id: usize,
        port: usize,
        now_us: i64,
    ) -> Option<InputQueueStatsSnapshot> {
        let node = self.nodes.get(node_id)?;
        let port_name = node.in_ports.name(port)?.to_string();
        let input = node.input_ports.get(port)?;
        let stats = &input.stats;
        let queued_packets = input.queue_len();
        let queued_bytes = input.queued_bytes(Ordering::SeqCst);
        let reserved_packets = input.reserved();
        let blocked = stats.is_blocked(Ordering::SeqCst);
        let blocked_for_us = stats.blocked_for_us(now_us, Ordering::SeqCst);
        let producer_name = self.edges[input.edge]
            .producer
            .map(|producer| self.nodes[producer].name.clone());
        Some(InputQueueStatsSnapshot {
            node_name: node.name.clone(),
            port_name,
            producer_name,
            packet_capacity: input.capacity,
            queued_packets,
            queued_bytes,
            reserved_packets,
            peak_queued_packets: stats.peak_packets.load(Ordering::Relaxed),
            peak_queued_bytes: stats.peak_bytes.load(Ordering::Relaxed),
            blocked,
            blocked_for_us,
            block_events: stats.block_events.load(Ordering::Relaxed),
            total_blocked_us: stats.total_blocked_us(now_us, Ordering::SeqCst),
        })
    }

    pub(super) fn dump(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "graph state={:?} nodes={} edges={} queued={} ({} bytes)\n",
            self.state(),
            self.nodes.len(),
            self.edges.len(),
            self.shared.total_queued(),
            self.shared.total_queued_bytes()
        ));
        s.push_str("node              state        queued  processed  errors  avg_us  max_us\n");
        for i in 0..self.nodes.len() {
            let st = self.node_stats(i).expect("node exists");
            let (opened, closed) = self.nodes[i]
                .sched
                .lock()
                .expect("scheduler lock poisoned")
                .lifecycle_flags();
            let state = if st.running {
                format!("RUNNING {}ms", st.running_for_us / 1000)
            } else if closed {
                "closed".to_string()
            } else if opened {
                "idle".to_string()
            } else {
                "new".to_string()
            };
            let avg = if st.processed > 0 {
                st.total_process_us / st.processed as i64
            } else {
                0
            };
            s.push_str(&format!(
                "{:<17} {:<12} {:>6}  {:>9}  {:>6}  {:>6}  {:>6}\n",
                st.node_name, state, st.queued, st.processed, st.errors, avg, st.max_process_us
            ));
            for port in 0..self.nodes[i].input_ports.len() {
                let queue = self.input_queue_stats(i, port).expect("input port exists");
                let capacity = queue
                    .packet_capacity
                    .map_or_else(|| "unbounded".to_string(), |value| value.to_string());
                s.push_str(&format!(
                    "  input `{}` capacity={} packets queued={}/{}B reserved={} peak={}/{}B blocked={} events={} total={}us\n",
                    queue.port_name,
                    capacity,
                    queue.queued_packets,
                    queue.queued_bytes,
                    queue.reserved_packets,
                    queue.peak_queued_packets,
                    queue.peak_queued_bytes,
                    queue.blocked,
                    queue.block_events,
                    queue.total_blocked_us,
                ));
            }
        }
        for e in &self.edges {
            s.push_str(&format!(
                "edge `{}` closed={} dropped={}\n",
                e.name,
                e.is_closed(),
                e.dropped_count()
            ));
            if e.is_graph_input {
                let watermark = e.watermark_backpressure.snapshot(self.epoch_us());
                s.push_str(&format!(
                    "  watermark limit={} queued={} blocked={} waiters={} events={} total={}us\n",
                    self.shared.config.max_queued_packets,
                    self.shared.total_queued(),
                    watermark.blocked,
                    watermark.active_waiters,
                    watermark.block_events,
                    watermark.total_blocked_us,
                ));
            }
            for poller in e.subscription.pollers() {
                let block = poller.block_backpressure.snapshot(self.epoch_us());
                let queued = poller.queue.lock().expect("poller lock poisoned").len();
                s.push_str(&format!(
                    "  poller policy={:?} capacity={} queued={} dropped={} blocked={} waiters={} events={} total={}us\n",
                    poller.overflow,
                    poller
                        .capacity
                        .map_or_else(|| "unbounded".to_string(), |value| value.to_string()),
                    queued,
                    poller.dropped.load(Ordering::Relaxed),
                    block.blocked,
                    block.active_waiters,
                    block.block_events,
                    block.total_blocked_us,
                ));
            }
        }
        s
    }

    pub(super) fn diagnostics_snapshot(&self) -> GraphDiagnosticsSnapshot {
        let now_us = self.epoch_us();
        let started_us = self.run_started_us.load(Ordering::Relaxed);
        let uptime_us = if started_us > 0 {
            (now_us - (started_us - 1)).max(0)
        } else {
            0
        };

        let e2e_frames = self.e2e_stats.frames.load(Ordering::Acquire);
        let e2e_total = self.e2e_stats.total_us.load(Ordering::Relaxed);
        let e2e_max = self.e2e_stats.max_us.load(Ordering::Relaxed);
        let e2e_buckets: [u64; LATENCY_BUCKETS] =
            std::array::from_fn(|i| self.e2e_stats.buckets[i].load(Ordering::Relaxed));
        let e2e = E2eDiagnosticsSnapshot {
            frames: e2e_frames,
            avg_us: e2e_total.checked_div(e2e_frames).unwrap_or(0),
            p50_us: latency_percentile_us(&e2e_buckets, 50),
            p95_us: latency_percentile_us(&e2e_buckets, 95),
            p99_us: latency_percentile_us(&e2e_buckets, 99),
            max_us: e2e_max,
        };

        let mut nodes = Vec::with_capacity(self.nodes.len());
        for (index, node) in self.nodes.iter().enumerate() {
            let st = &node.stats;
            let running = st.in_flight.load(Ordering::Relaxed) > 0;
            let running_for_us = if running && self.stats_level == StatsLevel::Full {
                (now_us - st.started_us.load(Ordering::Relaxed)).max(0)
            } else {
                0
            };
            let processed = st.processed.load(Ordering::Relaxed);
            let total_process_us = st.total_us.load(Ordering::Relaxed);
            let avg_process_us = if processed > 0 {
                total_process_us / processed as i64
            } else {
                0
            };
            let buckets: [u64; LATENCY_BUCKETS] =
                std::array::from_fn(|i| st.latency_buckets[i].load(Ordering::Relaxed));
            let mut input_queues = Vec::with_capacity(node.input_ports.len());
            let mut queued_sum = 0usize;
            for (port, input) in node.input_ports.iter().enumerate() {
                if let Some(q) = self.input_queue_stats_at(index, port, now_us) {
                    queued_sum = queued_sum.saturating_add(q.queued_packets);
                    input_queues.push(InputQueueDiagnosticsSnapshot {
                        port_name: q.port_name,
                        edge_name: self.edges[input.edge].name.clone(),
                        producer_name: q.producer_name,
                        packet_capacity: q.packet_capacity,
                        queued_packets: q.queued_packets,
                        queued_bytes: q.queued_bytes,
                        reserved_packets: q.reserved_packets,
                        peak_queued_packets: q.peak_queued_packets,
                        peak_queued_bytes: q.peak_queued_bytes,
                        blocked: q.blocked,
                        blocked_for_us: q.blocked_for_us,
                        block_events: q.block_events,
                        total_blocked_us: q.total_blocked_us,
                        is_back_edge: input.is_back_edge,
                        is_sticky: input.is_sticky,
                    });
                }
            }
            let route = node.kernel.route_stats().map(|route| {
                let rules = route
                    .config
                    .routes
                    .iter()
                    .enumerate()
                    .map(|(rule_idx, rule)| {
                        let (evaluated, matched, emitted) = route.rules[rule_idx];
                        let condition = rule
                            .when
                            .as_ref()
                            .map_or_else(|| "default".to_string(), |pred| pred.summary());
                        RouteRuleDiagnosticsSnapshot {
                            condition,
                            output_port: rule.to.clone(),
                            evaluated,
                            matched,
                            emitted,
                        }
                    })
                    .collect();
                RouteDiagnosticsSnapshot {
                    mode: route.config.mode.as_str().to_string(),
                    default_emitted: route.default_emitted,
                    unmatched: route.unmatched,
                    dropped: route.dropped,
                    errors: route.errors,
                    missing_metadata: route.missing_metadata,
                    evaluation_errors: route.evaluation_errors,
                    rules,
                }
            });
            nodes.push(NodeDiagnosticsSnapshot {
                index,
                name: node.name.clone(),
                kernel: node.kernel_name.clone(),
                executor: self.executors[node.executor].name().to_string(),
                running,
                running_for_us,
                processed,
                errors: st.errors.load(Ordering::Relaxed),
                packets_in: st.packets_in.load(Ordering::Relaxed),
                packets_out: st.packets_out.load(Ordering::Relaxed),
                total_process_us,
                avg_process_us,
                max_process_us: st.max_us.load(Ordering::Relaxed),
                p50_process_us: latency_percentile_us(&buckets, 50),
                p95_process_us: latency_percentile_us(&buckets, 95),
                p99_process_us: latency_percentile_us(&buckets, 99),
                queued: queued_sum,
                peak_queue_depth: st.peak_queue_depth.load(Ordering::Relaxed),
                cow_copies: st.cow_copies.load(Ordering::Relaxed),
                cow_bytes: st.cow_bytes.load(Ordering::Relaxed),
                input_queues,
                route,
            });
        }

        let edges = self
            .edges
            .iter()
            .enumerate()
            .map(|(edge_id, edge)| {
                let consumers = edge
                    .consumers
                    .iter()
                    .map(|&(node_id, port)| {
                        let node = &self.nodes[node_id];
                        let port_name = node.in_ports.name(port).unwrap_or_default().to_string();
                        let input = &node.input_ports[port];
                        (
                            node.name.clone(),
                            port_name,
                            input.is_back_edge,
                            input.is_sticky,
                        )
                    })
                    .collect();
                EdgeDiagnosticsSnapshot {
                    name: edge.name.clone(),
                    producer: edge.producer.map(|p| self.nodes[p].name.clone()),
                    consumers,
                    queued_packets: self.queue_depth(edge_id),
                    dropped_packets: edge.dropped_count(),
                    closed: edge.is_closed(),
                    is_graph_input: edge.is_graph_input,
                    is_graph_output: edge.is_graph_output,
                }
            })
            .collect();

        let executors = self
            .executors
            .iter()
            .filter_map(|executor| {
                let stats = self.executor_stats(executor.name())?;
                Some(ExecutorDiagnosticsSnapshot {
                    name: executor.name().to_string(),
                    threads: if executor.is_delegating() {
                        1
                    } else {
                        executor.num_threads()
                    },
                    delegating: executor.is_delegating(),
                    queued: stats.queued,
                    running: stats.running,
                    peak_queued: stats.peak_queued,
                    completed: stats.completed,
                    total_wait_us: stats.total_wait_us,
                    total_execution_us: stats.total_execution_us,
                    queued_for_us: stats.queued_for_us,
                    saturated: stats.saturated,
                    queued_nodes: stats.queued_nodes,
                })
            })
            .collect();

        let mut counters: Vec<(String, i64)> = self
            .shared
            .counter_names()
            .into_iter()
            .map(|name| {
                let value = self.shared.counter_value(&name);
                (name, value)
            })
            .collect();
        counters.sort_by(|a, b| a.0.cmp(&b.0));

        GraphDiagnosticsSnapshot {
            state: self.state(),
            uptime_us,
            stats_level: self.stats_level,
            trace_capacity: self.shared.config.trace_capacity,
            max_queued_packets: self.shared.config.max_queued_packets,
            total_queued_packets: self.shared.total_queued(),
            total_queued_bytes: self.shared.total_queued_bytes(),
            paused: self.paused.load(Ordering::Relaxed),
            last_error: self.shared.first_error().map(|err| err.to_string()),
            e2e,
            nodes,
            edges,
            executors,
            counters,
        }
    }
}
