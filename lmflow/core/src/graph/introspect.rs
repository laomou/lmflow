//! 内省:队列深度、节点统计快照、人读 dump。
//!
//! 与 [`super::dot`] 同理 —— 纯「读快照 + 格式化」,不参与调度、不碰锁序,
//! 单独成模块让 `mod.rs` 只剩并发核心。本模块是 `graph` 的子模块,故仍可访问私有字段。

use std::sync::atomic::Ordering;

use crate::config::StatsLevel;

use super::{
    EdgeId, ExecutorStatsSnapshot, GraphInner, InputQueueStatsSnapshot, NodeId, NodeStatsSnapshot,
    WatermarkBackpressureStatsSnapshot,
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
            let sched = self.nodes[i].sched.lock().expect("scheduler lock poisoned");
            let state = if st.running {
                format!("RUNNING {}ms", st.running_for_us / 1000)
            } else if sched.closed {
                "closed".to_string()
            } else if sched.opened {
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
}
