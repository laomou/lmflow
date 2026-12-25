//! Graph, Input, Poller, and KernelRunner WASM bindings for `@lmflow/web`.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use js_sys::Function;
use lmflow::config::{ExecutorConfig, GraphConfig};
use lmflow::lifecycle::RunTermination;
use lmflow::status::code;
use lmflow::{
    DotView, Error, Graph, Input, KernelRunner, OutputEvent, Poller, PollerOptions, PollerOverflow,
    PollerStatus, State, Timestamp,
};
use wasm_bindgen::prelude::*;

use crate::packet::WasmPacket;
use crate::{js_error, map_err};

const AUTO_DELEGATING_EXECUTOR: &str = "__lmflow_web_delegating";

thread_local! {
    static JS_OBSERVERS: RefCell<HashMap<usize, Function>> = RefCell::new(HashMap::new());
    static NEXT_OBSERVER_ID: Cell<usize> = const { Cell::new(1) };
}

fn prepare_web_config(yaml: &str, auto_bind_delegating: bool) -> Result<GraphConfig, Error> {
    let mut cfg = GraphConfig::from_yaml(yaml)?;
    let mut exec_types: HashMap<String, String> = HashMap::new();
    for exec in &cfg.executors {
        exec_types.insert(exec.name.clone(), exec.r#type.clone());
    }

    let mut need_auto_delegating = false;
    for node in &mut cfg.nodes {
        let is_internal_route = node.r#type == "route";
        let is_source = node.input_ports.is_empty() && !is_internal_route && node.block.is_none();

        if is_source {
            return Err(Error::Unsupported(format!(
                "node `{}` is a source node (no input ports), which requires a background thread;                  in single-threaded WASM use graph input_ports + graph.send() or a Web Worker/CameraStream driver instead",
                node.name
            )));
        }

        if node.executor.is_empty() {
            if auto_bind_delegating {
                need_auto_delegating = true;
                node.executor = AUTO_DELEGATING_EXECUTOR.to_string();
            } else {
                return Err(Error::Unsupported(format!(
                    "node `{}` uses the default ThreadPoolExecutor, which is unavailable in single-threaded WASM;                      declare a DelegatingExecutor and assign `executor:` or enable autoDelegating",
                    node.name
                )));
            }
        } else {
            let exec_type = exec_types
                .get(&node.executor)
                .map(String::as_str)
                .unwrap_or("");
            if exec_type != "DelegatingExecutor" {
                return Err(Error::Unsupported(format!(
                    "node `{}` references executor `{}` (type `{}`), which spawns OS threads unsupported in WASM;                      use `type: DelegatingExecutor` instead",
                    node.name,
                    node.executor,
                    if exec_type.is_empty() {
                        "ThreadPoolExecutor"
                    } else {
                        exec_type
                    }
                )));
            }
        }
    }

    if need_auto_delegating && !exec_types.contains_key(AUTO_DELEGATING_EXECUTOR) {
        cfg.executors.push(ExecutorConfig {
            name: AUTO_DELEGATING_EXECUTOR.to_string(),
            r#type: "DelegatingExecutor".to_string(),
            num_threads: 0,
            affinity: Vec::new(),
            priority: 0,
        });
    }

    Ok(cfg)
}

#[wasm_bindgen]
pub struct WasmInput {
    inner: Input,
}

#[wasm_bindgen]
impl WasmInput {
    pub fn send(&self, packet: &WasmPacket) -> Result<(), JsValue> {
        self.inner.send(packet.clone_core()?).map_err(map_err)
    }

    pub fn send_take(&self, packet: &mut WasmPacket) -> Result<(), JsValue> {
        self.inner.send(packet.take_core()?).map_err(map_err)
    }

    pub fn try_send(&self, packet: &WasmPacket) -> Result<bool, JsValue> {
        match self.inner.try_send(packet.clone_core()?) {
            Ok(()) => Ok(true),
            Err(Error::WouldBlock) => Ok(false),
            Err(err) => Err(map_err(err)),
        }
    }

    pub fn try_send_take(&self, packet: &mut WasmPacket) -> Result<bool, JsValue> {
        match self.inner.try_send(packet.take_core()?) {
            Ok(()) => Ok(true),
            Err(Error::WouldBlock) => Ok(false),
            Err(err) => Err(map_err(err)),
        }
    }

    pub fn close(&self) {
        self.inner.close();
    }
}

#[wasm_bindgen]
pub struct WasmPoller {
    inner: Option<Poller>,
}

#[wasm_bindgen]
impl WasmPoller {
    pub fn try_next(&self) -> Option<WasmPacket> {
        self.inner.as_ref()?.try_next().map(WasmPacket::from_core)
    }

    /// Non-blocking status poll returning `{ status: "packet" | "pending" | "closed", packet?: WasmPacket }`.
    pub fn try_next_status(&self) -> Result<JsValue, JsValue> {
        let obj = js_sys::Object::new();
        let Some(poller) = &self.inner else {
            js_sys::Reflect::set(
                &obj,
                &JsValue::from_str("status"),
                &JsValue::from_str("closed"),
            )?;
            return Ok(obj.into());
        };
        match poller.try_next_status().map_err(map_err)? {
            PollerStatus::Packet(pkt) => {
                js_sys::Reflect::set(
                    &obj,
                    &JsValue::from_str("status"),
                    &JsValue::from_str("packet"),
                )?;
                js_sys::Reflect::set(
                    &obj,
                    &JsValue::from_str("packet"),
                    &JsValue::from(WasmPacket::from_core(pkt)),
                )?;
            }
            PollerStatus::Pending => {
                js_sys::Reflect::set(
                    &obj,
                    &JsValue::from_str("status"),
                    &JsValue::from_str("pending"),
                )?;
            }
            PollerStatus::Closed => {
                js_sys::Reflect::set(
                    &obj,
                    &JsValue::from_str("status"),
                    &JsValue::from_str("closed"),
                )?;
            }
        }
        Ok(obj.into())
    }

    /// Non-blocking typed event poll returning `null` or `{ kind: "packet"|"timestamp_bound"|"done", ... }`.
    pub fn try_next_event(&self) -> Result<JsValue, JsValue> {
        let Some(poller) = &self.inner else {
            return Ok(JsValue::NULL);
        };
        let Some(event) = poller.try_next_event() else {
            return Ok(JsValue::NULL);
        };
        let obj = js_sys::Object::new();
        match event {
            OutputEvent::Packet(pkt) => {
                let ts = pkt.timestamp().0;
                js_sys::Reflect::set(
                    &obj,
                    &JsValue::from_str("kind"),
                    &JsValue::from_str("packet"),
                )?;
                js_sys::Reflect::set(&obj, &JsValue::from_str("timestamp"), &JsValue::from(ts))?;
                js_sys::Reflect::set(
                    &obj,
                    &JsValue::from_str("packet"),
                    &JsValue::from(WasmPacket::from_core(pkt)),
                )?;
            }
            OutputEvent::TimestampBound(ts) => {
                js_sys::Reflect::set(
                    &obj,
                    &JsValue::from_str("kind"),
                    &JsValue::from_str("timestamp_bound"),
                )?;
                js_sys::Reflect::set(&obj, &JsValue::from_str("timestamp"), &JsValue::from(ts.0))?;
            }
            OutputEvent::Done => {
                js_sys::Reflect::set(&obj, &JsValue::from_str("kind"), &JsValue::from_str("done"))?;
                js_sys::Reflect::set(
                    &obj,
                    &JsValue::from_str("timestamp"),
                    &JsValue::from(Timestamp::done().0),
                )?;
            }
        }
        Ok(obj.into())
    }

    pub fn is_closed(&self) -> bool {
        self.inner.as_ref().map(Poller::is_closed).unwrap_or(true)
    }

    pub fn is_empty(&self) -> bool {
        self.inner.as_ref().map(Poller::is_empty).unwrap_or(true)
    }

    /// Release the underlying subscription and drop any unread buffered packets.
    pub fn close(&mut self) {
        self.inner = None;
    }
}

#[wasm_bindgen]
pub struct WasmGraph {
    inner: Option<Graph>,
    observer_ids: Vec<usize>,
}

impl WasmGraph {
    fn graph(&self) -> Result<&Graph, JsValue> {
        self.inner
            .as_ref()
            .ok_or_else(|| js_error(code::CLOSED, "Graph has already been closed"))
    }

    fn release_observers(&mut self) {
        let ids = std::mem::take(&mut self.observer_ids);
        if ids.is_empty() {
            return;
        }
        JS_OBSERVERS.with(|map| {
            let mut m = map.borrow_mut();
            for id in ids {
                m.remove(&id);
            }
        });
    }
}

impl Drop for WasmGraph {
    fn drop(&mut self) {
        self.inner = None;
        self.release_observers();
    }
}

#[wasm_bindgen]
impl WasmGraph {
    pub fn from_yaml(yaml: &str, auto_bind_delegating: bool) -> Result<WasmGraph, JsValue> {
        let cfg = prepare_web_config(yaml, auto_bind_delegating).map_err(map_err)?;
        let graph = Graph::from_config(cfg).map_err(map_err)?;
        Ok(Self {
            inner: Some(graph),
            observer_ids: Vec::new(),
        })
    }

    pub fn input(&self, port: &str) -> Result<WasmInput, JsValue> {
        let input = self.graph()?.input(port).map_err(map_err)?;
        Ok(WasmInput { inner: input })
    }

    pub fn add_poller(
        &self,
        port: &str,
        observe_timestamp_bounds: bool,
    ) -> Result<WasmPoller, JsValue> {
        let poller = if observe_timestamp_bounds {
            self.graph()?.add_poller_with_timestamp_bounds(port)
        } else {
            self.graph()?.add_poller(port)
        }
        .map_err(map_err)?;
        Ok(WasmPoller {
            inner: Some(poller),
        })
    }

    pub fn add_poller_with_options(
        &self,
        port: &str,
        capacity: usize,
        overflow: &str,
    ) -> Result<WasmPoller, JsValue> {
        let policy = match overflow {
            "drop_oldest" => PollerOverflow::DropOldest,
            "drop_newest" => PollerOverflow::DropNewest,
            "latest" => PollerOverflow::Latest,
            "block" => PollerOverflow::Block,
            other => {
                return Err(js_error(
                    code::INVALID_ARG,
                    format!(
                        "unknown poller overflow policy `{other}` (expected drop_oldest|drop_newest|latest|block)"
                    ),
                ));
            }
        };
        let options = PollerOptions {
            capacity,
            overflow: policy,
            block_timeout: None,
        };
        let poller = self
            .graph()?
            .add_poller_with_options(port, options)
            .map_err(map_err)?;
        Ok(WasmPoller {
            inner: Some(poller),
        })
    }

    pub fn observe(
        &mut self,
        port: &str,
        callback: Function,
        observe_timestamp_bounds: bool,
    ) -> Result<(), JsValue> {
        let id = NEXT_OBSERVER_ID.with(|next| {
            let cur = next.get();
            next.set(cur.wrapping_add(1).max(1));
            cur
        });
        JS_OBSERVERS.with(|map| {
            map.borrow_mut().insert(id, callback);
        });
        let dispatch = move |pkt: &lmflow::Packet| {
            let cb = JS_OBSERVERS.with(|map| map.borrow().get(&id).cloned());
            if let Some(cb) = cb {
                let _ = cb.call1(
                    &JsValue::NULL,
                    &JsValue::from(WasmPacket::from_core(pkt.clone())),
                );
            }
        };
        let result = if observe_timestamp_bounds {
            self.graph()?.observe_with_timestamp_bounds(port, dispatch)
        } else {
            self.graph()?.observe(port, dispatch)
        };
        if let Err(err) = result {
            JS_OBSERVERS.with(|map| {
                map.borrow_mut().remove(&id);
            });
            return Err(map_err(err));
        }
        self.observer_ids.push(id);
        Ok(())
    }

    pub fn set_side_packet(&self, name: &str, packet: &WasmPacket) -> Result<(), JsValue> {
        self.graph()?
            .set_side_packet(name, packet.clone_core()?)
            .map_err(map_err)
    }

    pub fn start(&self) -> Result<(), JsValue> {
        self.graph()?.start().map_err(map_err)
    }

    pub fn reset(&self) -> Result<(), JsValue> {
        self.graph()?.reset().map_err(map_err)
    }

    pub fn pause(&self) -> Result<(), JsValue> {
        self.graph()?.pause();
        Ok(())
    }

    pub fn resume(&self) -> Result<(), JsValue> {
        self.graph()?.resume();
        Ok(())
    }

    pub fn is_paused(&self) -> Result<bool, JsValue> {
        Ok(self.graph()?.is_paused())
    }

    pub fn is_idle(&self) -> Result<bool, JsValue> {
        Ok(self.graph()?.is_idle())
    }

    pub fn cancel(&self) -> Result<(), JsValue> {
        self.graph()?.cancel();
        Ok(())
    }

    pub fn send(&self, port: &str, packet: &WasmPacket) -> Result<(), JsValue> {
        self.graph()?
            .input(port)
            .map_err(map_err)?
            .send(packet.clone_core()?)
            .map_err(map_err)
    }

    pub fn send_take(&self, port: &str, packet: &mut WasmPacket) -> Result<(), JsValue> {
        self.graph()?
            .input(port)
            .map_err(map_err)?
            .send(packet.take_core()?)
            .map_err(map_err)
    }

    pub fn try_send(&self, port: &str, packet: &WasmPacket) -> Result<bool, JsValue> {
        let input = self.graph()?.input(port).map_err(map_err)?;
        match input.try_send(packet.clone_core()?) {
            Ok(()) => Ok(true),
            Err(Error::WouldBlock) => Ok(false),
            Err(err) => Err(map_err(err)),
        }
    }

    pub fn close_input(&self, port: &str) -> Result<(), JsValue> {
        self.graph()?.close_input(port).map_err(map_err)
    }

    pub fn close_all_inputs(&self) -> Result<(), JsValue> {
        self.graph()?.close_all_inputs();
        Ok(())
    }

    pub fn pump_step(&self) -> Result<bool, JsValue> {
        Ok(self.graph()?.pump_step())
    }

    pub fn pump_steps(&self, max_steps: usize) -> Result<usize, JsValue> {
        Ok(self.graph()?.pump_steps(max_steps))
    }

    pub fn pump_all(&self, max_steps: usize) -> Result<usize, JsValue> {
        let graph = self.graph()?;
        let cap = if max_steps == 0 {
            usize::MAX
        } else {
            max_steps
        };
        let mut total = 0usize;
        while total < cap {
            let chunk = (cap - total).min(4096);
            let done = graph.pump_steps(chunk);
            total += done;
            if done < chunk {
                break;
            }
        }
        Ok(total)
    }

    /// Explicitly close the graph and release engine resources (idempotent).
    pub fn close(&mut self) {
        if let Some(graph) = self.inner.take() {
            drop(graph);
        }
        self.release_observers();
    }

    pub fn state(&self) -> i32 {
        match &self.inner {
            Some(g) => g.state() as i32,
            None => State::Terminated as i32,
        }
    }

    pub fn state_name(&self) -> String {
        match self.inner.as_ref().map(Graph::state) {
            Some(State::Created) => "created",
            Some(State::Initialized) => "initialized",
            Some(State::Running) => "running",
            Some(State::Draining) => "draining",
            Some(State::Terminated) | None => "terminated",
        }
        .to_string()
    }

    pub fn last_error(&self) -> Result<Option<String>, JsValue> {
        Ok(self.graph()?.last_error())
    }

    pub fn node_count(&self) -> Result<usize, JsValue> {
        Ok(self.graph()?.node_count())
    }

    pub fn node_name(&self, idx: usize) -> Result<Option<String>, JsValue> {
        Ok(self.graph()?.node_name(idx).map(str::to_owned))
    }

    pub fn node_input_port_count(&self, node: usize) -> Result<usize, JsValue> {
        Ok(self.graph()?.node_input_port_count(node))
    }

    pub fn input_port_names(&self) -> Result<Vec<String>, JsValue> {
        Ok(self
            .graph()?
            .input_port_names()
            .into_iter()
            .map(str::to_owned)
            .collect())
    }

    pub fn output_port_names(&self) -> Result<Vec<String>, JsValue> {
        Ok(self
            .graph()?
            .output_port_names()
            .into_iter()
            .map(str::to_owned)
            .collect())
    }

    pub fn executor_names(&self) -> Result<Vec<String>, JsValue> {
        Ok(self
            .graph()?
            .executor_names()
            .into_iter()
            .map(str::to_owned)
            .collect())
    }

    pub fn queue_depth(&self, port: &str) -> Result<Option<usize>, JsValue> {
        Ok(self.graph()?.queue_depth(port))
    }

    pub fn total_queued(&self) -> Result<usize, JsValue> {
        Ok(self.graph()?.total_queued())
    }

    pub fn total_queued_bytes(&self) -> Result<f64, JsValue> {
        Ok(self.graph()?.total_queued_bytes() as f64)
    }

    pub fn dropped_count(&self, port: &str) -> Result<Option<f64>, JsValue> {
        Ok(self.graph()?.dropped_count(port).map(|v| v as f64))
    }

    pub fn counter_value(&self, name: &str) -> Result<i64, JsValue> {
        Ok(self.graph()?.counter_value(name))
    }

    pub fn counter_names(&self) -> Result<Vec<String>, JsValue> {
        Ok(self.graph()?.counter_names())
    }

    pub fn node_stats_json(&self, idx: usize) -> Result<Option<String>, JsValue> {
        Ok(self.graph()?.node_stats(idx).map(|s| {
            serde_json::json!({
                "nodeName": s.node_name,
                "kernelName": s.kernel_name,
                "running": s.running,
                "runningForUs": s.running_for_us,
                "processed": s.processed,
                "errors": s.errors,
                "totalProcessUs": s.total_process_us,
                "maxProcessUs": s.max_process_us,
                "packetsIn": s.packets_in,
                "packetsOut": s.packets_out,
                "peakQueueDepth": s.peak_queue_depth,
                "queued": s.queued,
            })
            .to_string()
        }))
    }

    pub fn all_node_stats_json(&self) -> Result<String, JsValue> {
        let g = self.graph()?;
        let items: Vec<_> = (0..g.node_count())
            .filter_map(|i| g.node_stats(i))
            .map(|s| {
                serde_json::json!({
                    "nodeName": s.node_name,
                    "kernelName": s.kernel_name,
                    "running": s.running,
                    "runningForUs": s.running_for_us,
                    "processed": s.processed,
                    "errors": s.errors,
                    "totalProcessUs": s.total_process_us,
                    "maxProcessUs": s.max_process_us,
                    "packetsIn": s.packets_in,
                    "packetsOut": s.packets_out,
                    "peakQueueDepth": s.peak_queue_depth,
                    "queued": s.queued,
                })
            })
            .collect();
        Ok(serde_json::Value::Array(items).to_string())
    }

    pub fn input_queue_stats_json(
        &self,
        node: usize,
        port: usize,
    ) -> Result<Option<String>, JsValue> {
        Ok(self.graph()?.input_queue_stats(node, port).map(|q| {
            serde_json::json!({
                "nodeName": q.node_name,
                "portName": q.port_name,
                "producerName": q.producer_name,
                "packetCapacity": q.packet_capacity,
                "queuedPackets": q.queued_packets,
                "queuedBytes": q.queued_bytes,
                "reservedPackets": q.reserved_packets,
                "peakQueuedPackets": q.peak_queued_packets,
                "peakQueuedBytes": q.peak_queued_bytes,
                "blocked": q.blocked,
                "blockedForUs": q.blocked_for_us,
                "blockEvents": q.block_events,
                "totalBlockedUs": q.total_blocked_us,
            })
            .to_string()
        }))
    }

    pub fn to_dot(&self, view: &str) -> Result<String, JsValue> {
        let dot_view = match view {
            "topology" => DotView::Topology,
            "compact" => DotView::Compact,
            "diagnostics" | "" => DotView::Diagnostics,
            other => {
                return Err(js_error(
                    code::INVALID_ARG,
                    format!("unknown DOT view `{other}` (expected topology|compact|diagnostics)"),
                ));
            }
        };
        Ok(self.graph()?.to_dot_with_view(dot_view))
    }

    pub fn to_chrome_trace(&self) -> Result<String, JsValue> {
        Ok(self.graph()?.to_chrome_trace())
    }

    pub fn dump(&self) -> Result<String, JsValue> {
        Ok(self.graph()?.dump())
    }
}

/// Single-kernel test harness mirroring `lmflow::KernelRunner` and Python's `KernelRunner`.
#[wasm_bindgen]
pub struct WasmKernelRunner {
    inner: KernelRunner,
}

#[wasm_bindgen]
impl WasmKernelRunner {
    #[wasm_bindgen(constructor)]
    pub fn new(
        kernel_name: &str,
        input_ports: usize,
        output_ports: usize,
    ) -> Result<WasmKernelRunner, JsValue> {
        let inner = KernelRunner::new(kernel_name, input_ports, output_ports).map_err(map_err)?;
        Ok(Self { inner })
    }

    pub fn set_options_json(&mut self, json: &str) -> Result<(), JsValue> {
        self.inner.set_options_json(json).map_err(map_err)
    }

    pub fn set_side_packet(&mut self, name: &str, packet: &WasmPacket) -> Result<(), JsValue> {
        self.inner
            .set_side_packet(name, packet.clone_core()?)
            .map_err(map_err)
    }

    pub fn initialize(&mut self) -> Result<(), JsValue> {
        self.inner.initialize().map_err(map_err)
    }

    pub fn begin_run(&mut self) -> Result<(), JsValue> {
        self.inner.begin_run().map_err(map_err)
    }

    pub fn add_input(&mut self, port: usize, packet: &WasmPacket) -> Result<(), JsValue> {
        self.inner
            .add_input(port, packet.clone_core()?)
            .map_err(map_err)
    }

    pub fn add_input_take(&mut self, port: usize, packet: &mut WasmPacket) -> Result<(), JsValue> {
        self.inner
            .add_input(port, packet.take_core()?)
            .map_err(map_err)
    }

    pub fn process(&mut self, timestamp: i64) -> Result<(), JsValue> {
        self.inner
            .process_pending(Timestamp(timestamp))
            .map_err(map_err)
    }

    pub fn try_output(&mut self, port: usize) -> Result<Option<WasmPacket>, JsValue> {
        Ok(self
            .inner
            .try_output(port)
            .map_err(map_err)?
            .map(WasmPacket::from_core))
    }

    pub fn end_run(&mut self, kind: i32, error_msg: Option<String>) -> Result<(), JsValue> {
        let termination = match kind {
            0 => RunTermination::Normal,
            1 => RunTermination::Error(Error::Kernel(
                error_msg.unwrap_or_else(|| "kernel runner error".to_string()),
            )),
            2 => RunTermination::Cancelled,
            other => {
                return Err(js_error(
                    code::INVALID_ARG,
                    format!("unknown termination kind {other} (expected 0|1|2)"),
                ));
            }
        };
        self.inner.end_run(termination).map_err(map_err)
    }

    pub fn shutdown(&mut self) -> Result<String, JsValue> {
        let report = self.inner.shutdown().map_err(map_err)?;
        Ok(report.to_json())
    }

    pub fn cleanup_report_json(&self) -> String {
        self.inner.cleanup_report().to_json()
    }

    pub fn termination_json(&self) -> Option<String> {
        self.inner.termination().map(|t| {
            serde_json::json!({
                "kind": t.termination_kind(),
                "error": t.error().map(ToString::to_string),
            })
            .to_string()
        })
    }
}
