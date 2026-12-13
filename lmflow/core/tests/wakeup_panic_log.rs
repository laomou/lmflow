mod common;

use std::ffi::{c_char, c_void, CStr};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use lmflow::ffi::lmflow_set_log_callback;
use lmflow::runtime::LOG_WARN;
use lmflow::{Graph, Timestamp};

struct LogContext {
    graph: Arc<Graph>,
    result_tx: mpsc::Sender<bool>,
    started: AtomicBool,
    clear_thread: Mutex<Option<JoinHandle<()>>>,
}

struct LogCallbackGuard;

impl Drop for LogCallbackGuard {
    fn drop(&mut self) {
        lmflow_set_log_callback(None, std::ptr::null_mut());
    }
}

unsafe extern "C" fn log_callback(user: *mut c_void, level: i32, message: *const c_char) {
    if level != LOG_WARN || message.is_null() {
        return;
    }
    let message = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    if !message.contains("graph wakeup callback panicked") {
        return;
    }

    let context = unsafe { &*(user as *const LogContext) };
    if context.started.swap(true, Ordering::SeqCst) {
        return;
    }

    let (done_tx, done_rx) = mpsc::channel();
    let graph = context.graph.clone();
    let clear_thread = thread::spawn(move || {
        graph.clear_wakeup_callback();
        let _ = done_tx.send(());
    });
    *context.clear_thread.lock().unwrap() = Some(clear_thread);

    let cleared = done_rx.recv_timeout(Duration::from_secs(1)).is_ok();
    let _ = context.result_tx.send(cleared);
}

#[test]
fn wakeup_panic_logging_releases_callback_lock() {
    let graph = Arc::new(
        common::graph_from_yaml(
            r#"
executors:
  - { name: host, type: DelegatingExecutor }
nodes:
  - { name: pass, kernel: PassThrough, executor: host, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#,
        )
        .unwrap(),
    );
    graph.set_wakeup_callback(|| panic!("intentional wakeup panic"));

    let (result_tx, result_rx) = mpsc::channel();
    let mut context = LogContext {
        graph: graph.clone(),
        result_tx,
        started: AtomicBool::new(false),
        clear_thread: Mutex::new(None),
    };
    lmflow_set_log_callback(Some(log_callback), &mut context as *mut _ as *mut c_void);
    let _log_callback_guard = LogCallbackGuard;

    graph.start().unwrap();
    let input = graph.input("in").unwrap();
    let mut packet = lmflow::Packet::from_i64(1);
    packet.set_timestamp(Timestamp(0));
    let send_status = input.send(packet);
    let cleared = result_rx.recv_timeout(Duration::from_secs(3)).ok();

    lmflow_set_log_callback(None, std::ptr::null_mut());
    if let Some(clear_thread) = context.clear_thread.lock().unwrap().take() {
        clear_thread.join().unwrap();
    }

    graph.cancel();
    let _ = graph.wait_done_timeout(Duration::from_secs(2));

    assert!(send_status.is_ok(), "send failed: {send_status:?}");
    assert_eq!(
        cleared,
        Some(true),
        "host log callback ran while the wakeup callback mutex was held"
    );
}
