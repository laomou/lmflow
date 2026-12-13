use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use lmflow::ffi::lmflow_set_log_callback;

static TEST_LOCK: Mutex<()> = Mutex::new(());

struct CallbackState {
    calls: AtomicUsize,
    completed: AtomicUsize,
    block_first: AtomicBool,
    release: Barrier,
}

impl CallbackState {
    fn new(block_first: bool) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            block_first: AtomicBool::new(block_first),
            release: Barrier::new(2),
        }
    }
}

unsafe extern "C" fn blocking_sink(user: *mut c_void, _level: i32, _msg: *const c_char) {
    let state = unsafe { &*(user as *const CallbackState) };
    let call = state.calls.fetch_add(1, Ordering::SeqCst);
    if call == 0 && state.block_first.load(Ordering::SeqCst) {
        state.release.wait();
    }
    state.completed.fetch_add(1, Ordering::SeqCst);
}

unsafe extern "C" fn counting_sink(user: *mut c_void, _level: i32, _msg: *const c_char) {
    let state = unsafe { &*(user as *const CallbackState) };
    state.calls.fetch_add(1, Ordering::SeqCst);
    state.completed.fetch_add(1, Ordering::SeqCst);
}

fn wait_until(mut ready: impl FnMut() -> bool, what: &str) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if ready() {
            return true;
        }
        thread::sleep(Duration::from_millis(1));
    }
    eprintln!("timed out waiting for {what}");
    false
}

fn set_callback(
    cb: Option<unsafe extern "C" fn(*mut c_void, i32, *const c_char)>,
    user: *mut c_void,
) {
    lmflow_set_log_callback(cb, user);
}

#[test]
fn clear_waits_for_in_flight_dispatch() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let old = Arc::new(CallbackState::new(true));
    set_callback(Some(blocking_sink), Arc::as_ptr(&old) as *mut c_void);

    let logger = thread::spawn(move || {
        lmflow::runtime::log(lmflow::runtime::LOG_INFO, "blocked old callback");
    });
    let entered = wait_until(
        || old.calls.load(Ordering::SeqCst) == 1,
        "old callback entry",
    );
    assert_eq!(old.completed.load(Ordering::SeqCst), 0);

    let (done_tx, done_rx) = mpsc::channel();
    let setter = thread::spawn(move || {
        set_callback(None, std::ptr::null_mut());
        done_tx.send(()).expect("receiver dropped");
    });
    let cleared = wait_until(|| !lmflow::runtime::log_enabled(), "callback clear");
    let returned_while_blocked = !matches!(
        done_rx.recv_timeout(Duration::from_millis(200)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );

    old.release.wait();
    logger.join().expect("logger thread panicked");
    setter.join().expect("setter thread panicked");
    set_callback(None, std::ptr::null_mut());

    assert!(entered, "old callback did not start");
    assert!(cleared, "clear did not replace the sink");
    assert!(
        !returned_while_blocked,
        "clear returned while an old callback was still in flight"
    );
    assert_eq!(old.completed.load(Ordering::SeqCst), 1);
}

#[test]
fn replacement_installs_new_callback_before_old_dispatch_drains() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let old = Arc::new(CallbackState::new(true));
    let new = Arc::new(CallbackState::new(false));
    set_callback(Some(blocking_sink), Arc::as_ptr(&old) as *mut c_void);

    let logger = thread::spawn(|| {
        lmflow::runtime::log(lmflow::runtime::LOG_INFO, "blocked old callback");
    });
    let entered = wait_until(
        || old.calls.load(Ordering::SeqCst) == 1,
        "old callback entry",
    );

    let new_for_setter = Arc::clone(&new);
    let (done_tx, done_rx) = mpsc::channel();
    let setter = thread::spawn(move || {
        set_callback(
            Some(counting_sink),
            Arc::as_ptr(&new_for_setter) as *mut c_void,
        );
        done_tx.send(()).expect("receiver dropped");
    });
    let installed = wait_until(
        || {
            lmflow::runtime::log(lmflow::runtime::LOG_INFO, "probe new callback");
            new.calls.load(Ordering::SeqCst) > 0
        },
        "replacement callback installation",
    );
    let returned_while_blocked = !matches!(
        done_rx.recv_timeout(Duration::from_millis(200)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );

    old.release.wait();
    logger.join().expect("logger thread panicked");
    setter.join().expect("setter thread panicked");
    set_callback(None, std::ptr::null_mut());

    assert!(entered, "old callback did not start");
    assert!(installed, "replacement callback was not installed");
    assert!(
        !returned_while_blocked,
        "replacement returned while an old callback was still in flight"
    );
    assert!(old.completed.load(Ordering::SeqCst) >= 1);
    assert!(new.calls.load(Ordering::SeqCst) > 0);
}

struct ReentrantState {
    clear_returned: AtomicBool,
}

unsafe extern "C" fn reentrant_clear_sink(user: *mut c_void, _level: i32, _msg: *const c_char) {
    let state = unsafe { &*(user as *const ReentrantState) };
    set_callback(None, std::ptr::null_mut());
    state.clear_returned.store(true, Ordering::SeqCst);
}

struct NestedOuterState {
    inner: Arc<NestedInnerState>,
    installed: AtomicBool,
    allow_nested: Barrier,
}

struct NestedInnerState {
    other_thread: Mutex<Option<thread::ThreadId>>,
    other_entered: AtomicBool,
    release_other: Barrier,
    nested_done: mpsc::SyncSender<()>,
}

unsafe extern "C" fn nested_outer_sink(user: *mut c_void, _level: i32, _msg: *const c_char) {
    let state = unsafe { &*(user as *const NestedOuterState) };
    set_callback(
        Some(nested_inner_sink),
        Arc::as_ptr(&state.inner) as *mut c_void,
    );
    state.installed.store(true, Ordering::SeqCst);
    state.allow_nested.wait();
    lmflow::runtime::log(lmflow::runtime::LOG_INFO, "nested inner callback");
}

unsafe extern "C" fn nested_inner_sink(user: *mut c_void, _level: i32, _msg: *const c_char) {
    let state = unsafe { &*(user as *const NestedInnerState) };
    let is_other = state
        .other_thread
        .lock()
        .expect("other thread mutex poisoned")
        .map(|id| id == thread::current().id())
        .unwrap_or(false);
    if is_other {
        state.other_entered.store(true, Ordering::SeqCst);
        state.release_other.wait();
    } else {
        set_callback(None, std::ptr::null_mut());
        state.nested_done.send(()).expect("receiver dropped");
    }
}

#[test]
fn nested_clear_waits_for_other_dispatches_of_the_same_registration() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let (nested_done_tx, nested_done_rx) = mpsc::sync_channel(1);
    let inner = Arc::new(NestedInnerState {
        other_thread: Mutex::new(None),
        other_entered: AtomicBool::new(false),
        release_other: Barrier::new(2),
        nested_done: nested_done_tx,
    });
    let outer = Arc::new(NestedOuterState {
        inner: Arc::clone(&inner),
        installed: AtomicBool::new(false),
        allow_nested: Barrier::new(2),
    });
    set_callback(Some(nested_outer_sink), Arc::as_ptr(&outer) as *mut c_void);

    let (start_tx, start_rx) = mpsc::channel();
    let (id_tx, id_rx) = mpsc::channel();
    let other = thread::spawn(move || {
        id_tx
            .send(thread::current().id())
            .expect("id receiver dropped");
        start_rx.recv().expect("start sender dropped");
        lmflow::runtime::log(lmflow::runtime::LOG_INFO, "blocked inner callback");
    });
    let other_id = id_rx.recv().expect("other logger dropped");
    *inner
        .other_thread
        .lock()
        .expect("other thread mutex poisoned") = Some(other_id);
    let outer_logger = thread::spawn(move || {
        lmflow::runtime::log(lmflow::runtime::LOG_INFO, "outer callback");
    });

    let installed = wait_until(
        || outer.installed.load(Ordering::SeqCst),
        "inner installation",
    );
    start_tx.send(()).expect("other logger dropped");
    let other_entered = wait_until(
        || inner.other_entered.load(Ordering::SeqCst),
        "other inner entry",
    );
    outer.allow_nested.wait();
    let returned_while_blocked = matches!(
        nested_done_rx.recv_timeout(Duration::from_millis(200)),
        Ok(())
    );

    inner.release_other.wait();
    other.join().expect("other logger thread panicked");
    outer_logger.join().expect("outer logger thread panicked");
    set_callback(None, std::ptr::null_mut());

    assert!(installed, "inner callback was not installed");
    assert!(other_entered, "other inner callback did not start");
    assert!(
        !returned_while_blocked,
        "nested clear ignored another thread using the same registration"
    );
}

#[test]
fn callback_can_clear_its_own_registration_without_deadlocking() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let state = Arc::new(ReentrantState {
        clear_returned: AtomicBool::new(false),
    });
    set_callback(
        Some(reentrant_clear_sink),
        Arc::as_ptr(&state) as *mut c_void,
    );

    let (done_tx, done_rx) = mpsc::channel();
    let logger = thread::spawn(move || {
        lmflow::runtime::log(lmflow::runtime::LOG_INFO, "reentrant clear");
        done_tx.send(()).expect("receiver dropped");
    });
    let returned = matches!(done_rx.recv_timeout(Duration::from_secs(5)), Ok(()));
    if returned {
        logger.join().expect("logger thread panicked");
    }

    assert!(
        returned,
        "callback deadlocked while clearing its own registration"
    );
    assert!(
        state.clear_returned.load(Ordering::SeqCst),
        "reentrant clear did not return"
    );
}
