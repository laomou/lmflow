use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::time::Instant;

use crate::config::StatsLevel;

use super::platform::{pin_current_thread_to, set_current_thread_rt_priority};
use super::stats::{ExecutorStats, ExecutorStatsSnapshot};
use super::{ExecutorTarget, TaskId};

#[derive(Clone, Copy)]
enum Task {
    Run(TaskId),
    WakeSource(TaskId, u64),
    WakeBatch(TaskId, u64),
    AdvanceClose(TaskId),
}

struct QueuedTask {
    enqueued_at: Option<Instant>,
    task: Task,
}

struct DelayedTask {
    /// None means the remaining delay is beyond every representable Instant.
    deadline: Option<Instant>,
    /// Start of the current bounded deadline segment.
    started_at: Instant,
    /// Requested delay remaining at `started_at`. It is reduced by actual elapsed
    /// time whenever a bounded segment matures.
    remaining: Duration,
    enqueued_at: Option<Instant>,
    task: Task,
}

/// Split `delay` into a representable deadline segment and the remainder.
///
/// `Instant` has a platform-dependent finite horizon. Scheduling the remainder
/// as another bounded segment preserves the caller's not-before guarantee
/// instead of silently waking at the shortened segment deadline.
fn bounded_deadline(now: Instant, delay: Duration) -> Option<(Instant, Duration)> {
    if delay.is_zero() {
        return Some((now, Duration::ZERO));
    }
    let mut segment = delay;
    while !segment.is_zero() {
        if let Some(deadline) = now.checked_add(segment) {
            return (deadline > now).then_some((deadline, segment));
        }
        segment /= 2;
    }
    None
}

#[derive(Default)]
struct QueueState {
    ready: VecDeque<QueuedTask>,
    delayed: Vec<DelayedTask>,
}

struct Shared {
    queue: Mutex<QueueState>,
    cv: Condvar,
    stop: AtomicBool,
    stats: ExecutorStats,
}

impl Shared {
    fn promote_due(&self, queue: &mut QueueState, now: Instant) {
        while queue
            .delayed
            .first()
            .is_some_and(|delayed| delayed.deadline.is_some_and(|deadline| deadline <= now))
        {
            let mut delayed = queue.delayed.remove(0);
            delayed.remaining = delayed
                .remaining
                .saturating_sub(now.saturating_duration_since(delayed.started_at));
            if delayed.remaining.is_zero() {
                queue.ready.push_back(QueuedTask {
                    enqueued_at: delayed.enqueued_at,
                    task: delayed.task,
                });
                continue;
            }

            delayed.deadline =
                bounded_deadline(now, delayed.remaining).map(|(deadline, _)| deadline);
            delayed.started_at = now;
            let index =
                queue
                    .delayed
                    .partition_point(|queued| match (queued.deadline, delayed.deadline) {
                        (Some(existing), Some(new)) => existing <= new,
                        (Some(_), None) => true,
                        _ => false,
                    });
            queue.delayed.insert(index, delayed);
        }
    }

    /// 取一个任务;返回 `None` 表示「已关停且队列排空」。
    fn take(&self) -> Option<QueuedTask> {
        let mut queue = self.queue.lock().unwrap_or_else(|error| error.into_inner());
        loop {
            let now = Instant::now();
            self.promote_due(&mut queue, now);
            if let Some(task) = queue.ready.pop_front() {
                self.stats
                    .started(task.enqueued_at.map(|enqueued_at| enqueued_at.elapsed()));
                return Some(task);
            }
            if self.stop.load(Ordering::SeqCst) {
                return None;
            }
            if let Some(delayed) = queue.delayed.first() {
                if let Some(deadline) = delayed.deadline {
                    let timeout = deadline.saturating_duration_since(now);
                    let (next, _) = self
                        .cv
                        .wait_timeout(queue, timeout)
                        .unwrap_or_else(|error| error.into_inner());
                    queue = next;
                } else {
                    queue = self
                        .cv
                        .wait(queue)
                        .unwrap_or_else(|error| error.into_inner());
                }
            } else {
                queue = self
                    .cv
                    .wait(queue)
                    .unwrap_or_else(|error| error.into_inner());
            }
        }
    }
}

pub(crate) struct ThreadPool {
    name: String,
    num_threads: usize,
    affinity: Vec<usize>,
    priority: i32,
    shared: Arc<Shared>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl ThreadPool {
    pub(crate) fn new(
        name: &str,
        num_threads: usize,
        affinity: Vec<usize>,
        priority: i32,
        stats_level: StatsLevel,
    ) -> Self {
        Self {
            name: name.to_string(),
            num_threads: num_threads.max(1),
            affinity,
            priority,
            shared: Arc::new(Shared {
                queue: Mutex::new(QueueState::default()),
                cv: Condvar::new(),
                stop: AtomicBool::new(false),
                stats: ExecutorStats::new(stats_level),
            }),
            threads: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub(crate) fn affinity(&self) -> &[usize] {
        &self.affinity
    }

    pub(crate) fn priority(&self) -> i32 {
        self.priority
    }

    /// 拉起工作线程。任一线程创建失败都会停止并回收本次已经创建的线程，允许调用方回滚后重试。
    pub(crate) fn start_with_spawner<T, S>(
        &self,
        target: Weak<T>,
        spawner: &mut S,
    ) -> io::Result<()>
    where
        T: ExecutorTarget,
        S: FnMut(String, Box<dyn FnOnce() + Send + 'static>) -> io::Result<JoinHandle<()>>,
    {
        let mut handles = self
            .threads
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if !handles.is_empty() {
            return Ok(());
        }
        if self.shared.stop.load(Ordering::SeqCst) {
            return Err(io::Error::other("thread pool has been shut down"));
        }
        for index in 0..self.num_threads {
            let shared = self.shared.clone();
            let target = target.clone();
            let thread_name = format!("{}-{index}", self.name);
            let cpu = if self.affinity.is_empty() {
                None
            } else {
                Some(self.affinity[index % self.affinity.len()])
            };
            let priority = self.priority;
            let entry: Box<dyn FnOnce() + Send + 'static> = Box::new(move || {
                if let Some(cpu) = cpu {
                    pin_current_thread_to(cpu);
                }
                if priority > 0 {
                    set_current_thread_rt_priority(priority);
                }
                worker(shared, target);
            });
            let handle = match spawner(thread_name, entry) {
                Ok(handle) => handle,
                Err(error) => {
                    let error = io::Error::new(
                        error.kind(),
                        format!(
                            "failed to spawn worker {index} for executor {}: {error}",
                            self.name
                        ),
                    );
                    self.abort_start_locked(&mut handles);
                    return Err(error);
                }
            };
            handles.push(handle);
        }
        Ok(())
    }

    fn stop_and_join_locked(&self, handles: &mut Vec<JoinHandle<()>>, clear_queue: bool) {
        {
            let mut queue = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            self.shared.stop.store(true, Ordering::SeqCst);
            if clear_queue {
                let dropped = queue.ready.len() + queue.delayed.len();
                queue.ready.clear();
                queue.delayed.clear();
                self.shared.stats.dropped(dropped);
            }
        }
        self.shared.cv.notify_all();
        for handle in handles.drain(..) {
            let _ = handle.join();
        }
    }

    fn abort_start_locked(&self, handles: &mut Vec<JoinHandle<()>>) {
        self.stop_and_join_locked(handles, true);
        self.shared.stop.store(false, Ordering::SeqCst);
    }

    /// 回滚尚未进入 Running 的线程池，使其可以在下一次 start 时重新创建线程。
    pub(crate) fn abort_start(&self) {
        let mut handles = self
            .threads
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if !handles.is_empty() {
            self.abort_start_locked(&mut handles);
        }
    }

    #[cfg(test)]
    pub(crate) fn worker_count(&self) -> usize {
        self.threads
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .len()
    }

    /// 投递一个就绪节点。关停后返回 `false`。
    pub(crate) fn submit(&self, node: TaskId) -> bool {
        self.submit_task(Task::Run(node))
    }

    /// Queue a close-advancement check on a worker thread. Returns `false` after shutdown.
    pub(crate) fn submit_close(&self, node: TaskId) -> bool {
        self.submit_task(Task::AdvanceClose(node))
    }

    fn submit_task(&self, task: Task) -> bool {
        let mut queue = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if self.shared.stop.load(Ordering::SeqCst) {
            return false;
        }
        queue.ready.push_back(QueuedTask {
            enqueued_at: self.shared.stats.full().then(Instant::now),
            task,
        });
        self.shared.stats.enqueued();
        drop(queue);
        self.shared.cv.notify_one();
        true
    }

    /// Queue a source wake only if `accept` still approves it.
    ///
    /// The predicate runs while holding the same queue lock used by
    /// `clear_delayed`, so a caller can publish a cancellation flag before
    /// clearing delayed work without racing a later submission past that clear.
    /// It must not block or call back into this executor.
    pub(crate) fn submit_source_wake_if(
        &self,
        node: TaskId,
        generation: u64,
        delay: Duration,
        accept: impl FnOnce() -> bool,
    ) -> bool {
        self.submit_delayed_wake_if(Task::WakeSource(node, generation), delay, accept)
    }

    pub(crate) fn submit_batch_wake_if(
        &self,
        node: TaskId,
        generation: u64,
        delay: Duration,
        accept: impl FnOnce() -> bool,
    ) -> bool {
        self.submit_delayed_wake_if(Task::WakeBatch(node, generation), delay, accept)
    }

    fn submit_delayed_wake_if(
        &self,
        task: Task,
        delay: Duration,
        accept: impl FnOnce() -> bool,
    ) -> bool {
        let mut queue = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if self.shared.stop.load(Ordering::SeqCst) || !accept() {
            return false;
        }
        if delay.is_zero() {
            queue.ready.push_back(QueuedTask {
                enqueued_at: self.shared.stats.full().then(Instant::now),
                task,
            });
            self.shared.stats.enqueued();
        } else {
            let now = Instant::now();
            let deadline = bounded_deadline(now, delay).map(|(deadline, _)| deadline);
            let index =
                queue
                    .delayed
                    .partition_point(|delayed| match (delayed.deadline, deadline) {
                        (Some(existing), Some(new)) => existing <= new,
                        (Some(_), None) => true,
                        _ => false,
                    });
            let enqueued_at = self.shared.stats.full().then_some(now);
            queue.delayed.insert(
                index,
                DelayedTask {
                    deadline,
                    started_at: now,
                    remaining: delay,
                    enqueued_at,
                    task,
                },
            );
            self.shared.stats.enqueued();
        }
        drop(queue);
        self.shared.cv.notify_one();
        true
    }

    /// Remove any still-delayed batch wake for `node` at or before `max_generation`.
    pub(crate) fn cancel_batch_wake(&self, node: TaskId, max_generation: u64) {
        let mut queue = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let before = queue.delayed.len();
        queue.delayed.retain(|delayed| {
            !matches!(
                delayed.task,
                Task::WakeBatch(id, generation) if id == node && generation <= max_generation
            )
        });
        let removed = before - queue.delayed.len();
        if removed > 0 {
            self.shared.stats.dropped(removed);
            if let Some(oldest) = queue
                .ready
                .iter()
                .filter_map(|task| task.enqueued_at)
                .chain(queue.delayed.iter().filter_map(|task| task.enqueued_at))
                .min()
            {
                self.shared.stats.reset_queued_since(oldest);
            }
            drop(queue);
            self.shared.cv.notify_all();
        }
    }

    pub(crate) fn pending(&self) -> usize {
        self.shared.stats.queued()
    }

    pub(crate) fn clear_delayed(&self) {
        let mut queue = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let count = queue.delayed.len();
        queue.delayed.clear();
        self.shared.stats.dropped(count);
        if let Some(oldest) = queue.ready.iter().filter_map(|task| task.enqueued_at).min() {
            self.shared.stats.reset_queued_since(oldest);
        }
        drop(queue);
        self.shared.cv.notify_all();
    }

    pub(crate) fn stats(&self) -> ExecutorStatsSnapshot {
        self.shared.stats.snapshot()
    }

    pub(crate) fn has_pending_work(&self) -> bool {
        let queue = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        !queue.ready.is_empty() || !queue.delayed.is_empty() || self.shared.stats.has_running()
    }

    pub(crate) fn queued_nodes(&self) -> Vec<TaskId> {
        self.shared
            .queue
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .ready
            .iter()
            .filter_map(|task| match task.task {
                Task::Run(node) => Some(node),
                Task::WakeSource(_, _) | Task::WakeBatch(_, _) | Task::AdvanceClose(_) => None,
            })
            .collect()
    }

    pub(crate) fn reset_stats(&self) {
        self.shared.stats.reset();
    }

    /// 关停并 join。幂等。
    pub(crate) fn shutdown(&self) {
        let mut handles = self
            .threads
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        self.stop_and_join_locked(&mut handles, false);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker<T: ExecutorTarget>(shared: Arc<Shared>, target: Weak<T>) {
    while let Some(task) = shared.take() {
        let Some(target) = target.upgrade() else {
            break;
        };
        let started = shared.stats.full().then(Instant::now);
        match task.task {
            Task::Run(node) => target.run_task(node),
            Task::WakeSource(node, generation) => target.wake_source(node, generation),
            Task::WakeBatch(node, generation) => target.wake_batch(node, generation),
            Task::AdvanceClose(node) => target.advance_close(node),
        }
        shared
            .stats
            .completed(started.map(|started| started.elapsed()));
        target.task_completed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[derive(Default)]
    struct RecordingTarget {
        ran: Mutex<Vec<TaskId>>,
        woke: Mutex<Vec<(TaskId, u64)>>,
        closed: Mutex<Vec<TaskId>>,
        completed: AtomicUsize,
    }

    impl ExecutorTarget for RecordingTarget {
        fn run_task(&self, task_id: TaskId) {
            self.ran.lock().unwrap().push(task_id);
        }

        fn wake_source(&self, task_id: TaskId, generation: u64) {
            self.woke.lock().unwrap().push((task_id, generation));
        }

        fn wake_batch(&self, _task_id: TaskId, _generation: u64) {}

        fn advance_close(&self, task_id: TaskId) {
            self.closed.lock().unwrap().push(task_id);
        }

        fn task_completed(&self) {
            self.completed.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn zero_threads_becomes_one() {
        let pool = ThreadPool::new("test", 0, vec![], 0, StatsLevel::Full);
        assert_eq!(pool.num_threads(), 1);
    }

    #[test]
    fn submit_before_start_is_queued() {
        let pool = ThreadPool::new("test", 2, vec![], 0, StatsLevel::Full);
        assert!(pool.submit(1));
        assert_eq!(pool.pending(), 1);
    }

    #[test]
    fn delayed_tasks_are_counted_until_cleared() {
        let pool = ThreadPool::new("test", 1, vec![], 0, StatsLevel::Full);
        assert!(pool.submit_source_wake_if(7, 1, Duration::from_secs(60), || true));

        let stats = pool.stats();
        assert_eq!(pool.pending(), 1);
        assert_eq!(stats.queued, 1);
        assert_eq!(stats.peak_queued, 1);

        pool.clear_delayed();
        assert_eq!(pool.pending(), 0);
        assert_eq!(pool.stats().queued, 0);
    }

    #[test]
    fn rejected_source_wake_does_not_enter_either_queue() {
        let pool = ThreadPool::new("test", 1, vec![], 0, StatsLevel::Full);
        assert!(!pool.submit_source_wake_if(7, 1, Duration::ZERO, || false));
        assert!(!pool.submit_source_wake_if(7, 1, Duration::from_secs(60), || false));
        assert!(!pool.has_pending_work());
        assert_eq!(pool.pending(), 0);
        assert_eq!(pool.stats().queued, 0);
    }

    #[test]
    fn clearing_delayed_tasks_keeps_ready_task_accounting() {
        let pool = ThreadPool::new("test", 1, vec![], 0, StatsLevel::Full);
        assert!(pool.submit(1));
        assert!(pool.submit_source_wake_if(7, 1, Duration::from_secs(60), || true));

        pool.clear_delayed();

        assert_eq!(pool.pending(), 1);
        assert_eq!(pool.stats().queued, 1);
    }

    #[test]
    fn executes_tasks_and_rolls_back_partial_spawn_without_graph() {
        let target = Arc::new(RecordingTarget::default());
        let pool = ThreadPool::new("unit", 2, vec![], 0, StatsLevel::Full);
        let mut attempts = 0usize;
        let err = pool
            .start_with_spawner(Arc::downgrade(&target), &mut |name, entry| {
                attempts += 1;
                if attempts == 2 {
                    return Err(io::Error::other("synthetic spawn failure"));
                }
                std::thread::Builder::new().name(name).spawn(entry)
            })
            .unwrap_err();
        assert!(err.to_string().contains("synthetic spawn failure"));
        assert_eq!(pool.worker_count(), 0);

        pool.start_with_spawner(Arc::downgrade(&target), &mut |name, entry| {
            std::thread::Builder::new().name(name).spawn(entry)
        })
        .unwrap();
        assert_eq!(pool.worker_count(), 2);
        assert!(pool.submit(3));
        assert!(pool.submit_source_wake_if(9, 4, Duration::ZERO, || true));
        pool.shutdown();

        assert_eq!(*target.ran.lock().unwrap(), vec![3]);
        assert_eq!(*target.woke.lock().unwrap(), vec![(9, 4)]);
        assert_eq!(target.completed.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn submit_close_executes_on_worker() {
        #[derive(Default)]
        struct CloseTarget {
            closed: Mutex<Vec<TaskId>>,
            completed: AtomicUsize,
        }
        impl ExecutorTarget for CloseTarget {
            fn run_task(&self, _id: TaskId) {}
            fn advance_close(&self, id: TaskId) {
                self.closed.lock().unwrap().push(id);
            }
            fn wake_source(&self, _id: TaskId, _generation: u64) {}
            fn wake_batch(&self, _id: TaskId, _generation: u64) {}
            fn task_completed(&self) {
                self.completed.fetch_add(1, Ordering::SeqCst);
            }
        }

        let target = Arc::new(CloseTarget::default());
        let pool = ThreadPool::new("close-unit", 1, vec![], 0, StatsLevel::Full);
        pool.start_with_spawner(Arc::downgrade(&target), &mut |name, entry| {
            std::thread::Builder::new().name(name).spawn(entry)
        })
        .unwrap();
        assert!(pool.submit_close(42));
        pool.shutdown();

        assert_eq!(*target.closed.lock().unwrap(), vec![42]);
        assert_eq!(target.completed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn promoting_delayed_tasks_does_not_increment_queued_twice() {
        let stats = ExecutorStats::new(StatsLevel::Full);
        let shared = Shared {
            queue: Mutex::new(QueueState::default()),
            cv: Condvar::new(),
            stop: AtomicBool::new(false),
            stats,
        };
        let now = Instant::now();
        let mut queue = QueueState::default();
        queue.delayed.push(DelayedTask {
            deadline: Some(now),
            started_at: now,
            remaining: Duration::ZERO,
            enqueued_at: Some(now),
            task: Task::WakeSource(7, 1),
        });
        shared.stats.enqueued();

        shared.promote_due(&mut queue, now);

        assert_eq!(shared.stats.queued(), 1);
        assert_eq!(queue.ready.len(), 1);
        assert_eq!(queue.ready[0].enqueued_at, Some(now));
    }

    #[test]
    fn unrepresentable_source_delay_is_split_without_shortening() {
        let now = Instant::now();
        let delay = Duration::MAX;
        assert!(now.checked_add(delay).is_none());

        let (deadline, segment) = bounded_deadline(now, delay).expect("bounded deadline");

        assert!(deadline > now);
        assert!(segment < delay);
        assert_eq!(delay - segment, delay.saturating_sub(segment));
        assert!(segment > Duration::ZERO);
    }

    #[test]
    fn submitted_unrepresentable_delay_is_not_shortened_across_segments() {
        let pool = ThreadPool::new("test", 1, vec![], 0, StatsLevel::Full);
        let delay = Duration::MAX;
        assert!(pool.submit_source_wake_if(7, 1, delay, || true));

        let mut queue = pool.shared.queue.lock().unwrap();
        assert_eq!(queue.delayed.len(), 1);
        assert_eq!(queue.delayed[0].remaining, delay);

        let first_started_at = queue.delayed[0].started_at;
        let first_deadline = queue.delayed[0].deadline.expect("first bounded deadline");
        let first_segment = first_deadline.saturating_duration_since(first_started_at);
        assert!(first_segment > Duration::ZERO);
        assert!(first_segment < delay);

        pool.shared.promote_due(&mut queue, first_deadline);

        assert!(queue.ready.is_empty());
        assert_eq!(queue.delayed.len(), 1);
        assert_eq!(queue.delayed[0].remaining, delay - first_segment);
        assert_eq!(queue.delayed[0].started_at, first_deadline);
        let second_deadline = queue.delayed[0].deadline.expect("second bounded deadline");
        assert!(second_deadline > first_deadline);
        let second_segment = second_deadline.saturating_duration_since(first_deadline);

        pool.shared.promote_due(&mut queue, second_deadline);

        assert!(queue.ready.is_empty());
        assert_eq!(queue.delayed.len(), 1);
        assert_eq!(
            queue.delayed[0].remaining,
            delay - first_segment - second_segment
        );
        assert_eq!(pool.shared.stats.queued(), 1);
    }

    #[test]
    fn delay_beyond_instant_horizon_parks_without_busy_looping() {
        let mut now = Instant::now();
        let mut steps = 0;
        while let Some((deadline, _)) = bounded_deadline(now, Duration::MAX) {
            assert!(deadline > now);
            now = deadline;
            steps += 1;
            assert!(steps < 128, "failed to reach the instant horizon");
        }
        assert!(bounded_deadline(now, Duration::MAX).is_none());

        let stats = ExecutorStats::new(StatsLevel::Full);
        let shared = Shared {
            queue: Mutex::new(QueueState::default()),
            cv: Condvar::new(),
            stop: AtomicBool::new(false),
            stats,
        };
        let mut queue = QueueState::default();
        queue.delayed.push(DelayedTask {
            deadline: Some(now),
            started_at: now - Duration::from_secs(1),
            remaining: Duration::MAX,
            enqueued_at: Some(now - Duration::from_secs(1)),
            task: Task::WakeSource(7, 1),
        });
        shared.stats.enqueued();

        shared.promote_due(&mut queue, now);

        assert!(queue.ready.is_empty());
        assert_eq!(queue.delayed.len(), 1);
        assert_eq!(queue.delayed[0].deadline, None);
        assert_eq!(
            queue.delayed[0].remaining,
            Duration::MAX - Duration::from_secs(1)
        );
        assert_eq!(shared.stats.queued(), 1);
    }

    #[test]
    fn overdue_segmented_source_delay_is_rearmed_until_fully_elapsed() {
        let stats = ExecutorStats::new(StatsLevel::Full);
        let shared = Shared {
            queue: Mutex::new(QueueState::default()),
            cv: Condvar::new(),
            stop: AtomicBool::new(false),
            stats,
        };
        let now = Instant::now();
        let mut queue = QueueState::default();
        queue.delayed.push(DelayedTask {
            deadline: Some(now),
            started_at: now - Duration::from_millis(10),
            remaining: Duration::from_secs(60),
            enqueued_at: Some(now - Duration::from_millis(10)),
            task: Task::WakeSource(7, 1),
        });
        shared.stats.enqueued();

        shared.promote_due(&mut queue, now);

        assert!(queue.ready.is_empty());
        assert_eq!(queue.delayed.len(), 1);
        assert!(queue.delayed[0].deadline.expect("rearmed deadline") > now);
        assert!(queue.delayed[0].remaining < Duration::from_secs(60));
        assert!(queue.delayed[0].remaining > Duration::from_secs(59));
        assert_eq!(shared.stats.queued(), 1);

        queue.delayed[0].deadline = Some(now);
        queue.delayed[0].started_at = now - Duration::from_secs(61);
        shared.promote_due(&mut queue, now);

        assert_eq!(queue.ready.len(), 1);
        assert!(queue.delayed.is_empty());
        assert_eq!(shared.stats.queued(), 1);
    }

    #[test]
    fn submit_after_shutdown_is_rejected() {
        let pool = ThreadPool::new("test", 1, vec![], 0, StatsLevel::Full);
        pool.shutdown();
        assert!(!pool.submit(1));
    }

    #[test]
    fn shutdown_is_idempotent_and_joins() {
        let pool = ThreadPool::new("test", 3, vec![], 0, StatsLevel::Full);
        pool.shutdown();
        pool.shutdown();
    }
}
