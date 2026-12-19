//! Run-scoped admission for host operations that can observe or mutate a run.
//!
//! A lease is acquired before checking run state and retained through queue
//! consumption, input commit, or a blocking wait. Reset/shutdown first close
//! admission and wake hosts, then wait for every old lease to leave before
//! changing queues, edges, subscriptions, or the run generation. Consequently a
//! generation check and its corresponding dequeue/commit are one atomic action
//! with respect to reset; a generation counter alone would not provide that.

use std::sync::{Condvar, Mutex};

use crate::status::{Error, Result};

use super::GraphInner;

#[derive(Default)]
struct AdmissionState {
    generation: u64,
    closing: bool,
    final_closed: bool,
    leases: usize,
}

#[derive(Default)]
pub(super) struct Admission {
    state: Mutex<AdmissionState>,
    changed: Condvar,
}

/// Ownership of one admitted host operation. Drop releases the lease and wakes
/// a reset/shutdown that is draining the previous generation.
pub(super) struct RunAdmission<'a> {
    graph: &'a GraphInner,
    generation: u64,
}

impl RunAdmission<'_> {
    pub(super) fn is_current(&self) -> bool {
        let state = self
            .graph
            .admission
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        !state.closing && state.generation == self.generation
    }
}

impl Drop for RunAdmission<'_> {
    fn drop(&mut self) {
        let mut state = self
            .graph
            .admission
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        state.leases -= 1;
        let drained = state.leases == 0;
        drop(state);
        if drained {
            self.graph.admission.changed.notify_all();
        }
    }
}

impl GraphInner {
    pub(super) fn admission(&self) -> Result<RunAdmission<'_>> {
        if crate::runtime::is_graph_callback(self.shared.graph_id()) {
            return Err(Error::State(
                "run admission cannot be acquired reentrantly from a kernel callback".into(),
            ));
        }
        let mut state = self
            .admission
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if state.closing {
            return Err(Error::Closed);
        }
        state.leases += 1;
        let generation = state.generation;
        drop(state);
        Ok(RunAdmission {
            graph: self,
            generation,
        })
    }

    pub(super) fn admission_closed(&self) -> bool {
        self.admission
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .closing
    }

    pub(super) fn admission_final_closed(&self) -> bool {
        self.admission
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .final_closed
    }

    /// Close the host gate and wait until all previously admitted operations
    /// have observed cancellation/closure and released their leases. The
    /// lifecycle write lock must be held so no second closer can interleave.
    pub(super) fn close_admission(&self) -> Result<()> {
        self.close_admission_mode(false)
    }

    /// Permanently close admission after graph shutdown/destruction. Published
    /// poller data may still be drained, but no operation can enter a new run.
    pub(super) fn close_admission_final(&self) -> Result<()> {
        self.close_admission_mode(true)
    }

    fn close_admission_mode(&self, final_closed: bool) -> Result<()> {
        if crate::runtime::is_graph_callback(self.shared.graph_id()) {
            return Err(Error::State(
                "cannot close graph admission from a kernel callback".into(),
            ));
        }
        {
            let mut state = self
                .admission
                .state
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            state.closing = true;
            state.final_closed |= final_closed;
        }
        // Wake both activity waiters and event-loop hosts. No lifecycle state is
        // changed until every old lease has left.
        self.notify_activity();
        self.request_wakeup();
        let mut state = self
            .admission
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        state = self
            .admission
            .changed
            .wait_while(state, |state| state.leases != 0)
            .unwrap_or_else(|error| error.into_inner());
        debug_assert_eq!(state.leases, 0);
        Ok(())
    }

    /// Reopen admission after reset. Advancing the generation makes every
    /// stale lease (including one improperly retained by a caller) invalid.
    pub(super) fn reopen_admission(&self, advance_generation: bool) {
        let mut state = self
            .admission
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        debug_assert_eq!(state.leases, 0);
        debug_assert!(!state.final_closed);
        if advance_generation {
            state.generation = state.generation.wrapping_add(1);
        }
        state.closing = false;
        drop(state);
        self.admission.changed.notify_all();
    }
}

#[cfg(test)]
#[path = "admission_tests.rs"]
mod tests;
