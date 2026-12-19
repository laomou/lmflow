//! Instance/run lifecycle values shared by Graph, KernelRunner and the C ABI.

use crate::status::Error;

/// Immutable reason supplied to every end_run callback for one run.
///
/// The first claimed reason wins. In particular, cancellation arriving after a normal or error
/// termination cannot rewrite callbacks that already observed the earlier reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunTermination {
    Normal,
    Error(Error),
    Cancelled,
}

impl RunTermination {
    pub fn termination_kind(&self) -> i32 {
        match self {
            Self::Normal => crate::runtime::TERMINATION_NORMAL,
            Self::Error(_) => crate::runtime::TERMINATION_ERROR,
            Self::Cancelled => crate::runtime::TERMINATION_CANCELLED,
        }
    }

    pub fn error(&self) -> Option<&Error> {
        match self {
            Self::Error(error) => Some(error),
            _ => None,
        }
    }

    /// Callback text for the C ABI. A text supplied by a C caller is preserved
    /// verbatim instead of acquiring the Rust `Kernel` display prefix again.
    pub(crate) fn message(&self) -> Option<String> {
        self.error().map(|error| match error {
            Error::Kernel(message) => message.clone(),
            other => other.to_string(),
        })
    }
}

/// Lifecycle phase whose failure is retained in a CleanupReport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CleanupPhase {
    Initialize,
    BeginRun,
    EndRun,
    Shutdown,
    Destroy,
}

/// One cleanup failure. Cleanup failures never replace the primary run termination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CleanupFailure {
    pub phase: CleanupPhase,
    pub node: Option<String>,
    pub kernel: String,
    pub error: Error,
}

/// All cleanup failures observed for the current instance/run, in callback order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CleanupReport {
    pub failures: Vec<CleanupFailure>,
}

impl CleanupReport {
    pub fn record(&mut self, phase: CleanupPhase, node: Option<&str>, kernel: &str, error: Error) {
        self.failures.push(CleanupFailure {
            phase,
            node: node.map(str::to_owned),
            kernel: kernel.to_owned(),
            error,
        });
    }

    pub fn is_empty(&self) -> bool {
        self.failures.is_empty()
    }

    pub fn first_error(&self) -> Option<&Error> {
        self.failures.first().map(|failure| &failure.error)
    }

    /// Stable JSON representation used by the versioned C reporting API.
    pub fn to_json(&self) -> String {
        let failures: Vec<_> = self
            .failures
            .iter()
            .map(|failure| {
                serde_json::json!({
                    "phase": match failure.phase {
                        CleanupPhase::Initialize => "initialize",
                        CleanupPhase::BeginRun => "begin_run",
                        CleanupPhase::EndRun => "end_run",
                        CleanupPhase::Shutdown => "shutdown",
                        CleanupPhase::Destroy => "destroy",
                    },
                    "node": failure.node,
                    "kernel": failure.kernel,
                    "code": failure.error.code(),
                    "error": failure.error.to_string(),
                })
            })
            .collect();
        serde_json::json!({ "failures": failures }).to_string()
    }
}
