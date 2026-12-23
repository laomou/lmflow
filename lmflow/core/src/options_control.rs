//! Zero-downtime runtime control plane: option update parsing, RFC 7396 merge
//! patch semantics, and per-node deterministic scheduling state.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use crate::config::RouteConfig;
use crate::context::Options;
use crate::status::{Error, Result};
use crate::timestamp::Timestamp;

/// How a live options update payload is combined with the node's active options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum OptionsUpdateMode {
    /// RFC 7396 JSON Merge Patch: object keys merge recursively, `null` removes keys,
    /// non-object values replace.
    MergePatch = 0,
    /// Replace the entire options object with the supplied JSON object.
    Replace = 1,
}

impl OptionsUpdateMode {
    pub fn from_u32(raw: u32) -> Result<Self> {
        match raw {
            0 => Ok(Self::MergePatch),
            1 => Ok(Self::Replace),
            other => Err(Error::InvalidArg(format!(
                "unknown options update mode {other}; expected LMFLOW_OPTIONS_MERGE_PATCH (0) or LMFLOW_OPTIONS_REPLACE (1)"
            ))),
        }
    }
}

/// Convert a strict RFC 8259 JSON value into `serde_yaml::Value` while preserving
/// integer/float/bool/string/null distinctions.
fn json_to_yaml(value: serde_json::Value) -> serde_yaml::Value {
    match value {
        serde_json::Value::Null => serde_yaml::Value::Null,
        serde_json::Value::Bool(b) => serde_yaml::Value::Bool(b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                serde_yaml::Value::Number(serde_yaml::Number::from(i))
            } else if let Some(u) = n.as_u64() {
                serde_yaml::Value::Number(serde_yaml::Number::from(u))
            } else if let Some(f) = n.as_f64() {
                serde_yaml::Value::Number(serde_yaml::Number::from(f))
            } else {
                serde_yaml::Value::Null
            }
        }
        serde_json::Value::String(s) => serde_yaml::Value::String(s),
        serde_json::Value::Array(items) => {
            serde_yaml::Value::Sequence(items.into_iter().map(json_to_yaml).collect())
        }
        serde_json::Value::Object(entries) => {
            let mut map = serde_yaml::Mapping::new();
            for (k, v) in entries {
                map.insert(serde_yaml::Value::String(k), json_to_yaml(v));
            }
            serde_yaml::Value::Mapping(map)
        }
    }
}

/// Parse UTF-8 JSON requiring a top-level JSON object (`{...}`).
pub(crate) fn parse_options_object_json(json: &str) -> Result<serde_yaml::Value> {
    let parsed: serde_json::Value = serde_json::from_str(json)
        .map_err(|error| Error::InvalidArg(format!("invalid options JSON: {error}")))?;
    if !parsed.is_object() {
        return Err(Error::InvalidArg(
            "options JSON must be a JSON object ({...})".into(),
        ));
    }
    Ok(json_to_yaml(parsed))
}

/// Apply an RFC 7396 JSON Merge Patch to a YAML value tree.
fn merge_patch_yaml(base: &serde_yaml::Value, patch: &serde_yaml::Value) -> serde_yaml::Value {
    let Some(patch_map) = patch.as_mapping() else {
        return patch.clone();
    };
    let mut target = match base.as_mapping() {
        Some(base_map) => base_map.clone(),
        None => serde_yaml::Mapping::new(),
    };
    for (k, v) in patch_map {
        if v.is_null() {
            target.remove(k);
        } else if v.is_mapping() {
            let existing = target.get(k).unwrap_or(&serde_yaml::Value::Null);
            let merged = merge_patch_yaml(existing, v);
            target.insert(k.clone(), merged);
        } else {
            target.insert(k.clone(), v.clone());
        }
    }
    serde_yaml::Value::Mapping(target)
}

/// Combine `base` with `patch` according to `mode`.
pub(crate) fn apply_options_update(
    base: &serde_yaml::Value,
    patch: &serde_yaml::Value,
    mode: OptionsUpdateMode,
) -> serde_yaml::Value {
    match mode {
        OptionsUpdateMode::MergePatch => merge_patch_yaml(base, patch),
        OptionsUpdateMode::Replace => patch.clone(),
    }
}

/// Normalize an initial node options value so `Null` behaves like an empty mapping `{}`.
pub(crate) fn normalize_options_root(raw: serde_yaml::Value) -> serde_yaml::Value {
    if raw.is_null() {
        serde_yaml::Value::Mapping(serde_yaml::Mapping::new())
    } else {
        raw
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PendingOptionUpdate {
    pub target_version: u64,
    pub mode: OptionsUpdateMode,
    pub patch: serde_yaml::Value,
    pub effective_ts: Option<Timestamp>,
    /// Populated only for `type: route` nodes (pre-validated synchronously on enqueue).
    pub route_config: Option<RouteConfig>,
}

/// Detailed runtime control-plane status snapshot for a node or block stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeOptionsStatus {
    pub json: String,
    pub version: u64,
    pub pending_updates: usize,
    pub applied_updates: u64,
    pub rejected_updates: u64,
    pub last_rejected_version: Option<u64>,
    pub last_rejection_error: Option<String>,
}

/// Per-node (or per-block-stage) runtime options control state.
///
/// Guarded by the owning node's `sched` mutex (no extra lock level introduced).
#[derive(Debug)]
pub(crate) struct NodeOptionsState {
    pub active_raw: serde_yaml::Value,
    pub active: Arc<Options>,
    pub active_version: u64,
    pub next_version: u64,
    pub last_claimed_ts: Option<Timestamp>,
    pub hook_active: bool,
    pub pending_immediate: VecDeque<PendingOptionUpdate>,
    pub pending_scheduled: BTreeMap<Timestamp, Vec<PendingOptionUpdate>>,
    pub applied_updates: u64,
    pub rejected_updates: u64,
    pub last_rejection: Option<(u64, String)>,
}

impl NodeOptionsState {
    pub(crate) fn new(raw: serde_yaml::Value, active: Arc<Options>) -> Self {
        Self {
            active_raw: normalize_options_root(raw),
            active,
            active_version: 0,
            next_version: 1,
            last_claimed_ts: None,
            hook_active: false,
            pending_immediate: VecDeque::new(),
            pending_scheduled: BTreeMap::new(),
            applied_updates: 0,
            rejected_updates: 0,
            last_rejection: None,
        }
    }

    pub(crate) fn pending_count(&self) -> usize {
        self.pending_immediate.len() + self.pending_scheduled.values().map(Vec::len).sum::<usize>()
    }

    pub(crate) fn status(&self) -> NodeOptionsStatus {
        let (last_rejected_version, last_rejection_error) = match &self.last_rejection {
            Some((ver, err)) => (Some(*ver), Some(err.clone())),
            None => (None, None),
        };
        NodeOptionsStatus {
            json: self.active.json().to_string(),
            version: self.active_version,
            pending_updates: self.pending_count(),
            applied_updates: self.applied_updates,
            rejected_updates: self.rejected_updates,
            last_rejected_version,
            last_rejection_error,
        }
    }

    #[inline]
    pub(crate) fn has_due_updates(&self, inv_ts: Timestamp) -> bool {
        !self.pending_immediate.is_empty()
            || self
                .pending_scheduled
                .first_key_value()
                .is_some_and(|(&ts, _)| ts <= inv_ts)
    }

    pub(crate) fn has_pending_immediate(&self) -> bool {
        !self.pending_immediate.is_empty()
    }

    /// Record a claimed invocation timestamp (monotonically tracks the highest claimed ts).
    #[inline]
    pub(crate) fn note_claimed_ts(&mut self, inv_ts: Timestamp) {
        self.last_claimed_ts = Some(self.last_claimed_ts.map_or(inv_ts, |prev| prev.max(inv_ts)));
    }

    /// Validate timestamp monotonicity and enqueue a non-route update.
    pub(crate) fn enqueue_regular(
        &mut self,
        node_name: &str,
        patch: serde_yaml::Value,
        mode: OptionsUpdateMode,
        effective_ts: Option<Timestamp>,
    ) -> Result<u64> {
        self.validate_effective_ts(node_name, effective_ts)?;
        let version = self.next_version;
        self.next_version = self.next_version.saturating_add(1);
        let update = PendingOptionUpdate {
            target_version: version,
            mode,
            patch,
            effective_ts,
            route_config: None,
        };
        self.push_update(update);
        Ok(version)
    }

    /// Apply immediately while no run is active (e.g., before first `start()`).
    pub(crate) fn apply_uninitialized(
        &mut self,
        patch: serde_yaml::Value,
        mode: OptionsUpdateMode,
    ) -> (u64, Arc<Options>) {
        let version = self.next_version;
        self.next_version = self.next_version.saturating_add(1);
        let next_raw = apply_options_update(&self.active_raw, &patch, mode);
        let next_opts = Arc::new(Options::new(next_raw.clone()));
        self.active_raw = next_raw;
        self.active = next_opts.clone();
        self.active_version = version;
        self.applied_updates = self.applied_updates.saturating_add(1);
        self.last_rejection = None;
        (version, next_opts)
    }

    /// Validate a live update for a `type: route` node against the entire pending timeline
    /// so every immediate and timestamp-scheduled cutover produces a valid `RouteConfig`.
    pub(crate) fn enqueue_route<F>(
        &mut self,
        node_name: &str,
        patch: serde_yaml::Value,
        mode: OptionsUpdateMode,
        effective_ts: Option<Timestamp>,
        validate_yaml: F,
    ) -> Result<u64>
    where
        F: Fn(&serde_yaml::Value) -> Result<RouteConfig>,
    {
        self.validate_effective_ts(node_name, effective_ts)?;
        let version = self.next_version;
        let candidate = PendingOptionUpdate {
            target_version: version,
            mode,
            patch,
            effective_ts,
            route_config: None,
        };

        // Simulate the complete pending timeline (immediate FIFO, then scheduled by ascending ts)
        // to ensure every resulting RouteConfig is valid before mutating any state.
        let mut sim_immediate: Vec<PendingOptionUpdate> =
            self.pending_immediate.iter().cloned().collect();
        let mut sim_scheduled: BTreeMap<Timestamp, Vec<PendingOptionUpdate>> =
            self.pending_scheduled.clone();
        match effective_ts {
            None => sim_immediate.push(candidate),
            Some(ts) => sim_scheduled.entry(ts).or_default().push(candidate),
        }

        let mut running_raw = self.active_raw.clone();
        for item in &mut sim_immediate {
            running_raw = apply_options_update(&running_raw, &item.patch, item.mode);
            item.route_config = Some(validate_yaml(&running_raw)?);
        }
        for bucket in sim_scheduled.values_mut() {
            for item in bucket {
                running_raw = apply_options_update(&running_raw, &item.patch, item.mode);
                item.route_config = Some(validate_yaml(&running_raw)?);
            }
        }

        self.next_version = self.next_version.saturating_add(1);
        self.pending_immediate = sim_immediate.into();
        self.pending_scheduled = sim_scheduled;
        Ok(version)
    }

    /// Drain all updates due at or before `inv_ts` in deterministic activation order:
    /// immediate updates (FIFO) first, followed by scheduled updates with `ts <= inv_ts`
    /// in ascending `(ts, target_version)` order.
    pub(crate) fn drain_due(&mut self, inv_ts: Timestamp) -> Vec<PendingOptionUpdate> {
        let mut due = Vec::new();
        while let Some(item) = self.pending_immediate.pop_front() {
            due.push(item);
        }
        while let Some((&ts, _)) = self.pending_scheduled.first_key_value() {
            if ts > inv_ts {
                break;
            }
            if let Some((_, mut items)) = self.pending_scheduled.pop_first() {
                due.append(&mut items);
            }
        }
        self.ensure_monotonic_versions(&mut due);
        due
    }

    /// Drain only immediate updates (used during `start()` before `BeginRun` on an
    /// already-initialized node after `reset()`).
    pub(crate) fn drain_immediate(&mut self) -> Vec<PendingOptionUpdate> {
        let mut due: Vec<PendingOptionUpdate> = self.pending_immediate.drain(..).collect();
        self.ensure_monotonic_versions(&mut due);
        due
    }

    /// Re-prepend unrun drained updates (e.g. when an invocation skips a bad input under
    /// `on_error: skip`) so they run ahead of newer updates on the next valid invocation.
    pub(crate) fn requeue_front(&mut self, updates: Vec<PendingOptionUpdate>) {
        for upd in updates.into_iter().rev() {
            self.pending_immediate.push_front(upd);
        }
    }

    /// Ensure activated revisions are strictly monotonically increasing even when an
    /// immediate or earlier-timestamp update activates ahead of a previously enqueued
    /// future-timestamp update.
    fn ensure_monotonic_versions(&mut self, due: &mut [PendingOptionUpdate]) {
        let mut floor = self.active_version;
        for upd in due {
            if upd.target_version <= floor {
                upd.target_version = self.next_version;
                self.next_version = self.next_version.saturating_add(1);
            }
            floor = upd.target_version;
        }
    }

    /// Apply due updates directly (when there is no `on_options_updated` hook).
    /// Returns the last pre-validated `RouteConfig` if this is a route node.
    pub(crate) fn apply_due_without_hook(
        &mut self,
        due: Vec<PendingOptionUpdate>,
    ) -> (usize, Option<RouteConfig>) {
        let count = due.len();
        let mut last_route = None;
        for upd in due {
            self.active_raw = apply_options_update(&self.active_raw, &upd.patch, upd.mode);
            self.active_version = upd.target_version;
            if upd.route_config.is_some() {
                last_route = upd.route_config;
            }
        }
        if count > 0 {
            self.active = Arc::new(Options::new(self.active_raw.clone()));
            self.applied_updates = self.applied_updates.saturating_add(count as u64);
            self.last_rejection = None;
        }
        (count, last_route)
    }

    /// Reset per-run scheduling fields while preserving committed options & revision.
    pub(crate) fn reset_for_new_run(&mut self) {
        self.last_claimed_ts = None;
        self.hook_active = false;
        self.pending_immediate.clear();
        self.pending_scheduled.clear();
        self.applied_updates = 0;
        self.rejected_updates = 0;
        self.last_rejection = None;
    }

    fn validate_effective_ts(
        &self,
        node_name: &str,
        effective_ts: Option<Timestamp>,
    ) -> Result<()> {
        if let Some(ts) = effective_ts {
            if !ts.is_allowed_in_stream() {
                return Err(Error::InvalidArg(format!(
                    "node `{node_name}`: effective_ts {ts} is not a legal stream timestamp"
                )));
            }
            if let Some(claimed) = self.last_claimed_ts {
                if ts <= claimed {
                    return Err(Error::State(format!(
                        "node `{node_name}`: effective_ts {ts} is not after already-claimed timestamp {claimed}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn push_update(&mut self, update: PendingOptionUpdate) {
        match update.effective_ts {
            None => self.pending_immediate.push_back(update),
            Some(ts) => self.pending_scheduled.entry(ts).or_default().push(update),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc7396_merge_patch_merges_nested_and_removes_nulls() {
        let base = parse_options_object_json(
            r#"{"threshold": 0.5, "roi": {"x": 10, "y": 20, "w": 100}, "tags": ["a", "b"], "drop_me": true}"#,
        )
        .unwrap();
        let patch = parse_options_object_json(
            r#"{"threshold": 0.75, "roi": {"x": 30, "y": null}, "tags": ["c"], "drop_me": null}"#,
        )
        .unwrap();
        let merged = apply_options_update(&base, &patch, OptionsUpdateMode::MergePatch);
        let opts = Options::new(merged);
        assert_eq!(opts.f64("threshold"), Some(0.75));
        assert_eq!(opts.i64("roi.x"), Some(30));
        assert!(!opts.has("roi.y"));
        assert_eq!(opts.i64("roi.w"), Some(100));
        assert_eq!(opts.count("tags"), 1);
        assert!(!opts.has("drop_me"));
    }

    #[test]
    fn replace_mode_replaces_entire_object() {
        let base = parse_options_object_json(r#"{"a": 1, "b": 2}"#).unwrap();
        let patch = parse_options_object_json(r#"{"c": 3}"#).unwrap();
        let replaced = apply_options_update(&base, &patch, OptionsUpdateMode::Replace);
        let opts = Options::new(replaced);
        assert!(!opts.has("a"));
        assert!(!opts.has("b"));
        assert_eq!(opts.i64("c"), Some(3));
    }

    #[test]
    fn non_object_json_rejected() {
        for bad in ["[]", "42", "\"hi\"", "null", "true", "{invalid"] {
            assert!(
                parse_options_object_json(bad).is_err(),
                "expected error for {bad}"
            );
        }
    }
}
