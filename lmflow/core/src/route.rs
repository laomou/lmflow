//! Built-in `type: route` runtime: immutable rule generations, stats, and packet routing.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::config::{RouteConfig, RouteMode};
use crate::context::Context;
use crate::status::{Error, Result};

struct RouteRuleStats {
    evaluated: AtomicU64,
    matched: AtomicU64,
    emitted: AtomicU64,
}

/// Immutable per-update generation of a `type: route` node's rules and per-rule stats.
///
/// Pinned per invocation on `Context::route_generation` so concurrent `max_in_flight > 1`
/// evaluations never race with live rule updates and always match their exact timestamp boundary.
pub(crate) struct RouteGeneration {
    pub(crate) config: RouteConfig,
    rules: Vec<RouteRuleStats>,
}

impl RouteGeneration {
    fn new(config: RouteConfig) -> Self {
        let rules = config
            .routes
            .iter()
            .map(|_| RouteRuleStats {
                evaluated: AtomicU64::new(0),
                matched: AtomicU64::new(0),
                emitted: AtomicU64::new(0),
            })
            .collect();
        Self { config, rules }
    }
}

pub(crate) struct RouteRuntime {
    current: RwLock<Arc<RouteGeneration>>,
    default_emitted: AtomicU64,
    unmatched: AtomicU64,
    dropped: AtomicU64,
    errors: AtomicU64,
    missing_metadata: AtomicU64,
    evaluation_errors: AtomicU64,
}

impl RouteRuntime {
    pub(crate) fn new(config: RouteConfig) -> Self {
        Self {
            current: RwLock::new(Arc::new(RouteGeneration::new(config))),
            default_emitted: AtomicU64::new(0),
            unmatched: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            missing_metadata: AtomicU64::new(0),
            evaluation_errors: AtomicU64::new(0),
        }
    }

    pub(crate) fn current(&self) -> Arc<RouteGeneration> {
        Arc::clone(
            &self
                .current
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }

    pub(crate) fn swap(&self, config: RouteConfig) -> Arc<RouteGeneration> {
        let next = Arc::new(RouteGeneration::new(config));
        let mut guard = self
            .current
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Arc::clone(&next);
        next
    }

    pub(crate) fn stats(&self) -> RouteStatsSnapshot {
        let gen = self.current();
        RouteStatsSnapshot {
            config: gen.config.clone(),
            rules: gen
                .rules
                .iter()
                .map(|stats| {
                    (
                        stats.evaluated.load(Ordering::Relaxed),
                        stats.matched.load(Ordering::Relaxed),
                        stats.emitted.load(Ordering::Relaxed),
                    )
                })
                .collect(),
            default_emitted: self.default_emitted.load(Ordering::Relaxed),
            unmatched: self.unmatched.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
            missing_metadata: self.missing_metadata.load(Ordering::Relaxed),
            evaluation_errors: self.evaluation_errors.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn reset_stats(&self) {
        let gen = self.current();
        for stats in &gen.rules {
            stats.evaluated.store(0, Ordering::Relaxed);
            stats.matched.store(0, Ordering::Relaxed);
            stats.emitted.store(0, Ordering::Relaxed);
        }
        self.default_emitted.store(0, Ordering::Relaxed);
        self.unmatched.store(0, Ordering::Relaxed);
        self.dropped.store(0, Ordering::Relaxed);
        self.errors.store(0, Ordering::Relaxed);
        self.missing_metadata.store(0, Ordering::Relaxed);
        self.evaluation_errors.store(0, Ordering::Relaxed);
    }

    pub(crate) fn process(&self, context: &mut Context) -> Result<()> {
        let gen = context
            .route_generation
            .clone()
            .unwrap_or_else(|| self.current());
        let packet = context.input(0).cloned().unwrap_or_default();
        let mut matched = false;
        let mut default_output = None;
        for (index, rule) in gen.config.routes.iter().enumerate() {
            if rule.default {
                default_output = Some(rule.to.as_str());
                continue;
            }
            gen.rules[index].evaluated.fetch_add(1, Ordering::Relaxed);
            let predicate = rule
                .when
                .as_ref()
                .ok_or_else(|| Error::InvalidArg("route rule missing condition".into()))?;
            self.missing_metadata.fetch_add(
                predicate.missing_metadata_count(packet.metadata()),
                Ordering::Relaxed,
            );
            let hit = match predicate.evaluate(packet.metadata(), packet.timestamp()) {
                Ok(hit) => hit,
                Err(error) => {
                    self.evaluation_errors.fetch_add(1, Ordering::Relaxed);
                    return Err(error);
                }
            };
            if hit {
                gen.rules[index].matched.fetch_add(1, Ordering::Relaxed);
                let out = context.out_ports.index_by_name(&rule.to).ok_or_else(|| {
                    Error::InvalidArg(format!("unknown route output `{}`", rule.to))
                })?;
                context.emit(out, packet.clone())?;
                gen.rules[index].emitted.fetch_add(1, Ordering::Relaxed);
                context.shared.counter_add(
                    &format!("route.{}.matched.{}", context.node_name, rule.to),
                    1,
                );
                context.shared.counter_add(
                    &format!("route.{}.emitted.{}", context.node_name, rule.to),
                    1,
                );
                matched = true;
                if gen.config.mode == RouteMode::First {
                    break;
                }
            }
        }
        if !matched {
            if let Some(port) = default_output {
                let out = context
                    .out_ports
                    .index_by_name(port)
                    .ok_or_else(|| Error::InvalidArg(format!("unknown default output `{port}`")))?;
                context.emit(out, packet)?;
                self.default_emitted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            self.unmatched.fetch_add(1, Ordering::Relaxed);
            match gen.config.unmatched.as_str() {
                "drop" => {
                    self.dropped.fetch_add(1, Ordering::Relaxed);
                    context
                        .shared
                        .counter_add(&format!("route.{}.dropped", context.node_name), 1);
                    Ok(())
                }
                "error" => {
                    self.errors.fetch_add(1, Ordering::Relaxed);
                    Err(Error::Kernel("route packet did not match any rule".into()))
                }
                port => {
                    let out = context.out_ports.index_by_name(port).ok_or_else(|| {
                        Error::InvalidArg(format!("unknown unmatched output `{port}`"))
                    })?;
                    context
                        .shared
                        .counter_add(&format!("route.{}.emitted.{}", context.node_name, port), 1);
                    context.emit(out, packet)?;
                    Ok(())
                }
            }
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RouteStatsSnapshot {
    pub config: RouteConfig,
    pub rules: Vec<(u64, u64, u64)>,
    pub default_emitted: u64,
    pub unmatched: u64,
    pub dropped: u64,
    pub errors: u64,
    pub missing_metadata: u64,
    pub evaluation_errors: u64,
}
