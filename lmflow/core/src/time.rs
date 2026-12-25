//! Monotonic clock abstraction for native and browser WASM targets.
//!
//! On `wasm32-unknown-unknown`, `std::time::Instant::now()` panics at runtime;
//! `web-time` backs `Instant` with `performance.now()` while native targets
//! use `std::time::Instant` directly with zero overhead.

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub(crate) use web_time::Instant;

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(crate) use std::time::Instant;
