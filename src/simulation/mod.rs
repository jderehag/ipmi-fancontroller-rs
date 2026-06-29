//! Hardware-free closed-loop simulation harness.
//!
//! # Layout
//!
//! ```text
//! simulation/
//! ├── mod.rs        — this file; submodule declarations
//! ├── plant.rs      — ARX thermal plant, OLS/NNLS fitting, fan & power models
//! ├── transport.rs  — SimTransport (fake IPMI device) + sensor-map builder
//! ├── harness.rs    — SimLoop, run_closed_loop, result types, shared constants
//! ├── scenario.rs   — scenario runner, metrics, synthetic board, PI validation
//! ├── tests.rs      — all #[test] functions
//! └── data/
//!     ├── experiment.csv      — real hardware experiment data (OLS fitting)
//!     └── metrics_replay.csv  — 1 h idle replay (plant accuracy validation)
//! ```
//!
//! # Architecture
//!
//! ```text
//!   ┌─────────────────────────────────────────────────────────┐
//!   │  Test scenario                                          │
//!   │                                                         │
//!   │   load_trajectory(tick) ──→ cpu_load_frac               │
//!   │                                                         │
//!   │   harness::run_closed_loop / SimLoop::tick              │
//!   │          │                                              │
//!   │          ├─→ regulate::compute_pi_slew  (real code)     │
//!   │          ├─→ ThermalPlant::step         (sim plant)     │
//!   │          ├─→ reflex::Reflex::evaluate   (real code)     │
//!   │          └─→ identify::Estimator::update(real code)     │
//!   └─────────────────────────────────────────────────────────┘
//! ```
//!
//! Everything here is gated by `#[cfg(test)]` — nothing in this module
//! compiles into the release binary.

mod harness;
mod plant;
mod scenario;
mod tests;
mod transport;
