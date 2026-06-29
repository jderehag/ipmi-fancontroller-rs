//! Closed-loop simulation harness: `SimLoop`, `run_closed_loop`, result types.
//!
//! `SimLoop` drives the simulation tick-by-tick through the same real
//! control/estimator/reflex path as the daemon's `poll_tick`.
//!
//! `run_closed_loop` is the batch variant used by most scenario tests —
//! it runs N ticks without inspection between ticks and returns a
//! `ClosedLoopResult` with per-tick records.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::controller;
use crate::identify::{Estimator, SensorInfo};
use crate::reflex::{Reflex, SensorLimit};
use crate::regulate::{self, PiState};
use crate::sensor::Snapshot;

use super::plant::{fit_plant, plant_power_w, PlantSensorCoeffs, ThermalPlant};
use super::transport::{build_sim_sensor_map, SimTransport};

// ── Shared constants (also used by tests.rs and scenario.rs) ─────────────────

/// Temperature sensor names for the fixed-5 simulation board (matches
/// `build_sim_sensor_map` and the original chassis profile).
pub(super) const SIM_TEMP_SENSORS: [&str; 5] = [
    "CPU1 Temp",
    "CPU2 Temp",
    "PCH Temp",
    "Peripheral Temp",
    "MB_10G Temp",
];

/// Fan tachometer names for the fixed-5 simulation board.
pub(super) const SIM_FANS: [&str; 5] = ["FAN1", "FAN3", "FANA", "FANC", "FANE"];

/// UNC thresholds matching `build_sim_sensor_map`.
pub(super) const SENSOR_UNC: [f64; 5] = [82.0, 82.0, 90.0, 80.0, 95.0];

/// Control setpoints (unc − 15°C, matching `regulate.rs:SETPOINT_MARGIN`).
pub(super) const SENSOR_SETPOINTS: [f64; 5] = [67.0, 67.0, 75.0, 65.0, 80.0];

/// Sensor names for assertion messages.
pub(super) const SENSOR_NAMES: [&str; 5] = ["CPU1", "CPU2", "PCH", "Peripheral", "MB_10G"];

/// Zone names for assertion messages.
pub(super) const ZONE_NAMES: [&str; 3] = ["z0(CPU)", "z1(periph)", "z2(rear)"];

/// Standard warm idle initial temperatures.
pub(super) fn idle_init() -> [f64; 5] {
    [50.0, 50.0, 45.0, 42.0, 52.0]
}

// ── Result types ──────────────────────────────────────────────────────────────

/// Per-tick record emitted by `run_closed_loop`.
pub(super) struct TickRecord {
    /// Sensor temps after this tick: [CPU1,CPU2,PCH,Periph,MB10G].
    pub(super) temps: [f64; 5],
    /// Zone PWM commanded this tick: [z0,z1,z2].
    pub(super) pwm: [u8; 3],
    /// Total system power this tick (W).
    pub(super) power_w: f64,
}

pub(super) struct ClosedLoopResult {
    pub(super) ticks: Vec<TickRecord>,
    pub(super) final_report: crate::identify::ModelReport,
}

impl ClosedLoopResult {
    /// Mean PWM of zone `z` over `range` of ticks.
    pub(super) fn mean_pwm(&self, z: usize, range: std::ops::Range<usize>) -> f64 {
        let v: Vec<f64> = self.ticks[range]
            .iter()
            .map(|t| f64::from(t.pwm[z]))
            .collect();
        v.iter().sum::<f64>() / v.len().max(1) as f64
    }

    /// Std-dev of PWM for zone `z` over `range`.
    pub(super) fn std_pwm(&self, z: usize, range: std::ops::Range<usize>) -> f64 {
        let mean = self.mean_pwm(z, range.clone());
        let var = self.ticks[range]
            .iter()
            .map(|t| (f64::from(t.pwm[z]) - mean).powi(2))
            .sum::<f64>()
            / self.ticks.len().max(1) as f64;
        var.sqrt()
    }

    /// First tick at which ALL sensor temps are ≤ their setpoints and stay
    /// there for at least `window` consecutive ticks.
    pub(super) fn convergence_tick(&self, window: usize) -> Option<usize> {
        let n = self.ticks.len();
        'outer: for start in 0..n {
            let end = start + window;
            if end > n {
                break;
            }
            for tick in &self.ticks[start..end] {
                if tick
                    .temps
                    .iter()
                    .zip(SENSOR_SETPOINTS.iter())
                    .any(|(&t, &sp)| t > sp)
                {
                    continue 'outer;
                }
            }
            return Some(start);
        }
        None
    }

    /// Total PWM energy over `range` (sum of all zone duties).
    pub(super) fn total_pwm_energy(&self, range: std::ops::Range<usize>) -> f64 {
        self.ticks[range]
            .iter()
            .flat_map(|t| t.pwm.iter())
            .map(|&v| f64::from(v))
            .sum()
    }
}

// ── Batch harness ─────────────────────────────────────────────────────────────

/// Run the closed loop for `ticks` steps.
///
/// `cpu_load_fn(tick)` returns CPU utilisation in `[0, 1]`.  The plant
/// temperature evolves from `cpu_load` and the fan PWM the controller
/// commands.  System power is a derived output passed to the estimator as a
/// load signal; it is never fed back into the temperature equations.
pub(super) fn run_closed_loop(
    coeffs: [PlantSensorCoeffs; 5],
    init_temps: [f64; 5],
    init_cpu_load: f64,
    cpu_load_fn: impl Fn(u64) -> f64,
    ticks: u64,
) -> ClosedLoopResult {
    let sensor_map = build_sim_sensor_map();
    let sensors: Vec<SensorInfo> = SIM_TEMP_SENSORS
        .iter()
        .zip(init_temps.iter())
        .map(|(name, &temp)| {
            let meta = sensor_map.get(*name);
            SensorInfo {
                name: (*name).to_string(),
                temp,
                upper_noncritical: meta.and_then(|m| m.upper_noncritical),
                upper_critical: meta.and_then(|m| m.upper_critical),
            }
        })
        .collect();
    let fans: Vec<String> = SIM_FANS.iter().map(|s| (*s).to_string()).collect();

    let mut est = Estimator::new(&sensors, 3, &fans);
    // Seed zone priors in simulation to provide a warm start; production uses
    // the all-zones fallback and learns online without a prior hint.
    est.seed_zone_priors(&[Some(0), Some(0), Some(1), Some(1), Some(1)]);

    let mut plant = ThermalPlant::new(coeffs, init_temps);
    plant.cpu_load_frac = init_cpu_load.clamp(0.0, 1.0);

    let mut prev_cmd = vec![controller::PWM_MIN; 3];
    let mut pi_state = PiState::new(3);
    let mut last_temps: Vec<Option<f64>> = init_temps.iter().map(|&t| Some(t)).collect();
    let dt = 1.0_f64;
    let mut tick_records: Vec<TickRecord> = Vec::with_capacity(ticks as usize);

    for tick in 0..ticks {
        plant.cpu_load_frac = cpu_load_fn(tick).clamp(0.0, 1.0);
        let power_this_tick = plant.power_w();

        let report = est.report();
        let tau_s = report
            .tau
            .iter()
            .filter_map(|t| *t)
            .fold(f64::INFINITY, f64::min)
            .max(5.0);

        let pwm =
            regulate::compute_pi_slew(&report, &mut pi_state, &last_temps, &prev_cmd, dt, tau_s);

        for z in 0..3 {
            plant.pwm[z] = f64::from(pwm[z]);
        }
        let new_temps = plant.step();

        let new_temps_opt: Vec<Option<f64>> = new_temps.iter().map(|&t| Some(t)).collect();
        let rpms = plant.fan_rpms();
        let fans_now: Vec<(String, Option<f64>)> = SIM_FANS
            .iter()
            .enumerate()
            .map(|(i, name)| ((*name).to_string(), Some(rpms[i])))
            .collect();

        let pwm_f64: Vec<f64> = pwm.iter().map(|&p| f64::from(p)).collect();
        est.update(
            &new_temps_opt,
            &pwm_f64,
            power_this_tick,
            &fans_now,
            dt,
            true,
        );

        tick_records.push(TickRecord {
            temps: new_temps,
            pwm: [pwm[0], pwm[1], pwm[2]],
            power_w: power_this_tick,
        });

        last_temps = new_temps_opt;
        prev_cmd = pwm;
    }

    ClosedLoopResult {
        ticks: tick_records,
        final_report: est.report(),
    }
}

// ── SimLoop ───────────────────────────────────────────────────────────────────

/// Drives the closed-loop simulation tick-by-tick.
///
/// Exposes the plant and transport for inspection between ticks via
/// [`SimLoop::tick`], [`SimLoop::snapshot`] and [`SimLoop::model_report`].
pub struct SimLoop {
    /// The simulated IPMI device (plant + transport).
    pub dev: SimTransport,
    /// Shared estimator (real `identify::Estimator`).
    pub estimator: Arc<Mutex<Estimator>>,
    /// Reflex (real threshold reflex).
    pub reflex: Reflex,
    /// Previous PWM command (for slew limiter).
    pub prev_cmd: Vec<u8>,
    /// Monotonic tick counter (for assertions).
    pub control_tick: u64,
    pi_state: PiState,
    last_tick: Instant,
    db_path: String,
    /// Zone count.
    pub zone_count: usize,
    snapshot: Arc<std::sync::RwLock<Snapshot>>,
    db_tx: crate::db::WriterTx,
}

impl SimLoop {
    /// Create a `SimLoop` with a fresh estimator and plant seeded at `init_temps`.
    pub fn new(init_temps: [f64; 5]) -> Self {
        let coeffs = fit_plant();
        let plant = ThermalPlant::new(coeffs, init_temps);
        let dev = SimTransport::new(plant);
        let zone_count = 3_usize;
        let sensor_map = build_sim_sensor_map();

        let reflex_limits: HashMap<String, SensorLimit> = sensor_map
            .iter()
            .filter_map(|(name, meta)| {
                meta.upper_noncritical.map(|unc| {
                    (
                        name.clone(),
                        SensorLimit {
                            upper_noncritical: Some(unc),
                            negative_hysteresis: meta.negative_hysteresis,
                        },
                    )
                })
            })
            .collect();

        let sensors: Vec<SensorInfo> = SIM_TEMP_SENSORS
            .iter()
            .zip(init_temps.iter())
            .map(|(name, &temp)| {
                let meta = sensor_map.get(*name);
                SensorInfo {
                    name: (*name).to_string(),
                    temp,
                    upper_noncritical: meta.and_then(|m| m.upper_noncritical),
                    upper_critical: meta.and_then(|m| m.upper_critical),
                }
            })
            .collect();
        let fans: Vec<String> = SIM_FANS.iter().map(|s| (*s).to_string()).collect();

        let mut est = Estimator::new(&sensors, zone_count, &fans);
        // Seed zone priors in simulation to provide a warm start; production uses
        // the all-zones fallback and learns online without a prior hint.
        est.seed_zone_priors(&[Some(0), Some(0), Some(1), Some(1), Some(1)]);

        let db_path = format!("/tmp/sim_test_{}.db", std::process::id());

        let initial_snap = Snapshot {
            temps: SIM_TEMP_SENSORS
                .iter()
                .enumerate()
                .map(|(i, name)| ((*name).to_string(), Some(init_temps[i])))
                .collect(),
            fans: vec![
                ("FAN1".to_string(), Some(7000.0)),
                ("FAN3".to_string(), Some(7000.0)),
                ("FANA".to_string(), Some(7000.0)),
                ("FANC".to_string(), Some(7000.0)),
                ("FANE".to_string(), Some(1200.0)),
            ],
            total_power_w: Some(plant_power_w(0.0, &[50.0; 3])),
            zone_pwm: vec![Some(50.0); zone_count],
            sampled_at: Instant::now(),
        };
        let snapshot = Arc::new(std::sync::RwLock::new(initial_snap));
        let sim_temp_names: Vec<String> =
            SIM_TEMP_SENSORS.iter().map(|s| (*s).to_string()).collect();
        let sim_fan_names: Vec<String> = SIM_FANS.iter().map(|s| (*s).to_string()).collect();
        let db_tx =
            crate::db::spawn_writer(&db_path, &sim_temp_names, &sim_fan_names, zone_count as u8)
                .unwrap_or_else(|_| {
                    let (tx, _rx) = std::sync::mpsc::sync_channel(1);
                    tx
                });

        SimLoop {
            dev,
            estimator: Arc::new(Mutex::new(est)),
            reflex: Reflex::new(reflex_limits),
            prev_cmd: vec![controller::PWM_MIN; zone_count],
            control_tick: 0,
            pi_state: PiState::new(zone_count),
            last_tick: Instant::now(),
            db_path,
            zone_count,
            snapshot,
            db_tx,
        }
    }

    /// Build a `Snapshot` from the current plant state.
    pub fn snapshot(&self) -> Snapshot {
        let temps = &self.dev.plant.temps;
        let rpms = self.dev.plant.fan_rpms();
        Snapshot {
            temps: SIM_TEMP_SENSORS
                .iter()
                .enumerate()
                .map(|(i, name)| ((*name).to_string(), Some(temps[i])))
                .collect(),
            fans: SIM_FANS
                .iter()
                .enumerate()
                .map(|(i, name)| ((*name).to_string(), Some(rpms[i])))
                .collect(),
            total_power_w: Some(self.dev.plant.power_w()),
            zone_pwm: self.dev.plant.pwm.iter().map(|&p| Some(p)).collect(),
            sampled_at: Instant::now(),
        }
    }

    /// Current model report from the estimator.
    pub fn model_report(&self) -> crate::identify::ModelReport {
        self.estimator
            .lock()
            .map(|e| e.report())
            .unwrap_or_else(|e| panic!("estimator lock poisoned: {e}"))
    }

    /// Advance the closed loop by one tick at the given CPU load fraction.
    ///
    /// Mirrors the per-tick sequence of the real `poll_tick` in `main.rs`:
    /// compute PWM via the PI regulator, apply it to the plant, step the
    /// thermal model, evaluate the threshold reflex, feed the estimator.
    pub fn tick(&mut self, cpu_load: f64) -> Snapshot {
        self.dev.plant.cpu_load_frac = cpu_load.clamp(0.0, 1.0);

        let dt = self.last_tick.elapsed().as_secs_f64().max(1e-3);
        self.last_tick = Instant::now();

        let report = self.model_report();
        let tau_s = report
            .tau
            .iter()
            .filter_map(|t| *t)
            .fold(f64::INFINITY, f64::min)
            .max(5.0);
        let last_temps: Vec<Option<f64>> = self.dev.plant.temps.iter().map(|&t| Some(t)).collect();

        self.control_tick = self.control_tick.wrapping_add(1);
        let pwm = regulate::compute_pi_slew(
            &report,
            &mut self.pi_state,
            &last_temps,
            &self.prev_cmd,
            dt,
            tau_s,
        );
        self.prev_cmd.clone_from(&pwm);

        for (z, &p) in pwm.iter().enumerate().take(self.zone_count) {
            self.dev.plant.pwm[z] = f64::from(p);
        }
        self.dev.plant.step();

        let snap = self.snapshot();

        self.reflex.evaluate(&snap.named_temps());
        let allow = !self.reflex.is_tripped();

        let pwm_f64: Vec<f64> = pwm.iter().map(|&p| f64::from(p)).collect();
        let temps_opt: Vec<Option<f64>> = self.dev.plant.temps.iter().map(|&t| Some(t)).collect();
        let rpms = self.dev.plant.fan_rpms();
        let fans_now: Vec<(String, Option<f64>)> = SIM_FANS
            .iter()
            .enumerate()
            .map(|(i, name)| ((*name).to_string(), Some(rpms[i])))
            .collect();
        if let Ok(mut est) = self.estimator.lock() {
            est.update(
                &temps_opt,
                &pwm_f64,
                self.dev.plant.power_w(),
                &fans_now,
                dt,
                allow,
            );
        }

        if let Ok(mut guard) = self.snapshot.write() {
            *guard = snap.clone();
        }
        let _ = self.db_tx.try_send(snap.clone());
        let _ = &self.db_path;

        snap
    }
}
