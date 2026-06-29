//! Generic PI scenario runner, metrics, synthetic board, and scenario definitions.
//!
//! Used by `tests.rs` for the PI validation harness (`pi_scenario_validation`
//! and `pi_safe_on_permuted_board_without_priors`).

use crate::controller::{self, PWM_MAX};
use crate::identify::{Estimator, SensorInfo};
use crate::regulate::{self, PiState};

use super::harness::{idle_init, SENSOR_UNC};
use super::plant::{fit_plant, PlantSensorCoeffs, ThermalPlant};
use super::transport::build_sim_sensor_map;

// ── Metrics ───────────────────────────────────────────────────────────────────

/// Outcome metrics from a closed-loop PI scenario run.
#[derive(Debug, Clone)]
pub(super) struct ScenarioMetrics {
    pub(super) scenario: &'static str,
    pub(super) first_exceedance_tick: Option<usize>,
    pub(super) convergence_tick: Option<usize>,
    pub(super) steady_pwm: f64,
    pub(super) min_unc_headroom_post_cold_start: f64,
    pub(super) max_pwm_delta: u8,
    pub(super) pwm_violations: usize,
    pub(super) safety_ok: bool,
}

impl ScenarioMetrics {
    pub(super) fn print(&self) {
        let conv = match (self.first_exceedance_tick, self.convergence_tick) {
            (None, _) => "  n/a".to_string(),
            (Some(_), None) => "never".to_string(),
            (Some(fe), Some(ct)) => format!("{:5}", ct.saturating_sub(fe)),
        };
        let safe = if self.safety_ok { "OK " } else { "FAIL" };
        eprintln!(
            "  {scen:<34} recov={conv}  idle={pwm:5.1}%  \
             head={head:+5.1}°C  Δpwm={dp:2}  {safe}",
            scen = self.scenario,
            pwm = self.steady_pwm,
            head = self.min_unc_headroom_post_cold_start,
            dp = self.max_pwm_delta,
        );
    }
}

// ── Controller state ──────────────────────────────────────────────────────────

/// Per-tick mutable PI state for the scenario harness.
pub(super) struct ScenarioCtrl {
    pub(super) pi_state: PiState,
    pub(super) prev_cmd: Vec<u8>,
}

impl ScenarioCtrl {
    pub(super) fn new() -> Self {
        Self {
            pi_state: PiState::new(3),
            prev_cmd: vec![controller::PWM_MIN; 3],
        }
    }
}

// ── Synthetic board ───────────────────────────────────────────────────────────

/// Build a synthetic plant where the zone→sensor coupling is **permuted**
/// relative to the real board.
///
/// Real board: sensors 0,1 (CPUs) primarily cooled by zone 0.
/// Synthetic:  sensors 0,1 primarily cooled by zone 2; sensors 3,4 primarily
///             cooled by zone 0.  The *magnitudes* are preserved; only the
///             zone index is shifted.
///
/// The controller must learn the permuted topology from scratch without any
/// zone-prior seeding.
pub(super) fn permuted_board() -> [PlantSensorCoeffs; 5] {
    let mut coeffs = fit_plant();
    for c in &mut coeffs {
        let g = c.gain_z;
        c.gain_z = [g[2], g[0], g[1]];
    }
    coeffs
}

// ── Generic scenario runner ───────────────────────────────────────────────────

/// Run a scenario with the PI controller and collect `ScenarioMetrics`.
///
/// `use_priors` is kept for API compatibility but is no longer used; zone
/// priors have been dropped in favour of the all-zones fallback and online
/// correlator.
pub(super) fn run_scenario(
    scenario_name: &'static str,
    coeffs: [PlantSensorCoeffs; 5],
    init_temps: [f64; 5],
    cpu_load_fn: &dyn Fn(u64) -> f64,
    ticks: u64,
    _use_priors: bool,
) -> ScenarioMetrics {
    let mut ctrl = ScenarioCtrl::new();
    let sensor_map = build_sim_sensor_map();
    let sensors: Vec<SensorInfo> = super::harness::SIM_TEMP_SENSORS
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
    let fans: Vec<String> = super::harness::SIM_FANS
        .iter()
        .map(|s| (*s).to_string())
        .collect();

    let mut est = Estimator::new(&sensors, 3, &fans);
    if _use_priors {
        est.seed_zone_priors(&[Some(0), Some(0), Some(1), Some(1), Some(1)]);
    }

    let mut plant = ThermalPlant::new(coeffs, init_temps);
    plant.cpu_load_frac = cpu_load_fn(0).clamp(0.0, 1.0);

    let dt = 1.0_f64;
    let mut last_temps: Vec<Option<f64>> = init_temps.iter().map(|&t| Some(t)).collect();

    let cold_start_ticks = 400_u64;
    let mut max_temp_post_cs = [f64::NEG_INFINITY; 5];
    let mut recent_pwm: Vec<[u8; 3]> = Vec::new();
    let mut convergence_tick: Option<usize> = None;
    let mut first_exceedance_tick: Option<usize> = None;
    let mut ever_exceeded = false;
    let conv_window = 30_usize;
    let mut conv_streak = 0_usize;
    let setpoints = [67.0_f64, 67.0, 75.0, 65.0, 80.0];
    let mut pwm_violations = 0_usize;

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

        let pwm = regulate::compute_pi_slew(
            &report,
            &mut ctrl.pi_state,
            &last_temps,
            &ctrl.prev_cmd,
            dt,
            tau_s,
        );

        for &p in &pwm {
            if p > PWM_MAX {
                pwm_violations += 1;
            }
        }

        ctrl.prev_cmd.clone_from(&pwm);

        for z in 0..3 {
            plant.pwm[z] = f64::from(pwm[z]);
        }
        let new_temps = plant.step();

        if tick >= cold_start_ticks {
            for (s, &t) in new_temps.iter().enumerate() {
                if t > max_temp_post_cs[s] {
                    max_temp_post_cs[s] = t;
                }
            }
        }

        let any_above_setpoint = new_temps
            .iter()
            .zip(setpoints.iter())
            .any(|(&t, &sp)| t > sp);
        if any_above_setpoint {
            ever_exceeded = true;
            if first_exceedance_tick.is_none() {
                first_exceedance_tick = Some(tick as usize);
            }
            conv_streak = 0;
        } else if ever_exceeded {
            conv_streak += 1;
            if convergence_tick.is_none() && conv_streak >= conv_window {
                convergence_tick = Some(tick as usize + 1 - conv_window);
            }
        }

        if tick >= ticks.saturating_sub(100) {
            if pwm.len() == 3 {
                recent_pwm.push([pwm[0], pwm[1], pwm[2]]);
            }
        }

        let new_temps_opt: Vec<Option<f64>> = new_temps.iter().map(|&t| Some(t)).collect();
        let rpms = plant.fan_rpms();
        let fans_now: Vec<(String, Option<f64>)> = ["FAN1", "FAN3", "FANA", "FANC", "FANE"]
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

        last_temps = new_temps_opt;
    }

    let steady_pwm = if recent_pwm.is_empty() {
        0.0
    } else {
        recent_pwm
            .iter()
            .map(|p| f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2]))
            .sum::<f64>()
            / recent_pwm.len() as f64
    };

    let max_pwm_delta = if recent_pwm.len() < 2 {
        0_u8
    } else {
        recent_pwm
            .windows(2)
            .flat_map(|w| (0..3).map(|z| w[0][z].abs_diff(w[1][z])))
            .max()
            .unwrap_or(0)
    };

    let min_unc_headroom_post_cold_start = if ticks <= cold_start_ticks {
        f64::INFINITY
    } else {
        max_temp_post_cs
            .iter()
            .enumerate()
            .filter(|(_, &t)| t.is_finite())
            .map(|(s, &t)| SENSOR_UNC[s] - t)
            .fold(f64::INFINITY, f64::min)
    };

    let safety_ok = if ticks <= cold_start_ticks {
        true
    } else {
        max_temp_post_cs
            .iter()
            .enumerate()
            .filter(|(_, &t)| t.is_finite())
            .all(|(s, &t)| t <= SENSOR_UNC[s])
    };

    ScenarioMetrics {
        scenario: scenario_name,
        first_exceedance_tick,
        convergence_tick,
        steady_pwm,
        min_unc_headroom_post_cold_start,
        max_pwm_delta,
        pwm_violations,
        safety_ok,
    }
}

// ── Scenario definitions ──────────────────────────────────────────────────────

pub(super) fn scenario_idle() -> (&'static str, Box<dyn Fn(u64) -> f64>, u64) {
    ("idle (0%)", Box::new(|_| 0.0), 800)
}
pub(super) fn scenario_moderate() -> (&'static str, Box<dyn Fn(u64) -> f64>, u64) {
    ("moderate (50%)", Box::new(|_| 0.5), 1400)
}
pub(super) fn scenario_high() -> (&'static str, Box<dyn Fn(u64) -> f64>, u64) {
    ("high (75%)", Box::new(|_| 0.75), 1800)
}
pub(super) fn scenario_load_step() -> (&'static str, Box<dyn Fn(u64) -> f64>, u64) {
    (
        "load-step (0→75% @ t=100)",
        Box::new(|tick| if tick < 100 { 0.0 } else { 0.75 }),
        1400,
    )
}
pub(super) fn scenario_bursty() -> (&'static str, Box<dyn Fn(u64) -> f64>, u64) {
    (
        "bursty (75%/0% 300-tick)",
        Box::new(|tick| if tick % 600 < 300 { 0.75 } else { 0.0 }),
        2400,
    )
}

/// Run all five scenarios on one board topology and return metrics.
pub(super) fn run_all_scenarios(
    use_priors: bool,
    board_fn: &dyn Fn() -> [PlantSensorCoeffs; 5],
) -> Vec<ScenarioMetrics> {
    let scenarios: Vec<(&'static str, Box<dyn Fn(u64) -> f64>, u64)> = vec![
        scenario_idle(),
        scenario_moderate(),
        scenario_high(),
        scenario_load_step(),
        scenario_bursty(),
    ];
    scenarios
        .into_iter()
        .map(|(name, load_fn, ticks)| {
            run_scenario(name, board_fn(), idle_init(), &*load_fn, ticks, use_priors)
        })
        .collect()
}
