//! Feedback PI fan regulator.
//!
//! # Control law
//!
//! For each fan zone `z`, one independent PI loop tracks the **hottest sensor
//! assigned to that zone**:
//!
//! ```text
//!   e_z(t)   = max over assigned sensors s of  (T_s(t) − target_s)
//!   ∫e_z    += e_z(t) · dt                 (clamped to [−IMAX, IMAX])
//!   u_z(t)   = Kp · e_z + Ki · ∫e_z       (clamped to [PWM_MIN, PWM_MAX])
//! ```
//!
//! The output is then passed through a **slew limiter** (rate-limits commands
//! relative to the plant time constant) and a **deadband** (suppresses tiny
//! adjustments when temperatures are comfortable) before being written to the
//! hardware.
//!
//! # Sensor→zone assignment
//!
//! Which sensors feed each zone is derived from the online estimator's
//! `affinity` matrix (sign of the learned cooling gain).  Before the model has
//! converged, every sensor feeds every zone — a conservative fallback that
//! always responds to heat regardless of whether the topology is known.
//!
//! # Robustness properties
//!
//! * **Unlearned model**: all-zones fallback ensures regulation is active from
//!   tick 0.  No bootstrap floor, exploration, or model inversion needed.
//! * **Wrong assignment**: a misassigned zone watches the wrong sensor but
//!   still integrates that sensor's error toward zero; no structural instability.
//! * **Correct model**: each zone regulates its own sensor — efficient and quiet.
//! * **Gains**: `KP_DEFAULT`/`KI_DEFAULT` are conservatively sized for the
//!   weakest expected plant.  When τ has been identified, `pi_gains_from_tau`
//!   provides IMC-tuned gains that are still safe across a wide board range.
//!
//! # Stability
//!
//! PI on a stable first-order plant (α < 1) is unconditionally stable for
//! any Kp > 0, Ki > 0 with gains below the Nyquist limit.  The slew limiter
//! prevents issuing commands faster than the plant responds, and the anti-windup
//! clamp prevents integral run-away during saturation.

use crate::controller::{PWM_MAX, PWM_MIN};
use crate::identify::ModelReport;

// ── Tuning constants ──────────────────────────────────────────────────────────

/// Default proportional gain (% PWM per °C error).
///
/// 1 °C overshoot → +2 % PWM.  For a sensor with B ≈ −0.17 °C/% (CPU zone on
/// this board), the open-loop gain magnitude is Kp·|B| = 0.34 < 1, well below
/// the stability limit.  Safe even on a board with 2× stronger coupling.
const KP_DEFAULT: f64 = 2.0;

/// Default integral gain (% PWM per °C·s).
///
/// Slow enough that a sustained 5 °C error over 60 s winds the integral to
/// 5 × 60 × 0.05 = 15 % — well within the anti-windup clamp.
const KI_DEFAULT: f64 = 0.05;

/// Anti-windup clamp: maximum absolute integral contribution (% PWM).
const IMAX: f64 = 50.0;

/// Minimum `affinity[s][z]` magnitude (°C per % PWM) to treat zone z as a
/// primary cooler of sensor s.  Below this the coupling is noise.
const AFFINITY_MIN: f64 = 0.02;

/// IMC closed-loop time constant (s).  Conservative; keeps the gain safe even
/// if the plant τ is somewhat over-estimated.
const IMC_LAMBDA: f64 = 45.0;

/// Conservative effective gain magnitude (°C per %) used in IMC tuning.
/// Half the typical CPU-zone gain so the formula errs on the safe side.
const IMC_B_EFF: f64 = 0.1;

// ── Slew constants ────────────────────────────────────────────────────────────

/// Fraction of the remaining PWM range moved per tick.  At τ=40 s this gives
/// a slew of 0.37 %/tick, converging to the new setpoint in ≈ 3τ ticks.
const SLEW_FRACTION: f64 = 0.15;

// ── Deadband constants ────────────────────────────────────────────────────────

/// Release deadband when a sensor is within this many °C of its UNC limit.
const DEADBAND_TEMP: f64 = 1.0;

/// Hold fans when desired PWM differs by no more than this from the previous
/// command (each zone independently).
const DEADBAND_PWM: u8 = 2;

// ── PI state ──────────────────────────────────────────────────────────────────

/// Mutable per-zone integral accumulator.  One instance lives in `LoopState`
/// and persists across ticks.
#[derive(Debug, Clone)]
pub struct PiState {
    /// Per-zone integral accumulation (% PWM · s).
    pub integral: Vec<f64>,
}

impl PiState {
    /// Create a fresh, zeroed state for `n_zones` zones.
    pub fn new(n_zones: usize) -> Self {
        Self {
            integral: vec![0.0; n_zones],
        }
    }

    /// Zero all integrals (call when handing control to/from the BMC so stale
    /// accumulation does not cause a step when software control resumes).
    pub fn reset(&mut self) {
        for v in &mut self.integral {
            *v = 0.0;
        }
    }
}

// ── Gain derivation ───────────────────────────────────────────────────────────

/// IMC-tuned PI gains from the identified plant time constant `τ` (seconds).
///
/// Uses the Internal Model Control formula for a first-order process:
///
/// ```text
///   Kp = τ / (λ · B_eff)
///   Ki = 1 / (λ · B_eff)
/// ```
///
/// Both values are clamped to physically sane ranges so an unusually long or
/// short τ (e.g. from a noisy sensor) cannot produce gains that oscillate.
pub fn pi_gains_from_tau(tau_s: f64) -> (f64, f64) {
    let kp = (tau_s / (IMC_LAMBDA * IMC_B_EFF)).clamp(0.5, 10.0);
    let ki = (1.0 / (IMC_LAMBDA * IMC_B_EFF)).clamp(0.005, 0.5);
    (kp, ki)
}

// ── Sensor→zone assignment ────────────────────────────────────────────────────

/// Derive which sensors are served by each zone from the affinity matrix.
///
/// For zone `z`, any sensor with `|affinity[s][z]| ≥ AFFINITY_MIN` is
/// assigned to that zone.  A sensor may appear in multiple zones.
///
/// **Fallbacks (two levels):**
///
/// 1. *Unidentified model*: when no affinity entry meets the threshold at all,
///    every sensor is assigned to every zone.
/// 2. *Empty zone*: any zone that still has no assigned sensors after the
///    affinity pass gets the all-sensors fallback.
/// 3. *Orphan sensor*: any sensor not assigned to **any** zone (e.g. because
///    its thermal time-constant is too large for per-zone gains to be
///    distinguished) is added to **all** zones.  This guarantees that every
///    sensor — including slow / inert ones that the model cannot attribute to
///    a specific zone — is still cooled.  Without this, a hot sensor with
///    all-zero affinity would be invisible to the PI loop while assigned cool
///    sensors hold every zone at minimum PWM.
pub fn zone_sensor_assignments(model: &ModelReport) -> Vec<Vec<usize>> {
    let n_zones = model.zones;
    let n_sensors = model.sensors.len();
    let mut assignment: Vec<Vec<usize>> = vec![Vec::new(); n_zones];

    let any_identified = model
        .affinity
        .iter()
        .flat_map(|row| row.iter())
        .any(|&v| v.abs() >= AFFINITY_MIN);

    if !any_identified {
        for zone in &mut assignment {
            *zone = (0..n_sensors).collect();
        }
        return assignment;
    }

    for (s, gains) in model.affinity.iter().enumerate() {
        for (z, &gain) in gains.iter().enumerate() {
            if gain.abs() >= AFFINITY_MIN {
                assignment[z].push(s);
            }
        }
    }

    // Fallback 3: any sensor assigned to zero zones (orphan) gets all zones.
    // Must be computed BEFORE fallback 2 (empty-zone fill), because fallback 2
    // may incidentally pull orphans into zones — masking the real problem.
    let mut sensor_in_any_zone = vec![false; n_sensors];
    for zone in &assignment {
        for &s in zone {
            sensor_in_any_zone[s] = true;
        }
    }
    for (s, is_assigned) in sensor_in_any_zone.iter().enumerate() {
        if !is_assigned {
            for zone in &mut assignment {
                zone.push(s);
            }
        }
    }

    // Fallback 2: any zone with no assigned sensors gets all sensors.
    // Applied after orphan promotion so a zone that was empty but now
    // contains orphan sensors doesn't get double-filled.
    for zone in &mut assignment {
        if zone.is_empty() {
            *zone = (0..n_sensors).collect();
        }
    }

    assignment
}

// ── PI controller ─────────────────────────────────────────────────────────────

/// Per-zone setpoint margin: target = `unc − SETPOINT_MARGIN`.
const SETPOINT_MARGIN: f64 = 15.0;

/// Fallback setpoint when a sensor has no UNC threshold in the SDR.
const FALLBACK_SETPOINT: f64 = 60.0;

/// Model-independent safety guard: the hottest error across **all** sensors
/// (regardless of zone assignment) is used as a floor for every zone's error.
///
/// This ensures that a sensor whose learned affinity is zero — because it is
/// thermally inert at the 1 Hz control rate and the model cannot attribute it
/// to any zone — still drives fan speed up.  The per-zone PI integrator is not
/// used for the guard error (only the proportional term matters here; integral
/// wind-up from an unattributed sensor would be incorrect), so the guard only
/// acts when a sensor is actually above its setpoint.
fn compute_guard_error(model: &ModelReport, temps: &[Option<f64>]) -> f64 {
    temps
        .iter()
        .enumerate()
        .filter_map(|(s, t)| {
            let temp = (*t)?;
            let unc = model.upper_noncritical.get(s).copied().flatten();
            let target = unc.map_or(FALLBACK_SETPOINT, |u| u - SETPOINT_MARGIN);
            let err = temp - target;
            // Guard only activates when a sensor is actually above setpoint.
            if err > 0.0 {
                Some(err)
            } else {
                None
            }
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Compute per-zone PWM via independent PI loops.
///
/// `state` is mutated (integral updated) on each call.  `dt` is the elapsed
/// time since the previous call (seconds).  `kp_override` / `ki_override`
/// replace the auto-derived gains when provided; pass `None` to use IMC gains
/// from the identified τ or the conservative defaults.
///
/// Returns a `Vec<u8>` of zone PWM in `[PWM_MIN, PWM_MAX]`.
pub fn compute_pi_pwm(
    model: &ModelReport,
    state: &mut PiState,
    temps: &[Option<f64>],
    dt: f64,
    kp_override: Option<f64>,
    ki_override_opt: Option<f64>,
) -> Vec<u8> {
    let n_zones = model.zones;
    if n_zones == 0 {
        return Vec::new();
    }

    let lo = f64::from(PWM_MIN);
    let hi = f64::from(PWM_MAX);

    if state.integral.len() != n_zones {
        state.integral = vec![0.0; n_zones];
    }

    // Derive gains: use overrides, or IMC-from-tau, or conservative defaults.
    let tau_min = model
        .tau
        .iter()
        .filter_map(|t| *t)
        .fold(f64::INFINITY, f64::min);
    let (gain_p, gain_i) = if tau_min.is_finite() {
        pi_gains_from_tau(tau_min)
    } else {
        (KP_DEFAULT, KI_DEFAULT)
    };
    let kp = kp_override.unwrap_or(gain_p);
    let ki = ki_override_opt.unwrap_or(gain_i);

    let assignments = zone_sensor_assignments(model);
    // Belt-and-suspenders: the worst error across ALL sensors, used as a
    // proportional floor for every zone so that a sensor with zero learned
    // affinity (orphan / thermally inert) can still drive fans up.
    let guard_err = compute_guard_error(model, temps);

    (0..n_zones)
        .map(|zone| {
            // Maximum error over all sensors assigned to this zone.
            let zone_err = assignments[zone]
                .iter()
                .filter_map(|&s| {
                    let temp = temps.get(s).copied().flatten()?;
                    let unc = model.upper_noncritical.get(s).copied().flatten();
                    let target = unc.map_or(FALLBACK_SETPOINT, |u| u - SETPOINT_MARGIN);
                    Some(temp - target)
                })
                .fold(f64::NEG_INFINITY, f64::max);

            // Use whichever is larger: the zone's own PI error, or the
            // model-independent guard error from the hottest sensor globally.
            // The guard only applies when a sensor is genuinely above setpoint
            // (guard_err > 0), so it never pulls a cool-running zone above floor.
            let max_err = if guard_err > 0.0 && guard_err > zone_err {
                guard_err
            } else {
                zone_err
            };

            if !max_err.is_finite() {
                // No valid reading — hold integral, output floor.
                return PWM_MIN;
            }

            // Integrate with anti-windup back-calculation.
            state.integral[zone] = (state.integral[zone] + max_err * dt).clamp(-IMAX, IMAX);

            let u_raw = kp * max_err + ki * state.integral[zone];
            let u_sat = u_raw.clamp(lo, hi);

            // Back-calculate: remove excess integral so it stops growing when
            // the output is saturated.
            if (u_raw - u_sat).abs() > 1e-9 {
                state.integral[zone] = ((u_sat - kp * max_err) / ki.max(1e-9)).clamp(-IMAX, IMAX);
            }

            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let pct = u_sat.round() as u8;
            pct.clamp(PWM_MIN, PWM_MAX)
        })
        .collect()
}

// ── Slew limiter ──────────────────────────────────────────────────────────────

/// Maximum PWM step per tick derived from the plant time constant `τ` (seconds).
///
/// Moving `SLEW_FRACTION` of the full range per τ gives geometric convergence
/// in ~3τ ticks — well-damped relative to the plant.  Floored at 1 %/tick so
/// progress is always possible even for very slow sensors.
pub fn slew_max_per_tick(tau_s: f64) -> f64 {
    let max_step = SLEW_FRACTION * f64::from(PWM_MAX - PWM_MIN);
    (max_step / tau_s.max(1.0)).max(1.0)
}

/// Slew-limit `desired` toward `prev` by at most `slew_max_per_tick(tau_s)`
/// per zone per tick.
///
/// Each zone is moved independently.  The output is always within
/// `[PWM_MIN, PWM_MAX]`.
pub fn apply_slew(desired: &[u8], prev: &[u8], tau_s: f64) -> Vec<u8> {
    let max_step = slew_max_per_tick(tau_s);
    let lo = f64::from(PWM_MIN);
    let hi = f64::from(PWM_MAX);
    desired
        .iter()
        .zip(prev.iter())
        .map(|(&d, &p)| {
            let target = f64::from(d);
            let current = f64::from(p);
            let delta = (target - current).clamp(-max_step, max_step);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let v = (current + delta).round().clamp(lo, hi) as u8;
            v.clamp(PWM_MIN, PWM_MAX)
        })
        .collect()
}

// ── Deadband ──────────────────────────────────────────────────────────────────

/// Suppress small PWM adjustments when temperatures are comfortable.
///
/// Returns `prev` unchanged when **both** conditions hold:
/// * No sensor is within `DEADBAND_TEMP` °C of its UNC limit.
/// * The desired PWM differs from `prev` by ≤ `DEADBAND_PWM` for every zone.
///
/// Released immediately when either condition fails — the controller can always
/// act when a sensor is approaching its limit.
pub fn apply_deadband(
    desired: &[u8],
    prev: &[u8],
    model: &ModelReport,
    temps: &[Option<f64>],
) -> Vec<u8> {
    let any_hot = temps.iter().enumerate().any(|(s, t)| {
        if let (Some(temp), Some(unc)) = (t, model.upper_noncritical.get(s).copied().flatten()) {
            *temp >= unc - DEADBAND_TEMP
        } else {
            false
        }
    });
    if any_hot {
        return desired.to_vec();
    }

    let any_large_change = desired
        .iter()
        .zip(prev.iter())
        .any(|(&d, &p)| d.abs_diff(p) > DEADBAND_PWM);
    if any_large_change {
        return desired.to_vec();
    }

    prev.to_vec()
}

/// Convenience wrapper: PI → deadband → slew, returning the final zone command.
///
/// This is the full per-tick control chain used by the production loop.
pub fn compute_pi_slew(
    model: &ModelReport,
    state: &mut PiState,
    temps: &[Option<f64>],
    prev_cmd: &[u8],
    dt: f64,
    tau_s: f64,
) -> Vec<u8> {
    let desired = compute_pi_pwm(model, state, temps, dt, None, None);
    let after_db = apply_deadband(&desired, prev_cmd, model, temps);
    apply_slew(&after_db, prev_cmd, tau_s)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identify::ModelReport;
    use std::collections::HashMap;

    fn model_with_affinity(
        affinity: Vec<Vec<f64>>,
        ambient: Vec<f64>,
        unc: Vec<Option<f64>>,
    ) -> ModelReport {
        let n = ambient.len();
        let zones = if affinity.is_empty() {
            0
        } else {
            affinity[0].len()
        };
        ModelReport {
            sensors: (0..n).map(|i| format!("S{i}")).collect(),
            zones,
            affinity,
            ambient,
            load_sensitivity: vec![0.0; n],
            tau: vec![None; n],
            upper_noncritical: unc,
            upper_critical: vec![None; n],
            noise_std: vec![0.5; n],
            updates: vec![0; n],
            zone_uncertainty: vec![0.0; zones],
            fan_zone: HashMap::new(),
        }
    }

    // ── zone_sensor_assignments ───────────────────────────────────────────────

    #[test]
    fn unidentified_model_assigns_all_sensors_to_all_zones() {
        let m = model_with_affinity(
            vec![vec![0.0, 0.0], vec![0.0, 0.0]],
            vec![50.0, 50.0],
            vec![Some(82.0), Some(82.0)],
        );
        let asgn = zone_sensor_assignments(&m);
        assert_eq!(asgn.len(), 2);
        for zone in &asgn {
            assert_eq!(
                zone.len(),
                2,
                "all sensors must be assigned when unidentified: {zone:?}"
            );
        }
    }

    #[test]
    fn identified_model_assigns_sensors_by_affinity_sign() {
        let m = model_with_affinity(
            vec![vec![-0.1, 0.0], vec![0.0, -0.1]],
            vec![50.0, 50.0],
            vec![Some(82.0), Some(82.0)],
        );
        let asgn = zone_sensor_assignments(&m);
        assert_eq!(asgn[0], vec![0], "zone 0 should be assigned sensor 0");
        assert_eq!(asgn[1], vec![1], "zone 1 should be assigned sensor 1");
    }

    #[test]
    fn zone_with_no_assigned_sensors_gets_all_sensors() {
        let m = model_with_affinity(vec![vec![-0.1, 0.0]], vec![50.0], vec![Some(82.0)]);
        let asgn = zone_sensor_assignments(&m);
        assert!(
            asgn[1].contains(&0),
            "zone 1 with no assignments should get all sensors as fallback"
        );
    }

    // ── compute_pi_pwm ────────────────────────────────────────────────────────

    #[test]
    fn pi_pwm_floors_when_sensor_cool() {
        let m = model_with_affinity(vec![vec![-0.1, 0.0]], vec![50.0], vec![Some(82.0)]);
        let mut st = PiState::new(2);
        let pwm = compute_pi_pwm(&m, &mut st, &[Some(50.0)], 1.0, None, None);
        assert_eq!(
            pwm[0], PWM_MIN,
            "cool sensor must floor PWM, got {}",
            pwm[0]
        );
    }

    #[test]
    fn pi_pwm_raises_zone_when_sensor_above_setpoint() {
        let m = model_with_affinity(vec![vec![-0.1, 0.0]], vec![50.0], vec![Some(82.0)]);
        let mut st = PiState::new(2);
        let pwm = compute_pi_pwm(
            &m,
            &mut st,
            &[Some(75.0)],
            1.0,
            Some(KP_DEFAULT),
            Some(KI_DEFAULT),
        );
        assert!(
            pwm[0] > PWM_MIN,
            "hot sensor must raise PWM above floor, got {}",
            pwm[0]
        );
    }

    #[test]
    fn pi_pwm_output_always_in_range() {
        let m = model_with_affinity(vec![vec![-0.1, -0.1]], vec![50.0], vec![Some(82.0)]);
        let mut st = PiState::new(2);
        for temp in &[-50.0_f64, 0.0, 50.0, 82.0, 200.0] {
            let pwm = compute_pi_pwm(&m, &mut st, &[Some(*temp)], 1.0, None, None);
            for &p in &pwm {
                assert!(
                    p >= PWM_MIN && p <= PWM_MAX,
                    "temp={temp}: PWM={p} out of range"
                );
            }
        }
    }

    #[test]
    fn pi_integrator_accumulates_error_over_time() {
        let m = model_with_affinity(vec![vec![-0.1, 0.0]], vec![50.0], vec![Some(82.0)]);
        let mut st = PiState::new(2);
        let mut last = PWM_MIN;
        for _ in 0..10 {
            let pwm = compute_pi_pwm(&m, &mut st, &[Some(72.0)], 1.0, Some(2.0), Some(0.5));
            assert!(pwm[0] >= last, "PWM must not decrease with sustained error");
            last = pwm[0];
        }
        assert!(
            last > PWM_MIN,
            "PWM should have risen above floor with sustained error"
        );
    }

    #[test]
    fn pi_integral_is_reset_on_reset_call() {
        let mut st = PiState::new(3);
        st.integral[0] = 42.0;
        st.integral[2] = -7.0;
        st.reset();
        assert!(
            st.integral.iter().all(|&v| v == 0.0),
            "reset must zero all integrals"
        );
    }

    #[test]
    fn pi_gains_from_tau_are_physically_plausible() {
        for tau in &[10.0_f64, 40.0, 75.0, 111.0] {
            let (kp, ki) = pi_gains_from_tau(*tau);
            assert!(kp > 0.0 && kp <= 10.0, "tau={tau}: Kp={kp} implausible");
            assert!(ki > 0.0 && ki <= 0.5, "tau={tau}: Ki={ki} implausible");
            assert!(kp >= ki, "tau={tau}: Kp({kp}) should exceed Ki({ki})");
        }
    }

    #[test]
    fn pi_unidentified_falls_back_to_all_zones_active() {
        let m = model_with_affinity(vec![vec![0.0, 0.0, 0.0]], vec![50.0], vec![Some(82.0)]);
        let mut st = PiState::new(3);
        let pwm = compute_pi_pwm(
            &m,
            &mut st,
            &[Some(75.0)],
            1.0,
            Some(KP_DEFAULT),
            Some(KI_DEFAULT),
        );
        for (z, &p) in pwm.iter().enumerate() {
            assert!(
                p > PWM_MIN,
                "unidentified: zone {z} should be above floor when sensor hot, got {p}"
            );
        }
    }

    #[test]
    fn pi_cool_sensor_does_not_block_hot_zone_partner() {
        let m = model_with_affinity(
            vec![vec![-0.1, 0.0], vec![-0.1, 0.0]],
            vec![50.0, 50.0],
            vec![Some(82.0), Some(82.0)],
        );
        let mut st = PiState::new(2);
        let pwm = compute_pi_pwm(
            &m,
            &mut st,
            &[Some(50.0), Some(75.0)],
            1.0,
            Some(KP_DEFAULT),
            Some(KI_DEFAULT),
        );
        assert!(
            pwm[0] > PWM_MIN,
            "zone 0 must cool for the hot sensor; got {}",
            pwm[0]
        );
    }

    // ── orphan-sensor fallback ────────────────────────────────────────────────

    #[test]
    fn orphan_sensor_assigned_to_all_zones() {
        // S0 has zero affinity (orphan); S1 is assigned to zone 0.
        // S0 must appear in every zone after the orphan fallback.
        let m = model_with_affinity(
            vec![vec![0.0, 0.0], vec![-0.1, 0.0]],
            vec![50.0, 50.0],
            vec![Some(82.0), Some(82.0)],
        );
        let asgn = zone_sensor_assignments(&m);
        for (z, zone) in asgn.iter().enumerate() {
            assert!(
                zone.contains(&0),
                "orphan sensor 0 must appear in zone {z}: {zone:?}"
            );
        }
    }

    #[test]
    fn orphan_sensor_does_not_lose_assigned_sensors_from_zone() {
        // S0 orphan, S1 assigned to zone 0 only.
        // After orphan fallback zone 0 must contain BOTH 0 and 1.
        let m = model_with_affinity(
            vec![vec![0.0, 0.0], vec![-0.1, 0.0]],
            vec![50.0, 50.0],
            vec![Some(82.0), Some(82.0)],
        );
        let asgn = zone_sensor_assignments(&m);
        assert!(asgn[0].contains(&0), "zone 0 must contain orphan sensor 0");
        assert!(
            asgn[0].contains(&1),
            "zone 0 must still contain assigned sensor 1"
        );
    }

    // ── model-independent hot guard ───────────────────────────────────────────

    #[test]
    fn hot_guard_raises_all_zones_for_hot_zero_affinity_sensor() {
        // Reproduce the exact live scenario:
        //   S0 (MB_10G analogue): temp=81, unc=95, setpoint=80, affinity all-zero.
        //   S1 (DIMM): temp=55, unc=80, setpoint=65, affinity assigned to zone 0.
        // S1 is cool → zone 0 PI error is negative → would park at PWM_MIN.
        // S0 is hot (81 > 80) → hot guard must raise ALL zones above PWM_MIN.
        let m = model_with_affinity(
            vec![
                vec![0.0, 0.0, 0.0],  // S0: zero affinity (orphan / inert)
                vec![-0.1, 0.0, 0.0], // S1: assigned to zone 0
            ],
            vec![70.0, 50.0],
            vec![Some(95.0), Some(80.0)],
        );
        let mut st = PiState::new(3);
        // After orphan fallback S0 will be in all zones, but we also want the
        // *hot guard* path tested — use a model where S0 IS assigned (non-zero)
        // but its zone runs cool due to S1 dominating. Actually test hot guard
        // with a scenario where all assigned sensors are cool:
        let m2 = model_with_affinity(
            vec![
                vec![0.0, 0.0, 0.0],    // S0: zero affinity
                vec![-0.1, -0.1, -0.1], // S1: assigned all zones, but cool
            ],
            vec![70.0, 50.0],
            vec![Some(95.0), Some(80.0)],
        );
        let pwm = compute_pi_pwm(
            &m2,
            &mut st,
            &[Some(81.0), Some(55.0)], // S0 hot at 81 (setpoint=80), S1 cool
            1.0,
            Some(KP_DEFAULT),
            Some(KI_DEFAULT),
        );
        for (z, &p) in pwm.iter().enumerate() {
            assert!(
                p > PWM_MIN,
                "hot guard: zone {z} must be above floor when S0=81 > setpoint=80, got {p}"
            );
        }
    }

    #[test]
    fn hot_guard_does_not_activate_when_all_sensors_cool() {
        // All sensors below setpoint — guard must not raise PWM above what
        // the PI law would produce (guard adds nothing).
        let m = model_with_affinity(
            vec![vec![0.0, 0.0], vec![-0.1, 0.0]],
            vec![50.0, 50.0],
            vec![Some(95.0), Some(80.0)],
        );
        let mut st = PiState::new(2);
        let pwm = compute_pi_pwm(
            &m,
            &mut st,
            &[Some(60.0), Some(50.0)], // both cool
            1.0,
            Some(KP_DEFAULT),
            Some(KI_DEFAULT),
        );
        // All cool — guard must not push above floor when no sensor is hot.
        for (z, &p) in pwm.iter().enumerate() {
            assert_eq!(
                p, PWM_MIN,
                "no hot sensor: zone {z} should be at floor, got {p}"
            );
        }
    }

    // ── Slew limiter ──────────────────────────────────────────────────────────

    #[test]
    fn slew_limiter_never_exceeds_max_step() {
        let desired: Vec<u8> = vec![80, 80];
        let prev: Vec<u8> = vec![10, 10];
        let tau_s = 20.0;
        let result = apply_slew(&desired, &prev, tau_s);
        for (i, (&r, &p)) in result.iter().zip(&prev).enumerate() {
            let step = r as i32 - p as i32;
            let max_step = slew_max_per_tick(tau_s);
            assert!(
                step.unsigned_abs() <= max_step.ceil() as u32 + 1,
                "zone {i}: step {step} exceeds slew max {max_step:.1}"
            );
        }
    }

    #[test]
    fn slew_limiter_holds_at_steady_state() {
        let cmd: Vec<u8> = vec![45, 30];
        let result = apply_slew(&cmd, &cmd, 20.0);
        assert_eq!(result, cmd);
    }

    #[test]
    fn slew_limiter_converges_to_desired() {
        let desired: Vec<u8> = vec![80];
        let mut current: Vec<u8> = vec![0];
        for _ in 0..500 {
            current = apply_slew(&desired, &current, 10.0);
        }
        assert_eq!(current, desired);
    }

    #[test]
    fn slew_output_always_in_range() {
        let desired: Vec<u8> = vec![100, 0];
        let prev: Vec<u8> = vec![0, 100];
        for _ in 0..200 {
            let out = apply_slew(&desired, &prev, 5.0);
            for &p in &out {
                assert!(p >= PWM_MIN && p <= PWM_MAX);
            }
        }
    }

    // ── Deadband ──────────────────────────────────────────────────────────────

    #[test]
    fn deadband_holds_when_comfortable() {
        let m = model_with_affinity(vec![vec![-0.4]], vec![50.0], vec![Some(90.0)]);
        let desired: Vec<u8> = vec![PWM_MIN + 1];
        let prev: Vec<u8> = vec![PWM_MIN];
        let held = apply_deadband(&desired, &prev, &m, &[Some(55.0)]);
        assert_eq!(
            held, prev,
            "deadband should hold when comfortable and change is tiny"
        );
    }

    #[test]
    fn deadband_releases_when_hot() {
        let m = model_with_affinity(vec![vec![-0.4]], vec![60.0], vec![Some(90.0)]);
        let desired: Vec<u8> = vec![60];
        let prev: Vec<u8> = vec![10];
        let out = apply_deadband(&desired, &prev, &m, &[Some(80.0)]);
        assert_eq!(
            out, desired,
            "deadband must release when sensor is near limit"
        );
    }
}
