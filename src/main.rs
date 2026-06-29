#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![warn(clippy::pedantic)]
#![allow(clippy::module_name_repetitions)]

mod config;
mod controller;
mod db;
mod identify;
mod ipmi;
mod reflex;
mod regulate;
mod sdr;
mod sensor;
#[cfg(test)]
mod simulation;
mod systemd;
mod web;

use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use controller::{
    detect_zone_count, read_zone_pwm, set_fan_mode, set_zone_pwm, MODE_IPMI, MODE_MANUAL,
};
use ipmi::{IpmiDevice, Transport};
use regulate::PiState;
use sdr::{load_sensor_map, read_dcmi_power, read_sensor, SensorKind};
use sensor::Snapshot;

/// Shared, mutex-guarded online thermal-model estimator.
type SharedEstimator = std::sync::Arc<std::sync::Mutex<identify::Estimator>>;

/// How often to persist the learned model to the DB (5 minutes).
// `from_mins` is unstable on this toolchain; `from_secs` is the portable form.
#[allow(clippy::duration_suboptimal_units)]
const MODEL_SAVE_INTERVAL: Duration = Duration::from_secs(300);

/// Number of most-recent history rows replayed at startup to seed the estimator
/// (~30 min of data at 1 Hz poll rate).
const BOOTSTRAP_HISTORY_ROWS: usize = 1800;

/// Maximum number of fan zones to probe at startup.
const MAX_ZONE_PROBE: u8 = 8;

/// How long a snapshot may age before we consider sensor data stale.
const STALE_THRESHOLD: Duration = Duration::from_secs(20);

/// Target poll interval.
const POLL_INTERVAL: Duration = Duration::from_secs(1);

/// Web dashboard port.
const WEB_PORT: u16 = 8080;

/// How often to re-probe absent sensors for hotswap (30 s).
#[allow(clippy::duration_suboptimal_units)]
const REPROBE_INTERVAL: Duration = Duration::from_secs(30);

/// How many consecutive null readings before a live sensor is demoted to absent.
const ABSENT_CONFIRM_TICKS: u32 = 10;

// ── Sensor liveness tracker ───────────────────────────────────────────────────

/// Tracks which sensors are currently readable ("live") vs. absent (null every
/// tick), and re-probes absent sensors periodically to support hotswap.
///
/// "Live" sensors participate in control, the estimator, and the reflex.
/// "Absent" sensors are still represented in the DB schema (reserved columns)
/// so that a hotswap promotion never requires a schema rebuild.
pub struct SensorLiveness {
    /// All sensor names from the SDR walk (temps then fans, sorted, stable).
    all_temp_names: Vec<String>,
    all_fan_names: Vec<String>,
    /// Names currently producing readings.
    live_temp_names: Vec<String>,
    live_fan_names: Vec<String>,
    /// Consecutive-null counts for demotion hysteresis (keyed by name).
    null_streak: std::collections::HashMap<String, u32>,
    /// When the next absent re-probe is due.
    next_reprobe: Instant,
}

impl SensorLiveness {
    /// Build from the full SDR name lists and the first poll snapshot.
    /// Any sensor with a non-null reading in `snap` starts live; others absent.
    pub fn new(all_temp_names: Vec<String>, all_fan_names: Vec<String>, snap: &Snapshot) -> Self {
        let live_temps = reading_names(&snap.temps);
        let live_fans = reading_names(&snap.fans);
        let absent_temps: Vec<&str> = all_temp_names
            .iter()
            .filter(|n| !live_temps.contains(*n))
            .map(String::as_str)
            .collect();
        let absent_fans: Vec<&str> = all_fan_names
            .iter()
            .filter(|n| !live_fans.contains(*n))
            .map(String::as_str)
            .collect();
        if !absent_temps.is_empty() || !absent_fans.is_empty() {
            eprintln!(
                "Sensors absent on startup (will re-probe every {}s): temps={absent_temps:?} fans={absent_fans:?}",
                REPROBE_INTERVAL.as_secs()
            );
        }
        Self {
            null_streak: std::collections::HashMap::new(),
            next_reprobe: Instant::now() + REPROBE_INTERVAL,
            live_temp_names: live_temps,
            live_fan_names: live_fans,
            all_temp_names,
            all_fan_names,
        }
    }

    #[must_use]
    pub fn live_temp_names(&self) -> &[String] {
        &self.live_temp_names
    }

    #[must_use]
    pub fn live_fan_names(&self) -> &[String] {
        &self.live_fan_names
    }

    /// Absent sensor names for each category, for dashboard display.
    #[must_use]
    pub fn absent_temp_names(&self) -> Vec<&str> {
        absent_of(&self.all_temp_names, &self.live_temp_names)
    }

    #[must_use]
    pub fn absent_fan_names(&self) -> Vec<&str> {
        absent_of(&self.all_fan_names, &self.live_fan_names)
    }

    /// Update liveness from a completed snapshot tick.
    ///
    /// * Sensors that returned `Some` this tick have their null streak reset.
    /// * Sensors that returned `None` increment their null streak; after
    ///   `ABSENT_CONFIRM_TICKS` consecutive nulls they are demoted to absent.
    /// * Returns `true` if any liveness change occurred (caller may want to
    ///   rebuild control lists).
    pub fn update_from_snapshot(&mut self, snap: &Snapshot) -> bool {
        let mut changed = false;
        changed |= update_live_list(
            &snap.temps,
            &mut self.live_temp_names,
            &mut self.null_streak,
        );
        changed |= update_live_list(&snap.fans, &mut self.live_fan_names, &mut self.null_streak);
        changed
    }

    /// Re-probe absent sensors if the reprobe interval has elapsed.
    /// Returns `true` if any sensor was promoted to live.
    pub fn reprobe_absent_if_due(
        &mut self,
        dev: &mut impl Transport,
        sensor_map: &std::collections::HashMap<String, sdr::SensorMeta>,
    ) -> bool {
        if Instant::now() < self.next_reprobe {
            return false;
        }
        self.next_reprobe = Instant::now() + REPROBE_INTERVAL;
        let mut promoted = false;
        promoted |= reprobe_list(
            &absent_of(&self.all_temp_names, &self.live_temp_names)
                .iter()
                .map(|s| (*s).to_owned())
                .collect::<Vec<_>>(),
            sensor_map,
            dev,
            &mut self.live_temp_names,
        );
        promoted |= reprobe_list(
            &absent_of(&self.all_fan_names, &self.live_fan_names)
                .iter()
                .map(|s| (*s).to_owned())
                .collect::<Vec<_>>(),
            sensor_map,
            dev,
            &mut self.live_fan_names,
        );
        if promoted {
            self.live_temp_names.sort();
            self.live_fan_names.sort();
        }
        promoted
    }
}

/// Names of sensors that produced a non-null reading.
fn reading_names(readings: &[(String, Option<f64>)]) -> Vec<String> {
    readings
        .iter()
        .filter_map(|(n, v)| v.map(|_| n.clone()))
        .collect()
}

/// Sensors in `all` that are not in `live`.
fn absent_of<'a>(all: &'a [String], live: &[String]) -> Vec<&'a str> {
    all.iter()
        .filter(|n| !live.contains(*n))
        .map(String::as_str)
        .collect()
}

/// Apply one tick of demotion logic to a live list, returning true if changed.
fn update_live_list(
    readings: &[(String, Option<f64>)],
    live: &mut Vec<String>,
    null_streak: &mut std::collections::HashMap<String, u32>,
) -> bool {
    let mut changed = false;
    for (name, val) in readings {
        if val.is_some() {
            null_streak.remove(name);
        } else {
            let streak = null_streak.entry(name.clone()).or_insert(0);
            *streak += 1;
            if *streak >= ABSENT_CONFIRM_TICKS {
                if let Some(pos) = live.iter().position(|n| n == name) {
                    live.remove(pos);
                    eprintln!("Sensor '{name}' demoted to absent ({ABSENT_CONFIRM_TICKS} consecutive nulls)");
                    changed = true;
                }
                null_streak.remove(name);
            }
        }
    }
    changed
}

/// Re-probe a list of absent names; promote any that now return a reading.
fn reprobe_list(
    absent: &[String],
    sensor_map: &std::collections::HashMap<String, sdr::SensorMeta>,
    dev: &mut impl Transport,
    live: &mut Vec<String>,
) -> bool {
    let mut promoted = false;
    for name in absent {
        let Some(meta) = sensor_map.get(name) else {
            continue;
        };
        if let Ok(Some(_)) = read_sensor(dev, meta) {
            eprintln!("Sensor '{name}' promoted to live (hotswap detected)");
            live.push(name.clone());
            promoted = true;
        }
    }
    promoted
}

#[cfg(test)]
mod liveness_tests {
    use super::*;
    use std::time::Instant;

    fn snap(readings: &[(&str, Option<f64>)]) -> Snapshot {
        Snapshot {
            temps: readings.iter().map(|(n, v)| (n.to_string(), *v)).collect(),
            fans: vec![],
            total_power_w: None,
            zone_pwm: vec![],
            sampled_at: Instant::now(),
        }
    }

    #[test]
    fn live_sensors_classified_at_startup() {
        let all = vec!["A".to_string(), "B".to_string(), "C".to_string()];
        let s = snap(&[("A", Some(50.0)), ("B", None), ("C", Some(45.0))]);
        let lv = SensorLiveness::new(all, vec![], &s);
        assert_eq!(lv.live_temp_names(), &["A".to_string(), "C".to_string()]);
        assert_eq!(lv.absent_temp_names(), vec!["B"]);
    }

    #[test]
    fn sensor_demoted_after_consecutive_nulls() {
        let all = vec!["A".to_string(), "B".to_string()];
        let s = snap(&[("A", Some(50.0)), ("B", Some(40.0))]);
        let mut lv = SensorLiveness::new(all, vec![], &s);
        assert!(lv.live_temp_names().contains(&"B".to_string()));

        // Feed ABSENT_CONFIRM_TICKS - 1 nulls → still live.
        for _ in 0..ABSENT_CONFIRM_TICKS - 1 {
            let s2 = snap(&[("A", Some(50.0)), ("B", None)]);
            lv.update_from_snapshot(&s2);
        }
        assert!(
            lv.live_temp_names().contains(&"B".to_string()),
            "still live before threshold"
        );

        // One more null pushes over threshold → demoted.
        let s3 = snap(&[("A", Some(50.0)), ("B", None)]);
        let changed = lv.update_from_snapshot(&s3);
        assert!(changed, "change must be reported on demotion");
        assert!(
            !lv.live_temp_names().contains(&"B".to_string()),
            "B must be absent"
        );
        assert!(
            lv.absent_temp_names().contains(&"B"),
            "B must appear in absent list"
        );
    }

    #[test]
    fn null_streak_reset_on_valid_reading() {
        let all = vec!["A".to_string()];
        let s = snap(&[("A", Some(50.0))]);
        let mut lv = SensorLiveness::new(all, vec![], &s);

        // Accumulate some nulls (not enough to demote).
        for _ in 0..5 {
            let s2 = snap(&[("A", None)]);
            lv.update_from_snapshot(&s2);
        }
        // Valid reading resets the streak.
        let s3 = snap(&[("A", Some(50.0))]);
        lv.update_from_snapshot(&s3);
        // Now feed ABSENT_CONFIRM_TICKS - 1 nulls again — must NOT demote
        // because the streak was reset by the valid reading.
        for _ in 0..ABSENT_CONFIRM_TICKS - 1 {
            let s4 = snap(&[("A", None)]);
            lv.update_from_snapshot(&s4);
        }
        assert!(
            lv.live_temp_names().contains(&"A".to_string()),
            "A must still be live after streak reset"
        );
    }

    #[test]
    fn absent_at_startup_appears_in_absent_list() {
        let all = vec!["FAN1".to_string(), "FAN2".to_string()];
        let s = Snapshot {
            temps: vec![],
            fans: vec![
                ("FAN1".to_string(), Some(1400.0)),
                ("FAN2".to_string(), None),
            ],
            total_power_w: None,
            zone_pwm: vec![],
            sampled_at: Instant::now(),
        };
        let lv = SensorLiveness::new(vec![], all, &s);
        assert_eq!(lv.live_fan_names(), &["FAN1".to_string()]);
        assert!(
            lv.absent_fan_names().contains(&"FAN2"),
            "FAN2 must be absent"
        );
    }
}

// ── Shutdown flag ─────────────────────────────────────────────────────────────

static SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_sig: libc::c_int) {
    SHUTDOWN.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    // SAFETY: `handle_signal` only calls `AtomicBool::store` which is
    // lock-free and async-signal-safe on all supported platforms.
    unsafe {
        libc::signal(
            libc::SIGTERM,
            handle_signal as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGINT,
            handle_signal as *const () as libc::sighandler_t,
        );
    }
}

// ── Sensor poll helpers ───────────────────────────────────────────────────────

fn read_opt(
    dev: &mut impl Transport,
    sensor_map: &std::collections::HashMap<String, sdr::SensorMeta>,
    name: &str,
) -> Result<Option<f64>, Box<dyn std::error::Error>> {
    match sensor_map.get(name) {
        None => Ok(None),
        Some(meta) => Ok(read_sensor(dev, meta)?),
    }
}

fn poll_sensors(
    dev: &mut impl Transport,
    sensor_map: &std::collections::HashMap<String, sdr::SensorMeta>,
    temp_names: &[String],
    fan_names: &[String],
) -> Result<Snapshot, Box<dyn std::error::Error>> {
    let total_power_w = match read_dcmi_power(dev) {
        Ok(Some(r)) => Some(f64::from(r.current_w)),
        Ok(None) => None,
        Err(e) => {
            eprintln!("WARNING: DCMI power reading failed: {e}");
            None
        }
    };
    let mut temps = Vec::with_capacity(temp_names.len());
    for name in temp_names {
        temps.push((name.clone(), read_opt(dev, sensor_map, name)?));
    }
    let mut fans = Vec::with_capacity(fan_names.len());
    for name in fan_names {
        fans.push((name.clone(), read_opt(dev, sensor_map, name)?));
    }
    Ok(Snapshot {
        temps,
        fans,
        total_power_w,
        // Populated later this tick by `feed_estimator` once PWM is read back.
        zone_pwm: Vec::new(),
        sampled_at: Instant::now(),
    })
}

// ── Poll-and-control loop tick ────────────────────────────────────────────────

struct LoopState {
    /// `true` while software (PI controller) owns the fans; `false` while
    /// handed to the BMC (reflex tripped / disabled / stale / calibrating).
    software_active: bool,
    reflex: reflex::Reflex,
    last_model_tick: Instant,
    last_model_save: Instant,
    /// PI integral accumulators — one per zone, persists across ticks.
    pi_state: PiState,
    /// The PWM command issued on the previous software-control tick, used by
    /// the slew limiter to rate-limit changes relative to the plant response time.
    prev_cmd: Vec<u8>,
}

/// Persistent context passed into every tick — avoids too-many-arguments lint.
struct PollCtx<'a> {
    sensor_map: &'a std::collections::HashMap<String, sdr::SensorMeta>,
    snapshot: &'a Arc<RwLock<Snapshot>>,
    db_tx: &'a db::WriterTx,
    db_path: &'a str,
    estimator: &'a SharedEstimator,
    zone_count: u8,
}

fn poll_tick(
    dev: &mut impl Transport,
    ctx: &PollCtx<'_>,
    ls: &mut LoopState,
    live_temp_names: &[String],
    live_fan_names: &[String],
) {
    match poll_sensors(dev, ctx.sensor_map, live_temp_names, live_fan_names) {
        Ok(mut snap) => {
            update_control(dev, &mut snap, ctx, ls);

            // Online model identification + persistence.  Runs after control so
            // the PWM readback reflects this tick's actuation.
            feed_estimator(dev, &snap, ctx, ls);

            match ctx.snapshot.write() {
                Ok(mut guard) => *guard = snap.clone(),
                Err(e) => eprintln!("ERROR: snapshot lock poisoned: {e}"),
            }
            if ctx.db_tx.try_send(snap).is_err() {
                eprintln!("WARNING: DB writer channel full — dropping snapshot");
            }
        }
        Err(e) => eprintln!("ERROR: sensor poll failed: {e}"),
    }
}

/// Read the applied PWM duty (percent) for every zone, returning `None` for any
/// zone whose read-back fails.  Used while the BMC owns the fans, where the
/// duty register is truthful (the BMC never drives a zone to 0%).
fn read_zone_pwm_vec(dev: &mut impl Transport, zone_count: u8) -> Vec<Option<f64>> {
    (0..zone_count)
        .map(|z| match read_zone_pwm(dev, z) {
            Ok(duty) => Some(f64::from(duty)),
            Err(e) => {
                eprintln!("WARNING: zone {z} PWM readback failed: {e}");
                None
            }
        })
        .collect()
}

/// Feed one observation into the online estimator and persist periodically.
///
/// Uses the per-zone PWM already captured on the snapshot this tick (commanded
/// duty under software control, read-back under BMC control), assembles the
/// temperature and fan vectors, and updates the estimator.  Learning is
/// suppressed while the reflex is tripped (emergency data is unrepresentative).
fn feed_estimator(
    dev: &mut impl Transport,
    snap: &Snapshot,
    ctx: &PollCtx<'_>,
    ls: &mut LoopState,
) {
    if ctx.zone_count == 0 {
        return;
    }

    // Use the PWM captured during control; fall back to a fresh read-back if it
    // is missing (e.g. control was skipped this tick).  Any unavailable zone
    // makes the PWM vector incomplete, so skip the update.
    let pwm_src = if snap.zone_pwm.len() == ctx.zone_count as usize {
        snap.zone_pwm.clone()
    } else {
        read_zone_pwm_vec(dev, ctx.zone_count)
    };
    let mut pwm = Vec::with_capacity(ctx.zone_count as usize);
    for (z, duty) in pwm_src.into_iter().enumerate() {
        let Some(d) = duty else {
            eprintln!("WARNING: zone {z} PWM unavailable — skipping estimator update");
            return;
        };
        pwm.push(d);
    }

    let temps: Vec<Option<f64>> = snap.temps.iter().map(|(_, v)| *v).collect();
    let fans: Vec<(String, Option<f64>)> = snap.fans.clone();
    // Electrical load (watts) drives the load regressor; 0 when unavailable so
    // the term contributes nothing rather than poisoning the fit.
    let load = snap.total_power_w.unwrap_or(0.0);
    let dt = ls.last_model_tick.elapsed().as_secs_f64();
    ls.last_model_tick = Instant::now();

    // Suppress learning while the reflex is tripped (BMC owns the fans and the
    // thermal data is not representative of normal control).
    let allow = !ls.reflex.is_tripped();

    if let Ok(mut est) = ctx.estimator.lock() {
        est.update(&temps, &pwm, load, &fans, dt, allow);
    }

    // Periodic persistence.
    if ls.last_model_save.elapsed() >= MODEL_SAVE_INTERVAL {
        ls.last_model_save = Instant::now();
        save_model(ctx.estimator, ctx.db_path);
    }
}

/// Config key under which the learned thermal model is persisted.
const MODEL_KEY: &str = "thermal_model";

/// Persist the current learned model to the DB config table.
fn save_model(estimator: &SharedEstimator, db_path: &str) {
    let json = match estimator.lock() {
        Ok(est) => est.save_state(),
        Err(e) => {
            eprintln!("WARNING: estimator lock poisoned during save: {e}");
            return;
        }
    };
    if let Err(e) = db::config_set(db_path, MODEL_KEY, &json) {
        eprintln!("WARNING: could not persist thermal model: {e}");
    }
}

/// Fan-control logic: decides between software (PI) control and handing the
/// board to the BMC, and drives the fans when software-active.
///
/// The board is handed to the BMC (`MODE_IPMI`) whenever any of these hold:
/// fan control is disabled, sensors are stale, or the threshold reflex is
/// tripped.  Otherwise the PI controller computes per-zone PWM and writes every
/// zone.
fn update_control(
    dev: &mut impl Transport,
    snap: &mut Snapshot,
    ctx: &PollCtx<'_>,
    ls: &mut LoopState,
) {
    let control_enabled = db::config_get(ctx.db_path, "fan_control_enabled")
        .ok()
        .flatten()
        .is_none_or(|v| v != "0");
    let stale = snap.is_stale(STALE_THRESHOLD);

    // Evaluate the threshold reflex against the current temperatures.
    let reflex_tripped = ls.reflex.evaluate(&snap.named_temps());

    let hand_to_bmc = !control_enabled || stale || reflex_tripped;

    if hand_to_bmc {
        if ls.software_active {
            let reason = if !control_enabled {
                "fan control disabled"
            } else if stale {
                "stale sensors"
            } else {
                "threshold reflex tripped"
            };
            eprintln!("Handing fans to BMC ({reason})");
            if let Err(e) = set_fan_mode(dev, MODE_IPMI) {
                eprintln!("ERROR: could not switch to IPMI control: {e}");
            }
            ls.software_active = false;
            // Reset PI integrals so stale accumulation does not cause a step
            // when software control resumes.
            ls.pi_state.reset();
        }
        // BMC owns the fans: read the duty it applies.
        snap.zone_pwm = read_zone_pwm_vec(dev, ctx.zone_count);
        return;
    }

    // ── Software (PI) control ──
    if !ls.software_active {
        eprintln!("Taking software fan control (PI regulator)");
        if let Err(e) = set_fan_mode(dev, MODE_MANUAL) {
            eprintln!("ERROR: could not enter manual mode: {e}");
            return;
        }
        ls.software_active = true;
    }

    let temps: Vec<Option<f64>> = snap.temps.iter().map(|(_, v)| *v).collect();
    let (report, tau_s) = match ctx.estimator.lock() {
        Ok(est) => {
            let rep = est.report();
            // Use the fastest identified τ for the slew rate; floor at 5 s
            // (≤ 3 %/tick) so we never command faster than the plant responds.
            let tau = rep
                .tau
                .iter()
                .filter_map(|t| *t)
                .fold(f64::INFINITY, f64::min)
                .max(5.0);
            (rep, tau)
        }
        Err(e) => {
            eprintln!("ERROR: estimator lock poisoned: {e}");
            return;
        }
    };

    // Ensure prev_cmd is sized to match the zone count.
    if ls.prev_cmd.len() != ctx.zone_count as usize {
        ls.prev_cmd = vec![controller::PWM_MIN; ctx.zone_count as usize];
    }

    let dt = ls.last_model_tick.elapsed().as_secs_f64().max(0.001);
    let pwm = regulate::compute_pi_slew(&report, &mut ls.pi_state, &temps, &ls.prev_cmd, dt, tau_s);

    for (zone, &duty) in pwm.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)] // zone_count ≤ MAX_ZONE_PROBE (8)
        if let Err(e) = set_zone_pwm(dev, zone as u8, duty) {
            eprintln!("ERROR: set zone {zone} PWM failed: {e}");
        }
    }
    ls.prev_cmd.clone_from(&pwm);
    snap.zone_pwm = pwm.iter().map(|&d| Some(f64::from(d))).collect();
}

// ── Startup builders ──────────────────────────────────────────────────────────

/// Build the per-sensor reflex limits (UNC + negative hysteresis) from the SDR
/// map, for every temperature sensor discovered in the SDR walk.
fn build_reflex_limits(
    sensor_map: &std::collections::HashMap<String, sdr::SensorMeta>,
) -> std::collections::HashMap<String, reflex::SensorLimit> {
    sensor_map
        .iter()
        .filter(|(_, m)| m.kind() == SensorKind::Temperature)
        .map(|(name, m)| {
            (
                name.clone(),
                reflex::SensorLimit {
                    upper_noncritical: m.upper_noncritical,
                    negative_hysteresis: m.negative_hysteresis,
                },
            )
        })
        .collect()
}

/// Construct the online estimator, seeding sensor priors with current readings
/// and restoring any previously-persisted model state.
fn build_estimator(
    snapshot: &Arc<RwLock<Snapshot>>,
    zone_count: u8,
    db_path: &str,
    sensor_map: &std::collections::HashMap<String, sdr::SensorMeta>,
) -> SharedEstimator {
    use std::sync::{Arc, Mutex};
    let snap = snapshot.read().ok();
    // Build sensor info from the discovered temperature sensors.
    // Use the snapshot's current temp readings as initial priors.
    let snap_temps: std::collections::HashMap<String, Option<f64>> = snap
        .as_deref()
        .map(|s| s.temps.iter().cloned().collect())
        .unwrap_or_default();
    let mut sensors: Vec<identify::SensorInfo> = sensor_map
        .iter()
        .filter(|(_, m)| m.kind() == SensorKind::Temperature)
        .map(|(name, m)| {
            let temp = snap_temps.get(name).copied().flatten().unwrap_or(40.0);
            identify::SensorInfo {
                name: name.clone(),
                temp,
                upper_noncritical: m.upper_noncritical,
                upper_critical: m.upper_critical,
            }
        })
        .collect();
    // Sort for deterministic estimator ordering.
    sensors.sort_by(|a, b| a.name.cmp(&b.name));

    let mut fans: Vec<String> = sensor_map
        .iter()
        .filter(|(_, m)| m.kind() == SensorKind::Fan)
        .map(|(n, _)| n.clone())
        .collect();
    fans.sort();

    let mut est = identify::Estimator::new(&sensors, zone_count as usize, &fans);

    match db::config_get(db_path, MODEL_KEY) {
        Ok(Some(json)) => {
            est.load_state(&json);
            eprintln!("Thermal model restored from DB");
        }
        Ok(None) => eprintln!("No persisted thermal model — starting fresh"),
        Err(e) => eprintln!("WARNING: could not load thermal model: {e}"),
    }

    // Cold-start: no zone priors (all-zones fallback is safe).
    // Zone priors dropped per PLAN Stage 4; online correlator learns this.

    match db::query_replay_rows(db_path, BOOTSTRAP_HISTORY_ROWS) {
        Ok(rows) if !rows.is_empty() => {
            // Map db::ReplayRow (name-keyed) → identify::ReplayRow (position-keyed).
            // The estimator's sensor/fan order is the same as `sensors`/`fans`
            // built above (sorted names).  We look up each sensor by its sanitized
            // column name since that is what the DB stores.
            let temp_col_names: Vec<String> = sensors
                .iter()
                .map(|s| db::sanitize_col_name(&s.name))
                .collect();
            let fan_col_names: Vec<String> =
                fans.iter().map(|n| db::sanitize_col_name(n)).collect();

            let replay: Vec<identify::ReplayRow> = rows
                .into_iter()
                .map(|r| {
                    let t: Vec<Option<f64>> =
                        temp_col_names.iter().map(|col| r.temp(col)).collect();
                    let f: Vec<Option<f64>> = fan_col_names.iter().map(|col| r.fan(col)).collect();
                    identify::ReplayRow {
                        temps: t,
                        fans: f,
                        load: r.load.unwrap_or(0.0),
                    }
                })
                .collect();
            // Zone-to-fan prior removed; the fan→zone correlator learns online.
            // Replay contributes temperature history for ambient/τ without
            // needing a per-fan zone assignment.
            est.replay_history(&replay, &[]);
            let rep = est.report();
            eprintln!(
                "Replayed {} history rows; sensor updates: {:?}",
                replay.len(),
                rep.updates
            );
        }
        Ok(_) => eprintln!("No history to replay — starting fresh"),
        Err(e) => eprintln!("WARNING: could not read history for replay: {e}"),
    }

    Arc::new(Mutex::new(est))
}

// ── Main run loop ─────────────────────────────────────────────────────────────

fn load_sensor_map_startup(
    dev_path: &str,
) -> Result<std::collections::HashMap<String, sdr::SensorMeta>, Box<dyn std::error::Error>> {
    eprintln!("Loading SDR map from {dev_path} …");
    let mut dev = IpmiDevice::open(dev_path)?;
    let sensor_map = load_sensor_map(&mut dev)?;
    let found = sensor_map.len();
    if found == 0 {
        eprintln!("WARNING: SDR walk found no temperature or fan sensors.");
    } else {
        eprintln!("SDR map loaded: {found} sensor(s) discovered (temperatures + fans).");
    }
    Ok(sensor_map)
}

fn restore_bmc_auto(dev: &mut IpmiDevice) {
    eprintln!("Shutting down — handing fan control back to IPMI …");
    let mut restored = false;
    for attempt in 1_u8..=3 {
        match set_fan_mode(dev, MODE_IPMI) {
            Ok(()) => {
                eprintln!("IPMI fan control restored. Goodbye.");
                restored = true;
                break;
            }
            Err(e) => {
                eprintln!("WARNING: restore attempt {attempt}/3 failed: {e}");
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    }
    if !restored {
        eprintln!("ERROR: could not restore IPMI fan control after 3 attempts.");
    }
}

/// Ordered (`temp_names`, `fan_names`) derived from `sensor_map`.
fn sensor_name_lists(
    sensor_map: &std::collections::HashMap<String, sdr::SensorMeta>,
) -> (Vec<String>, Vec<String>) {
    let mut temps: Vec<String> = sensor_map
        .iter()
        .filter(|(_, m)| m.kind() == sdr::SensorKind::Temperature)
        .map(|(n, _)| n.clone())
        .collect();
    temps.sort();
    let mut fans: Vec<String> = sensor_map
        .iter()
        .filter(|(_, m)| m.kind() == sdr::SensorKind::Fan)
        .map(|(n, _)| n.clone())
        .collect();
    fans.sort();
    (temps, fans)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    install_signal_handlers();

    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("install") => return systemd::cmd_install(),
        Some("uninstall") => return systemd::cmd_uninstall(),
        Some(other) => {
            eprintln!("Unknown subcommand: {other}");
            eprintln!("Usage: {} [install|uninstall]", args[0]);
            process::exit(1);
        }
        None => {}
    }

    let auth = config::resolve_auth(&config::load_dotenv());
    let dev_path = "/dev/ipmi0";
    let sensor_map = load_sensor_map_startup(dev_path)?;
    let (temp_names, fan_names) = sensor_name_lists(&sensor_map);
    eprintln!(
        "Discovered {} temp sensor(s): {temp_names:?}",
        temp_names.len()
    );
    eprintln!(
        "Discovered {} fan sensor(s): {fan_names:?}",
        fan_names.len()
    );

    let mut dev = IpmiDevice::open(dev_path)?;
    // First poll uses the full SDR lists to discover which sensors respond.
    let first = poll_sensors(&mut dev, &sensor_map, &temp_names, &fan_names)?;
    let snapshot: Arc<RwLock<Snapshot>> = Arc::new(RwLock::new(first.clone()));

    // Classify sensors as live (returned a reading) vs absent (null).
    // The DB schema reserves columns for ALL SDR sensors so hotswap promotion
    // never requires a schema rebuild.
    let mut liveness = SensorLiveness::new(temp_names.clone(), fan_names.clone(), &first);
    let absent_sensors: Arc<RwLock<web::AbsentSensors>> =
        Arc::new(RwLock::new(web::AbsentSensors::from_liveness(&liveness)));

    // Enter manual mode first so the active zone-probe writes are honoured.
    set_fan_mode(&mut dev, MODE_MANUAL)?;
    eprintln!("Fan mode → manual (PI regulator active)");

    let zone_count = detect_zone_count(&mut dev, MAX_ZONE_PROBE);
    eprintln!("Detected {zone_count} fan PWM zone(s)");

    let db_tx = db::spawn_writer(db::DB_PATH, &temp_names, &fan_names, zone_count)?;
    eprintln!("SQLite writer ready → {}", db::DB_PATH);

    let estimator = build_estimator(&snapshot, zone_count, db::DB_PATH, &sensor_map);
    web::spawn_server(web::ServerConfig {
        snapshot: Arc::clone(&snapshot),
        auth,
        db_path: db::DB_PATH.to_owned(),
        port: WEB_PORT,
        stale_threshold: STALE_THRESHOLD,
        estimator: Arc::clone(&estimator),
        absent_sensors: Arc::clone(&absent_sensors),
    })?;

    run_poll_loop(
        &mut dev,
        &sensor_map,
        &snapshot,
        &db_tx,
        &estimator,
        zone_count,
        &mut liveness,
        &absent_sensors,
    );

    save_model(&estimator, db::DB_PATH);
    restore_bmc_auto(&mut dev);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_poll_loop(
    dev: &mut IpmiDevice,
    sensor_map: &std::collections::HashMap<String, sdr::SensorMeta>,
    snapshot: &Arc<RwLock<Snapshot>>,
    db_tx: &db::WriterTx,
    estimator: &SharedEstimator,
    zone_count: u8,
    liveness: &mut SensorLiveness,
    absent_sensors: &Arc<RwLock<web::AbsentSensors>>,
) {
    let now = Instant::now();
    let mut ls = LoopState {
        software_active: true,
        reflex: reflex::Reflex::new(build_reflex_limits(sensor_map)),
        last_model_tick: now,
        last_model_save: now,
        pi_state: PiState::new(zone_count as usize),
        prev_cmd: vec![controller::PWM_MIN; zone_count as usize],
    };
    let ctx = PollCtx {
        sensor_map,
        snapshot,
        db_tx,
        db_path: db::DB_PATH,
        estimator,
        zone_count,
    };

    loop {
        if SHUTDOWN.load(Ordering::SeqCst) {
            break;
        }
        let tick_start = Instant::now();
        let promoted = liveness.reprobe_absent_if_due(dev, sensor_map);
        poll_tick(
            dev,
            &ctx,
            &mut ls,
            liveness.live_temp_names(),
            liveness.live_fan_names(),
        );
        let snap_ref = ctx.snapshot.read().ok();
        let demoted = snap_ref
            .as_deref()
            .is_some_and(|s| liveness.update_from_snapshot(s));
        if promoted || demoted {
            if let Ok(mut ab) = absent_sensors.write() {
                *ab = web::AbsentSensors::from_liveness(liveness);
            }
        }
        if let Some(remaining) = POLL_INTERVAL.checked_sub(tick_start.elapsed()) {
            std::thread::sleep(remaining);
        }
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Fatal: {e}");
        process::exit(1);
    }
}
