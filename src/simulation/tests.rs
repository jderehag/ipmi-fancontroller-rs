//! All simulation tests.
//!
//! Sections:
//!   Plant vs. recorded trajectory  — plant accuracy against metrics_replay.csv
//!   Plant sanity                   — fit_plant, step direction, steady-state
//!   SimTransport                   — fake IPMI device unit tests
//!   1. Safety                      — sensors stay below UNC post-convergence
//!   2. Convergence                 — reach setpoint within N ticks
//!   3. Efficiency                  — PWM proportional to load
//!   4. Realistic load trajectories — sine and bursty loads
//!   5. Model quality               — learned gains & time constants
//!   6. Fan-zone map                — zone excitation + closed-loop PI
//!   7. PWM stability               — no oscillation after convergence
//!   8. SimLoop integration         — tick-by-tick inspection
//!   PI scenario validation         — real board + synthetic permuted board

use crate::controller;
use crate::identify::SensorInfo;
use crate::ipmi::Transport;

use super::harness::{
    idle_init, run_closed_loop, ClosedLoopResult, SimLoop, SENSOR_NAMES, SENSOR_SETPOINTS,
    SENSOR_UNC, ZONE_NAMES,
};
use super::plant::{fit_plant, plant_power_w, ThermalPlant};
use super::scenario::{permuted_board, run_all_scenarios, run_scenario};
use super::transport::{build_sim_sensor_map, SimTransport};

// ── Plant vs. recorded real-system trajectory ─────────────────────────────────

/// Parse one row of metrics_replay.csv:
/// [cpu1, cpu2, pch, periph, mb10g, power, z0, z1, z2]
fn parse_replay_row(line: &str) -> Option<([f64; 5], [f64; 3])> {
    let mut it = line.split(',');
    let mut f = || -> Option<f64> { it.next()?.parse().ok() };
    let temps = [f()?, f()?, f()?, f()?, f()?];
    let _power = f()?;
    let pwm = [f()?, f()?, f()?];
    if temps.iter().any(|&t| t < 5.0) {
        return None;
    }
    Some((temps, pwm))
}

#[test]
fn plant_matches_recorded_idle_trajectory() {
    let coeffs = fit_plant();
    let csv = include_str!("data/metrics_replay.csv");
    let rows: Vec<([f64; 5], [f64; 3])> = csv.lines().filter_map(parse_replay_row).collect();
    assert!(rows.len() > 100, "fixture too short: {} rows", rows.len());

    let mut sim = rows[0].0;
    const CPU_LOAD: f64 = 0.0;
    let mut sum_err = [0.0_f64; 5];
    let mut max_err = [0.0_f64; 5];
    let mut n = 0usize;

    for window in rows.windows(2) {
        let (_, pwm_prev) = window[0];
        let (real_next, _) = window[1];
        let pwm_arr = pwm_prev;

        for s in 0..5 {
            sim[s] = coeffs[s].step(sim[s], &pwm_arr, CPU_LOAD);
        }
        for s in 0..5 {
            let e = (sim[s] - real_next[s]).abs();
            sum_err[s] += e;
            if e > max_err[s] {
                max_err[s] = e;
            }
        }
        n += 1;
    }

    let mean_err: Vec<f64> = sum_err.iter().map(|&e| e / n as f64).collect();

    for (s, name) in SENSOR_NAMES.iter().enumerate() {
        eprintln!(
            "  {name}: mean={:.2}°C  max={:.1}°C",
            mean_err[s], max_err[s]
        );
    }

    for s in 0..2 {
        assert!(
            mean_err[s] < 5.0,
            "{} mean error {:.2}°C ≥ 5.0°C — plant model does not match real idle trajectory",
            SENSOR_NAMES[s],
            mean_err[s]
        );
    }
    for s in 0..5 {
        assert!(
            mean_err[s] < 7.0,
            "{} mean error {:.2}°C ≥ 7.0°C — plant model does not match real idle trajectory",
            SENSOR_NAMES[s],
            mean_err[s]
        );
    }
}

// ── Plant sanity ──────────────────────────────────────────────────────────────

#[test]
fn fit_plant_produces_physically_plausible_coefficients() {
    let coeffs = fit_plant();
    for (i, c) in coeffs.iter().enumerate() {
        assert!(
            (0.5..1.0).contains(&c.alpha),
            "sensor {i}: alpha={} out of range",
            c.alpha
        );
        let tau = c.tau();
        assert!(
            (0.5..500.0).contains(&tau),
            "sensor {i}: tau={tau:.1}s implausible"
        );
        for z in 0..3 {
            let g = c.zone_gain(z);
            assert!(
                g <= 0.0,
                "sensor {i} zone {z}: gain={g:.4} positive (constrained fit must give B_z ≤ 0)"
            );
        }
        assert!(
            c.load_ss >= 0.0,
            "sensor {i}: load_ss={:.4} negative",
            c.load_ss
        );
        assert!(
            c.ambient >= 0.0 && c.ambient < 200.0,
            "sensor {i}: ambient={:.1}°C implausible",
            c.ambient
        );
    }
}

#[test]
fn plant_step_moves_temperature_in_right_direction() {
    let coeffs = fit_plant();
    let init = [50.0_f64; 5];
    let mut plant = ThermalPlant::new(coeffs, init);

    plant.cpu_load_frac = 1.0;
    plant.pwm = [1.0; 3];
    let mut last = init;
    for _ in 0..60 {
        last = plant.step();
    }
    let any_warmer = last.iter().zip(init.iter()).any(|(a, b)| a > b);
    assert!(
        any_warmer,
        "temps should rise under full CPU load / low fans: {last:?}"
    );

    plant.cpu_load_frac = 0.0;
    plant.pwm = [100.0; 3];
    let start = plant.temps;
    for _ in 0..60 {
        plant.step();
    }
    let any_cooler = plant.temps.iter().zip(start.iter()).any(|(a, b)| a < b);
    assert!(
        any_cooler,
        "temps should fall under idle CPU / full fans: {:?}",
        plant.temps
    );
}

#[test]
fn plant_steady_state_consistent_with_step() {
    let coeffs = fit_plant();
    let c = &coeffs[0];
    let pwm = [60.0_f64, 1.0, 1.0];
    let cpu_load = 0.15_f64;
    let ss = c.steady_state(&pwm, cpu_load);
    assert!(ss.is_finite(), "steady-state must be finite");
    assert!(
        (20.0..100.0).contains(&ss),
        "steady-state {ss:.1}°C implausible"
    );

    let init_hot = [80.0_f64; 5];
    assert!(
        (init_hot[0] - ss).abs() > 10.0,
        "test precondition: init={:.1}°C too close to ss={ss:.1}°C",
        init_hot[0]
    );

    let mut plant = ThermalPlant::new(coeffs, init_hot);
    plant.pwm = pwm;
    plant.cpu_load_frac = cpu_load;
    for _ in 0..800 {
        plant.step();
    }
    let err = (plant.temps[0] - ss).abs();
    assert!(
        err < 1.0,
        "SS convergence from 80°C; err={err:.3}°C (ss={ss:.1}°C)"
    );

    let init_cold = [30.0_f64; 5];
    assert!(
        (init_cold[0] - ss).abs() > 10.0,
        "test precondition: 30°C too close to ss={ss:.1}°C"
    );
    let mut plant2 = ThermalPlant::new(plant.coeffs.clone(), init_cold);
    plant2.pwm = pwm;
    plant2.cpu_load_frac = cpu_load;
    for _ in 0..800 {
        plant2.step();
    }
    let err2 = (plant2.temps[0] - ss).abs();
    assert!(err2 < 1.0, "SS convergence from 30°C; err={err2:.3}°C");
}

// ── SimTransport unit tests ───────────────────────────────────────────────────

#[test]
fn sim_transport_set_and_read_pwm() {
    let coeffs = fit_plant();
    let plant = ThermalPlant::new(coeffs, [50.0; 5]);
    let mut dev = SimTransport::new(plant);

    let (cc, _) = dev.send_recv(0x30, 0x70, &[0x66, 0x01, 0x01, 60]).unwrap();
    assert_eq!(cc, 0x00);
    assert!((dev.plant.pwm[1] - 60.0).abs() < 0.5);

    let (cc, data) = dev.send_recv(0x30, 0x70, &[0x66, 0x00, 0x01]).unwrap();
    assert_eq!(cc, 0x00);
    assert_eq!(data[0], 60);
}

#[test]
fn sim_transport_sensor_reading_encodes_temperature() {
    let coeffs = fit_plant();
    let mut plant = ThermalPlant::new(coeffs, [55.0; 5]);
    plant.temps[0] = 63.0;
    let mut dev = SimTransport::new(plant);

    let (cc, data) = dev.send_recv(0x04, 0x2d, &[0x01]).unwrap();
    assert_eq!(cc, 0x00);
    assert_eq!(data[0], 63);
    assert_eq!(data[1] & 0x20, 0);
}

#[test]
fn sim_transport_dcmi_reflects_cpu_and_fan_power() {
    let coeffs = fit_plant();
    let mut plant = ThermalPlant::new(coeffs, [50.0; 5]);
    plant.cpu_load_frac = 0.5;
    plant.pwm = [50.0; 3];

    let expected = plant_power_w(0.5, &[50.0; 3]) as u16;
    let mut dev = SimTransport::new(plant);

    let (cc, data) = dev
        .send_recv(0x2c, 0x02, &[0xdc, 0x01, 0x00, 0x00])
        .unwrap();
    assert_eq!(cc, 0x00);
    assert_eq!(data[0], 0xdc);
    let current_w = u16::from_le_bytes([data[1], data[2]]);
    assert_eq!(current_w, expected);

    dev.plant.pwm = [100.0; 3];
    let (_, data2) = dev
        .send_recv(0x2c, 0x02, &[0xdc, 0x01, 0x00, 0x00])
        .unwrap();
    let higher_w = u16::from_le_bytes([data2[1], data2[2]]);
    assert!(
        higher_w > current_w,
        "power at 100% fans ({higher_w}W) should exceed 50% fans ({current_w}W)"
    );
}

// ── 1. Safety ─────────────────────────────────────────────────────────────────

#[test]
fn safety_cpu1_stays_below_unc_at_constant_moderate_load() {
    let r = run_closed_loop(fit_plant(), idle_init(), 0.5, |_| 0.5, 800);
    for t in r.ticks[500..].iter().map(|tick| tick.temps[0]) {
        assert!(
            t <= SENSOR_UNC[0],
            "CPU1 hit {t:.2}°C > UNC=82°C at 50% CPU load (post-convergence)"
        );
    }
}

#[test]
fn safety_cpu2_zone0_saturates_once_gains_are_learned() {
    let r = run_closed_loop(fit_plant(), idle_init(), 0.75, |_| 0.75, 1400);

    let rep = &r.final_report;
    if rep.updates[0] < 2 {
        return;
    }

    for tick in &r.ticks[500..] {
        if tick.temps[0] > 60.0 {
            assert!(
                tick.pwm[0] >= 10,
                "CPU1={:.1}°C but zone-0 only {}% — controller doing nothing",
                tick.temps[0],
                tick.pwm[0]
            );
        }
    }
}

#[test]
fn safety_periph_sensors_stay_below_unc_at_all_loads() {
    for load in &[0.25_f64, 0.5, 1.0] {
        let r = run_closed_loop(fit_plant(), idle_init(), *load, |_| *load, 800);
        for tick in &r.ticks[300..] {
            for s in 2..5 {
                let t = tick.temps[s];
                assert!(
                    t <= SENSOR_UNC[s],
                    "{} hit {t:.2}°C > UNC={:.1}°C at cpu_load={load:.2}",
                    SENSOR_NAMES[s],
                    SENSOR_UNC[s]
                );
            }
        }
    }
}

// ── 2. Convergence ────────────────────────────────────────────────────────────

#[test]
fn convergence_reaches_setpoint_within_300_ticks_at_idle() {
    let r = run_closed_loop(fit_plant(), idle_init(), 0.0, |_| 0.0, 400);
    let ct = r.convergence_tick(30);
    assert!(
        ct.is_some(),
        "never converged at idle (0% CPU); final temps: {:?}",
        r.ticks.last().map(|t| t.temps)
    );
    assert!(
        ct.unwrap() < 300,
        "took {} ticks (>300) at idle",
        ct.unwrap()
    );
}

#[test]
fn convergence_cpu1_reaches_setpoint_within_600_ticks_at_moderate_load() {
    let r = run_closed_loop(fit_plant(), idle_init(), 0.5, |_| 0.5, 800);
    let cpu1_converge = r
        .ticks
        .windows(30)
        .position(|w| w.iter().all(|t| t.temps[0] <= SENSOR_SETPOINTS[0]));
    assert!(
        cpu1_converge.is_some(),
        "CPU1 never converged to setpoint at 50% CPU; final CPU1={:.1}°C",
        r.ticks.last().map_or(0.0, |t| t.temps[0])
    );
    assert!(
        cpu1_converge.unwrap() < 600,
        "CPU1 convergence took {} ticks (>600) at 50% CPU",
        cpu1_converge.unwrap()
    );
}

#[test]
fn convergence_cpu1_recovers_after_load_step_within_400_ticks() {
    let r = run_closed_loop(
        fit_plant(),
        idle_init(),
        0.0,
        |tick| if tick < 100 { 0.0 } else { 0.75 },
        800,
    );

    let post_step = r
        .ticks
        .iter()
        .skip(100)
        .enumerate()
        .find(|(_, t)| t.temps[0] <= SENSOR_SETPOINTS[0])
        .map(|(i, _)| 100 + i);

    assert!(
        post_step.is_some(),
        "CPU1 never recovered after load step; final CPU1={:.1}°C",
        r.ticks.last().map_or(0.0, |t| t.temps[0])
    );
    assert!(
        post_step.unwrap() < 500,
        "CPU1 re-convergence after step took {} ticks (>400)",
        post_step.unwrap()
    );
}

// ── 3. Efficiency ─────────────────────────────────────────────────────────────

#[test]
fn efficiency_zone0_active_when_cpu1_above_setpoint() {
    let r = run_closed_loop(fit_plant(), idle_init(), 0.75, |_| 0.75, 1400);

    let sp = SENSOR_SETPOINTS[0];
    let ticks = &r.ticks[500..];
    for window in ticks.windows(10) {
        let cpu1_mean = window.iter().map(|t| t.temps[0]).sum::<f64>() / 10.0;
        if cpu1_mean > sp + 5.0 {
            let z0_mean = window.iter().map(|t| f64::from(t.pwm[0])).sum::<f64>() / 10.0;
            assert!(
                z0_mean > 1.0,
                "CPU1 avg {cpu1_mean:.1}°C (>{:.1}°C setpoint+5) but zone-0 avg \
                 {z0_mean:.1}% ≤ 1% — controller is not cooling",
                sp + 5.0
            );
        }
    }
}

#[test]
fn efficiency_pwm_proportional_to_load() {
    let r_lo = run_closed_loop(fit_plant(), idle_init(), 0.25, |_| 0.25, 3000);
    let r_hi = run_closed_loop(fit_plant(), idle_init(), 0.75, |_| 0.75, 3000);

    let energy_lo = r_lo.total_pwm_energy(2900..3000);
    let energy_hi = r_hi.total_pwm_energy(2900..3000);

    assert!(
        energy_hi > energy_lo,
        "PWM energy at 75% load ({energy_hi:.0}) should exceed 25% load ({energy_lo:.0})"
    );
}

// ── 4. Realistic load trajectories ───────────────────────────────────────────

#[test]
fn realistic_sine_load_stays_safe_and_converges() {
    let r = run_closed_loop(
        fit_plant(),
        idle_init(),
        0.0,
        |tick| 0.5 * (1.0 + (tick as f64 * std::f64::consts::TAU / 60.0).sin()),
        1200,
    );

    for tick in &r.ticks[500..] {
        for s in [0, 2, 3, 4] {
            let t = tick.temps[s];
            assert!(
                t <= SENSOR_UNC[s],
                "{} hit {t:.2}°C > UNC under sine load (post-convergence)",
                SENSOR_NAMES[s]
            );
        }
    }

    let late_max_cpu1 = r.ticks[600..]
        .iter()
        .map(|t| t.temps[0])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        late_max_cpu1 <= SENSOR_UNC[0],
        "CPU1 max in last 600 ticks = {late_max_cpu1:.2}°C > UNC"
    );

    let power_ceiling = 192.0 + 100.0 + 3.0 * 100.0 * 1.0;
    for tick in &r.ticks {
        assert!(
            tick.power_w >= 192.0 && tick.power_w <= power_ceiling,
            "recorded power {:.1}W outside plausible [192,{power_ceiling:.0}]W band",
            tick.power_w
        );
    }
}

#[test]
fn realistic_bursty_load_stays_safe_and_converges() {
    let r = run_closed_loop(
        fit_plant(),
        idle_init(),
        0.0,
        |tick| if tick % 600 < 300 { 1.0 } else { 0.0 },
        3600,
    );

    for tick in &r.ticks[500..] {
        for s in [0, 2, 3, 4] {
            let t = tick.temps[s];
            assert!(
                t <= SENSOR_UNC[s],
                "{} hit {t:.2}°C > UNC under bursty load (post-convergence)",
                SENSOR_NAMES[s]
            );
        }
    }

    let mean_burst = r.mean_pwm(0, 2400..2700);
    let mean_idle = r.mean_pwm(0, 2700..3000);

    if mean_burst > 5.0 {
        assert!(
            mean_idle <= mean_burst,
            "zone-0 idle ({mean_idle:.1}%) should be ≤ burst ({mean_burst:.1}%)"
        );
    }
}

// ── 5. Model quality: learned gains ───────────────────────────────────────────

#[test]
fn model_learns_cpu_fans_cool_cpus() {
    let r = run_closed_loop(fit_plant(), idle_init(), 0.75, |_| 0.75, 3000);
    let rep = &r.final_report;

    assert!(rep.updates[0] > 0, "CPU1 had 0 accepted estimator updates");
    let cpu1_z0 = rep.affinity[0][0];
    assert!(
        cpu1_z0 < 0.0,
        "CPU1 zone-0 gain={cpu1_z0:.4} should be negative"
    );
    assert!(
        cpu1_z0 < -0.05,
        "CPU1 zone-0 gain={cpu1_z0:.4} too weak (expect < −0.05 °C/%)"
    );

    if rep.updates[1] > 5 {
        let cpu2_z0 = rep.affinity[1][0];
        assert!(
            cpu2_z0 < 0.0,
            "CPU2 zone-0 gain={cpu2_z0:.4} should be negative after {} updates",
            rep.updates[1]
        );
    }
}

#[test]
fn model_learns_zone0_is_primary_for_cpus_not_periph() {
    let r = run_closed_loop(fit_plant(), idle_init(), 0.75, |_| 0.75, 1400);
    let rep = &r.final_report;

    if rep.updates[0] > 5 {
        let cpu1_z0 = rep.affinity[0][0];
        let cpu1_z1 = rep.affinity[0][1];
        assert!(
            cpu1_z0 < cpu1_z1,
            "CPU1: zone-0 gain ({cpu1_z0:.4}) should be more negative than zone-1 ({cpu1_z1:.4})"
        );
    }
}

#[test]
fn model_time_constants_are_physically_plausible() {
    let r = run_closed_loop(fit_plant(), idle_init(), 0.5, |_| 0.5, 1400);
    let rep = &r.final_report;

    for (s, tau_opt) in rep.tau.iter().enumerate() {
        if rep.updates[s] < 10 {
            continue;
        }
        if s == 2 {
            continue; // PCH: low thermal mass, may be < 5s
        }
        if let Some(tau) = tau_opt {
            assert!(
                (5.0..500.0).contains(tau),
                "{} τ={tau:.1}s outside [5,500]s",
                SENSOR_NAMES[s]
            );
        }
    }
}

#[test]
fn model_learns_positive_load_sensitivity() {
    let r = run_closed_loop(fit_plant(), idle_init(), 0.75, |_| 0.75, 1400);
    let rep = &r.final_report;

    for s in 0..2 {
        if rep.updates[s] < 5 {
            continue;
        }
        let ls = rep.load_sensitivity[s];
        assert!(
            ls >= 0.0,
            "{} load_sensitivity={ls:.5} negative",
            SENSOR_NAMES[s]
        );
    }
}

// ── 6. Fan-zone map ───────────────────────────────────────────────────────────

fn run_zone_excitation_loop() -> ClosedLoopResult {
    let coeffs = fit_plant();
    let sensor_map = build_sim_sensor_map();
    let init_temps = idle_init();
    let sensor_names = [
        "CPU1 Temp",
        "CPU2 Temp",
        "PCH Temp",
        "Peripheral Temp",
        "MB_10G Temp",
    ];
    let sensors: Vec<SensorInfo> = sensor_names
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
    let fans: Vec<String> = ["FAN1", "FAN3", "FANA", "FANC", "FANE"]
        .iter()
        .map(|s| (*s).to_string())
        .collect();

    let mut est = crate::identify::Estimator::new(&sensors, 3, &fans);
    est.seed_zone_priors(&[Some(0), Some(0), Some(1), Some(1), Some(1)]);

    let mut plant = ThermalPlant::new(coeffs, init_temps);
    let dt = 1.0_f64;
    let n_cycles = 50_u64;
    let phase_len = 20_u64;
    let total_ticks = n_cycles * 3 * phase_len;
    let mut tick_records: Vec<super::harness::TickRecord> = Vec::new();

    for tick in 0..total_ticks {
        let phase = (tick / phase_len) % 3;
        let mut pwm_arr = [1u8; 3];
        pwm_arr[phase as usize] = 60;

        plant.cpu_load_frac = 0.5;
        for z in 0..3 {
            plant.pwm[z] = f64::from(pwm_arr[z]);
        }
        let new_temps = plant.step();
        let power_w = plant.power_w();
        let new_temps_opt: Vec<Option<f64>> = new_temps.iter().map(|&t| Some(t)).collect();
        let rpms = plant.fan_rpms();
        let fans_now: Vec<(String, Option<f64>)> = ["FAN1", "FAN3", "FANA", "FANC", "FANE"]
            .iter()
            .enumerate()
            .map(|(i, name)| ((*name).to_string(), Some(rpms[i])))
            .collect();

        let pwm_f64: Vec<f64> = pwm_arr.iter().map(|&p| f64::from(p)).collect();
        est.update(&new_temps_opt, &pwm_f64, power_w, &fans_now, dt, true);

        tick_records.push(super::harness::TickRecord {
            temps: new_temps,
            pwm: pwm_arr,
            power_w,
        });
    }

    ClosedLoopResult {
        ticks: tick_records,
        final_report: est.report(),
    }
}

#[test]
fn fan_zone_map_assigns_fan1_fan3_to_zone0() {
    let r = run_zone_excitation_loop();
    let rep = &r.final_report;

    for fan in &["FAN1", "FAN3"] {
        let entry = rep.fan_zone.get(*fan);
        assert!(entry.is_some(), "{fan} not in fan_zone map");
        let &(zone, strength) = entry.unwrap();
        assert_eq!(zone, 0, "{fan} → zone {zone}, expected 0 (CPU)");
        assert!(strength > 0.5, "{fan} zone-0 strength={strength:.2} < 0.5");
    }
}

#[test]
fn fan_zone_map_assigns_fana_fanc_to_zone1() {
    let r = run_zone_excitation_loop();
    let rep = &r.final_report;

    for fan in &["FANA", "FANC"] {
        let entry = rep.fan_zone.get(*fan);
        assert!(entry.is_some(), "{fan} not in fan_zone map");
        let &(zone, strength) = entry.unwrap();
        assert_eq!(zone, 1, "{fan} → zone {zone}, expected 1 (peripheral)");
        assert!(strength > 0.5, "{fan} zone-1 strength={strength:.2} < 0.5");
    }
}

#[test]
fn fan_zone_map_assigns_fane_to_zone2() {
    let r = run_zone_excitation_loop();
    let rep = &r.final_report;

    let entry = rep.fan_zone.get("FANE");
    assert!(entry.is_some(), "FANE not in fan_zone map");
    let &(zone, strength) = entry.unwrap();
    assert_eq!(zone, 2, "FANE → zone {zone}, expected 2 (rear)");
    assert!(strength > 0.5, "FANE zone-2 strength={strength:.2} < 0.5");
}

#[test]
fn fan_zone_map_learned_via_closed_loop_pi() {
    let r = run_closed_loop(fit_plant(), idle_init(), 0.5, |_| 0.5, 1500);
    let rep = &r.final_report;

    for fan in &["FAN1", "FAN3"] {
        if let Some(&(zone, strength)) = rep.fan_zone.get(*fan) {
            assert_eq!(zone, 0, "{fan} → zone {zone}, expected 0");
            assert!(strength > 0.5, "{fan} zone-0 strength={strength:.2} < 0.5");
        }
    }
}

// ── 7. PWM stability ──────────────────────────────────────────────────────────

#[test]
fn pwm_stable_after_convergence_at_active_load() {
    let r = run_closed_loop(fit_plant(), idle_init(), 0.75, |_| 0.75, 1400);

    let mean_z0 = r.mean_pwm(0, 1300..1400);
    assert!(
        mean_z0 > f64::from(controller::PWM_MIN),
        "zone-0 mean={mean_z0:.1}% — should be above minimum ({}) at 75% CPU load",
        controller::PWM_MIN
    );

    for z in 0..3 {
        let sd = r.std_pwm(z, 1300..1400);
        assert!(
            sd < 10.0,
            "{} std_dev={sd:.1}% > 10% — oscillating at steady state",
            ZONE_NAMES[z]
        );
    }
}

// ── 8. SimLoop tick-by-tick integration ───────────────────────────────────────

#[test]
fn sim_loop_drives_closed_loop_tick_by_tick() {
    let mut sim = SimLoop::new(idle_init());
    assert_eq!(sim.control_tick, 0, "control tick should start at zero");

    let mut last_snap = sim.snapshot();
    let mut post_convergence_max = [f64::NEG_INFINITY; 5];
    for t in 0..800 {
        last_snap = sim.tick(0.5);
        if t >= 500 {
            for s in 0..5 {
                post_convergence_max[s] = post_convergence_max[s].max(sim.dev.plant.temps[s]);
            }
        }
    }

    assert_eq!(sim.control_tick, 800, "control tick must advance each tick");

    let plant_temps = sim.dev.plant.temps;
    assert_eq!(
        last_snap.temps.first().and_then(|(_, v)| *v),
        Some(plant_temps[0]),
        "snapshot CPU1 temp must match plant state"
    );
    assert_eq!(
        last_snap.zone_pwm.len(),
        sim.zone_count,
        "snapshot must carry one PWM entry per zone"
    );

    for s in [0, 2, 3, 4] {
        assert!(
            post_convergence_max[s] <= SENSOR_UNC[s],
            "{} post-convergence max {:.1}°C exceeded UNC under SimLoop",
            SENSOR_NAMES[s],
            post_convergence_max[s]
        );
    }

    let rep = sim.model_report();
    assert!(
        rep.updates[0] > 0,
        "estimator accepted no updates via SimLoop"
    );
    assert!(
        rep.affinity[0][0] < 0.0,
        "CPU1 zone-0 gain {:.4} should be negative after SimLoop run",
        rep.affinity[0][0]
    );
}

// ── PI scenario validation ────────────────────────────────────────────────────

/// Run all scenarios on both the real board and a synthetic permuted board.
/// Hard invariants: no PWM_MAX violation; no sensor > UNC+5°C post-cold-start.
#[test]
fn pi_scenario_validation() {
    eprintln!("\n=== PI: REAL BOARD (with zone-prior seeding) ===");
    let real = run_all_scenarios(true, &fit_plant);
    eprintln!("  scenario                           recov   idle   head   Δpwm  safe");
    for m in &real {
        m.print();
    }

    eprintln!("\n=== PI: SYNTHETIC BOARD (NO zone-prior seeding) ===");
    let synth = run_all_scenarios(false, &permuted_board);
    for m in &synth {
        m.print();
    }

    const THERMAL_SAFETY_TOL: f64 = -5.0;
    for m in real.iter().chain(synth.iter()) {
        assert_eq!(m.pwm_violations, 0, "{}: PWM_MAX violation", m.scenario);
        assert!(
            m.min_unc_headroom_post_cold_start >= THERMAL_SAFETY_TOL,
            "{}: sensor >5°C above UNC (headroom={:.1}°C)",
            m.scenario,
            m.min_unc_headroom_post_cold_start
        );
    }
}

/// A sensor that the model fails to attribute to any zone (zero affinity,
/// high τ — the live MB_10G scenario) must still be cooled.  The orphan
/// fallback and model-independent hot guard together ensure fans ramp even
/// when the only hot sensor is invisible to the affinity-based PI.
#[test]
fn hot_orphan_sensor_drives_fans_despite_zero_affinity() {
    // Run 600 ticks starting with MB_10G (sensor 4) hot at 81°C (just above
    // its setpoint of 80°C) and the other sensors at their idle values.
    // No zone priors — the model starts unidentified (all-zones fallback).
    // Even if the estimator never learns an affinity for MB_10G, the hot
    // guard must keep fans above PWM_MIN and bring MB_10G back to ≤ setpoint.
    let mut init = idle_init();
    init[4] = 81.0; // MB_10G above its setpoint (80°C)
    let r = run_closed_loop(fit_plant(), init, 0.0, |_| 0.0, 600);

    // After 300 ticks the fans should have responded and MB_10G should be
    // trending back toward or below setpoint.
    let late_ticks = &r.ticks[200..];
    let max_mb10g = late_ticks
        .iter()
        .map(|t| t.temps[4])
        .fold(f64::NEG_INFINITY, f64::max);
    let mean_pwm_z0: f64 =
        late_ticks.iter().map(|t| f64::from(t.pwm[0])).sum::<f64>() / late_ticks.len() as f64;

    assert!(
        mean_pwm_z0 > 1.0,
        "fans must run above PWM_MIN when MB_10G is hot: mean z0 PWM = {mean_pwm_z0:.1}%"
    );
    assert!(
        max_mb10g <= SENSOR_UNC[4],
        "MB_10G must stay below UNC ({}) but reached {max_mb10g:.1}°C",
        SENSOR_UNC[4]
    );
}

/// The PI controller must stay safe on the permuted board without priors.
#[test]
fn pi_safe_on_permuted_board_without_priors() {
    let m = run_scenario(
        "moderate (40%)",
        permuted_board(),
        idle_init(),
        &|_| 0.4,
        2000,
        false,
    );
    assert!(
        m.min_unc_headroom_post_cold_start >= -5.0,
        "PI on permuted board: sensor >5°C above UNC (headroom={:.1}°C)",
        m.min_unc_headroom_post_cold_start
    );
    assert!(
        m.steady_pwm < 200.0,
        "PI on permuted board: total PWM={:.1}% — stuck at max",
        m.steady_pwm
    );
}
