#!/usr/bin/env python3
"""
Fit a per-sensor first-order ARX plant model from experiment.csv.

Model per sensor s:
    T_s(t) = α_s·T_s(t−1) + β0_s + Σ_z β_z_s·PWM_z(t−1) + β_load_s·W(t−1)

Uses the same structure as the Rust Estimator so gains are directly comparable.
Fits by OLS on each sensor independently.

Outputs:
  - per-sensor fit diagnostics (τ, ambient, B[zone], B_load, R²)
  - a Rust-ready const block for src/sim.rs
"""

import csv
import math
import sys
from collections import defaultdict

import numpy as np

CSV_PATH = "experiment.csv"

# Sensor columns in the order used by the Rust model (MODEL_SENSORS in main.rs)
SENSORS = [
    "CPU1_Temp",
    "CPU2_Temp",
    "PCH_Temp",
    "Peripheral_Temp",
    "MB_10G_Temp",
]

# Fan columns in the order used by Rust MODEL_FANS
FAN_COLS = ["FAN1", "FAN3", "FANA", "FANC", "FANE"]

PWM_COLS = ["act_pwm_z0", "act_pwm_z1", "act_pwm_z2"]
N_ZONES = 3

# ── Load data ────────────────────────────────────────────────────────────────

rows = list(csv.DictReader(open(CSV_PATH)))

# Drop pre_cool rows — those are all at 100% and bias the fan-gain estimate
rows = [r for r in rows if r["phase"] != "pre_cool"]
print(f"Rows after dropping pre_cool: {len(rows)}")

# Drop aborted step rows (they contain emergency-cool excursions)
rows = [r for r in rows if r["step_done"] != "aborted"]
print(f"Rows after dropping aborted: {len(rows)}")

# We need consecutive rows within the same step to form (T_prev, T_now) pairs.
# Sort by step_id then by elapsed_in_step_s to be safe.
rows.sort(key=lambda r: (int(r["step_id"]), float(r["elapsed_in_step_s"])))

# ── Build (T_prev, X_prev, T_now) design matrix per sensor ─────────────────
# Regressor φ = [T_prev, 1, PWM_z0_prev, PWM_z1_prev, PWM_z2_prev, W_prev]
# We only pair consecutive rows within the same step.

def to_f(r, col):
    v = r.get(col, "")
    if v == "" or v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return None

samples = defaultdict(list)   # sensor → list of (T_now, phi)

for i in range(1, len(rows)):
    prev, cur = rows[i - 1], rows[i]
    # Must be same step
    if prev["step_id"] != cur["step_id"]:
        continue

    dt = to_f(cur, "wall_dt_s")
    if dt is None or dt <= 0 or dt > 5.0:
        continue  # gap or missing

    # Inputs from previous tick (lagged, matching ARX convention)
    pwms = [to_f(prev, c) for c in PWM_COLS]
    load = to_f(prev, "power_w")
    if any(v is None for v in pwms) or load is None:
        continue

    for sensor in SENSORS:
        t_prev = to_f(prev, sensor)
        t_now = to_f(cur, sensor)
        if t_prev is None or t_now is None:
            continue
        phi = [t_prev, 1.0] + pwms + [load]
        samples[sensor].append((t_now, phi, dt))

print(f"\nSamples per sensor:")
for s in SENSORS:
    print(f"  {s}: {len(samples[s])}")

# ── OLS fit ────────────────────────────────────────────────────────────────
# We want to fit one ARX per dt value, but since the loop runs at ~1 s we
# fit a single model using the majority dt.  The α we recover is the discrete
# pole at the median dt; we then solve for τ from that.

print("\n" + "="*70)
print("Per-sensor OLS fit")
print("="*70)

MEDIAN_DT = 1.0  # approximate; use per-sample dt for residuals but fit as if 1 s

results = {}

for sensor in SENSORS:
    data = samples[sensor]
    if len(data) < 20:
        print(f"{sensor}: insufficient data ({len(data)} samples)")
        continue

    Y = np.array([d[0] for d in data])           # T(t)
    Phi = np.array([d[1] for d in data])          # [T_prev, 1, z0, z1, z2, load]
    # dts = np.array([d[2] for d in data])

    # OLS: theta = (Phi^T Phi)^{-1} Phi^T Y
    theta, residuals, rank, sv = np.linalg.lstsq(Phi, Y, rcond=None)

    Y_hat = Phi @ theta
    ss_res = np.sum((Y - Y_hat) ** 2)
    ss_tot = np.sum((Y - Y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    rmse = math.sqrt(ss_res / len(Y))

    alpha = float(theta[0])
    beta0 = float(theta[1])
    beta_z = [float(theta[2 + z]) for z in range(N_ZONES)]
    beta_load = float(theta[5])

    # Physical steady-state quantities
    one_minus_alpha = 1.0 - alpha
    if abs(one_minus_alpha) < 1e-9:
        tau = float("inf")
    else:
        if alpha > 0:
            tau = -MEDIAN_DT / math.log(alpha)
        else:
            tau = float("nan")
    ambient = beta0 / one_minus_alpha if abs(one_minus_alpha) > 1e-9 else float("nan")
    B_zone = [bz / one_minus_alpha for bz in beta_z]
    B_load = beta_load / one_minus_alpha

    results[sensor] = dict(
        alpha=alpha, beta0=beta0, beta_z=beta_z, beta_load=beta_load,
        tau=tau, ambient=ambient, B_zone=B_zone, B_load=B_load,
        r2=r2, rmse=rmse, n=len(data),
    )

    print(f"\n{sensor}  (n={len(data)}, R²={r2:.4f}, RMSE={rmse:.3f}°C)")
    print(f"  α={alpha:.6f}  τ={tau:.1f}s  ambient={ambient:.1f}°C")
    print(f"  B_zone = [z0={B_zone[0]:.4f}, z1={B_zone[1]:.4f}, z2={B_zone[2]:.4f}] °C/%")
    print(f"  B_load = {B_load:.5f} °C/W")
    print(f"  β raw  = [α={alpha:.6f}, β0={beta0:.5f}, βz={beta_z}, βL={beta_load:.6f}]")

# ── Fan RPM min/max for the fan model ──────────────────────────────────────
print("\n" + "="*70)
print("Fan RPM ranges (for SimTransport fan model)")
print("="*70)

fan_ranges = {}
for fan in FAN_COLS:
    vals = [to_f(r, fan) for r in rows]
    vals = [v for v in vals if v is not None and v > 0]
    if vals:
        lo, hi = min(vals), max(vals)
        fan_ranges[fan] = (lo, hi)
        print(f"  {fan}: [{lo:.0f}, {hi:.0f}] RPM")

# ── Rust const block ────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Rust PlantCoeffs const block (paste into src/sim.rs)")
print("="*70)

sensor_order = [s for s in SENSORS if s in results]

print("""
/// Per-sensor ARX coefficients fitted from collect/experiment.csv by
/// collect/fit_plant.py.  Sensor order matches `MODEL_SENSORS` in main.rs.
/// Model:  T(t) = alpha*T(t-1) + beta0 + sum_z(beta_z[z]*PWM_z(t-1)) + beta_load*W(t-1)
pub const PLANT_COEFFS: &[PlantSensorCoeffs] = &[""")

for sensor in sensor_order:
    r = results[sensor]
    bz = r["beta_z"]
    print(f"    // {sensor}  τ={r['tau']:.1f}s  R²={r['r2']:.4f}")
    print(f"    PlantSensorCoeffs {{")
    print(f"        alpha: {r['alpha']:.8f}_f64,")
    print(f"        beta0: {r['beta0']:.8f}_f64,")
    print(f"        beta_z: [{bz[0]:.8f}_f64, {bz[1]:.8f}_f64, {bz[2]:.8f}_f64],")
    print(f"        beta_load: {r['beta_load']:.8f}_f64,")
    print(f"    }},")

print("];")

print("""
/// Fan RPM ranges fitted from experiment.csv. Order: FAN1, FAN3, FANA, FANC, FANE.
pub const FAN_RPM_RANGES: &[(f64, f64)] = &[""")
for fan in FAN_COLS:
    if fan in fan_ranges:
        lo, hi = fan_ranges[fan]
        print(f"    ({lo:.0f}.0_f64, {hi:.0f}.0_f64),  // {fan}")
print("];")
