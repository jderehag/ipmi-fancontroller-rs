//! Thermal plant model: ARX coefficients, OLS/NNLS fitting, fan & power models.
//!
//! The experiment data lives in `data/experiment.csv` (embedded at compile time
//! via `include_bytes!`).  All functions here are pure and hardware-free.

// ── OLS helpers ───────────────────────────────────────────────────────────────

/// Solve the normal equations `(AᵀA + λI)θ = AᵀY` for `θ`.
///
/// Ridge parameter `lambda` prevents ill-conditioning when regressors are
/// collinear.  With `lambda = 0` this is plain OLS.
pub(super) fn ridge_solve(a: &[Vec<f64>], y: &[f64], lambda: f64) -> Vec<f64> {
    let n = a.len();
    let p = a[0].len();
    // AᵀA
    let mut ata = vec![vec![0f64; p]; p];
    for row in a {
        for i in 0..p {
            for j in 0..p {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    // Ridge: add λ to diagonal
    for i in 0..p {
        ata[i][i] += lambda;
    }
    // AᵀY
    let mut aty = vec![0f64; p];
    for (row, &yi) in a.iter().zip(y) {
        for j in 0..p {
            aty[j] += row[j] * yi;
        }
    }
    // Gaussian elimination with partial pivoting
    let mut aug: Vec<Vec<f64>> = (0..p)
        .map(|i| {
            let mut row = ata[i].clone();
            row.push(aty[i]);
            row
        })
        .collect();
    for col in 0..p {
        // Pivot
        let pivot =
            (col..p).max_by(|&a, &b| aug[a][col].abs().partial_cmp(&aug[b][col].abs()).unwrap());
        if let Some(pivot) = pivot {
            aug.swap(col, pivot);
        }
        let diag = aug[col][col];
        if diag.abs() < 1e-15 {
            continue;
        }
        for row in (col + 1)..p {
            let factor = aug[row][col] / diag;
            for k in col..=p {
                let val = aug[col][k];
                aug[row][k] -= factor * val;
            }
        }
    }
    // Back-substitution
    let mut theta = vec![0f64; p];
    for i in (0..p).rev() {
        let mut sum = aug[i][p];
        for j in (i + 1)..p {
            sum -= aug[i][j] * theta[j];
        }
        theta[i] = if aug[i][i].abs() > 1e-15 {
            sum / aug[i][i]
        } else {
            0.0
        };
    }
    let _ = n; // used through loop above
    theta
}

// ── CSV parser ────────────────────────────────────────────────────────────────

/// One row of experiment.csv as needed for fitting.
pub(super) struct CsvRow {
    pub(super) step_id: i32,
    /// CPU load fraction `[0, 1]` derived from the `phase` column:
    /// `idle` → 0.0, `cpu_50` → 0.5, `cpu_100` → 1.0.
    pub(super) cpu_load: f64,
    pub(super) step_done: String,
    pub(super) wall_dt_s: f64,
    pub(super) act_pwm: [f64; 3],
    pub(super) temps: [f64; 5], // CPU1, CPU2, PCH, Peripheral, MB_10G
    pub(super) fans: [f64; 5],  // FAN1, FAN3, FANA, FANC, FANE
}

pub(super) fn parse_csv(bytes: &[u8]) -> Vec<CsvRow> {
    let text = std::str::from_utf8(bytes).unwrap_or("");
    let mut lines = text.lines();
    let header: Vec<&str> = match lines.next() {
        Some(h) => h.split(',').collect(),
        None => return Vec::new(),
    };
    let idx =
        |name: &str| -> usize { header.iter().position(|&h| h == name).unwrap_or(usize::MAX) };
    let i_step = idx("step_id");
    let i_phase = idx("phase");
    let i_done = idx("step_done");
    let i_dt = idx("wall_dt_s");
    let i_pwm = [idx("act_pwm_z0"), idx("act_pwm_z1"), idx("act_pwm_z2")];
    let i_temps = [
        idx("CPU1_Temp"),
        idx("CPU2_Temp"),
        idx("PCH_Temp"),
        idx("Peripheral_Temp"),
        idx("MB_10G_Temp"),
    ];
    let i_fans = [
        idx("FAN1"),
        idx("FAN3"),
        idx("FANA"),
        idx("FANC"),
        idx("FANE"),
    ];

    fn pf(fields: &[&str], i: usize) -> f64 {
        if i == usize::MAX {
            return f64::NAN;
        }
        fields
            .get(i)
            .and_then(|s| s.parse().ok())
            .unwrap_or(f64::NAN)
    }

    lines
        .filter_map(|line| {
            let f: Vec<&str> = line.split(',').collect();
            if f.len() < 10 {
                return None;
            }
            let step_id: i32 = f.get(i_step).and_then(|s| s.parse().ok()).unwrap_or(-99);
            let phase = f.get(i_phase).copied().unwrap_or("");
            let cpu_load = match phase {
                "idle" => 0.0_f64,
                "cpu_50" => 0.5,
                "cpu_100" => 1.0,
                _ => return None,
            };
            let step_done = f.get(i_done).unwrap_or(&"").to_string();
            let wall_dt_s = pf(&f, i_dt);
            let act_pwm = [pf(&f, i_pwm[0]), pf(&f, i_pwm[1]), pf(&f, i_pwm[2])];
            let temps = [
                pf(&f, i_temps[0]),
                pf(&f, i_temps[1]),
                pf(&f, i_temps[2]),
                pf(&f, i_temps[3]),
                pf(&f, i_temps[4]),
            ];
            let fans = [
                pf(&f, i_fans[0]),
                pf(&f, i_fans[1]),
                pf(&f, i_fans[2]),
                pf(&f, i_fans[3]),
                pf(&f, i_fans[4]),
            ];
            Some(CsvRow {
                step_id,
                cpu_load,
                step_done,
                wall_dt_s,
                act_pwm,
                temps,
                fans,
            })
        })
        .collect()
}

// ── Plant coefficients ────────────────────────────────────────────────────────

/// Per-sensor ARX(1) coefficients for the thermal plant.
///
/// The model is parameterised in **steady-state** form to avoid the
/// `1/(1−α)` amplification that makes OLS-fitted `beta0` unreliable when
/// `α ≈ 1`:
///
/// ```text
/// T(t) = α·T(t−1) + (1−α)·[ambient + load_ss·cpu_load + Σ_z B_z·PWM_z]
/// ```
///
/// where:
/// - `ambient`  — baseline temperature at zero CPU load and zero PWM (°C)
/// - `load_ss`  — steady-state temperature rise per unit cpu_load (°C per 1.0)
/// - `B_z`      — steady-state cooling gain for zone z (°C per % PWM, ≤ 0)
#[derive(Debug, Clone)]
pub struct PlantSensorCoeffs {
    pub alpha: f64,
    /// Steady-state baseline temperature at cpu_load=0, PWM=0 (°C).
    pub ambient: f64,
    /// Steady-state temperature rise per unit cpu_load (°C / 1.0, ≥ 0).
    pub load_ss: f64,
    /// Steady-state cooling gains per zone (°C / % PWM, ≤ 0).
    pub gain_z: [f64; 3],
}

impl PlantSensorCoeffs {
    /// Predict next temperature given current temp, previous PWM and cpu_load.
    #[inline]
    pub fn step(&self, t_prev: f64, pwm: &[f64; 3], cpu_load: f64) -> f64 {
        let ss = self.ambient
            + self.load_ss * cpu_load
            + self.gain_z[0] * pwm[0]
            + self.gain_z[1] * pwm[1]
            + self.gain_z[2] * pwm[2];
        self.alpha * t_prev + (1.0 - self.alpha) * ss
    }

    /// Steady-state temperature at constant PWM and cpu_load.
    pub fn steady_state(&self, pwm: &[f64; 3], cpu_load: f64) -> f64 {
        self.ambient
            + self.load_ss * cpu_load
            + self.gain_z[0] * pwm[0]
            + self.gain_z[1] * pwm[1]
            + self.gain_z[2] * pwm[2]
    }

    /// Cooling gain for zone z (°C per % PWM, ≤ 0).
    pub fn zone_gain(&self, z: usize) -> f64 {
        self.gain_z[z]
    }

    /// Time constant τ (seconds, at dt = 1 s).
    pub fn tau(&self) -> f64 {
        if self.alpha <= 0.0 || self.alpha >= 1.0 {
            return f64::NAN;
        }
        -1.0 / self.alpha.ln()
    }
}

/// Solve the non-negative least squares problem `min ‖Ax − b‖²  s.t. x ≥ 0`
/// using the Lawson-Hanson active-set algorithm.
pub(super) fn nnls(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let m = a.len();
    let n = if m == 0 { 0 } else { a[0].len() };

    let mut ata = vec![vec![0.0_f64; n]; n];
    let mut atb = vec![0.0_f64; n];
    for i in 0..m {
        for j in 0..n {
            atb[j] += a[i][j] * b[i];
            for k in 0..n {
                ata[j][k] += a[i][j] * a[i][k];
            }
        }
    }

    let mut x = vec![0.0_f64; n];
    let mut passive = vec![false; n];

    let w_vec = |x: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|j| atb[j] - (0..n).map(|k| ata[j][k] * x[k]).sum::<f64>())
            .collect()
    };

    for _outer in 0..50 {
        let w = w_vec(&x);
        let best = (0..n)
            .filter(|&j| !passive[j])
            .max_by(|&a, &b| w[a].partial_cmp(&w[b]).unwrap_or(std::cmp::Ordering::Equal));
        let Some(t) = best else { break };
        if w[t] <= 1e-10 {
            break;
        }
        passive[t] = true;

        loop {
            let pass: Vec<usize> = (0..n).filter(|&j| passive[j]).collect();
            let p = pass.len();
            let ata_p: Vec<Vec<f64>> = pass
                .iter()
                .map(|&j| pass.iter().map(|&k| ata[j][k]).collect())
                .collect();
            let atb_p: Vec<f64> = pass.iter().map(|&j| atb[j]).collect();
            let s_p = ridge_solve(&ata_p, &atb_p, 1e-12);

            if s_p.iter().all(|&v| v > 0.0) {
                for (i, &j) in pass.iter().enumerate() {
                    x[j] = s_p[i];
                }
                break;
            }

            let alpha = pass
                .iter()
                .enumerate()
                .filter(|&(i, &j)| s_p[i] <= 0.0 && x[j] > 0.0)
                .map(|(i, &j)| x[j] / (x[j] - s_p[i]))
                .fold(f64::INFINITY, f64::min);
            let alpha = if alpha.is_infinite() {
                0.5
            } else {
                alpha.min(1.0)
            };

            for (i, &j) in pass.iter().enumerate() {
                x[j] += alpha * (s_p[i] - x[j]);
                if x[j] < 1e-12 {
                    x[j] = 0.0;
                    passive[j] = false;
                }
            }
            for j in 0..p {
                if passive[pass[j]] && x[pass[j]] < 1e-12 {
                    x[pass[j]] = 0.0;
                    passive[pass[j]] = false;
                }
            }
        }
    }
    x
}

/// Fit per-sensor ARX coefficients from the embedded experiment CSV.
///
/// # Model
///
/// ```text
/// T(t) = α·T(t−1) + (1−α)·[ambient + load_ss·cpu_load + Σ_z B_z·PWM_z]
/// ```
///
/// Returns one [`PlantSensorCoeffs`] per sensor:
/// `[CPU1, CPU2, PCH, Peripheral, MB_10G]`.
pub fn fit_plant() -> [PlantSensorCoeffs; 5] {
    let bytes = include_bytes!("data/experiment.csv");
    let rows = parse_csv(bytes);
    let rows: Vec<&CsvRow> = rows.iter().filter(|r| r.step_done != "aborted").collect();

    let mut t_prev_s: [Vec<f64>; 5] = Default::default();
    let mut cl_prev_s: [Vec<f64>; 5] = Default::default();
    let mut pwm_prev_s: [Vec<[f64; 3]>; 5] = Default::default();
    let mut t_now_s: [Vec<f64>; 5] = Default::default();

    for window in rows.windows(2) {
        let prev = window[0];
        let cur = window[1];
        if prev.step_id != cur.step_id {
            continue;
        }
        let dt = cur.wall_dt_s;
        if dt.is_nan() || dt <= 0.0 || dt > 5.0 {
            continue;
        }
        for s in 0..5 {
            let tp = prev.temps[s];
            let tn = cur.temps[s];
            if tp.is_nan() || tn.is_nan() {
                continue;
            }
            t_prev_s[s].push(tp);
            cl_prev_s[s].push(prev.cpu_load);
            pwm_prev_s[s].push(prev.act_pwm);
            t_now_s[s].push(tn);
        }
    }

    let default_coeff = PlantSensorCoeffs {
        alpha: 0.97,
        ambient: 50.0,
        load_ss: 10.0,
        gain_z: [0.0; 3],
    };
    let mut result = [
        default_coeff.clone(),
        default_coeff.clone(),
        default_coeff.clone(),
        default_coeff.clone(),
        default_coeff,
    ];

    const N_ALPHA: usize = 150;

    for s in 0..5 {
        let tp = &t_prev_s[s];
        let cl = &cl_prev_s[s];
        let pw = &pwm_prev_s[s];
        let tn = &t_now_s[s];
        let n = tp.len();
        if n < 20 {
            continue;
        }

        let ols_alpha = {
            let phi_ols: Vec<Vec<f64>> = (0..n)
                .map(|i| vec![tp[i], 1.0, cl[i], pw[i][0], pw[i][1], pw[i][2]])
                .collect();
            let theta = ridge_solve(&phi_ols, tn, 1e-6);
            theta[0].clamp(0.5, 0.999)
        };

        let alpha_lo = (ols_alpha - 0.10).max(0.5);
        let alpha_hi = (ols_alpha + 0.10).min(0.999);

        let mut best_sse = f64::INFINITY;
        let mut best_alpha = ols_alpha;
        let mut best_ss_coef = [50.0_f64, 0.0, 0.0, 0.0, 0.0];

        for step in 0..N_ALPHA {
            let alpha = alpha_lo + (alpha_hi - alpha_lo) / (N_ALPHA - 1) as f64 * step as f64;
            let one_minus_a = 1.0 - alpha;

            let r: Vec<f64> = (0..n).map(|i| tn[i] - alpha * tp[i]).collect();

            let a_mat: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    vec![
                        one_minus_a,
                        one_minus_a * cl[i],
                        -one_minus_a * pw[i][0],
                        -one_minus_a * pw[i][1],
                        -one_minus_a * pw[i][2],
                    ]
                })
                .collect();

            let coef = nnls(&a_mat, &r);
            let sse: f64 = (0..n)
                .map(|i| {
                    let pred = alpha * tp[i]
                        + one_minus_a
                            * (coef[0] + coef[1] * cl[i]
                                - coef[2] * pw[i][0]
                                - coef[3] * pw[i][1]
                                - coef[4] * pw[i][2]);
                    (tn[i] - pred).powi(2)
                })
                .sum();

            if sse < best_sse {
                best_sse = sse;
                best_alpha = alpha;
                best_ss_coef = [coef[0], coef[1], coef[2], coef[3], coef[4]];
            }
        }

        result[s] = PlantSensorCoeffs {
            alpha: best_alpha,
            ambient: best_ss_coef[0],
            load_ss: best_ss_coef[1],
            gain_z: [-best_ss_coef[2], -best_ss_coef[3], -best_ss_coef[4]],
        };
    }

    result
}

// ── Fan RPM model ─────────────────────────────────────────────────────────────

/// Per-fan linear PWM→RPM ranges fitted from the CSV data.
/// Order: FAN1, FAN3, FANA, FANC, FANE.
pub(super) fn fit_fan_ranges(bytes: &[u8]) -> [(f64, f64); 5] {
    let rows = parse_csv(bytes);
    let rows: Vec<&CsvRow> = rows.iter().filter(|r| r.step_done != "aborted").collect();

    let mut lo = [f64::INFINITY; 5];
    let mut hi = [f64::NEG_INFINITY; 5];
    for r in rows {
        for f in 0..5 {
            let v = r.fans[f];
            if !v.is_nan() && v > 0.0 {
                lo[f] = lo[f].min(v);
                hi[f] = hi[f].max(v);
            }
        }
    }
    let mut ranges = [(1000.0_f64, 13500.0_f64); 5];
    for f in 0..5 {
        if lo[f].is_finite() && hi[f] > lo[f] {
            ranges[f] = (lo[f], hi[f]);
        }
    }
    ranges
}

/// Convert PWM% → RPM using a linear map between the observed min/max.
pub(super) fn pwm_to_rpm(pwm_frac: f64, lo: f64, hi: f64) -> f64 {
    (lo + (hi - lo) * pwm_frac.clamp(0.0, 1.0)).max(lo)
}

// ── Power model ───────────────────────────────────────────────────────────────

const P_BASE: f64 = 192.0;
const P_CPU_MID: f64 = 60.0;
const P_CPU_FULL: f64 = 40.0;
const P_Z0_PER_PCT: f64 = 1.00;
const P_Z1_PER_PCT: f64 = 0.94;
const P_Z2_PER_PCT: f64 = 0.68;

/// Compute total system power (W) from CPU load fraction [0,1] and zone PWMs.
///
/// This is the quantity the real DCMI `Get Power Reading` command returns.
/// Power is an **output** — never fed back into temperature equations.
pub fn plant_power_w(cpu_load: f64, pwm: &[f64; 3]) -> f64 {
    let u = cpu_load.clamp(0.0, 1.0);
    let cpu_w = if u <= 0.5 {
        P_CPU_MID * (u / 0.5)
    } else {
        P_CPU_MID + P_CPU_FULL * ((u - 0.5) / 0.5)
    };
    P_BASE + cpu_w + P_Z0_PER_PCT * pwm[0] + P_Z1_PER_PCT * pwm[1] + P_Z2_PER_PCT * pwm[2]
}

// ── Thermal plant ─────────────────────────────────────────────────────────────

/// Simulated thermal plant.  Holds the ARX state and advances one tick at a time.
pub struct ThermalPlant {
    pub coeffs: [PlantSensorCoeffs; 5],
    /// Current sensor temperatures: [CPU1, CPU2, PCH, Peripheral, MB_10G].
    pub temps: [f64; 5],
    /// Current zone PWM (%), used as lagged input for the ARX next tick.
    pub pwm: [f64; 3],
    /// CPU utilisation fraction [0, 1].
    pub cpu_load_frac: f64,
    /// Fan RPM (min, max) per fan: FAN1, FAN3, FANA, FANC, FANE.
    fan_ranges: [(f64, f64); 5],
    /// Zone assignment per fan (0..5 → zone 0/1/2).
    fan_zones: [usize; 5],
}

impl ThermalPlant {
    /// Construct a plant from fitted coefficients and an initial temperature state.
    pub fn new(coeffs: [PlantSensorCoeffs; 5], init_temps: [f64; 5]) -> Self {
        let bytes = include_bytes!("data/experiment.csv");
        Self {
            coeffs,
            temps: init_temps,
            pwm: [50.0; 3],
            cpu_load_frac: 0.0,
            fan_ranges: fit_fan_ranges(bytes),
            fan_zones: [0, 0, 1, 1, 2],
        }
    }

    /// Compute current total system power (W).
    pub fn power_w(&self) -> f64 {
        plant_power_w(self.cpu_load_frac, &self.pwm)
    }

    /// Advance the plant by one tick.  Updates `self.temps` and returns the new values.
    pub fn step(&mut self) -> [f64; 5] {
        let cpu_load = self.cpu_load_frac;
        let pwm = self.pwm;
        let mut next = [0.0_f64; 5];
        for s in 0..5 {
            next[s] = self.coeffs[s].step(self.temps[s], &pwm, cpu_load);
        }
        self.temps = next;
        next
    }

    /// Fan RPMs given the current zone PWM settings.
    pub fn fan_rpms(&self) -> [f64; 5] {
        let mut rpms = [0.0_f64; 5];
        for f in 0..5 {
            let zone = self.fan_zones[f];
            let frac = self.pwm[zone] / 100.0;
            let (lo, hi) = self.fan_ranges[f];
            rpms[f] = pwm_to_rpm(frac, lo, hi);
        }
        rpms
    }
}
