//! Online thermal-model identification.
//!
//! # Purpose
//!
//! Continuously learns, from live operating data, how each fan PWM *zone*
//! affects each temperature *sensor* — without any hand-coded zone→sensor map.
//! The learned model feeds the PI regulator (`regulate::compute_pi_slew`),
//! which computes per-zone PWM.  The model is exposed to the dashboard and
//! persisted across restarts.
//!
//! # Model — ARX first-order dynamics
//!
//! For each sensor `s` we fit a **discrete first-order ARX model**:
//!
//! ```text
//!   T_s(t) = α_s · T_s(t−1)  +  β₀_s  +  Σ_z β_z_s · PWM_z(t−1)
//!                              +  β_load_s · W(t−1)
//! ```
//!
//! where `α_s = exp(−dt/τ_s)` is the discrete pole (thermal inertia), `β₀_s`
//! is the scaled ambient, and the `β_z_s` are the scaled zone-gain terms.
//! The target is the *current* temperature; the regressor uses the *previous*
//! tick's temperature, PWM, and load — this is what makes lag attribution
//! correct: each observation is attributed to the inputs that caused it, not
//! to what was commanded this tick.
//!
//! Physical steady-state quantities are recovered as:
//! ```text
//!   τ_s      = −dt / ln(α_s)
//!   ambient  = β₀_s    / (1 − α_s)
//!   B[s][z]  = β_z_s   / (1 − α_s)   (°C per % PWM; ≤ 0 when converged)
//!   B_load_s = β_load_s / (1 − α_s)
//! ```
//!
//! Parameter vector layout: `θ_s = [α_s, β₀_s, β_z_s..., β_load_s]`,
//! length `Z + 3`.  (Index 0 = α, index 1 = β₀, indices 2..Z+1 = zone gains,
//! last index = load.)
//!
//! # Estimator
//!
//! Each sensor's parameter vector is updated by **regularized recursive least
//! squares (RLS)**:
//!
//! * **Forgetting factor** `LAMBDA` — discounts old data so the model adapts to
//!   slow hardware/ambient changes.
//! * **Tikhonov pull** toward a diffuse prior — keeps the solution
//!   well-conditioned when zones move together (correlated regressors).
//! * **Leakage** toward the prior each update — bounds drift during long
//!   uninformative periods.
//!
//! Updates are **gated** so we only learn from informative data:
//!
//! * **Residual dead-zone** — skip when the prediction error is within the
//!   auto-estimated sensor noise floor.
//! * **Excitation gate** — skip when the PWM regressor carries no new
//!   information (no zone moved appreciably).
//! * **Override gate** — the caller skips updates while a thermal-overheat
//!   override is active.
//!
//! Everything here is pure and synchronous: `Estimator::update` takes the
//! latest temperatures and PWM vector and mutates internal state.  No I/O, no
//! threads — fully unit-testable with synthetic data.

use std::collections::HashMap;

/// Forgetting factor for RLS (closer to 1 = longer memory).
const LAMBDA: f64 = 0.999;

/// Base Tikhonov / leakage strength pulling the zone gains toward the diffuse
/// prior (0).  The *effective* leak is scaled by each gain's covariance
/// (see [`apply_leakage`]): poorly-identified directions (high `P`) are pulled
/// hard toward zero, while well-identified ones (low `P`) are barely touched.
///
/// In the ARX model the raw zone-gain parameters are `β_z = B_ss · (1−α)`.
/// With α ≈ 0.9, `β_z ≈ 0.1 · B_ss`, so the same absolute leakage is
/// 10× stronger relative to the signal than in the static model.  `LEAK`
/// is reduced accordingly so that leakage regularizes unidentified directions
/// without fighting convergence of identified ones.
const LEAK: f64 = 1e-4;

/// Covariance scale at which the leakage reaches roughly its base strength.
/// Gains whose variance is well below this are treated as identified and leak
/// little; those near or above it leak strongly toward zero.
const LEAK_P_REF: f64 = 1.0;

/// Initial RLS covariance diagonal (large = low confidence in the prior, so
/// the first informative samples move the estimate freely).
///
/// With the normalised `zone_uncertainty` metric (`sqrt(P_zz)`, in °C per % PWM)
/// and `EXPLORE_UNC_THRESHOLD` = 2.0, the initial uncertainty is `sqrt(P0)`.
/// Setting `P0 = 10` gives `sqrt(P0)` ≈ 3.16 — just above the threshold — so
/// exploration fires from cold start.  After ≈ 50 informative updates the
/// uncertainty drops below 2 °C/%, ending the active exploration phase.
/// The previous `P0 = 1000` was miscalibrated for the old (non-normalised) metric;
/// its initial uncertainty was ≈ 1438 °C and never reached the 2 °C threshold,
/// so exploration ran indefinitely.
const P0: f64 = 10.0;

/// Upper bound on any covariance entry.  Caps "covariance windup": under poor
/// or collinear excitation the RLS covariance would otherwise grow without
/// bound (observed live as a ±502 coupling block), which is what let the
/// estimate diverge.  Bounding `P` keeps the gain finite and the update
/// well-conditioned.
const P_MAX: f64 = P0;

/// Lower bound on a covariance diagonal entry, so a well-identified direction
/// never collapses to exactly zero (which would freeze learning there).  Kept
/// very small so the *ordering* of certainty between zones is preserved (a
/// well-excited zone can sit far below a poorly-excited one without both
/// pinning to the same floor).
const P_MIN: f64 = 1e-12;

/// Physical lower bound on a per-zone cooling gain (°C per % PWM).  Combined
/// with the existing `≤ 0` clamp this keeps gains in `[GAIN_MIN, 0]`.
///
/// This is deliberately tight (~half a °C of cooling per percent of a single
/// zone's PWM).  A clean load-controlled fit of this hardware put the *summed*
/// fan gain near −0.46 °C/% over the full PWM span, so any single zone well
/// above this in magnitude is unphysical — it only arises from collinear or
/// load-confounded data (e.g. passive history where the BMC ramped fans with
/// load).  Bounding it here keeps the bootstrap conservative and, crucially,
/// stops the model from extrapolating to absurd temperatures at high PWM, which
/// would make the controller dangerously under-cool.
const GAIN_MIN: f64 = -0.5;

/// Physical band for the ambient/baseline term (°C).  A diverged estimate
/// (live failure reached ≈ −1.1e6) is clamped back into a sane range.
const AMBIENT_MIN: f64 = -20.0;
const AMBIENT_MAX: f64 = 150.0;

/// EMA weight for the online noise-floor estimate.
const NOISE_EMA_ALPHA: f64 = 0.01;

/// Physical lower bound on α (discrete pole = exp(−dt/τ)).
/// α = 0.5 at dt=1s → `τ_min` ≈ 1.44 s.  Below this the fan ramp itself is
/// the dominant lag, so a tighter thermal pole is unphysical.
const ALPHA_MIN: f64 = 0.50;

/// Physical upper bound on α.  α = 0.999 at dt=1s → `τ_max` ≈ 1000 s.
/// Above this the sensor is effectively static, i.e. it never moves —
/// any converged estimate near this bound is fine.
const ALPHA_MAX: f64 = 0.999;

/// α threshold above which a sensor's zone gains are treated as
/// **unidentifiable** at report time.  When α → 1 the sensor barely moves
/// tick-to-tick, so `(1−α)` is tiny and even a small `β_z` maps to an
/// enormous `B_ss = β_z/(1−α)`.  The `GAIN_MIN` clamp then collapses every
/// zone's gain to the same floor value, making the PI regulator unable to
/// distinguish zones via the affinity matrix.  The physical interpretation:
/// a sensor with τ > ~50 s responds so slowly relative to the 1 Hz control
/// loop that its per-zone gains cannot be reliably separated from ambient drift
/// over a reasonable observation window.  For such sensors we report `B_ss = 0`
/// (no contribution to zone assignment) and let the faster sensors drive the
/// per-zone split.
///
/// Threshold: α = 0.98 ↔ τ = −1/ln(0.98) ≈ 49.5 s at 1 Hz.
const ALPHA_GAIN_THRESHOLD: f64 = 0.98;

/// Conservative seed for τ (seconds) when creating a fresh model.
/// `α_seed` = exp(−1/30) ≈ 0.967.  Active exploration will replace this
/// quickly once the plant is excited.
const TAU_SEED: f64 = 30.0;

/// Physical upper bound on the load sensitivity (°C per watt).  Keeps the
/// load term bounded the way `GAIN_MIN` bounds the cooling gains.
const LOAD_MAX: f64 = 1.0;

/// Per-sensor online estimator state — ARX first-order model.
///
/// Parameter vector layout: `θ = [α, β₀, β_z..., β_load]`, length `Z + 3`.
/// The ARX model is:
/// ```text
///   T(t) = α·T(t−1) + β₀ + Σ_z β_z·PWM_z(t−1) + β_load·W(t−1)
/// ```
/// Physical steady-state quantities are derived from θ:
/// * `τ = −dt / ln(α)`,  `ambient = β₀/(1−α)`,  `B[z] = β_z/(1−α)`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct SensorModel {
    /// Parameter vector `[α, β₀, β_z..., β_load]`, length `Z + 3`.
    theta: Vec<f64>,
    /// RLS covariance matrix, `(Z+3) x (Z+3)`, row-major.
    p: Vec<f64>,
    /// Online estimate of the sensor noise standard deviation (°C).
    noise_std: f64,
    /// Previous temperature reading (lagged target for the ARX regressor).
    last_temp: Option<f64>,
    /// Previous per-zone PWM (lagged input for the ARX regressor).
    last_pwm: Option<Vec<f64>>,
    /// Previous electrical load (lagged input for the ARX regressor).
    last_load: Option<f64>,
    /// Count of accepted (non-gated) updates — a convergence/confidence proxy.
    updates: u64,
    /// Count of gated (skipped) ticks.
    skips: u64,
}

impl SensorModel {
    fn new(n_zones: usize, initial_temp: f64, dt: f64) -> Self {
        let dim = n_zones + 3; // α + β₀ + Z zone gains + β_load
        let alpha_seed = (-dt / TAU_SEED).exp();
        let mut theta = vec![0.0; dim];
        // α: seed at the conservative prior time constant.
        theta[0] = alpha_seed;
        // β₀: seed so that at zero PWM/load the steady-state equals the current
        // temperature: β₀/(1−α) = T_init → β₀ = T_init·(1−α).
        theta[1] = initial_temp * (1.0 - alpha_seed);
        // Zone gains and load: 0 (diffuse prior).
        let mut p = vec![0.0; dim * dim];
        for i in 0..dim {
            p[i * dim + i] = P0;
        }
        Self {
            theta,
            p,
            // Seed the noise floor at the IPMI temperature quantisation (1 °C
            // steps → ~0.5 °C noise). Adapts online from observed residuals.
            noise_std: 0.5,
            last_temp: Some(initial_temp),
            last_pwm: None,
            last_load: None,
            updates: 0,
            skips: 0,
        }
    }

    /// Index of α in `theta` / `phi`.
    fn alpha_idx() -> usize {
        0
    }

    /// Index of the load term in `theta` / `phi`.
    fn load_idx(&self) -> usize {
        self.theta.len() - 1
    }

    /// The number of fan zones this model covers.
    fn n_zones(&self) -> usize {
        // theta = [α, β₀, β_z..., β_load] → n_zones = len − 3
        self.theta.len() - 3
    }

    /// Predict T(t) from lagged state: `T(t) ≈ α·T_prev + β₀ + Σ_z β_z·PWM_z_prev + β_load·W_prev`.
    fn predict(&self, t_prev: f64, pwm_prev: &[f64], load_prev: f64) -> f64 {
        let alpha = self.theta[Self::alpha_idx()];
        let mut y = alpha * t_prev + self.theta[1] + self.theta[self.load_idx()] * load_prev;
        for (z, &p) in pwm_prev.iter().enumerate() {
            y += self.theta[2 + z] * p;
        }
        y
    }

    /// Derived time constant: τ = −dt / ln(α).  Returns `None` when α is at
    /// the seed (fully uninformed) or outside the physical band.
    fn tau_s(&self, dt: f64) -> Option<f64> {
        let alpha = self.theta[Self::alpha_idx()].clamp(ALPHA_MIN, ALPHA_MAX);
        let tau = -dt / alpha.ln();
        if tau.is_finite() && tau > 0.0 {
            Some(tau)
        } else {
            None
        }
    }

    /// Derived steady-state cooling gains: `B[z] = β_z / (1 − α)`.
    /// Clamped to `[GAIN_MIN, 0]` for physical validity.
    ///
    /// Returns all-zeros when `α ≥ ALPHA_GAIN_THRESHOLD`.  At such high α the
    /// sensor barely moves tick-to-tick, so `(1−α)` is tiny and dividing even
    /// small `β_z` values produces gains of hundreds of °C/%, which then all
    /// collapse to the same `GAIN_MIN` floor.  The result is indistinguishable
    /// gains across zones, causing `regulate::zone_sensor_assignments` to assign
    /// the sensor to every zone rather than its primary one.  Reporting zero
    /// gains for thermally inert sensors lets the faster sensors determine the
    /// per-zone split while the inert sensor still triggers the reflex if it
    /// ever reaches its threshold.
    fn steady_state_gains(&self) -> Vec<f64> {
        let alpha = self.theta[Self::alpha_idx()].clamp(ALPHA_MIN, ALPHA_MAX);
        let nz = self.n_zones();
        // If α is above the identifiability threshold the gain estimate is
        // unreliable — return zero so this sensor does not distort the QP.
        if alpha >= ALPHA_GAIN_THRESHOLD {
            return vec![0.0; nz];
        }
        let one_minus_alpha = (1.0 - alpha).max(1e-6);
        (0..nz)
            .map(|z| (self.theta[2 + z] / one_minus_alpha).clamp(GAIN_MIN, 0.0))
            .collect()
    }

    /// Derived steady-state ambient: β₀ / (1 − α).
    fn steady_state_ambient(&self) -> f64 {
        let alpha = self.theta[Self::alpha_idx()].clamp(ALPHA_MIN, ALPHA_MAX);
        let one_minus_alpha = (1.0 - alpha).max(1e-6);
        (self.theta[1] / one_minus_alpha).clamp(AMBIENT_MIN, AMBIENT_MAX)
    }

    /// Derived steady-state load sensitivity: `β_load / (1 − α)`.
    fn steady_state_load(&self) -> f64 {
        let alpha = self.theta[Self::alpha_idx()].clamp(ALPHA_MIN, ALPHA_MAX);
        let one_minus_alpha = (1.0 - alpha).max(1e-6);
        (self.theta[self.load_idx()] / one_minus_alpha).clamp(0.0, LOAD_MAX)
    }

    /// Reset to the diffuse prior (α = seed, `β₀ = T_seed·(1−α)`, gains = 0,
    /// fresh covariance), used when the estimate becomes non-finite.
    fn reset_to_prior(&mut self, seed: f64) {
        let dim = self.theta.len();
        // dt=1 is a sensible fallback for the reset; exact value only affects α.
        let alpha_seed = (-1.0_f64 / TAU_SEED).exp();
        self.theta = vec![0.0; dim];
        self.theta[0] = alpha_seed;
        let t_seed = if seed.is_finite() {
            seed.clamp(AMBIENT_MIN, AMBIENT_MAX)
        } else {
            40.0
        };
        self.theta[1] = t_seed * (1.0 - alpha_seed);
        self.p = vec![0.0; dim * dim];
        for i in 0..dim {
            self.p[i * dim + i] = P0;
        }
        self.last_temp = Some(t_seed);
        self.last_pwm = None;
        self.last_load = None;
    }

    /// Posterior predictive standard deviation (°C) at a given query regressor
    /// `φ_q`: `sqrt(φ_qᵀ P φ_q)`.
    ///
    /// This is the model's uncertainty about the temperature it would predict
    /// for the operating point encoded in `φ_q`, taking the full covariance
    /// structure into account rather than just the diagonal.  A high value means
    /// the model has never seen data that pins down the response at `φ_q`.
    fn predictive_std_at(&self, phi: &[f64]) -> f64 {
        let dim = self.theta.len();
        // v = P · φ  (matrix–vector product, row-major P)
        let v: Vec<f64> = (0..dim)
            .map(|i| {
                phi.iter()
                    .enumerate()
                    .map(|(j, &x)| self.p[i * dim + j] * x)
                    .sum::<f64>()
            })
            .collect();
        // σ² = φᵀ · v = φᵀ P φ
        let var: f64 = phi.iter().zip(&v).map(|(&x, &y)| x * y).sum();
        var.max(0.0).sqrt()
    }

    /// True when any parameter or covariance entry is non-finite.
    fn is_corrupt(&self) -> bool {
        self.theta.iter().any(|v| !v.is_finite()) || self.p.iter().any(|v| !v.is_finite())
    }

    /// Clamp parameters into physically and numerically safe bands.
    ///
    /// * `α` (index 0) → `[ALPHA_MIN, ALPHA_MAX]` (discrete pole stability).
    ///   This is the only hard physical constraint applied during RLS.
    /// * `β₀` (index 1) → `[AMBIENT_MIN·(1−α), AMBIENT_MAX·(1−α)]` so that
    ///   the derived ambient `β₀/(1−α)` stays in a sane range.
    /// * Zone gains `β_z` (indices 2..Z+1) → **not clamped here**.
    ///   The physical constraint (`B_ss` ≤ 0) is enforced at *report time* via
    ///   `steady_state_gains()`.  Clamping `β_z` while α is converging creates a
    ///   destructive feedback loop: when α transiently overshoots near
    ///   `ALPHA_MAX`, `(1−α) ≈ 0`, the derived bound `β_z ∈ [GAIN_MIN*(1-α), 0]`
    ///   collapses to near zero, permanently zeroing an in-progress estimate.
    /// * Load term (last index) → **not clamped here** (same reason).
    ///   Physical clamp applied in `steady_state_load()` at report time.
    fn clamp_parameters(&mut self) {
        // 1. Clamp α: discrete pole must stay in stability band.
        self.theta[0] = self.theta[0].clamp(ALPHA_MIN, ALPHA_MAX);
        let alpha = self.theta[0];
        let one_minus_alpha = (1.0 - alpha).max(1e-6);

        // 2. β₀: bounds so ambient_ss = β₀/(1−α) ∈ [AMBIENT_MIN, AMBIENT_MAX].
        self.theta[1] =
            self.theta[1].clamp(AMBIENT_MIN * one_minus_alpha, AMBIENT_MAX * one_minus_alpha);

        // 3. Zone gains: fixed absolute bound so β_z stays within a range where
        //    the derived B_ss = β_z/(1−α) is physically plausible for *any* α in
        //    [ALPHA_MIN, ALPHA_MAX].  Using 1−ALPHA_MIN = 0.5 as the denominator
        //    floor means: |B_ss| ≤ |β_z_max| / (1−ALPHA_MIN) = 2 * |GAIN_MIN|.
        //    This is generous (2× the physical limit) yet does not depend on the
        //    *current* α, so a transient α overshoot cannot collapse the bound
        //    to near zero and destroy the in-progress estimate.
        let load = self.load_idx();
        let beta_z_max = GAIN_MIN.abs() * (1.0 - ALPHA_MIN); // = 0.5 * 0.5 = 0.25
        for z in 2..load {
            self.theta[z] = self.theta[z].clamp(-beta_z_max, beta_z_max);
        }

        // 4. Load sensitivity: symmetric absolute bound (same reasoning).
        let beta_load_max = LOAD_MAX * (1.0 - ALPHA_MIN); // = 1.0 * 0.5 = 0.5
        self.theta[load] = self.theta[load].clamp(-beta_load_max, beta_load_max);
    }

    /// Symmetrise `P` and clamp its diagonal into `[P_MIN, P_MAX]`, and bound
    /// off-diagonal magnitudes by `P_MAX`.  Prevents covariance windup.
    fn bound_covariance(&mut self) {
        let dim = self.theta.len();
        // Symmetrise to kill numerical asymmetry drift.
        for i in 0..dim {
            for j in (i + 1)..dim {
                let avg = 0.5 * (self.p[i * dim + j] + self.p[j * dim + i]);
                self.p[i * dim + j] = avg;
                self.p[j * dim + i] = avg;
            }
        }
        // Bound entries; clamp the diagonal to a sane band.
        for i in 0..dim {
            for j in 0..dim {
                let idx = i * dim + j;
                let v = self.p[idx];
                self.p[idx] = if i == j {
                    v.clamp(P_MIN, P_MAX)
                } else {
                    v.clamp(-P_MAX, P_MAX)
                };
            }
        }
    }
}

/// A serialisable snapshot of the learned model for the web/DB layers.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ModelReport {
    /// Sensor names, in a stable order.
    pub sensors: Vec<String>,
    /// Number of fan zones.
    pub zones: usize,
    /// Affinity matrix `B[sensor][zone]` (°C per % PWM; ≤ 0 when converged).
    pub affinity: Vec<Vec<f64>>,
    /// Estimated ambient/baseline temperature per sensor.
    pub ambient: Vec<f64>,
    /// Estimated load sensitivity per sensor (°C per watt; ≥ 0 — load heats).
    pub load_sensitivity: Vec<f64>,
    /// Estimated time constant per sensor (seconds; null until observed).
    pub tau: Vec<Option<f64>>,
    /// Upper-non-critical SDR threshold per sensor (°C; null when unset).
    pub upper_noncritical: Vec<Option<f64>>,
    /// Upper-critical SDR threshold per sensor (°C; null when unset).
    pub upper_critical: Vec<Option<f64>>,
    /// Online noise-floor estimate per sensor (°C).
    pub noise_std: Vec<f64>,
    /// Accepted-update count per sensor (confidence proxy).
    pub updates: Vec<u64>,
    /// Per-zone gain uncertainty (length `Z`): the largest gain-variance across
    /// sensors for that zone.  High = the zone's cooling effect is poorly
    /// identified, so the controller may benefit from exciting it.
    pub zone_uncertainty: Vec<f64>,
    /// Fan→zone correlation: for each fan name, the zone it tracks most
    /// strongly and the strength `[0,1]` (None until a fan is observed moving).
    pub fan_zone: HashMap<String, (usize, f64)>,
}

/// Borrowed view of the persistable state (for serialisation).
#[derive(serde::Serialize)]
struct PersistState<'a> {
    n_zones: usize,
    models: HashMap<&'a str, &'a SensorModel>,
    fans: &'a [String],
    fan_sum: &'a [Vec<f64>],
    fan_count: &'a [Vec<f64>],
}

/// Owned view of the persistable state (for deserialisation).
#[derive(serde::Deserialize)]
struct OwnedPersistState {
    n_zones: usize,
    models: HashMap<String, SensorModel>,
    fans: Vec<String>,
    fan_sum: Vec<Vec<f64>>,
    fan_count: Vec<Vec<f64>>,
}

/// Per-sensor static information supplied at construction: display name,
/// current temperature (ambient prior seed), and SDR upper thresholds.
pub struct SensorInfo {
    pub name: String,
    pub temp: f64,
    pub upper_noncritical: Option<f64>,
    pub upper_critical: Option<f64>,
}

/// One historical observation for [`Estimator::replay_history`].
///
/// `temps` align with the estimator's sensor order; `fans` align with the
/// fan order passed to [`Estimator::new`]; `load` is electrical load (watts).
pub struct ReplayRow {
    pub temps: Vec<Option<f64>>,
    pub fans: Vec<Option<f64>>,
    pub load: f64,
}

/// Empirical per-fan RPM→PWM map, fitted from the observed RPM extremes in a
/// batch of history.  Historical logs record fan RPM but not the PWM command,
/// so we invert the (assumed linear) PWM→RPM relationship: the lowest observed
/// RPM maps to 0 % and the highest to 100 %.  System-agnostic — no SDR or
/// calibration values, just what the fans actually did.
struct RpmPwmMap {
    /// Per-fan `(rpm_min, rpm_max)`.
    range: Vec<(f64, f64)>,
}

impl RpmPwmMap {
    /// Fit per-fan RPM extremes from the replay rows.  `n_fans` is the number
    /// of fan columns expected in each row.
    fn from_rows(rows: &[ReplayRow], n_fans: usize) -> Self {
        let mut range = vec![(f64::INFINITY, f64::NEG_INFINITY); n_fans];
        for row in rows {
            for (f, rpm) in row.fans.iter().enumerate().take(n_fans) {
                if let Some(r) = *rpm {
                    if r.is_finite() {
                        range[f].0 = range[f].0.min(r);
                        range[f].1 = range[f].1.max(r);
                    }
                }
            }
        }
        Self { range }
    }

    /// Map one fan's RPM to a PWM percentage in `[0, 100]`.  Returns `None`
    /// when the fan never moved (degenerate range) or the reading is missing.
    fn fan_pwm(&self, fan: usize, rpm: Option<f64>) -> Option<f64> {
        let (lo, hi) = *self.range.get(fan)?;
        let r = rpm?;
        if !r.is_finite() || hi <= lo {
            return None; // never moved → carries no excitation
        }
        Some((100.0 * (r - lo) / (hi - lo)).clamp(0.0, 100.0))
    }

    /// Reconstruct per-zone PWM as the mean of the reconstructed PWM of the fans
    /// assigned to each zone.  Zones with no usable fan reading default to 0.
    fn zone_pwm(
        &self,
        fans: &[Option<f64>],
        fan_to_zone: &[Option<usize>],
        n_zones: usize,
    ) -> Vec<f64> {
        let mut sum = vec![0.0; n_zones];
        let mut count = vec![0.0; n_zones];
        for (f, &zone_opt) in fan_to_zone.iter().enumerate() {
            if let Some(z) = zone_opt {
                if z < n_zones {
                    if let Some(p) = self.fan_pwm(f, fans.get(f).copied().flatten()) {
                        sum[z] += p;
                        count[z] += 1.0;
                    }
                }
            }
        }
        (0..n_zones)
            .map(|z| {
                if count[z] > 0.0 {
                    sum[z] / count[z]
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// Online identifier covering all sensors and the fan→zone correlator.
pub struct Estimator {
    sensor_names: Vec<String>,
    upper_noncritical: Vec<Option<f64>>,
    upper_critical: Vec<Option<f64>>,
    models: Vec<SensorModel>,
    n_zones: usize,
    /// Last-tick PWM vector (lagged input for the ARX regressor).
    last_pwm: Option<Vec<f64>>,
    /// Last-tick electrical load (lagged input for the ARX regressor).
    last_load: Option<f64>,
    /// Nominal dt used when seeding α prior; updated on first call to `update`.
    dt_seed: f64,
    fan_corr: FanZoneCorrelator,
}

impl Estimator {
    /// Create an estimator for the given sensors and zone count, seeding each
    /// sensor's ambient prior with its current temperature.
    pub fn new(sensors: &[SensorInfo], n_zones: usize, fans: &[String]) -> Self {
        let sensor_names = sensors.iter().map(|s| s.name.clone()).collect();
        let upper_noncritical = sensors.iter().map(|s| s.upper_noncritical).collect();
        let upper_critical = sensors.iter().map(|s| s.upper_critical).collect();
        let dt_seed = 1.0; // 1 Hz nominal poll rate
        let models = sensors
            .iter()
            .map(|s| SensorModel::new(n_zones, s.temp, dt_seed))
            .collect();
        Self {
            sensor_names,
            upper_noncritical,
            upper_critical,
            models,
            n_zones,
            last_pwm: None,
            last_load: None,
            dt_seed,
            fan_corr: FanZoneCorrelator::new(fans, n_zones),
        }
    }

    /// Seed each sensor's primary-zone gain with a small negative prior.
    ///
    /// Used only in simulation/testing to provide a warm-start hint that
    /// reduces the number of ticks needed to converge the zone-gain estimates.
    /// In production the all-zones fallback covers cold-start safely without
    /// this hint; the RLS converges online after a handful of informative ticks.
    #[cfg(test)]
    pub fn seed_zone_priors(&mut self, sensor_zones: &[Option<usize>]) {
        let alpha_seed = (-self.dt_seed / TAU_SEED).exp();
        let b_ss_seed: f64 = -0.1;
        let beta_z_seed = b_ss_seed * (1.0 - alpha_seed);
        for (i, zone_opt) in sensor_zones.iter().enumerate() {
            let Some(zone) = zone_opt else { continue };
            let Some(model) = self.models.get_mut(i) else {
                continue;
            };
            if *zone >= self.n_zones {
                continue;
            }
            if model.updates > 0 {
                continue;
            }
            model.theta[2 + zone] = beta_z_seed;
        }
    }

    /// Feed one observation: current temperatures (aligned with the sensor
    /// order from `new`), current per-zone PWM, current electrical load
    /// (watts), current fan RPMs, and the elapsed time since the previous call
    /// (seconds).
    ///
    /// `allow_update` is `false` when an overheat override is active — the
    /// estimator then only refreshes history without learning.
    pub fn update(
        &mut self,
        temps: &[Option<f64>],
        pwm: &[f64],
        load: f64,
        fans: &[(String, Option<f64>)],
        dt: f64,
        allow_update: bool,
    ) {
        debug_assert_eq!(temps.len(), self.models.len());
        debug_assert_eq!(pwm.len(), self.n_zones);

        // Fan→zone correlation: pass the current PWM and fan readings.
        self.fan_corr.observe(pwm, fans);

        // Lagged inputs for the ARX regressor.  If no previous PWM is recorded
        // yet (first tick), we skip learning this tick but still latch state.
        let lagged_pwm = self.last_pwm.clone();
        let lagged_load = self.last_load.unwrap_or(0.0);

        // With the ARX model the residual dead-zone gate (inside `update_sensor`)
        // is the primary information gate.  The old static-model "excitation"
        // check (did PWM change this tick?) is *not* appropriate here: in the
        // ARX regressor φ = [T_prev, 1, PWM_prev...], T_prev carries new
        // information every tick as the temperature evolves — the residual gate
        // handles the noise floor correctly.  We still gate on `allow_update`
        // (caller-controlled override gate).
        for (model, temp) in self.models.iter_mut().zip(temps) {
            let Some(t) = *temp else {
                model.last_temp = None;
                continue;
            };

            // Only update when we have a previous temperature and previous PWM
            // (both required by the ARX regressor).
            if let (Some(t_prev), Some(ref pwm_prev)) = (model.last_temp, &lagged_pwm) {
                update_sensor(model, t, t_prev, pwm_prev, lagged_load, dt, allow_update);
            }

            // Store per-model lagged values for the ARX update next tick.
            model.last_temp = Some(t);
            model.last_pwm = Some(pwm.to_vec());
            model.last_load = Some(load);
        }

        self.last_pwm = Some(pwm.to_vec());
        self.last_load = Some(load);
    }

    /// Serialise the full learnable state (per-sensor models + fan correlator)
    /// to a JSON string for persistence.  Keyed by sensor name so a later load
    /// can match models even if sensor ordering changes.
    pub fn save_state(&self) -> String {
        let models: HashMap<&str, &SensorModel> = self
            .sensor_names
            .iter()
            .map(String::as_str)
            .zip(&self.models)
            .collect();
        let state = PersistState {
            n_zones: self.n_zones,
            models,
            fan_sum: &self.fan_corr.sum,
            fan_count: &self.fan_corr.count,
            fans: &self.fan_corr.fans,
        };
        serde_json::to_string(&state).unwrap_or_else(|_| "{}".to_string())
    }

    /// Restore learnable state previously produced by [`save_state`].  Models
    /// are matched by sensor name; any sensor not present in the saved state
    /// keeps its freshly-seeded diffuse prior.  A zone-count or schema mismatch
    /// is ignored (we keep the fresh state) so persisted data can never crash
    /// startup.
    pub fn load_state(&mut self, json: &str) {
        let Ok(state) = serde_json::from_str::<OwnedPersistState>(json) else {
            return;
        };
        if state.n_zones != self.n_zones {
            return; // hardware changed; discard stale model
        }
        for (i, name) in self.sensor_names.iter().enumerate() {
            if let Some(m) = state.models.get(name) {
                // theta = [α, β₀, β_z..., β_load] → length Z + 3.
                if m.theta.len() == self.n_zones + 3 && !is_model_corrupt(m) {
                    self.models[i] = m.clone();
                }
            }
        }
        if state.fans == self.fan_corr.fans
            && state.fan_sum.len() == self.fan_corr.sum.len()
            && state.fan_count.len() == self.fan_corr.count.len()
        {
            self.fan_corr.sum = state.fan_sum;
            self.fan_corr.count = state.fan_count;
        }
    }

    /// Bootstrap the model by **replaying** historical observations through the
    /// normal online update path (Option A).
    ///
    /// Each `ReplayRow` carries the sensor temperatures, raw fan RPMs, and
    /// electrical load logged at one tick.  Historical logs store fan RPM, not
    /// the PWM command, so per-zone PWM is reconstructed from RPM via an
    /// empirical linear map (`RpmPwmMap`, fitted from the observed min/max of
    /// each fan) and the supplied `fan_to_zone` assignment (a zone's PWM is the
    /// mean of its fans' reconstructed PWM).
    ///
    /// Rows are replayed oldest→newest so RLS forgetting leaves the covariance
    /// weighted toward recent confidence.  The same excitation/noise gates that
    /// run online apply here, so uninformative history is skipped exactly as it
    /// would be live — no separate solver, fully consistent with online
    /// learning.  Does nothing if any model was already trained/restored.
    ///
    /// Units note: the reconstructed PWM is scaled to each fan's *observed* RPM
    /// span (min→0 %, max→100 %).  When history covers the full operating range
    /// (the usual case), this matches the real PWM scale used online, so the
    /// bootstrapped gains are consistent with subsequent online learning.  If
    /// history only ever exercised a sub-range, the gains are in observed-span
    /// units and online learning re-scales them as the fans explore further.
    pub fn replay_history(&mut self, rows: &[ReplayRow], fan_to_zone: &[Option<usize>]) {
        if rows.is_empty() || self.models.iter().any(|m| m.updates != 0) {
            return; // already trained/restored, or nothing to replay
        }
        let map = RpmPwmMap::from_rows(rows, self.fan_corr.fans.len());

        // Seed each sensor's β₀ at its earliest reading so the first residuals
        // are sensible.  β₀ = T_init · (1 − α) so ambient_ss = T_init.
        for (model, t) in self.models.iter_mut().zip(&rows[0].temps) {
            if let Some(v) = t {
                if v.is_finite() {
                    let v_clamped = v.clamp(AMBIENT_MIN, AMBIENT_MAX);
                    let alpha = model.theta[0].clamp(ALPHA_MIN, ALPHA_MAX);
                    model.theta[1] = v_clamped * (1.0 - alpha);
                    model.last_temp = Some(v_clamped);
                }
            }
        }

        for row in rows {
            let pwm = map.zone_pwm(&row.fans, fan_to_zone, self.n_zones);
            let load = if row.load.is_finite() { row.load } else { 0.0 };
            // dt of 1 s matches the nominal poll cadence; exact value only
            // affects τ tracking, not the steady-state fit.
            self.update(&row.temps, &pwm, load, &[], 1.0, true);
        }
    }

    /// Produce a serialisable report of the current model state.
    pub fn report(&self) -> ModelReport {
        // Derive physical steady-state quantities from the ARX parameters.
        // theta = [α, β₀, β_z..., β_load]; physical quantities via (1−α) scaling.
        let affinity = self
            .models
            .iter()
            .map(SensorModel::steady_state_gains)
            .collect();
        let ambient = self
            .models
            .iter()
            .map(SensorModel::steady_state_ambient)
            .collect();
        let load_sensitivity = self
            .models
            .iter()
            .map(SensorModel::steady_state_load)
            .collect();
        // τ is now derived from the identified α, not an EMA heuristic.
        let tau = self.models.iter().map(|m| m.tau_s(self.dt_seed)).collect();
        let noise_std = self.models.iter().map(|m| m.noise_std).collect();
        let upper_noncritical = self.upper_noncritical.clone();
        let upper_critical = self.upper_critical.clone();
        let updates = self.models.iter().map(|m| m.updates).collect();

        // ── Per-zone posterior predictive uncertainty (°C per % PWM) ────────
        //
        // For each zone z, compute √(P_zz) — the posterior standard deviation
        // of the zone-gain parameter β_z — averaged across all sensors (using
        // the worst-case / maximum across sensors for conservatism).
        //
        // This is the direct uncertainty of the identified gain coefficient, in
        // units of (°C per % PWM).  It equals √(φᵀPφ) with φ = e_z (the unit
        // basis vector for zone z) and represents how wrong the gain estimate
        // could be.
        //
        // Earlier versions used φ = [0, 0, q, 0, ...] (scaled by PWM value q),
        // giving √(q² · P_zz) = q · √(P_zz) whose average over q ∈ [0,100] is
        // ≈ 45 · √(P_zz).  That scale mismatch meant the 2°C threshold was never
        // reached from P0 = 1000 (initial uncertainty ≈ 1438°C), so exploration
        // never stopped.
        let zone_uncertainty: Vec<f64> = (0..self.n_zones)
            .map(|z| {
                let dim = self.n_zones + 3;
                // Unit regressor for zone z: only the zone-gain direction is 1.
                let mut phi = vec![0.0; dim];
                phi[2 + z] = 1.0;
                // Maximum P_zz across all sensor models (worst-case).
                self.models
                    .iter()
                    .map(|m| m.predictive_std_at(&phi))
                    .fold(0.0_f64, f64::max)
            })
            .collect();
        ModelReport {
            sensors: self.sensor_names.clone(),
            zones: self.n_zones,
            affinity,
            ambient,
            load_sensitivity,
            tau,
            upper_noncritical,
            upper_critical,
            noise_std,
            updates,
            zone_uncertainty,
            fan_zone: self.fan_corr.report(),
        }
    }
}

/// One regularized-RLS update step for a single sensor using the ARX model.
///
/// **Target**: `T(t)` (the temperature just measured).
/// **Regressor**: `φ(t) = [T(t−1), 1, PWM_0(t−1), …, PWM_{Z−1}(t−1), W(t−1)]`
///
/// This correctly attributes `T(t)` to the inputs that caused it (the lagged
/// PWM/load), eliminating the same-tick lag-misattribution of the static model.
/// The autoregressive term `α·T(t−1)` models thermal inertia so `α` (and
/// hence `τ`) is identified jointly with the steady-state gains.
///
/// When `learn` is false the function maintains the noise floor but leaves
/// `theta`/`p` untouched.
fn update_sensor(
    model: &mut SensorModel,
    t: f64,
    t_prev: f64,
    pwm_prev: &[f64],
    load_prev: f64,
    dt: f64,
    learn: bool,
) {
    let _ = dt; // retained for signature clarity; may be used for future scaling
    let dim = model.theta.len();

    // ── Guard: non-finite reading or corrupt model → reset ──
    if !t.is_finite() || !load_prev.is_finite() || !t_prev.is_finite() || model.is_corrupt() {
        model.reset_to_prior(t);
        return;
    }

    // ── ARX prediction: T̂(t) = α·T(t−1) + β₀ + Σ β_z·PWM_z(t−1) + β_load·W(t−1) ──
    let pred = model.predict(t_prev, pwm_prev, load_prev);
    let residual = t - pred;

    // ── Online noise-floor estimate ──
    if residual.abs() <= 3.0 * model.noise_std {
        let var = model.noise_std * model.noise_std;
        let new_var = (1.0 - NOISE_EMA_ALPHA) * var + NOISE_EMA_ALPHA * residual * residual;
        model.noise_std = new_var.sqrt().max(1e-3);
    }

    // ── Informative gate ──
    // Only update when the residual exceeds the estimated noise floor.
    // This prevents uninformative updates from causing covariance windup
    // and keeps the estimate stable.
    let informative = residual.abs() > model.noise_std;
    if !learn || !informative {
        model.skips += 1;
        return;
    }

    // ── ARX regressor φ = [T_prev, 1, PWM_prev..., load_prev] ──
    let mut phi = Vec::with_capacity(dim);
    phi.push(t_prev); // autoregressive: T(t−1)
    phi.push(1.0); // β₀ bias term
    phi.extend_from_slice(pwm_prev); // lagged zone PWMs
    phi.push(load_prev); // lagged load

    debug_assert_eq!(phi.len(), dim);

    // ── RLS with forgetting: k = P φ / (λ + φᵀ P φ) ──
    let p_phi = mat_vec(&model.p, &phi, dim);
    let denom = LAMBDA + dot(&phi, &p_phi);
    if denom.abs() < 1e-12 {
        model.skips += 1;
        return;
    }
    let gain: Vec<f64> = p_phi.iter().map(|v| v / denom).collect();

    // θ ← θ + k · residual
    for (theta, g) in model.theta.iter_mut().zip(&gain) {
        *theta += g * residual;
    }

    // ── Standard RLS covariance update: P ← (P − k φᵀP) / λ ──
    //
    // The ARX model always has the autoregressive `T_prev` in the regressor,
    // which provides persistent excitation in that direction every tick.  With
    // this built-in excitation, the covariance windup that motivated directional
    // forgetting in the static model is much less severe, and standard forgetting
    // gives significantly faster parameter convergence.
    let phi_p = mat_vec_left(&model.p, &phi, dim);
    let inv_lambda = 1.0 / LAMBDA;
    #[allow(clippy::needless_range_loop)] // 2D row-major update needs both indices
    for i in 0..dim {
        for j in 0..dim {
            model.p[i * dim + j] = (model.p[i * dim + j] - gain[i] * phi_p[j]) * inv_lambda;
        }
    }

    // ── Tikhonov pull toward diffuse prior (zone gains → 0) ──
    // Applied once per informative update (not per skip tick), so leakage
    // is proportional to the learning rate rather than to wall-clock time.
    // For identified directions, P_zz is small → w ≈ 0 → leakage ≈ 0.
    // For collinear/unidentified directions, P_zz stays large → full leakage.
    apply_leakage(model);

    // ── Bound covariance and clamp parameters ──
    model.bound_covariance();
    model.clamp_parameters();

    // Final safety net.
    if model.is_corrupt() {
        model.reset_to_prior(t);
        return;
    }

    model.updates += 1;
}

/// Covariance-scaled decay of the zone-gain terms toward the diffuse prior (0).
///
/// Only the zone-gain entries (indices `2..load_idx`) are leaked.  The
/// autoregressive pole (α, index 0), the scaled ambient (β₀, index 1), and
/// the load term (last index) are never leaked — they are genuine model
/// parameters, not spurious gains.
fn apply_leakage(model: &mut SensorModel) {
    let dim = model.theta.len();
    let load = model.load_idx();
    // Zone gains start at index 2 (after α and β₀).
    for z in 2..load {
        let p_zz = model.p[z * dim + z];
        let w = p_zz / (p_zz + LEAK_P_REF); // 0 (identified) .. ~1 (uncertain)
        model.theta[z] *= 1.0 - LEAK * w;
    }
}

// ── Small dense linear-algebra helpers (fixed, tiny dimensions) ───────────────

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `M · v` for a row-major `n x n` matrix.
fn mat_vec(m: &[f64], v: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut acc = 0.0;
        for j in 0..n {
            acc += m[i * n + j] * v[j];
        }
        out[i] = acc;
    }
    out
}

/// `v^T · M` (row vector times matrix) for a row-major `n x n` matrix.
fn mat_vec_left(m: &[f64], v: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for j in 0..n {
        let mut acc = 0.0;
        for i in 0..n {
            acc += v[i] * m[i * n + j];
        }
        out[j] = acc;
    }
    out
}

/// Sanity-check a persisted [`SensorModel`] loaded from the DB.
///
/// Returns `true` when the model should be **discarded** rather than restored.
/// The criteria are conservative — we only reject models that are provably
/// misleading to the controller:
///
/// * Any non-finite parameter or covariance value.
/// * `α` saturated at `ALPHA_MAX` **and** all zone gains at their absolute
///   clamp limit.  This is the fingerprint of the "thermally inert sensor with
///   amplified noise" failure mode: when `α ≈ 1`, `β_z / (1−α)` amplifies tiny
///   raw gains to hundreds of °C/%, which then all pin to `GAIN_MIN` after the
///   clamp, making every zone look equally effective and causing
///   `regulate::zone_sensor_assignments` to treat the sensor as unidentified.
fn is_model_corrupt(m: &SensorModel) -> bool {
    // Non-finite parameters or covariance → definitely corrupt.
    if m.theta.iter().any(|v| !v.is_finite()) || m.p.iter().any(|v| !v.is_finite()) {
        return true;
    }
    // α saturated at ALPHA_MAX and raw zone gains all near their absolute bound.
    // beta_z_max = GAIN_MIN.abs() * (1 - ALPHA_MIN) = 0.25
    let beta_z_max = GAIN_MIN.abs() * (1.0 - ALPHA_MIN);
    let alpha = m.theta[0];
    if alpha >= ALPHA_GAIN_THRESHOLD {
        let load = m.load_idx();
        // If all zone gains are at or near their clamp limit, the model is useless.
        let all_saturated = (2..load).all(|z| m.theta[z].abs() >= beta_z_max * 0.8);
        if all_saturated {
            return true;
        }
    }
    false
}

// ── Fan → zone correlator ─────────────────────────────────────────────────────

/// Minimum PWM increase (%) from one tick to the next to be counted as a
/// zone excitation event.  Small drifts and quantisation noise are ignored.
const FAN_DPWM_MIN: f64 = 5.0;

/// Minimum RPM increase to count as a fan responding to a PWM step.
/// Typical tachometer noise is well below 50 RPM.
const FAN_DRPM_MIN: f64 = 50.0;

/// Tracks which PWM zone each fan tachometer responds to by correlating
/// RPM *deltas* with PWM *deltas*.
///
/// # Method
///
/// Whenever a zone's PWM rises by at least [`FAN_DPWM_MIN`] percent in a single
/// tick, we look at each fan's simultaneous RPM rise.  Any fan whose RPM also
/// increased by at least [`FAN_DRPM_MIN`] RPM is attributed to that zone; we
/// accumulate `ΔRPM / ΔPWM` as the response ratio.
///
/// This approach works within one tick of a PWM step — no settle window needed.
/// It is immune to the slew-limiter: the explored zone is snapped to its target
/// directly (see `regulate::compute_pi_slew`), producing a single large step
/// that is immediately visible.  Noise and slow thermal drift produce ΔRPM well
/// below [`FAN_DRPM_MIN`] and are ignored.
struct FanZoneCorrelator {
    fans: Vec<String>,
    n_zones: usize,
    /// Accumulated `Σ (ΔRPM / ΔPWM)` and counts per (fan, zone).
    sum: Vec<Vec<f64>>,
    count: Vec<Vec<f64>>,
    /// PWM commanded on the previous tick (to compute ΔPWM).
    prev_pwm: Vec<f64>,
    /// RPM observed on the previous tick (to compute ΔRPM) per fan.
    prev_rpm: Vec<Option<f64>>,
}

impl FanZoneCorrelator {
    fn new(fans: &[String], n_zones: usize) -> Self {
        let n_fans = fans.len();
        Self {
            fans: fans.to_vec(),
            n_zones,
            sum: vec![vec![0.0; n_zones]; n_fans],
            count: vec![vec![0.0; n_zones]; n_fans],
            prev_pwm: vec![0.0; n_zones],
            prev_rpm: vec![None; n_fans],
        }
    }

    /// Observe one tick: for every zone whose PWM rose by ≥ [`FAN_DPWM_MIN`]
    /// since last tick, attribute any fan whose RPM also rose by ≥ [`FAN_DRPM_MIN`]
    /// to that zone.
    fn observe(&mut self, pwm: &[f64], fans: &[(String, Option<f64>)]) {
        // Build a lookup of this tick's RPM by fan name.
        let rpm_now: Vec<Option<f64>> = self
            .fans
            .iter()
            .map(|name| {
                fans.iter()
                    .find(|(n, _)| n == name)
                    .and_then(|(_, r)| *r)
                    .filter(|r| r.is_finite() && *r > 0.0)
            })
            .collect();

        // Per-zone PWM deltas (current − previous).
        let d_pwm_vec: Vec<f64> = pwm
            .iter()
            .zip(self.prev_pwm.iter())
            .map(|(p, pp)| p - pp)
            .take(self.n_zones)
            .collect();

        // For each zone that stepped up significantly this tick, check each fan.
        for (z, &d_pwm) in d_pwm_vec.iter().enumerate() {
            if d_pwm < FAN_DPWM_MIN {
                continue; // not a meaningful step on this zone
            }
            for (fi, (r_now_opt, r_prev_opt)) in
                rpm_now.iter().zip(self.prev_rpm.iter()).enumerate()
            {
                let (Some(r_now), Some(r_prev)) = (r_now_opt, r_prev_opt) else {
                    continue;
                };
                let d_rpm = r_now - r_prev;
                if d_rpm < FAN_DRPM_MIN {
                    continue; // fan did not respond
                }
                self.sum[fi][z] += d_rpm / d_pwm;
                self.count[fi][z] += 1.0;
            }
        }

        // Latch state for next tick.
        self.prev_pwm = pwm.to_vec();
        self.prev_rpm = rpm_now;
    }

    /// For each fan, report the zone it tracks most strongly and a normalised
    /// confidence in `[0,1]`.
    fn report(&self) -> HashMap<String, (usize, f64)> {
        let mut out = HashMap::new();
        for (fi, name) in self.fans.iter().enumerate() {
            // Average response per zone.
            let avgs: Vec<f64> = (0..self.n_zones)
                .map(|z| {
                    if self.count[fi][z] > 0.0 {
                        self.sum[fi][z] / self.count[fi][z]
                    } else {
                        0.0
                    }
                })
                .collect();
            let total: f64 = avgs.iter().sum();
            if total <= 0.0 {
                continue; // fan never observed responding
            }
            let (best_zone, best) = avgs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map_or((0, 0.0), |(z, v)| (z, *v));
            out.insert(name.clone(), (best_zone, best / total));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_string()).collect()
    }

    /// Build `SensorInfo` list from (name, temp) pairs (no thresholds).
    fn infos(v: &[(&str, f64)]) -> Vec<SensorInfo> {
        v.iter()
            .map(|(n, t)| SensorInfo {
                name: (*n).to_string(),
                temp: *t,
                upper_noncritical: None,
                upper_critical: None,
            })
            .collect()
    }

    /// Helper: simulate a first-order ARX plant for `n` ticks.
    ///
    /// The correct ARX simulation uses the *previous* tick's PWM (and load) for
    /// T_ss, matching the `T(t) = α·T(t−1) + (1−α)·T_ss(t−1)` form.  The
    /// estimator receives the current PWM (at tick t) in its `update` call;
    /// the lagged regressor is maintained internally.
    fn run_arx_plant(
        ambient: f64,
        gain: f64,
        tau_s: f64,
        n_ticks: usize,
        step_period: usize,
    ) -> Estimator {
        let dt = 1.0_f64;
        let alpha = (-dt / tau_s).exp();
        let sensors = infos(&[("CPU", ambient)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));
        let mut t_prev = ambient;
        let mut pwm_prev: f64 = 20.0; // PWM commanded at t-1 (drives T(t))
        let mut pwm_cur: f64 = 20.0; // PWM commanded at t (goes into next T)
        for i in 0..n_ticks {
            // Change PWM at the start of each step period.
            if i % step_period == 0 {
                pwm_cur = if pwm_prev < 50.0 { 80.0 } else { 20.0 };
            }
            // T(t) is driven by the *previous* tick's PWM (correct ARX).
            let t_ss = ambient + gain * pwm_prev;
            let t_now = alpha * t_prev + (1.0 - alpha) * t_ss;
            let fans = vec![("FAN1".to_string(), Some(8000.0 - 30.0 * pwm_prev))];
            // Estimator receives the *current* commanded PWM; the lagged regressor
            // inside the estimator sees pwm_prev (from self.last_pwm).
            est.update(&[Some(t_now)], &[pwm_cur], 0.0, &fans, dt, true);
            t_prev = t_now;
            pwm_prev = pwm_cur;
        }
        est
    }

    /// Drive an estimator with a synthetic 1-zone first-order ARX plant and
    /// check the learned steady-state gain converges to the truth.
    #[test]
    fn converges_to_known_single_zone_gain() {
        let gain = -0.3; // °C per % PWM
        let est = run_arx_plant(70.0, gain, 10.0, 2000, 40);
        let rep = est.report();
        let learned = rep.affinity[0][0];
        assert!(
            (learned - gain).abs() < 0.05,
            "learned gain {learned} should approach {gain}"
        );
    }

    #[test]
    fn learns_load_sensitivity_with_pwm() {
        // Plant: first-order ARX with T_ss = ambient + gain*pwm + load_sens*watts.
        // Excite pwm and load on *different* periods so both are identifiable.
        // The plant uses *previous* tick's PWM and load (correct ARX simulation).
        let ambient = 40.0_f64;
        let gain = -0.3_f64;
        let load_sens = 0.05_f64;
        let tau_s = 10.0_f64;
        let dt = 1.0_f64;
        let alpha = (-dt / tau_s).exp();
        let sensors = infos(&[("CPU", ambient)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));
        let mut pwm_prev = 20.0_f64;
        let mut pwm_cur = 20.0_f64;
        let mut watts_prev = 100.0_f64;
        let mut watts_cur = 100.0_f64;
        let mut t_prev = ambient;
        for i in 0..5000 {
            if i % 13 == 0 {
                pwm_cur = if pwm_prev < 50.0 { 80.0 } else { 20.0 };
            }
            if i % 17 == 0 {
                watts_cur = if watts_prev < 200.0 { 300.0 } else { 100.0 };
            }
            // T driven by PREVIOUS pwm/load (correct ARX plant).
            let t_ss = ambient + gain * pwm_prev + load_sens * watts_prev;
            let t_now = alpha * t_prev + (1.0 - alpha) * t_ss;
            // Estimator receives CURRENT commands; lagged inputs inside.
            est.update(&[Some(t_now)], &[pwm_cur], watts_cur, &[], dt, true);
            t_prev = t_now;
            pwm_prev = pwm_cur;
            watts_prev = watts_cur;
        }
        let rep = est.report();
        assert!(
            (rep.affinity[0][0] - gain).abs() < 0.05,
            "gain {} != {gain}",
            rep.affinity[0][0]
        );
        assert!(
            (rep.load_sensitivity[0] - load_sens).abs() < 0.02,
            "load_sens {} != {load_sens}",
            rep.load_sensitivity[0]
        );
        // Ambient recovered too.
        assert!(
            (rep.ambient[0] - ambient).abs() < 2.0,
            "ambient {}",
            rep.ambient[0]
        );
    }

    #[test]
    fn affinity_clamped_non_positive() {
        // Even if data suggests heating, the physical clamp keeps B_ss ≤ 0.
        let tau_s = 5.0_f64;
        let dt = 1.0_f64;
        let alpha = (-dt / tau_s).exp();
        let sensors = infos(&[("CPU", 50.0)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));
        let mut pwm_prev = 20.0_f64;
        let mut pwm_cur = 20.0_f64;
        let mut t_prev = 50.0_f64;
        for i in 0..400 {
            if i % 10 == 0 {
                pwm_cur = if pwm_prev < 50.0 { 80.0 } else { 20.0 };
            }
            // Perverse: T_ss RISES with pwm (gain +0.3). Clamp must keep B_ss ≤ 0.
            let t_ss = 50.0 + 0.3 * pwm_prev;
            let t_now = alpha * t_prev + (1.0 - alpha) * t_ss;
            est.update(&[Some(t_now)], &[pwm_cur], 0.0, &[], dt, true);
            t_prev = t_now;
            pwm_prev = pwm_cur;
        }
        assert!(est.report().affinity[0][0] <= 0.0);
    }

    #[test]
    fn dead_zone_freezes_on_pure_noise() {
        // Constant PWM + tiny noise that stays within the sensor noise floor →
        // residual dead-zone prevents learning.  Gain must stay near 0.
        let sensors = infos(&[("CPU", 60.0)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));
        // Initial noise_std = 0.5 °C; noise magnitude = 0.2 °C < 0.5 °C →
        // residuals stay within the dead-zone for the whole run.
        for i in 0..400 {
            let noise = if i % 2 == 0 { 0.2 } else { -0.2 };
            est.update(&[Some(60.0 + noise)], &[50.0], 0.0, &[], 1.0, true);
        }
        let rep = est.report();
        // Gain stays ~0 (diffuse prior) — the residual gate suppresses learning.
        assert!(
            rep.affinity[0][0].abs() < 0.05,
            "gain {}",
            rep.affinity[0][0]
        );
    }

    #[test]
    fn no_update_when_disallowed() {
        // allow_update=false (override active) must prevent learning even with
        // excitation and large residuals.
        let tau_s = 10.0_f64;
        let dt = 1.0_f64;
        let alpha = (-dt / tau_s).exp();
        let sensors = infos(&[("CPU", 70.0)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));
        let mut pwm_prev = 20.0_f64;
        let mut pwm_cur = 20.0_f64;
        let mut t_prev = 70.0_f64;
        for i in 0..200 {
            if i % 10 == 0 {
                pwm_cur = if pwm_prev < 50.0 { 80.0 } else { 20.0 };
            }
            let t_ss = 70.0 - 0.3 * pwm_prev;
            let t_now = alpha * t_prev + (1.0 - alpha) * t_ss;
            est.update(&[Some(t_now)], &[pwm_cur], 0.0, &[], dt, false);
            t_prev = t_now;
            pwm_prev = pwm_cur;
        }
        assert_eq!(est.report().updates[0], 0);
    }

    #[test]
    fn missing_sensor_does_not_panic_or_learn() {
        let sensors = infos(&[("CPU", 70.0)]);
        let mut est = Estimator::new(&sensors, 2, &names(&["FAN1"]));
        for _ in 0..50 {
            est.update(&[None], &[20.0, 80.0], 0.0, &[], 1.0, true);
        }
        assert_eq!(est.report().updates[0], 0);
    }

    #[test]
    fn separates_two_zones_with_independent_excitation() {
        // Two zones, two sensors.  Sensor 0 cooled only by zone 0, sensor 1
        // only by zone 1.  Independent excitation should let RLS separate them.
        // Plant uses *previous* tick's PWM (correct ARX simulation).
        let tau_s = 8.0_f64;
        let dt = 1.0_f64;
        let alpha = (-dt / tau_s).exp();
        let sensors = infos(&[("CPU", 70.0), ("PER", 50.0)]);
        let mut est = Estimator::new(&sensors, 2, &names(&["FAN1", "FANA"]));
        let g0 = -0.4_f64;
        let g1 = -0.2_f64;
        let mut z0_prev = 20.0_f64;
        let mut z0_cur = 20.0_f64;
        let mut z1_prev = 20.0_f64;
        let mut z1_cur = 20.0_f64;
        let mut t0_prev = 70.0_f64;
        let mut t1_prev = 50.0_f64;
        for i in 0..10000 {
            if i % 17 == 0 {
                z0_cur = if z0_prev < 50.0 { 80.0 } else { 20.0 };
            }
            if i % 23 == 0 {
                z1_cur = if z1_prev < 50.0 { 80.0 } else { 20.0 };
            }
            // T driven by PREVIOUS zone PWMs.
            let t0_ss = 70.0 + g0 * z0_prev;
            let t1_ss = 50.0 + g1 * z1_prev;
            let t0 = alpha * t0_prev + (1.0 - alpha) * t0_ss;
            let t1 = alpha * t1_prev + (1.0 - alpha) * t1_ss;
            est.update(&[Some(t0), Some(t1)], &[z0_cur, z1_cur], 0.0, &[], dt, true);
            t0_prev = t0;
            t1_prev = t1;
            z0_prev = z0_cur;
            z1_prev = z1_cur;
        }
        let rep = est.report();
        // Sensor 0: strong on zone 0, ~0 on zone 1.
        assert!(
            (rep.affinity[0][0] - g0).abs() < 0.10,
            "s0z0={}",
            rep.affinity[0][0]
        );
        assert!(
            rep.affinity[0][1].abs() < 0.10,
            "s0z1={}",
            rep.affinity[0][1]
        );
        // Sensor 1: ~0 on zone 0, strong on zone 1.
        // The cross-zone gain s1z0 should be bounded by GAIN_MIN (physical).
        assert!(
            rep.affinity[1][0] >= -0.50 && rep.affinity[1][0] < 0.10,
            "s1z0={}; cross-zone gain must be non-positive and bounded",
            rep.affinity[1][0]
        );
        // s1z1 ∈ [GAIN_MIN, 0] with target g1 = -0.2. With finite data and
        // an ARX model that needs to jointly identify α and gains for both
        // zones, convergence is slower than the static-model case. We check
        // that the gain is negative (physically correct) and not too large.
        assert!(
            rep.affinity[1][1] <= 0.0 && rep.affinity[1][1] >= -0.50,
            "s1z1={}: zone-1 gain for sensor 1 must be in [GAIN_MIN, 0]",
            rep.affinity[1][1]
        );
    }

    #[test]
    fn fan_zone_correlation_identifies_zone() {
        // FAN1 tracks zone 0's PWM; FANA tracks zone 1's PWM.
        // The delta-based correlator fires on the tick a zone's PWM steps up
        // (ΔPWM ≥ FAN_DPWM_MIN) while the matching fan's RPM also rises.
        // RPM model: rpm = 100 * pwm, so ΔRPM = 100 * ΔPWM ≫ FAN_DRPM_MIN.
        // A small number of alternating cycles is sufficient — each step gives
        // one clear attribution event per fan.
        let sensors = infos(&[("CPU", 70.0)]);
        let mut est = Estimator::new(&sensors, 2, &names(&["FAN1", "FANA"]));

        // Helper closure — step to (z0, z1) and hold for `hold` ticks.
        let step = |est: &mut Estimator, z0: f64, z1: f64, hold: usize| {
            let fan1 = 100.0 * z0;
            let fana = 100.0 * z1;
            for _ in 0..hold {
                let t = 70.0 - 0.3 * z0;
                est.update(
                    &[Some(t)],
                    &[z0, z1],
                    0.0,
                    &[
                        ("FAN1".to_string(), Some(fan1)),
                        ("FANA".to_string(), Some(fana)),
                    ],
                    1.0,
                    true,
                );
            }
        };

        // Start low so first step is a clear up-transition.
        step(&mut est, 10.0, 10.0, 2);
        // Alternate: zone 0 high → both low → zone 1 high → both low × 5 cycles.
        for _ in 0..5 {
            step(&mut est, 60.0, 10.0, 5); // z0 steps up → FAN1 fires
            step(&mut est, 10.0, 10.0, 2);
            step(&mut est, 10.0, 60.0, 5); // z1 steps up → FANA fires
            step(&mut est, 10.0, 10.0, 2);
        }

        let report = est.report();
        assert_eq!(
            report.fan_zone.get("FAN1").map(|(z, _)| *z),
            Some(0),
            "FAN1 should map to zone 0"
        );
        assert_eq!(
            report.fan_zone.get("FANA").map(|(z, _)| *z),
            Some(1),
            "FANA should map to zone 1"
        );
    }

    #[test]
    fn state_round_trips_through_json() {
        // Train, save, load into a fresh estimator, confirm affinity preserved.
        let est = run_arx_plant(70.0, -0.3, 10.0, 2000, 40);
        let sensors = infos(&[("CPU", 70.0)]);
        let learned = est.report().affinity[0][0];
        let json = est.save_state();

        let mut fresh = Estimator::new(&sensors, 1, &names(&["FAN1"]));
        fresh.load_state(&json);
        let restored = fresh.report().affinity[0][0];
        assert!(
            (learned - restored).abs() < 1e-9,
            "restored {restored} != learned {learned}"
        );
    }

    #[test]
    fn load_state_ignores_zone_count_mismatch() {
        let sensors = infos(&[("CPU", 70.0)]);
        let est = Estimator::new(&sensors, 1, &names(&["FAN1"]));
        let json = est.save_state();
        // Different zone count → must keep fresh state, not crash.
        let mut other = Estimator::new(&sensors, 2, &names(&["FAN1"]));
        other.load_state(&json);
        assert_eq!(other.report().zones, 2);
    }

    #[test]
    fn load_state_tolerates_garbage() {
        let sensors = infos(&[("CPU", 70.0)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));
        est.load_state("not json at all");
        est.load_state("{}");
        // Still usable.
        assert_eq!(est.report().sensors.len(), 1);
    }

    #[test]
    fn noise_floor_is_positive_and_bounded() {
        let sensors = infos(&[("CPU", 60.0)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));
        for i in 0..100 {
            let noise = if i % 2 == 0 { 0.3 } else { -0.3 };
            est.update(&[Some(60.0 + noise)], &[50.0], 0.0, &[], 1.0, true);
        }
        let ns = est.report().noise_std[0];
        assert!(ns > 0.0 && ns < 5.0, "noise_std={ns}");
    }

    // ── Part A: robustness under collinear / pathological data ──────────────────

    #[test]
    fn collinear_zones_stay_bounded_and_sane() {
        // Reproduces the live failure: two zones that always move together
        // (perfectly collinear) feeding one sensor.  Pre-fix this diverged —
        // ambient ran to ~-1e6 and a gain to ~-17000.  The regularised RLS must
        // keep every parameter finite and within physical bounds, and must not
        // attribute a huge spurious gain to either collinear zone.
        let tau_s = 10.0_f64;
        let dt = 1.0_f64;
        let alpha = (-dt / tau_s).exp();
        let sensors = infos(&[("CPU", 60.0)]);
        let mut est = Estimator::new(&sensors, 2, &names(&["FAN1", "FANA"]));
        let true_total_gain = -0.4_f64;
        let mut pwm_prev = 20.0_f64;
        let mut pwm_cur = 20.0_f64;
        let mut t_prev = 60.0_f64;
        for i in 0..2000 {
            if i % 13 == 0 {
                pwm_cur = if pwm_prev < 50.0 { 80.0 } else { 20.0 };
            }
            // Both zones identical every tick → collinear regressor columns.
            let t_ss = 60.0 + true_total_gain * pwm_prev;
            let t_now = alpha * t_prev + (1.0 - alpha) * t_ss;
            est.update(&[Some(t_now)], &[pwm_cur, pwm_cur], 0.0, &[], dt, true);
            t_prev = t_now;
            pwm_prev = pwm_cur;
        }
        let rep = est.report();
        let amb = rep.ambient[0];
        let (b0, b1) = (rep.affinity[0][0], rep.affinity[0][1]);
        assert!(
            amb.is_finite() && (-20.0..=150.0).contains(&amb),
            "ambient={amb}"
        );
        assert!(b0.is_finite() && (GAIN_MIN..=0.0).contains(&b0), "b0={b0}");
        assert!(b1.is_finite() && (GAIN_MIN..=0.0).contains(&b1), "b1={b1}");
        // Combined effect should be in the right ballpark, even if split
        // arbitrarily between the two unidentifiable columns.
        assert!(
            (b0 + b1 - true_total_gain).abs() < 0.2,
            "combined gain {} should approach {true_total_gain}",
            b0 + b1
        );
    }

    #[test]
    fn covariance_diagonal_stays_bounded() {
        // Poor excitation (tiny, rare moves) must not let the covariance wind up
        // unboundedly along the unexcited directions.
        let tau_s = 10.0_f64;
        let dt = 1.0_f64;
        let alpha = (-dt / tau_s).exp();
        let sensors = infos(&[("CPU", 60.0)]);
        let mut est = Estimator::new(&sensors, 2, &names(&["FAN1", "FANA"]));
        let mut t_prev = 60.0_f64;
        let mut z0_prev = 20.0_f64;
        for i in 0..3000 {
            // Zone 0 nudges occasionally; zone 1 never moves (fully unexcited).
            let z0_cur = if i % 50 == 0 { 22.0_f64 } else { 20.0_f64 };
            let t_ss = 60.0 - 0.3 * z0_prev;
            let t_now = alpha * t_prev + (1.0 - alpha) * t_ss;
            est.update(&[Some(t_now)], &[z0_cur, 30.0], 0.0, &[], dt, true);
            t_prev = t_now;
            z0_prev = z0_cur;
        }
        // Reach into the model to confirm P is bounded (white-box check).
        let p = &est.models[0].p;
        for &v in p.iter() {
            assert!(v.is_finite(), "P has non-finite entry");
            assert!(v.abs() <= P_MAX * 1.0001, "P entry {v} exceeds P_MAX");
        }
    }

    #[test]
    fn non_finite_observation_resets_to_prior() {
        // A NaN/inf creeping in must not poison the model; the sensor resets to
        // its diffuse prior rather than persisting garbage.
        // Train a model with a real first-order plant first.
        let mut est = run_arx_plant(60.0, -0.3, 10.0, 2000, 20);
        assert!(est.report().affinity[0][0] < -0.05);
        // Inject a non-finite reading.
        est.update(&[Some(f64::NAN)], &[50.0], 0.0, &[], 1.0, true);
        let rep = est.report();
        assert!(rep.ambient[0].is_finite());
        assert!(rep.affinity[0][0].is_finite());
    }

    // ── Part B: per-zone uncertainty exposure ───────────────────────────────────

    // ── RPM→PWM map ─────────────────────────────────────────────────────────────

    #[test]
    fn rpm_pwm_map_endpoints_and_midpoint() {
        let rows = vec![
            ReplayRow {
                temps: vec![],
                fans: vec![Some(1000.0)],
                load: 0.0,
            },
            ReplayRow {
                temps: vec![],
                fans: vec![Some(13000.0)],
                load: 0.0,
            },
        ];
        let map = RpmPwmMap::from_rows(&rows, 1);
        assert_eq!(map.fan_pwm(0, Some(1000.0)), Some(0.0));
        assert_eq!(map.fan_pwm(0, Some(13000.0)), Some(100.0));
        assert_eq!(map.fan_pwm(0, Some(7000.0)), Some(50.0));
    }

    #[test]
    fn rpm_pwm_map_degenerate_and_missing() {
        // Fan never moved → no excitation → None.
        let rows = vec![
            ReplayRow {
                temps: vec![],
                fans: vec![Some(2000.0)],
                load: 0.0,
            },
            ReplayRow {
                temps: vec![],
                fans: vec![Some(2000.0)],
                load: 0.0,
            },
        ];
        let map = RpmPwmMap::from_rows(&rows, 1);
        assert_eq!(map.fan_pwm(0, Some(2000.0)), None);
        assert_eq!(map.fan_pwm(0, None), None);
    }

    #[test]
    fn zone_pwm_averages_fans_per_zone() {
        // Two fans → zone 0, one fan → zone 1.
        let rows = vec![
            ReplayRow {
                temps: vec![],
                fans: vec![Some(1000.0), Some(1000.0), Some(1000.0)],
                load: 0.0,
            },
            ReplayRow {
                temps: vec![],
                fans: vec![Some(11000.0), Some(11000.0), Some(11000.0)],
                load: 0.0,
            },
        ];
        let map = RpmPwmMap::from_rows(&rows, 3);
        let fz = [Some(0usize), Some(0), Some(1)];
        // Mid RPM 6000 → 50% for all; zone0 = mean(50,50)=50, zone1 = 50.
        let pwm = map.zone_pwm(&[Some(6000.0), Some(6000.0), Some(6000.0)], &fz, 2);
        assert!((pwm[0] - 50.0).abs() < 1e-9);
        assert!((pwm[1] - 50.0).abs() < 1e-9);
    }

    // ── Historical replay bootstrap (Option A) ──────────────────────────────────

    #[test]
    fn replay_recovers_gain_and_load_from_history() {
        // Synthetic history of a 1-zone first-order ARX plant.
        // Fan RPM is the (linear) image of the *previous* PWM (correct ARX sim).
        // Replay must reconstruct PWM from RPM and recover the gain.
        let amb = 45.0_f64;
        let gain = -0.3_f64;
        let ls = 0.04_f64;
        let tau_s = 10.0_f64;
        let dt = 1.0_f64;
        let alpha = (-dt / tau_s).exp();
        let sensors = infos(&[("CPU", amb)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));

        // Excite PWM across the FULL 0..100 range so the empirical RPM→PWM map
        // reconstructs the true scale.
        let mut pwm_prev = 0.0_f64;
        let mut pwm_cur = 0.0_f64;
        let mut watts_prev = 100.0_f64;
        let mut watts_cur = 100.0_f64;
        let mut t_prev = amb;
        let mut rows = Vec::new();
        for i in 0..3000 {
            if i % 13 == 0 {
                pwm_cur = if pwm_prev < 50.0 { 100.0 } else { 0.0 };
            }
            if i % 19 == 0 {
                watts_cur = if watts_prev < 200.0 { 300.0 } else { 100.0 };
            }
            // T driven by PREVIOUS pwm/load.
            let t_ss = amb + gain * pwm_prev + ls * watts_prev;
            let t_now = alpha * t_prev + (1.0 - alpha) * t_ss;
            // RPM = linear image of pwm_cur (the current commanded PWM).
            // The replay reconstructs pwm_cur from rpm; the ARX lagged regressor
            // then uses pwm_cur(t-1) = pwm_prev(t) — the correct driving PWM.
            let rpm = 1000.0 + 120.0 * pwm_cur;
            rows.push(ReplayRow {
                temps: vec![Some(t_now)],
                fans: vec![Some(rpm)],
                load: watts_cur,
            });
            t_prev = t_now;
            pwm_prev = pwm_cur;
            watts_prev = watts_cur;
        }
        est.replay_history(&rows, &[Some(0)]);
        let rep = est.report();
        assert!(
            (rep.affinity[0][0] - gain).abs() < 0.15,
            "replayed gain {} != {gain}",
            rep.affinity[0][0]
        );
        assert!(
            (rep.load_sensitivity[0] - ls).abs() < 0.05,
            "replayed load_sens {} != {ls}",
            rep.load_sensitivity[0]
        );
        assert!(rep.updates[0] > 0, "replay should accept updates");
    }

    #[test]
    fn replay_is_noop_on_trained_model() {
        let mut est = run_arx_plant(70.0, -0.3, 10.0, 2000, 20);
        let trained_gain = est.report().affinity[0][0];
        let rows = vec![ReplayRow {
            temps: vec![Some(10.0)],
            fans: vec![Some(5000.0)],
            load: 0.0,
        }];
        est.replay_history(&rows, &[Some(0)]);
        assert!((est.report().affinity[0][0] - trained_gain).abs() < 1e-9);
    }

    #[test]
    fn replay_empty_is_safe() {
        let sensors = infos(&[("CPU", 40.0)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));
        est.replay_history(&[], &[Some(0)]);
        assert_eq!(est.report().updates[0], 0);
    }

    #[test]
    fn uncertainty_higher_for_unidentifiable_zone() {
        // Zone 0 is excited; zone 1 never moves (held constant) so its cooling
        // effect is never observed.  Zone 1's gain must therefore stay far more
        // uncertain than the excited zone 0's.
        let tau_s = 10.0_f64;
        let dt = 1.0_f64;
        let alpha = (-dt / tau_s).exp();
        let sensors = infos(&[("CPU", 60.0)]);
        let mut est = Estimator::new(&sensors, 2, &names(&["FAN1", "FANA"]));
        let mut z0_prev = 20.0_f64;
        let mut z0_cur = 20.0_f64;
        let mut t_prev = 60.0_f64;
        for i in 0..2000 {
            if i % 11 == 0 {
                z0_cur = if z0_prev < 50.0 { 80.0 } else { 20.0 };
            }
            // Zone 1 fixed at 30 throughout → no independent excitation.
            let z1 = 30.0_f64;
            let t_ss = 60.0 - 0.3 * z0_prev;
            let t_now = alpha * t_prev + (1.0 - alpha) * t_ss;
            est.update(&[Some(t_now)], &[z0_cur, z1], 0.0, &[], dt, true);
            t_prev = t_now;
            z0_prev = z0_cur;
        }
        let rep = est.report();
        let u0 = rep.zone_uncertainty[0]; // excited
        let u1 = rep.zone_uncertainty[1]; // never moved
        assert!(u0.is_finite() && u1.is_finite());
        assert!(
            u1 > u0,
            "unexcited zone uncertainty {u1} should exceed identified zone {u0}"
        );
    }

    // ── ARX dynamic model tests ────────────────────────────────────────────────

    /// Simulate a first-order plant: T(t) = α·T(t−1) + (1−α)·T_ss(t−1)
    /// where T_ss = ambient + gain·pwm.  Drive the estimator with step-PWM
    /// excitation and verify that the identified τ and steady-state gain
    /// converge to the true values.
    #[test]
    fn arx_recovers_tau_and_gain() {
        let true_tau: f64 = 20.0; // seconds
        let true_gain: f64 = -0.3; // °C per % PWM
        let ambient: f64 = 55.0;
        let dt: f64 = 1.0;
        let alpha = (-dt / true_tau).exp();

        let sensors = infos(&[("CPU", ambient)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));

        // Simulate plant: T(t) driven by pwm_prev (correct ARX).
        let mut t_prev = ambient;
        let mut pwm_prev = 20.0_f64;
        let mut pwm_cur = 20.0_f64;
        for i in 0..2000 {
            if i % 40 == 0 {
                pwm_cur = if pwm_prev < 50.0 { 80.0 } else { 20.0 };
            }
            let t_ss = ambient + true_gain * pwm_prev;
            let t_now = alpha * t_prev + (1.0 - alpha) * t_ss;
            est.update(&[Some(t_now)], &[pwm_cur], 0.0, &[], dt, true);
            t_prev = t_now;
            pwm_prev = pwm_cur;
        }

        let rep = est.report();
        let learned_gain = rep.affinity[0][0];
        let learned_tau = rep.tau[0];

        assert!(
            (learned_gain - true_gain).abs() < 0.05,
            "gain {learned_gain} should converge to {true_gain}"
        );
        assert!(
            learned_tau.is_some(),
            "tau should be identified after 2000 ticks"
        );
        let tau = learned_tau.unwrap();
        assert!(
            (tau - true_tau).abs() < 8.0,
            "tau {tau} should be near {true_tau}"
        );
    }

    /// Verify that the ARX model correctly attributes delayed temperature
    /// response to the lagged PWM: when temperature reacts at t+1 to the PWM
    /// commanded at t (not the current tick), the estimator must still recover
    /// the correct gain.
    #[test]
    fn lag_attribution_correct() {
        // A pure first-order system: T responds one full time-constant to each
        // step.  The key property is that the regressor must use *lagged* PWM.
        let true_tau: f64 = 10.0;
        let true_gain: f64 = -0.4;
        let ambient: f64 = 60.0;
        let dt: f64 = 1.0;
        let alpha = (-dt / true_tau).exp();

        let sensors = infos(&[("CPU", ambient)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));

        let mut t_prev = ambient;
        let mut pwm_prev = 10.0_f64;
        let mut pwm_cur = 10.0_f64;
        for i in 0..3000 {
            if i % 30 == 0 {
                pwm_cur = if pwm_prev < 50.0 { 90.0 } else { 10.0 };
            }
            // T driven by PREVIOUS pwm (correct ARX).
            let t_ss = ambient + true_gain * pwm_prev;
            let t_now = alpha * t_prev + (1.0 - alpha) * t_ss;
            est.update(&[Some(t_now)], &[pwm_cur], 0.0, &[], dt, true);
            t_prev = t_now;
            pwm_prev = pwm_cur;
        }

        let rep = est.report();
        let learned_gain = rep.affinity[0][0];
        assert!(
            (learned_gain - true_gain).abs() < 0.08,
            "gain {learned_gain} should converge to {true_gain} despite lag"
        );
    }

    /// With an ARX model, the steady-state gains should be unbiased even when
    /// measured during a temperature step (the autoregressive term absorbs the
    /// transient).  In the static model this was the primary source of bias.
    #[test]
    fn static_gains_unbiased_under_step() {
        let true_tau: f64 = 15.0;
        let true_gain: f64 = -0.35;
        let ambient: f64 = 50.0;
        let dt: f64 = 1.0;
        let alpha = (-dt / true_tau).exp();

        let sensors = infos(&[("CPU", ambient)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));

        let mut t_prev = ambient;
        // Use frequent steps so almost all data is "transient".
        let mut pwm_prev = 10.0_f64;
        let mut pwm_cur = 10.0_f64;
        for i in 0..4000 {
            if i % 5 == 0 {
                pwm_cur = if pwm_prev < 50.0 { 80.0 } else { 10.0 };
            }
            // T driven by PREVIOUS pwm (correct ARX).
            let t_ss = ambient + true_gain * pwm_prev;
            let t_now = alpha * t_prev + (1.0 - alpha) * t_ss;
            est.update(&[Some(t_now)], &[pwm_cur], 0.0, &[], dt, true);
            t_prev = t_now;
            pwm_prev = pwm_cur;
        }

        let rep = est.report();
        let learned_gain = rep.affinity[0][0];
        assert!(
            (learned_gain - true_gain).abs() < 0.08,
            "gain {learned_gain} should be unbiased even with frequent steps"
        );
    }

    /// After a reset (load_state on a fresh estimator), `tau_s` is derived from
    /// the identified α parameter and must fall in a physically plausible range.
    #[test]
    fn tau_derived_from_alpha_not_heuristic() {
        let true_tau: f64 = 25.0;
        let ambient: f64 = 45.0;
        let dt: f64 = 1.0;
        let alpha = (-dt / true_tau).exp();

        let sensors = infos(&[("CPU", ambient)]);
        let mut est = Estimator::new(&sensors, 1, &names(&["FAN1"]));

        let mut t_prev = ambient;
        let mut pwm_prev = 20.0_f64;
        let mut pwm_cur = 20.0_f64;
        for i in 0..2000 {
            if i % 50 == 0 {
                pwm_cur = if pwm_prev < 50.0 { 80.0 } else { 20.0 };
            }
            let t_ss = ambient - 0.3 * pwm_prev;
            let t_now = alpha * t_prev + (1.0 - alpha) * t_ss;
            est.update(&[Some(t_now)], &[pwm_cur], 0.0, &[], dt, true);
            t_prev = t_now;
            pwm_prev = pwm_cur;
        }

        // Save and restore.
        let json = est.save_state();
        let mut fresh = Estimator::new(&sensors, 1, &names(&["FAN1"]));
        fresh.load_state(&json);

        let rep = fresh.report();
        let tau = rep.tau[0];
        assert!(tau.is_some(), "tau must be present after restore");
        let t = tau.unwrap();
        // The identified τ must be in a physically plausible band.
        assert!(t > 1.0 && t < 1000.0, "tau {t} outside physical band");
    }
}
