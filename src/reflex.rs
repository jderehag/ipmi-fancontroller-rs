//! Threshold safety reflex.
//!
//! A controller-independent safety mechanism: if **any** temperature sensor
//! reaches its SDR upper-non-critical (`unc`) threshold, the board is handed
//! back to BMC "Optimal" control (`MODE_IPMI`).  Software control re-engages
//! only once **every** sensor has fallen below `unc` by at least its
//! SDR-provided negative hysteresis.
//!
//! This replaces the old hand-picked overheat constants (CPU≥85, Periph≥95):
//! every limit now comes from the hardware's own SDR thresholds, per sensor.
//!
//! The reflex is deliberately model-independent.  Even with an unconverged or
//! wrong thermal model, a sensor crossing its `unc` forces a safe handover, so
//! the BMC's complete thermal curve protects the system while the model is
//! still learning.

use std::collections::HashMap;

/// Per-sensor static limits used by the reflex, keyed by sensor name.
#[derive(Debug, Clone)]
pub struct SensorLimit {
    /// Upper-non-critical threshold (°C).  `None` → sensor never triggers.
    pub upper_noncritical: Option<f64>,
    /// Negative-going hysteresis (°C) — how far below `unc` the sensor must
    /// fall before the limit is considered cleared.
    pub negative_hysteresis: f64,
}

/// Threshold reflex with engaged/tripped hysteresis state.
#[derive(Debug)]
pub struct Reflex {
    limits: HashMap<String, SensorLimit>,
    /// `true` while the reflex is tripped (board handed to the BMC).
    tripped: bool,
}

impl Reflex {
    pub fn new(limits: HashMap<String, SensorLimit>) -> Self {
        Self {
            limits,
            tripped: false,
        }
    }

    /// `true` if the reflex is currently tripped (BMC owns the fans).
    pub fn is_tripped(&self) -> bool {
        self.tripped
    }

    /// Evaluate the reflex against the current named temperatures.
    ///
    /// Returns `true` if the reflex is tripped *after* this evaluation (i.e.
    /// software control must stay/handed off to the BMC).  Transitions are
    /// hysteretic:
    ///
    /// * **Trip** when any sensor reading ≥ its `unc`.
    /// * **Clear** only when every sensor with a limit is below
    ///   `unc − negative_hysteresis`.
    ///
    /// Sensors without an `unc` limit never contribute to tripping and never
    /// block clearing.
    pub fn evaluate(&mut self, temps: &[(&str, f64)]) -> bool {
        if self.tripped {
            // Stay tripped until everything is comfortably back under unc.
            let all_clear = temps.iter().all(|(name, t)| {
                match self
                    .limits
                    .get(*name)
                    .and_then(|l| l.upper_noncritical.map(|u| (u, l.negative_hysteresis)))
                {
                    Some((unc, hyst)) => *t < unc - hyst,
                    None => true, // no limit → not blocking
                }
            });
            if all_clear {
                self.tripped = false;
            }
        } else {
            // Trip if any sensor has reached its unc.
            let any_hot = temps.iter().any(|(name, t)| {
                self.limits
                    .get(*name)
                    .and_then(|l| l.upper_noncritical)
                    .is_some_and(|unc| *t >= unc)
            });
            if any_hot {
                self.tripped = true;
            }
        }
        self.tripped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> HashMap<String, SensorLimit> {
        let mut m = HashMap::new();
        m.insert(
            "CPU1 Temp".to_string(),
            SensorLimit {
                upper_noncritical: Some(90.0),
                negative_hysteresis: 3.0,
            },
        );
        m.insert(
            "Peripheral Temp".to_string(),
            SensorLimit {
                upper_noncritical: Some(80.0),
                negative_hysteresis: 2.0,
            },
        );
        // A sensor with no limit (e.g. a fan or unthresholded sensor).
        m.insert(
            "System Temp".to_string(),
            SensorLimit {
                upper_noncritical: None,
                negative_hysteresis: 0.0,
            },
        );
        m
    }

    #[test]
    fn does_not_trip_when_all_cool() {
        let mut r = Reflex::new(limits());
        assert!(!r.evaluate(&[("CPU1 Temp", 50.0), ("Peripheral Temp", 40.0)]));
        assert!(!r.is_tripped());
    }

    #[test]
    fn trips_when_a_sensor_reaches_unc() {
        let mut r = Reflex::new(limits());
        // Peripheral hits its 80 °C unc exactly.
        assert!(r.evaluate(&[("CPU1 Temp", 50.0), ("Peripheral Temp", 80.0)]));
        assert!(r.is_tripped());
    }

    #[test]
    fn stays_tripped_within_hysteresis_band() {
        let mut r = Reflex::new(limits());
        r.evaluate(&[("Peripheral Temp", 82.0)]); // trip
        assert!(r.is_tripped());
        // Drop to 79 °C — below unc (80) but NOT below unc - hyst (78) → still tripped.
        assert!(r.evaluate(&[("Peripheral Temp", 79.0)]));
        assert!(r.is_tripped());
    }

    #[test]
    fn clears_only_below_unc_minus_hysteresis() {
        let mut r = Reflex::new(limits());
        r.evaluate(&[("Peripheral Temp", 82.0)]); // trip
                                                  // 77.9 °C < 80 - 2 = 78 → clears.
        assert!(!r.evaluate(&[("Peripheral Temp", 77.9)]));
        assert!(!r.is_tripped());
    }

    #[test]
    fn clearing_requires_all_sensors_under_band() {
        let mut r = Reflex::new(limits());
        r.evaluate(&[("CPU1 Temp", 92.0), ("Peripheral Temp", 82.0)]); // trip
                                                                       // Peripheral clears but CPU still hot → stays tripped.
        assert!(r.evaluate(&[("CPU1 Temp", 88.0), ("Peripheral Temp", 70.0)]));
        assert!(r.is_tripped());
        // Both now clear (CPU < 87, Periph < 78).
        assert!(!r.evaluate(&[("CPU1 Temp", 86.0), ("Peripheral Temp", 70.0)]));
    }

    #[test]
    fn unthresholded_sensor_never_trips_or_blocks() {
        let mut r = Reflex::new(limits());
        // System Temp very hot but has no unc → no trip.
        assert!(!r.evaluate(&[("System Temp", 200.0)]));
        // Trip via CPU, then System Temp staying hot must not block clearing.
        r.evaluate(&[("CPU1 Temp", 95.0)]);
        assert!(r.is_tripped());
        assert!(!r.evaluate(&[("CPU1 Temp", 80.0), ("System Temp", 200.0)]));
    }

    #[test]
    fn missing_sensor_in_limits_is_ignored() {
        let mut r = Reflex::new(limits());
        // Unknown sensor name → ignored entirely.
        assert!(!r.evaluate(&[("Unknown Temp", 999.0)]));
    }
}
