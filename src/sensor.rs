use std::time::{Duration, Instant};

// ── Snapshot ──────────────────────────────────────────────────────────────────

/// All sensor readings captured in a single poll cycle.
///
/// `temps` and `fans` are ordered by the name lists established at startup from
/// the SDR walk.  Order is stable across ticks for a given daemon run.
/// `None` values mean the BMC reported the reading as unavailable, or the
/// sensor was absent from the SDR map.
///
/// The poll loop records `sampled_at` immediately after all `Get Sensor
/// Reading` calls return, so that stale-data detection is based on wall time,
/// not on whether the values themselves changed.
#[derive(Debug, Clone)]
pub struct Snapshot {
    // ── Temperature sensors (discovered order) ────────────────────────────────
    /// `(name, reading_°C)` for every temperature sensor the SDR walk found,
    /// in stable discovery order.
    pub temps: Vec<(String, Option<f64>)>,

    // ── Fan tachometers (discovered order) ────────────────────────────────────
    /// `(name, reading_rpm)` for every fan sensor the SDR walk found,
    /// in stable discovery order.
    pub fans: Vec<(String, Option<f64>)>,

    // ── Power ─────────────────────────────────────────────────────────────────
    /// Total system power draw in Watts from the DCMI `Get Power Reading`
    /// command.  `None` if the BMC does not support DCMI or reports the
    /// measurement as inactive.
    pub total_power_w: Option<f64>,

    /// Applied PWM duty (percent) per control zone, indexed by zone number.
    ///
    /// Sourced from the BMC duty read-back.  Empty until the first control
    /// tick populates it; `None` for a zone whose read-back failed this tick.
    pub zone_pwm: Vec<Option<f64>>,

    /// Wall-clock time at which this snapshot was collected.
    pub sampled_at: Instant,
}

impl Snapshot {
    // ── Safety ────────────────────────────────────────────────────────────────

    /// Named temperature readings `(name, value)` for every available
    /// temperature sensor, for threshold-reflex evaluation against the SDR
    /// per-sensor limits.  Unavailable sensors (`None` reading) are omitted.
    pub fn named_temps(&self) -> Vec<(&str, f64)> {
        self.temps
            .iter()
            .filter_map(|(n, v)| v.map(|t| (n.as_str(), t)))
            .collect()
    }

    /// `true` if the snapshot is older than `threshold`.
    pub fn is_stale(&self, threshold: Duration) -> bool {
        self.sampled_at.elapsed() > threshold
    }
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn idle_snapshot() -> Snapshot {
        Snapshot {
            temps: vec![
                ("CPU1 Temp".to_string(), Some(48.0)),
                ("CPU2 Temp".to_string(), Some(47.0)),
                ("PCH Temp".to_string(), Some(45.0)),
                ("Peripheral Temp".to_string(), Some(41.0)),
                ("MB_10G Temp".to_string(), Some(53.0)),
            ],
            fans: vec![
                ("FAN1".to_string(), Some(7100.0)),
                ("FAN3".to_string(), Some(7000.0)),
                ("FANA".to_string(), Some(6900.0)),
                ("FANC".to_string(), Some(7000.0)),
                ("FANE".to_string(), Some(1200.0)),
            ],
            total_power_w: Some(216.0),
            zone_pwm: vec![Some(40.0), Some(45.0)],
            sampled_at: Instant::now(),
        }
    }

    // ── named_temps ─────────────────────────────────────────────────────────

    #[test]
    fn named_temps_lists_populated_sensors() {
        let s = idle_snapshot();
        let nt = s.named_temps();
        assert_eq!(nt.len(), 5);
        assert!(nt.contains(&("CPU1 Temp", 48.0)));
        assert!(nt.contains(&("MB_10G Temp", 53.0)));
    }

    #[test]
    fn named_temps_omits_missing_sensors() {
        let s = Snapshot {
            temps: vec![
                ("CPU1 Temp".to_string(), None),
                ("CPU2 Temp".to_string(), Some(47.0)),
                ("PCH Temp".to_string(), None),
                ("Peripheral Temp".to_string(), Some(41.0)),
                ("MB_10G Temp".to_string(), Some(53.0)),
            ],
            ..idle_snapshot()
        };
        let nt = s.named_temps();
        assert_eq!(nt.len(), 3);
        assert!(!nt.iter().any(|(n, _)| *n == "CPU1 Temp"));
        assert!(!nt.iter().any(|(n, _)| *n == "PCH Temp"));
    }

    #[test]
    fn named_temps_dynamic_count() {
        // Verify the implementation works for an arbitrary number of temps.
        let s = Snapshot {
            temps: vec![
                ("T1".to_string(), Some(30.0)),
                ("T2".to_string(), Some(40.0)),
                ("T3".to_string(), None),
            ],
            fans: vec![],
            total_power_w: None,
            zone_pwm: vec![],
            sampled_at: Instant::now(),
        };
        let nt = s.named_temps();
        assert_eq!(nt.len(), 2);
        assert!(nt.contains(&("T1", 30.0)));
        assert!(nt.contains(&("T2", 40.0)));
    }

    // ── is_stale ──────────────────────────────────────────────────────────────

    #[test]
    fn is_stale_false_for_fresh_snapshot() {
        assert!(!idle_snapshot().is_stale(Duration::from_secs(20)));
    }

    #[test]
    fn is_stale_true_for_old_snapshot() {
        let s = Snapshot {
            sampled_at: Instant::now() - Duration::from_secs(21),
            ..idle_snapshot()
        };
        assert!(s.is_stale(Duration::from_secs(20)));
    }

    #[test]
    fn is_stale_false_just_before_threshold() {
        let s = Snapshot {
            sampled_at: Instant::now() - Duration::from_secs(19),
            ..idle_snapshot()
        };
        assert!(!s.is_stale(Duration::from_secs(20)));
    }
}
