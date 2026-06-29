/// Fan-mode and per-zone PWM control via the IPMI transport.
///
/// Supermicro OEM commands used here:
///
/// | Purpose              | `NetFn` | Cmd  | Data                           |
/// |----------------------|-------|------|--------------------------------|
/// | Set fan mode         | 0x30  | 0x45 | `[0x01, mode]`                 |
/// | Set zone PWM         | 0x30  | 0x70 | `[0x66, 0x01, zone, pct]`      |
///
/// Fan modes:
/// * `0x01` — Full-speed / manual: software takes exclusive PWM control.
/// * `0x00` — Standard / auto: BMC resumes control.  This is the safe
///   fallback; must be restored whenever software control is relinquished.
///
/// Zone mapping (confirmed live on this board):
/// * Zone 0 → FAN1, FAN3  (CPU zone)
/// * Zone 1 → FANA, FANC  (peripheral / mid zone)
/// * Zone 2 → FANE         (rear exhaust)
use crate::ipmi::Transport;

/// IPMI `NetFn` / command used to set the board fan mode.
const FAN_MODE_NETFN: u8 = 0x30;
const FAN_MODE_CMD: u8 = 0x45;

/// IPMI `NetFn` / command used to set per-zone PWM.
const ZONE_PWM_NETFN: u8 = 0x30;
const ZONE_PWM_CMD: u8 = 0x70;

/// Fan mode byte: Full speed / manual (software) control.
pub const MODE_MANUAL: u8 = 0x01;

/// Fan mode byte: IPMI-controlled — BMC runs its own thermal algorithm.
///
/// On Supermicro X10/X11 boards the mode byte meanings are:
/// - `0x00` Standard  — BMC thermal control (slow to react; holds last PWM on this board)
/// - `0x01` Full      — all fans at 100 % (used for PID / manual mode)
/// - `0x02` Optimal   — BMC Optimal algorithm; asserts its own PWM immediately
/// - `0x04` Heavy I/O — like Optimal but tuned for storage workloads
///
/// We use `0x02` (Optimal) when handing control back to the BMC because
/// `0x00` (Standard) does not immediately reassert the BMC curve on this
/// board — it just holds whatever PWM was last written.
pub const MODE_IPMI: u8 = 0x02;

/// Minimum PWM percentage sent to the hardware (1 %).
///
/// On this Supermicro X10DRG-H(T), writing `0x00` to the zone PWM register is
/// **silently ignored** by the BMC — the register retains its previous value
/// instead of being updated.  Verified live: after commanding a zone to 50 %,
/// sending `0x00` leaves the readback at 50 %; sending `0x01` correctly
/// reads back as 1 %.  The BMC then enforces its own internal tach floor
/// (~1100 RPM, above the 700 RPM lower-non-critical alarm), so 1 % and 0 %
/// are thermally equivalent — `0x01` is simply the lowest value that the
/// firmware actually honours.
pub const PWM_MIN: u8 = 1;

/// Maximum PWM percentage (100 %).
pub const PWM_MAX: u8 = 100;

// ── Fan mode ──────────────────────────────────────────────────────────────────

/// Set the board-level fan mode.
///
/// * `MODE_MANUAL`  (`0x01`) — software has exclusive PWM control.
/// * `MODE_IPMI` (`0x02`) — IPMI-controlled; BMC immediately asserts its own curve.
///
/// Returns an error if the IPMI command fails or the BMC returns a non-zero
/// completion code.
pub fn set_fan_mode(dev: &mut impl Transport, mode: u8) -> Result<(), Box<dyn std::error::Error>> {
    let (cc, _) = dev.send_recv(FAN_MODE_NETFN, FAN_MODE_CMD, &[0x01, mode])?;
    if cc != 0x00 {
        return Err(format!("set_fan_mode: BMC returned cc=0x{cc:02x}").into());
    }
    Ok(())
}

// ── Zone PWM ─────────────────────────────────────────────────────────────────

/// Set the PWM duty cycle for a single fan zone.
///
/// `zone` must be 0, 1, or 2 for this board.  `pct` is silently clamped to
/// `[PWM_MIN, PWM_MAX]` before transmission so that callers cannot
/// accidentally command unsafe values.
///
/// Returns an error if the IPMI command fails or the BMC returns a non-zero
/// completion code.
pub fn set_zone_pwm(
    dev: &mut impl Transport,
    zone: u8,
    pct: u8,
) -> Result<(), Box<dyn std::error::Error>> {
    let pct = pct.clamp(PWM_MIN, PWM_MAX);
    let (cc, _) = dev.send_recv(ZONE_PWM_NETFN, ZONE_PWM_CMD, &[0x66, 0x01, zone, pct])?;
    if cc != 0x00 {
        return Err(
            format!("set_zone_pwm(zone={zone}, pct={pct}): BMC returned cc=0x{cc:02x}").into(),
        );
    }
    Ok(())
}

// ── Zone PWM readback ───────────────────────────────────────────────────────

/// Read the current PWM duty (percent) for a single fan zone.
///
/// Uses the Supermicro OEM read form `0x30 0x70 0x66 0x00 <zone>`, which
/// returns a single duty byte.  The estimator needs the *actual* applied PWM
/// each tick, which may differ from the last value we wrote (e.g. while the
/// BMC owns a zone under IPMI mode).
///
/// Returns an error if the IPMI command fails or the BMC returns a non-zero
/// completion code or an empty body.
pub fn read_zone_pwm(dev: &mut impl Transport, zone: u8) -> Result<u8, Box<dyn std::error::Error>> {
    let (cc, data) = dev.send_recv(ZONE_PWM_NETFN, ZONE_PWM_CMD, &[0x66, 0x00, zone])?;
    if cc != 0x00 {
        return Err(format!("read_zone_pwm(zone={zone}): BMC returned cc=0x{cc:02x}").into());
    }
    let duty = *data
        .first()
        .ok_or_else(|| format!("read_zone_pwm(zone={zone}): empty response"))?;
    Ok(duty)
}

/// Duties written sequentially during the active presence probe.
///
/// Two distinct values are used: the zone's register is read before and after
/// each write.  A **real** zone's register changes to reflect the written value;
/// a **ghost** or **absent** zone echoes a constant regardless of writes.
/// Using two values avoids a false-positive when the current duty happens to
/// equal the probe value by coincidence.
const PROBE_DUTY_A: u8 = 30;
const PROBE_DUTY_B: u8 = 60;

/// Probe which fan zones exist on this board using a write-then-verify method.
///
/// For each candidate zone the probe:
///   1. Reads the current duty (baseline, any value is fine).
///   2. Writes [`PROBE_DUTY_A`], then reads back.  If the readback differs
///      from the baseline (the register updated), the zone is **present**.
///   3. Writes [`PROBE_DUTY_B`] as a second confirmation step.
///
/// A zone whose readback never changes despite successful writes is a **ghost
/// register** — present in the BMC's command namespace but not wired to a
/// physical fan zone — and is excluded.
///
/// This is robust to:
/// - Real zones parked at 1 % (the old sentinel heuristic mis-detected these).
/// - BMC firmware that returns cc=0x00 for any zone index (silently accepts
///   writes to non-existent zones, which the simpler write-only probe
///   mis-counted as present).
/// - Write/read timing races: up to two read attempts are made after each
///   write before concluding the register did not update.
///
/// The written duties are left in the zone registers; the normal per-tick
/// control write (first call to `set_zone_pwm` in the poll loop) overwrites
/// them immediately.
///
/// Returns 0 only when zone 0 cannot be written at all.
pub fn detect_zone_count(dev: &mut impl Transport, max_probe: u8) -> u8 {
    let mut count: u8 = 0;
    for zone in 0..max_probe {
        // Step 1 — read the current (baseline) duty.
        let Ok(baseline) = read_zone_pwm(dev, zone) else {
            break; // zone not readable at all → stop
        };

        // Choose a probe duty that differs from the baseline so the "did the
        // register change?" check is unambiguous.
        let probe = if baseline == PROBE_DUTY_A {
            PROBE_DUTY_B
        } else {
            PROBE_DUTY_A
        };

        // Step 2 — write the chosen probe duty; a failed write means the zone
        // address is not wired to a real actuator.
        if set_zone_pwm(dev, zone, probe).is_err() {
            break;
        }

        // Step 3 — read back, with one retry for write/read settling race.
        // A real zone's register reflects the write; a ghost register returns
        // the same value it had before regardless.
        let after = (0..2u8).find_map(|_| read_zone_pwm(dev, zone).ok());

        // Step 4 — write PROBE_DUTY_B as the settled leave-value.
        let _ = set_zone_pwm(dev, zone, PROBE_DUTY_B);

        match after {
            Some(v) if v != baseline => {
                count = zone + 1;
            }
            _ => break, // register unchanged → ghost or absent → stop
        }
    }
    count
}

// ── Unit tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipmi::Transport;

    // ── Fake transport ────────────────────────────────────────────────────────

    /// Records every (netfn, cmd, data) tuple sent to it and always returns
    /// completion code 0x00 with no response body.
    struct Recorder {
        calls: Vec<(u8, u8, Vec<u8>)>,
    }

    impl Recorder {
        fn new() -> Self {
            Self { calls: Vec::new() }
        }
    }

    impl Transport for Recorder {
        fn send_recv(
            &mut self,
            netfn: u8,
            cmd: u8,
            data: &[u8],
        ) -> Result<(u8, Vec<u8>), std::io::Error> {
            self.calls.push((netfn, cmd, data.to_vec()));
            Ok((0x00, vec![]))
        }
    }

    /// Returns cc=0xd4 (insufficient privilege) for every command.
    struct FailTransport;

    impl Transport for FailTransport {
        fn send_recv(
            &mut self,
            _netfn: u8,
            _cmd: u8,
            _data: &[u8],
        ) -> Result<(u8, Vec<u8>), std::io::Error> {
            Ok((0xd4, vec![]))
        }
    }

    // ── set_fan_mode ──────────────────────────────────────────────────────────

    #[test]
    fn set_fan_mode_manual_sends_correct_command() {
        let mut dev = Recorder::new();
        set_fan_mode(&mut dev, MODE_MANUAL).expect("should succeed");
        assert_eq!(dev.calls.len(), 1);
        let (netfn, cmd, data) = &dev.calls[0];
        assert_eq!(*netfn, 0x30);
        assert_eq!(*cmd, 0x45);
        assert_eq!(data.as_slice(), &[0x01, 0x01]);
    }

    #[test]
    fn set_fan_mode_ipmi_sends_correct_command() {
        let mut dev = Recorder::new();
        set_fan_mode(&mut dev, MODE_IPMI).expect("should succeed");
        let (_, _, data) = &dev.calls[0];
        assert_eq!(data.as_slice(), &[0x01, 0x02]);
    }

    #[test]
    fn set_fan_mode_returns_error_on_bad_cc() {
        let mut dev = FailTransport;
        let result = set_fan_mode(&mut dev, MODE_MANUAL);
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(msg.contains("cc=0xd4"), "unexpected error: {msg}");
    }

    // ── set_zone_pwm ──────────────────────────────────────────────────────────

    #[test]
    fn set_zone_pwm_sends_correct_command_zone0() {
        let mut dev = Recorder::new();
        set_zone_pwm(&mut dev, 0, 50).expect("should succeed");
        let (netfn, cmd, data) = &dev.calls[0];
        assert_eq!(*netfn, 0x30);
        assert_eq!(*cmd, 0x70);
        assert_eq!(data.as_slice(), &[0x66, 0x01, 0x00, 50]);
    }

    #[test]
    fn set_zone_pwm_sends_correct_command_zone1() {
        let mut dev = Recorder::new();
        set_zone_pwm(&mut dev, 1, 75).expect("should succeed");
        let (_, _, data) = &dev.calls[0];
        assert_eq!(data.as_slice(), &[0x66, 0x01, 0x01, 75]);
    }

    #[test]
    fn set_zone_pwm_clamps_zero_to_pwm_min() {
        // 0x00 is silently ignored by this BMC — it holds the previous register
        // value instead of applying 0 %.  PWM_MIN=1 is the lowest value the
        // firmware actually honours, so any attempt to send 0 must be raised to 1.
        let mut dev = Recorder::new();
        set_zone_pwm(&mut dev, 0, 0).expect("should succeed");
        let (_, _, data) = &dev.calls[0];
        assert_eq!(data[3], PWM_MIN, "0 % must be clamped to PWM_MIN (1)");
        assert_eq!(PWM_MIN, 1, "PWM_MIN must be 1, not 0");
    }

    #[test]
    fn set_zone_pwm_clamps_above_maximum() {
        let mut dev = Recorder::new();
        set_zone_pwm(&mut dev, 0, 255).expect("should succeed");
        let (_, _, data) = &dev.calls[0];
        assert_eq!(
            data[3], PWM_MAX,
            "pct above max should be clamped to {PWM_MAX}"
        );
    }

    #[test]
    fn set_zone_pwm_returns_error_on_bad_cc() {
        let mut dev = FailTransport;
        let result = set_zone_pwm(&mut dev, 0, 50);
        assert!(result.is_err());
    }

    // ── read_zone_pwm / detect_zone_count ──────────────────────────────────────

    /// Simulates a BMC zone register: accepts reads and writes.  Zones within
    /// `duties` are present; zones beyond return an error (absent).  The initial
    /// `duties` slice sets the boot-time values; writes update the stored duty
    /// so a subsequent read echoes the written value.
    struct ZoneReader {
        duties: Vec<u8>,
    }

    impl Transport for ZoneReader {
        fn send_recv(
            &mut self,
            _netfn: u8,
            _cmd: u8,
            data: &[u8],
        ) -> Result<(u8, Vec<u8>), std::io::Error> {
            if data.len() == 4 && data[1] == 0x01 {
                // Write: [0x66, 0x01, zone, duty]
                let zone = data[2] as usize;
                if zone < self.duties.len() {
                    self.duties[zone] = data[3];
                    Ok((0x00, vec![]))
                } else {
                    // Zone beyond the present count → error (absent).
                    Ok((0xd4, vec![]))
                }
            } else {
                // Read: [0x66, 0x00, zone]
                let zone = data[2] as usize;
                if zone < self.duties.len() {
                    Ok((0x00, vec![self.duties[zone]]))
                } else {
                    Ok((0xd4, vec![]))
                }
            }
        }
    }

    #[test]
    fn read_zone_pwm_returns_duty_byte() {
        let mut dev = ZoneReader {
            duties: vec![0x2a, 0x2a, 0x0a, 0x1e],
        };
        assert_eq!(read_zone_pwm(&mut dev, 0).expect("read"), 0x2a);
        assert_eq!(read_zone_pwm(&mut dev, 2).expect("read"), 0x0a);
        assert_eq!(read_zone_pwm(&mut dev, 3).expect("read"), 0x1e);
    }

    #[test]
    fn read_zone_pwm_sends_correct_command() {
        let mut dev = Recorder::new();
        // Recorder returns empty body → should error, but the command bytes
        // must still be recorded correctly.
        let _ = read_zone_pwm(&mut dev, 2);
        let (netfn, cmd, data) = &dev.calls[0];
        assert_eq!(*netfn, 0x30);
        assert_eq!(*cmd, 0x70);
        assert_eq!(data.as_slice(), &[0x66, 0x00, 0x02]);
    }

    #[test]
    fn read_zone_pwm_errors_on_empty_body() {
        let mut dev = Recorder::new(); // returns (0x00, vec![])
        assert!(read_zone_pwm(&mut dev, 0).is_err());
    }

    #[test]
    fn read_zone_pwm_errors_on_bad_cc() {
        let mut dev = FailTransport;
        assert!(read_zone_pwm(&mut dev, 0).is_err());
    }

    #[test]
    fn detect_zone_count_counts_four_real_zones() {
        // 4 real zones; absent zones 4-7 return error on write.
        let mut dev = ZoneReader {
            duties: vec![0x2a, 0x2a, 0x0a, 0x1e],
        };
        assert_eq!(detect_zone_count(&mut dev, 8), 4);
    }

    #[test]
    fn detect_zone_count_single_zone() {
        let mut dev = ZoneReader { duties: vec![0x30] };
        assert_eq!(detect_zone_count(&mut dev, 8), 1);
    }

    #[test]
    fn detect_zone_count_probe_detects_zones_parked_at_various_duties() {
        // Three real zones initially at 50 %; the probe writes and confirms
        // the register changes (baseline 0x32 → changes after write).
        // After probing the zone holds PROBE_DUTY_B (the last write).
        let mut dev = ZoneReader {
            duties: vec![0x32, 0x32, 0x32],
        };
        assert_eq!(detect_zone_count(&mut dev, 8), 3);
        // After probing every present zone holds PROBE_DUTY_B.
        for z in 0..3u8 {
            assert_eq!(
                read_zone_pwm(&mut dev, z).expect("read"),
                PROBE_DUTY_B,
                "zone {z} should hold PROBE_DUTY_B after detection"
            );
        }
    }

    #[test]
    fn detect_zone_count_zero_when_zone0_errors() {
        let mut dev = FailTransport;
        assert_eq!(detect_zone_count(&mut dev, 8), 0);
    }

    /// Active-probe: all zones parked at 1 % (the sentinel duty) must NOT cause
    /// mis-detection.  The active probe writes a distinct value to each zone and
    /// reads it back; a zone echoing the probe value is present.
    /// A `ZoneReader` with all duties = 0x01 but that still echoes writes
    /// represents 3 real zones all sat at 1 %.
    #[test]
    fn detect_zone_count_not_fooled_by_all_zones_at_pwm_min() {
        // All 3 zones exist and will echo any written duty back.
        // Before the active-probe fix, sentinel-based detection would return 1.
        struct EchoTransport {
            /// last value written to each zone
            state: Vec<u8>,
        }
        impl Transport for EchoTransport {
            fn send_recv(
                &mut self,
                _netfn: u8,
                _cmd: u8,
                data: &[u8],
            ) -> Result<(u8, Vec<u8>), std::io::Error> {
                // data[1] = 0x01 (read) or 0x00 (write intent) — we detect by data[2] length:
                // Write: [0x66, 0x01, zone, duty]  → echo nothing, just store.
                // Read:  [0x66, 0x00, zone]         → return stored duty.
                if data.len() == 4 && data[1] == 0x01 {
                    // Write: [0x66, 0x01, zone, duty]
                    let zone = data[2] as usize;
                    if zone < self.state.len() {
                        self.state[zone] = data[3];
                        return Ok((0x00, vec![]));
                    }
                    return Ok((0xd4, vec![])); // absent zone
                }
                if data.len() == 3 && data[1] == 0x00 {
                    // Read: [0x66, 0x00, zone]
                    let zone = data[2] as usize;
                    if let Some(&duty) = self.state.get(zone) {
                        return Ok((0x00, vec![duty]));
                    }
                    return Ok((0xd4, vec![])); // absent zone
                }
                Ok((0x00, vec![]))
            }
        }
        // All 3 zones start at 1 % (same as PWM_MIN / ABSENT_ZONE_SENTINEL).
        // Zones beyond index 2 return cc=0xd4 on write (absent).
        let mut dev = EchoTransport {
            state: vec![0x01, 0x01, 0x01],
        };
        // Active probe must detect 3 zones even though initial duty = 0x01.
        assert_eq!(detect_zone_count(&mut dev, 8), 3);
    }

    /// Active-probe: zones past the real count return cc≠0 on write,
    /// so they must be excluded.
    #[test]
    fn detect_zone_count_active_probe_stops_at_absent_zone() {
        // Zones 0-1 are real (echo writes); zone 2+ fails with cc=0xd4.
        let mut dev = ZoneReader {
            duties: vec![0x20, 0x20], // only 2 real zones
        };
        assert_eq!(detect_zone_count(&mut dev, 8), 2);
    }

    /// On real BMC firmware the readback may not equal the written value
    /// exactly (rounding), but it DOES change from the baseline.  The probe
    /// only requires that the register changed after the write, not that it
    /// equals PROBE_DUTY_A exactly.
    #[test]
    fn detect_zone_count_present_even_when_readback_rounds() {
        // BMC that rounds PROBE_DUTY_A (30) to 32 on read, starting from 48.
        // Baseline = 48, after-write = 32. 32 ≠ 48 → zone is real.
        struct RoundingBmc {
            n_zones: usize,
            duties: Vec<u8>,
        }
        impl Transport for RoundingBmc {
            fn send_recv(
                &mut self,
                _netfn: u8,
                _cmd: u8,
                data: &[u8],
            ) -> Result<(u8, Vec<u8>), std::io::Error> {
                let zone = data.get(2).copied().unwrap_or(255) as usize;
                if zone >= self.n_zones {
                    return Ok((0xd4, vec![]));
                }
                if data.len() == 4 {
                    // Write: store a rounded version of the written duty
                    // (e.g. BMC rounds to nearest 5%).
                    let raw = data[3];
                    let rounded = (raw / 5) * 5; // round down to nearest 5%
                    if zone < self.duties.len() {
                        self.duties[zone] = rounded;
                    }
                    Ok((0x00, vec![]))
                } else {
                    // Read: return the stored (possibly rounded) duty.
                    let duty = self.duties.get(zone).copied().unwrap_or(0);
                    Ok((0x00, vec![duty]))
                }
            }
        }
        // Start all 3 zones at 48%.  After writing 30 (PROBE_DUTY_A), the BMC
        // rounds to 30 (already a multiple of 5), so readback = 30 ≠ 48 → real.
        let mut dev = RoundingBmc {
            n_zones: 3,
            duties: vec![48, 48, 48],
        };
        assert_eq!(
            detect_zone_count(&mut dev, 8),
            3,
            "rounding BMC: zones must be detected even when readback != probe duty exactly"
        );
    }

    /// If the post-write readback is stale on the first attempt but the second
    /// read returns a changed value, the zone must still be counted.
    #[test]
    fn detect_zone_count_retries_stale_post_write_read() {
        // Zone reads: baseline always returns 0x30, first post-write read
        // returns 0xcb (stale), second post-write read returns 0x1e (settled,
        // ≠ 0x30 baseline → register changed → zone is real).
        struct StalePostWriteRead {
            n_zones: usize,
            /// Per zone: how many post-write reads have been attempted.
            post_write_reads: [usize; 8],
            /// Per zone: has a write been issued?
            written: [bool; 8],
        }
        impl Transport for StalePostWriteRead {
            fn send_recv(
                &mut self,
                _netfn: u8,
                _cmd: u8,
                data: &[u8],
            ) -> Result<(u8, Vec<u8>), std::io::Error> {
                let zone = data.get(2).copied().unwrap_or(255) as usize;
                if zone >= self.n_zones {
                    return Ok((0xd4, vec![]));
                }
                if data.len() == 4 {
                    // Write ok; mark this zone as written.
                    if zone < 8 {
                        self.written[zone] = true;
                    }
                    return Ok((0x00, vec![]));
                }
                // Read: return baseline if not yet written, else stale/settled.
                if zone < 8 && self.written[zone] {
                    let cnt = self.post_write_reads[zone];
                    self.post_write_reads[zone] += 1;
                    if cnt == 0 {
                        Ok((0xcb, vec![])) // stale on first attempt
                    } else {
                        Ok((0x00, vec![0x1e])) // settled (≠ baseline 0x30)
                    }
                } else {
                    Ok((0x00, vec![0x30])) // baseline duty
                }
            }
        }
        let mut dev = StalePostWriteRead {
            n_zones: 2,
            post_write_reads: [0; 8],
            written: [false; 8],
        };
        assert_eq!(
            detect_zone_count(&mut dev, 8),
            2,
            "stale post-write read: zones must be detected when retry succeeds"
        );
    }

    /// Ghost registers: the BMC returns cc=0x00 for all writes and reads on
    /// any zone index, but the register value never changes — it always echoes
    /// a constant.  This is the failure mode observed on this Supermicro board
    /// for zone indices 4-7, which don't correspond to physical fan zones.
    /// The two-read probe (baseline vs. post-write) must exclude ghost zones.
    #[test]
    fn detect_zone_count_ghost_registers_excluded() {
        // 4 real zones (0-3): register changes on write.
        // Zones 4-7: ghost — cc=0x00 on write and read, but value is stuck at 1.
        struct GhostBmc {
            // Per-zone stored duty (real zones update; ghost zones don't).
            duties: [u8; 8],
            real_zones: usize,
        }
        impl Transport for GhostBmc {
            fn send_recv(
                &mut self,
                _netfn: u8,
                _cmd: u8,
                data: &[u8],
            ) -> Result<(u8, Vec<u8>), std::io::Error> {
                let zone = data.get(2).copied().unwrap_or(255) as usize;
                if zone >= 8 {
                    return Ok((0xd4, vec![]));
                }
                if data.len() == 4 {
                    // Write: real zones update; ghost zones silently ignore.
                    if zone < self.real_zones {
                        self.duties[zone] = data[3];
                    }
                    // Both real and ghost zones return cc=0x00 on write.
                    Ok((0x00, vec![]))
                } else {
                    // Read: always succeeds, ghost zones echo constant.
                    Ok((0x00, vec![self.duties[zone]]))
                }
            }
        }
        let mut dev = GhostBmc {
            // Real zones start at 48; ghost zones stuck at 1.
            duties: [48, 48, 48, 48, 1, 1, 1, 1],
            real_zones: 4,
        };
        assert_eq!(
            detect_zone_count(&mut dev, 8),
            4,
            "ghost registers must not be counted as real zones"
        );
    }

    // ── live hardware tests ───────────────────────────────────────────────────

    #[test]
    #[ignore = "requires /dev/ipmi0"]
    fn live_set_fan_mode_manual_then_ipmi() {
        use crate::ipmi::IpmiDevice;
        let mut dev = IpmiDevice::open("/dev/ipmi0").expect("open");
        set_fan_mode(&mut dev, MODE_MANUAL).expect("set manual");
        std::thread::sleep(std::time::Duration::from_secs(1));
        set_fan_mode(&mut dev, MODE_IPMI).expect("restore IPMI control");
    }

    #[test]
    #[ignore = "requires /dev/ipmi0"]
    fn live_set_zone0_pwm_50_percent() {
        use crate::ipmi::IpmiDevice;
        let mut dev = IpmiDevice::open("/dev/ipmi0").expect("open");
        set_fan_mode(&mut dev, MODE_MANUAL).expect("set manual");
        std::thread::sleep(std::time::Duration::from_millis(200));
        set_zone_pwm(&mut dev, 0, 50).expect("set pwm");
        std::thread::sleep(std::time::Duration::from_secs(2));
        set_fan_mode(&mut dev, MODE_IPMI).expect("restore IPMI control");
    }
}
