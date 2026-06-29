use std::collections::HashMap;
use std::io;

use crate::ipmi::Transport;

/// Sensor classification derived from the SDR sensor-type code (body offset [7]).
///
/// The IPMI spec defines dozens of sensor types; only `Temperature` (0x01) and
/// `Fan` (0x04) are used by this controller.  Everything else is `Other` and is
/// excluded from the active sensor map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensorKind {
    /// Temperature sensor (sensor-type code 0x01).
    Temperature,
    /// Fan tachometer (sensor-type code 0x04).
    Fan,
    /// Any other sensor type — not tracked by the controller.
    Other,
}

/// Analog (numeric) data format of a sensor's raw reading, from the unit byte
/// (IPMI spec Table 43-1, body offset [15], bits [7:6]).  Determines how a raw
/// byte is interpreted before the linear conversion is applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalogFormat {
    /// Raw byte is an unsigned value (`0..=255`).
    Unsigned,
    /// Raw byte is a 1's-complement signed value.
    OnesComplement,
    /// Raw byte is a 2's-complement signed value (temperature sensors here).
    TwosComplement,
    /// Sensor does not return an analog reading; treated as unsigned.
    NotAnalog,
}

/// Decode the analog data format from the unit byte (body offset [15]),
/// using only bits [7:6].
pub fn decode_analog_format(unit_byte: u8) -> AnalogFormat {
    match (unit_byte >> 6) & 0x03 {
        0b00 => AnalogFormat::Unsigned,
        0b01 => AnalogFormat::OnesComplement,
        0b10 => AnalogFormat::TwosComplement,
        _ => AnalogFormat::NotAnalog,
    }
}

/// Linearization coefficients extracted from a Full Sensor Record (type 0x01).
///
/// `upper_noncritical` / `upper_critical` are the linearized upper threshold
/// values from the same record (IPMI spec Table 43-1 body offsets [33] / [32]).
/// They are `None` when the raw threshold byte is `0x00`, which on this board
/// indicates the threshold is not set for that sensor (e.g. fan tachometers
/// carry no meaningful upper-temperature limit).
#[derive(Debug, Clone)]
pub struct SensorMeta {
    pub sensor_number: u8,
    pub m: i16,
    pub b: i16,
    pub b_exp: i8,
    pub r_exp: i8,
    /// Analog data format of the raw reading byte (signed/unsigned).
    pub format: AnalogFormat,
    pub upper_noncritical: Option<f64>,
    pub upper_critical: Option<f64>,
    /// Negative-going hysteresis (°C), as a magnitude delta.  A sensor must
    /// fall this far below a threshold before the threshold is considered
    /// cleared.  `0.0` when the SDR reports no hysteresis.
    pub negative_hysteresis: f64,
    /// Raw sensor-type code from SDR body offset [7] (IPMI Table 42-3).
    /// `0x01` = temperature, `0x04` = fan tachometer.
    pub sensor_type: u8,
    /// Raw base-unit code from SDR body offset [16] (IPMI Table 43-15).
    /// `0x01` = degrees Celsius, `0x12` = RPM.
    pub base_unit: u8,
}

impl SensorMeta {
    /// Classify this sensor by its `sensor_type` and `base_unit` codes.
    ///
    /// A sensor is a `Fan` if its type code is `0x04` *or* its base unit is
    /// RPM (`0x12`), to handle BMC firmware that mis-classifies tachometers.
    /// A sensor is a `Temperature` if its type code is `0x01`.  Everything
    /// else is `Other` and excluded from the active map.
    pub fn kind(&self) -> SensorKind {
        match self.sensor_type {
            0x01 => SensorKind::Temperature,
            0x04 => SensorKind::Fan,
            _ => {
                // Secondary check: classify by base unit (RPM = fan).
                if self.base_unit == 0x12 {
                    SensorKind::Fan
                } else {
                    SensorKind::Other
                }
            }
        }
    }
}

// ── SDR field decoders ─────────────────────────────────────────────────────────

/// Decode the 10-bit two's-complement M field from SDR body bytes [19] and [20].
///
/// Bit layout (IPMI spec Table 36-15):
///   byte[19] = M[7:0]
///   byte[20] bits [7:6] = M[9:8] (two's-complement sign extension from bit 9)
pub fn decode_m(b19: u8, b20: u8) -> i16 {
    let lo = u16::from(b19);
    let hi = (u16::from(b20) >> 6) & 0x03;
    let raw10 = (hi << 8) | lo;
    sign_extend_10(raw10)
}

/// Decode the 10-bit two's-complement B field from SDR body bytes [21] and [22].
///
/// Bit layout:
///   byte[21] = B[7:0]
///   byte[22] bits [7:6] = B[9:8]
pub fn decode_b(b21: u8, b22: u8) -> i16 {
    let lo = u16::from(b21);
    let hi = (u16::from(b22) >> 6) & 0x03;
    let raw10 = (hi << 8) | lo;
    sign_extend_10(raw10)
}

/// Decode `R_exp` (upper nibble, 4-bit signed) and `B_exp` (lower nibble, 4-bit signed)
/// from SDR body byte [24].
///
/// Returns `(r_exp, b_exp)`.
pub fn decode_exponents(b24: u8) -> (i8, i8) {
    let r_exp = sign_extend_4((b24 >> 4) & 0x0f);
    let b_exp = sign_extend_4(b24 & 0x0f);
    (r_exp, b_exp)
}

fn sign_extend_10(val: u16) -> i16 {
    // Bit 9 is the sign bit of a 10-bit two's complement number.
    if val & 0x200 != 0 {
        // Sign-extend: fill upper bits with 1s. The bitwise-or sets the top 6 bits,
        // making the value negative when reinterpreted as i16.
        (val | 0xfc00).cast_signed()
    } else {
        val.cast_signed()
    }
}

fn sign_extend_4(val: u8) -> i8 {
    // Bit 3 is the sign bit of a 4-bit two's complement number.
    if val & 0x08 != 0 {
        // Sign-extend: set the top 4 bits, then reinterpret as i8.
        (val | 0xf0).cast_signed()
    } else {
        val.cast_signed()
    }
}

// ── Linearization ──────────────────────────────────────────────────────────────

/// Interpret a raw sensor byte as a real number according to its analog data
/// format, applying sign extension for the signed (complement) formats.
fn raw_to_f64(raw: u8, format: AnalogFormat) -> f64 {
    match format {
        AnalogFormat::Unsigned | AnalogFormat::NotAnalog => f64::from(raw),
        // 2's complement: reinterpret the byte as a signed 8-bit integer.
        AnalogFormat::TwosComplement => f64::from(raw.cast_signed()),
        // 1's complement: negative when the sign bit is set; magnitude is the
        // bitwise complement of the value.
        AnalogFormat::OnesComplement => {
            if raw & 0x80 != 0 {
                -f64::from(!raw)
            } else {
                f64::from(raw)
            }
        }
    }
}

/// Convert a raw sensor byte to an engineering-unit value using the IPMI
/// linear conversion formula:
///
/// ```text
/// value = (M * raw + B * 10^B_exp) * 10^R_exp
/// ```
///
/// `raw` is first interpreted according to the sensor's [`AnalogFormat`], so
/// 2's-complement sensors (e.g. temperatures, which read below 0 °C) decode
/// negative values correctly instead of wrapping to 255.
pub fn linearize(meta: &SensorMeta, raw: u8) -> f64 {
    let raw = raw_to_f64(raw, meta.format);
    (f64::from(meta.m) * raw + f64::from(meta.b) * 10f64.powi(i32::from(meta.b_exp)))
        * 10f64.powi(i32::from(meta.r_exp))
}

// ── SDR repository walk ────────────────────────────────────────────────────────

/// Parse one raw SDR record (as returned by `Get SDR`, with the leading
/// next-record-id bytes already stripped) into a `(name, SensorMeta)` pair.
///
/// Returns `None` — never an error — when the record is not a linear Full
/// Sensor Record we can use: wrong record type, too short, non-linear
/// conversion, or an id string we can't decode. Callers treat `None` as
/// "skip this record".
///
/// `record` layout (IPMI spec Table 43-1, Full Sensor Record type 0x01):
///
/// ```text
///   header: record_id(2) + version(1) + type(1) + length(1) = 5 bytes
///   body starts at byte 5; body offsets used here:
///     [2]    sensor number
///     [15]   unit byte (bits[7:6] = analog data format)
///     [18]   linearization (0x00 = linear)
///     [19,20] M           [21,22] B
///     [24]   R_exp/B_exp
///     [27]   normal maximum (raw)        — NOT a threshold; skipped
///     [28]   normal minimum (raw)        — NOT a threshold; skipped
///     [32]   upper critical threshold (raw)
///     [33]   upper non-critical threshold (raw)
///     [38]   negative-going hysteresis (raw delta)
///     [42]   id string type/length  (bits[7:6]=type, bits[5:0]=byte-length)
///     [43..] id string bytes
/// ```
pub fn parse_full_sensor_record(record: &[u8]) -> Option<(String, SensorMeta)> {
    // Minimum header: record_id(2) + version(1) + type(1) + length(1) = 5 bytes.
    if record.len() < 5 {
        return None;
    }

    let record_type = record[3];
    if record_type != 0x01 {
        // Not a Full Sensor Record.
        return None;
    }

    let body = &record[5..];

    // We need body offsets up to [42] for the type/length byte, then the id
    // string extends from [43] onwards.  Minimum body size before id string: 43.
    if body.len() < 43 {
        return None;
    }

    let linearization = body[18];
    if linearization != 0x00 {
        // Non-linear sensor — not supported.
        return None;
    }

    let sensor_type = body[7];
    let format = decode_analog_format(body[15]);
    let base_unit = body[16];
    let m = decode_m(body[19], body[20]);
    let b = decode_b(body[21], body[22]);
    let (r_exp, b_exp) = decode_exponents(body[24]);

    // Upper thresholds (raw bytes), linearized through the same conversion.
    // body[32] = upper critical, body[33] = upper non-critical (IPMI Table
    // 43-1).  body[27]/[28] are the *normal range* max/min — NOT thresholds.
    // A raw byte of 0x00 means the threshold is not set for this sensor.
    let upper_critical = threshold_or_none(m, b, b_exp, r_exp, format, body[32]);
    let upper_noncritical = threshold_or_none(m, b, b_exp, r_exp, format, body[33]);

    // Negative-going hysteresis (body[38]) is a *delta*, so only the slope (M)
    // and exponent scaling apply — the B offset must not be added.
    let negative_hysteresis = linearize_delta(m, r_exp, body[38]);

    // Parse the id string (IPMI spec Table 43-1, record byte 47 = body[42]).
    // bits[7:6] = string type  (0x03 = 8-bit ASCII + Latin 1)
    // bits[5:0] = byte length  (0..63)
    let type_len = body[42];
    let str_type = (type_len >> 6) & 0x03;
    let str_len = (type_len & 0x3f) as usize;

    if body.len() < 43 + str_len {
        return None;
    }

    // Only 8-bit ASCII (type 0x03) is used on this board; 6-bit packed / BCD
    // are not decoded.
    if str_type != 0x03 {
        return None;
    }
    let name = String::from_utf8_lossy(&body[43..43 + str_len])
        .trim_end_matches('\0')
        .to_string();

    let sensor_number = body[2];
    Some((
        name,
        SensorMeta {
            sensor_number,
            m,
            b,
            b_exp,
            r_exp,
            format,
            upper_noncritical,
            upper_critical,
            negative_hysteresis,
            sensor_type,
            base_unit,
        },
    ))
}

/// Linearize a raw threshold byte, returning `None` when the raw byte is `0x00`
/// (threshold not set for this sensor).
fn threshold_or_none(
    m: i16,
    b: i16,
    b_exp: i8,
    r_exp: i8,
    format: AnalogFormat,
    raw: u8,
) -> Option<f64> {
    if raw == 0x00 {
        return None;
    }
    let meta = SensorMeta {
        sensor_number: 0,
        m,
        b,
        b_exp,
        r_exp,
        format,
        upper_noncritical: None,
        upper_critical: None,
        negative_hysteresis: 0.0,
        sensor_type: 0,
        base_unit: 0,
    };
    Some(linearize(&meta, raw))
}

/// Linearize a raw *delta* byte (e.g. hysteresis): applies `M` and `R_exp` but
/// omits the `B` offset, returning a non-negative magnitude.
fn linearize_delta(m: i16, r_exp: i8, raw: u8) -> f64 {
    (f64::from(m) * f64::from(raw) * 10f64.powi(i32::from(r_exp))).abs()
}

/// Walk the SDR repository and return a map of sensor-name → `SensorMeta`
/// for every temperature (`sensor_type = 0x01`) and fan (`sensor_type = 0x04`)
/// sensor found in the SDR.  All other sensor types are skipped.
pub fn load_sensor_map(dev: &mut impl Transport) -> Result<HashMap<String, SensorMeta>, io::Error> {
    // Step 1 — Get SDR Repository Info to learn total record count.
    let (cc, info) = dev.send_recv(0x0a, 0x20, &[])?;
    if cc != 0x00 {
        return Err(io::Error::other(format!("Get SDR Repo Info cc=0x{cc:02x}")));
    }
    if info.len() < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "SDR repo info too short",
        ));
    }

    // Step 2 — Reserve SDR Repository (required before partial reads) and
    // Step 3 — Iterate records.
    //
    // If the BMC cancels the reservation mid-walk (cc=0xc5 = "reservation
    // cancelled"), re-reserve and restart from record 0.  The IPMI spec
    // allows this; the BMC cancels reservations on any write to the SDR
    // repository.  We cap retries to avoid an infinite loop on a broken BMC.
    let mut map = HashMap::new();

    // Maximum retries if the BMC repeatedly cancels our reservation.
    'walk: for attempt in 0..3_u8 {
        // Reserve SDR Repo.
        let (cc, resv) = dev.send_recv(0x0a, 0x22, &[])?;
        if cc != 0x00 {
            return Err(io::Error::other(format!("Reserve SDR Repo cc=0x{cc:02x}")));
        }
        if resv.len() < 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "reservation ID too short",
            ));
        }
        let resv_lo = resv[0];
        let resv_hi = resv[1];

        map.clear();
        let mut next_id: u16 = 0x0000;

        while next_id != 0xffff {
            let record_id = next_id;
            let id_lo = (record_id & 0xff) as u8;
            let id_hi = (record_id >> 8) as u8;

            // Request the full record (offset=0, count=0xff = read all).
            let req = [resv_lo, resv_hi, id_lo, id_hi, 0x00, 0xff];
            let (cc, data) = dev.send_recv(0x0a, 0x23, &req)?;

            if cc == 0xc5 {
                // Reservation cancelled — re-reserve and restart the walk.
                if attempt + 1 < 3 {
                    continue 'walk;
                }
                return Err(io::Error::other(
                    "SDR reservation repeatedly cancelled by BMC",
                ));
            }
            if cc != 0x00 {
                return Err(io::Error::other(format!(
                    "Get SDR id=0x{record_id:04x} cc=0x{cc:02x}"
                )));
            }
            if data.len() < 3 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Get SDR response too short",
                ));
            }

            // Response: next_id[1:0], record_data[...]
            next_id = u16::from_le_bytes([data[0], data[1]]);
            let record = &data[2..];

            if let Some((name, meta)) = parse_full_sensor_record(record) {
                if meta.kind() != SensorKind::Other {
                    map.insert(name, meta);
                }
            }
        }

        // Walk completed without reservation cancellation.
        break 'walk;
    }

    Ok(map)
}

/// Completion codes from `Get Sensor Reading` that mean "sensor not readable
/// right now" rather than a protocol or privilege error.  Treated as
/// `Ok(None)` so a single unpopulated fan header does not abort the poll loop.
///
/// * `0xcb` — "Requested sensor, data, or record not present": the SDR entry
///   exists but the BMC cannot address the sensor (e.g. a fan header that is
///   wired in the SDR but physically absent on this board variant).
/// * `0xd5` — "Cannot return requested number of data bytes": sensor disabled
///   or not yet initialised.
const CC_SENSOR_NOT_PRESENT: u8 = 0xcb;
const CC_SENSOR_DISABLED: u8 = 0xd5;

/// Read a single raw sensor byte and return the linearized value.
///
/// Returns `None` if the reading is marked as unavailable by the BMC, or if
/// the BMC returns a "sensor not present / disabled" completion code
/// ([`CC_SENSOR_NOT_PRESENT`] / [`CC_SENSOR_DISABLED`]).  All other non-zero
/// completion codes are returned as errors.
pub fn read_sensor(dev: &mut impl Transport, meta: &SensorMeta) -> Result<Option<f64>, io::Error> {
    let (cc, data) = dev.send_recv(0x04, 0x2d, &[meta.sensor_number])?;
    if cc != 0x00 {
        // Treat "not present" / "disabled" as a soft unavailable, not fatal.
        if cc == CC_SENSOR_NOT_PRESENT || cc == CC_SENSOR_DISABLED {
            return Ok(None);
        }
        return Err(io::Error::other(format!(
            "Get Sensor Reading cc=0x{cc:02x}"
        )));
    }
    if data.len() < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "sensor reading too short",
        ));
    }
    let raw = data[0];
    // Byte 2 bits [5] = reading/state unavailable when 1.
    let unavailable = (data[1] & 0x20) != 0;
    if unavailable {
        return Ok(None);
    }
    Ok(Some(linearize(meta, raw)))
}

// ── DCMI power reading ─────────────────────────────────────────────────────────

/// Holds the values returned by a DCMI `Get Power Reading` command.
///
/// All fields are in Watts.  `activated` reflects bit 6 of the state byte:
/// `true` means the power-management subsystem is actively monitoring.
#[derive(Debug, Clone, PartialEq)]
pub struct DcmiPowerReading {
    /// Instantaneous system power draw, Watts.
    pub current_w: u16,
    /// Minimum power draw observed during the sampling period.
    pub min_w: u16,
    /// Maximum power draw observed during the sampling period.
    pub max_w: u16,
    /// Average power draw over the sampling period.
    pub avg_w: u16,
    /// `true` when the power-management subsystem is activated.
    pub activated: bool,
}

/// Parse the raw response payload from a DCMI `Get Power Reading` command
/// (netfn `0x2c`, cmd `0x02`, mode `0x01`) into a [`DcmiPowerReading`].
///
/// `payload` is the slice **after** the completion code (i.e. `data` returned
/// by [`Transport::send_recv`]).  The first byte must be the DCMI group
/// extension echo (`0xdc`); if it is absent or the slice is too short, `None`
/// is returned.
///
/// Wire layout (DCMI 1.0 spec, Table 6-2):
///
/// | Offset | Size | Field                 |
/// |--------|------|-----------------------|
/// | 0      | 1    | Group extension (`0xdc`) |
/// | 1      | 2 LE | Current power (W)     |
/// | 3      | 2 LE | Minimum power (W)     |
/// | 5      | 2 LE | Maximum power (W)     |
/// | 7      | 2 LE | Average power (W)     |
/// | 9      | 4 LE | IPMI timestamp        |
/// | 13     | 4 LE | Sampling period (ms)  |
/// | 17     | 1    | State flags           |
pub fn parse_dcmi_power_response(payload: &[u8]) -> Option<DcmiPowerReading> {
    // Minimum: group_ext(1) + cur(2) + min(2) + max(2) + avg(2) + ts(4) + period(4) + state(1) = 18
    if payload.len() < 18 {
        return None;
    }
    if payload[0] != 0xdc {
        return None;
    }
    let current_w = u16::from_le_bytes([payload[1], payload[2]]);
    let min_w = u16::from_le_bytes([payload[3], payload[4]]);
    let max_w = u16::from_le_bytes([payload[5], payload[6]]);
    let avg_w = u16::from_le_bytes([payload[7], payload[8]]);
    // State byte at offset 17; bit 6 = "Power Measurement Active".
    let activated = (payload[17] & 0x40) != 0;
    Some(DcmiPowerReading {
        current_w,
        min_w,
        max_w,
        avg_w,
        activated,
    })
}

/// Issue a DCMI `Get Power Reading` command and return the parsed result.
///
/// Returns `Ok(None)` if the BMC indicates the reading is not active.
/// Returns `Err` on transport errors or malformed responses.
///
/// This is a system-wide (total) power reading — not per-PSU.  The DCMI
/// specification does not provide individual PSU watt readings; only the
/// aggregate is available through this interface.
pub fn read_dcmi_power(dev: &mut impl Transport) -> Result<Option<DcmiPowerReading>, io::Error> {
    // DCMI Get Power Reading:
    //   netfn = 0x2c  (IPMI Group Extension Request)
    //   cmd   = 0x02
    //   data  = [0xdc, 0x01, 0x00, 0x00]
    //             ^^^   ^^^   ^^^   ^^^
    //             |     |     |     reserved
    //             |     |     reserved
    //             |     0x01 = "System Power Statistics" (mode)
    //             group extension identification (DCMI = 0xdc)
    let (cc, data) = dev.send_recv(0x2c, 0x02, &[0xdc, 0x01, 0x00, 0x00])?;
    if cc != 0x00 {
        return Err(io::Error::other(format!(
            "DCMI Get Power Reading cc=0x{cc:02x}"
        )));
    }
    Ok(parse_dcmi_power_response(&data))
}

// ── Unit tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a `SensorMeta` for conversion tests (no thresholds, unsigned).
    fn meta(m: i16, b: i16, b_exp: i8, r_exp: i8) -> SensorMeta {
        SensorMeta {
            sensor_number: 0,
            m,
            b,
            b_exp,
            r_exp,
            format: AnalogFormat::Unsigned,
            upper_noncritical: None,
            upper_critical: None,
            negative_hysteresis: 0.0,
            sensor_type: 0x01,
            base_unit: 0x01,
        }
    }

    // ── decode_analog_format ─────────────────────────────────────────────────

    #[test]
    fn decode_analog_format_unsigned() {
        assert_eq!(decode_analog_format(0x00), AnalogFormat::Unsigned);
    }

    #[test]
    fn decode_analog_format_ones_complement() {
        // bits[7:6] = 0b01 → 1's complement
        assert_eq!(decode_analog_format(0x40), AnalogFormat::OnesComplement);
    }

    #[test]
    fn decode_analog_format_twos_complement() {
        // bits[7:6] = 0b10 → 2's complement
        assert_eq!(decode_analog_format(0x80), AnalogFormat::TwosComplement);
    }

    #[test]
    fn decode_analog_format_not_analog() {
        // bits[7:6] = 0b11 → does not return analog reading
        assert_eq!(decode_analog_format(0xc0), AnalogFormat::NotAnalog);
    }

    #[test]
    fn decode_analog_format_ignores_low_bits() {
        // Only bits[7:6] matter; the rest of the unit byte is masked off.
        assert_eq!(decode_analog_format(0x3f), AnalogFormat::Unsigned);
        assert_eq!(decode_analog_format(0xbf), AnalogFormat::TwosComplement);
    }

    // ── signed linearize ─────────────────────────────────────────────────────

    #[test]
    fn linearize_twos_complement_negative() {
        // 0xFC in 2's complement = -4; identity conversion → -4.0.
        let mut m = meta(1, 0, 0, 0);
        m.format = AnalogFormat::TwosComplement;
        assert_eq!(linearize(&m, 0xfc), -4.0);
        assert_eq!(linearize(&m, 0xff), -1.0);
        assert_eq!(linearize(&m, 0x7f), 127.0);
        assert_eq!(linearize(&m, 0x00), 0.0);
    }

    #[test]
    fn linearize_ones_complement_negative() {
        // 0xFE in 1's complement = -1; identity conversion → -1.0.
        let mut m = meta(1, 0, 0, 0);
        m.format = AnalogFormat::OnesComplement;
        assert_eq!(linearize(&m, 0xfe), -1.0);
        assert_eq!(linearize(&m, 0x00), 0.0);
        assert_eq!(linearize(&m, 0x7f), 127.0);
    }

    #[test]
    fn linearize_unsigned_preserves_high_bytes() {
        // Unsigned (default): 0xFC stays 252, not -4.
        let m = meta(1, 0, 0, 0);
        assert_eq!(linearize(&m, 0xfc), 252.0);
    }

    // ── linearize ──────────────────────────────────────────────────────────────

    #[test]
    fn linearize_identity() {
        // M=1, B=0, B_exp=0, R_exp=0 → value = raw (CPU temp case)
        let meta = meta(1, 0, 0, 0);
        assert_eq!(linearize(&meta, 48), 48.0);
        assert_eq!(linearize(&meta, 0), 0.0);
        assert_eq!(linearize(&meta, 255), 255.0);
    }

    #[test]
    fn linearize_fan_multiplier() {
        // Fan sensors: M=100, B=0, exps=0 → value = raw * 100
        let meta = meta(100, 0, 0, 0);
        assert_eq!(linearize(&meta, 71), 7100.0);
        assert_eq!(linearize(&meta, 70), 7000.0);
    }

    #[test]
    fn linearize_negative_r_exp() {
        // M=1, B=0, B_exp=0, R_exp=-2 → value = raw * 0.01
        let meta = meta(1, 0, 0, -2);
        let result = linearize(&meta, 100);
        assert!((result - 1.0).abs() < 1e-9);
    }

    #[test]
    fn linearize_negative_b_exp() {
        // M=1, B=500, B_exp=-1, R_exp=0 → value = raw + 50
        let meta = meta(1, 500, -1, 0);
        let result = linearize(&meta, 0);
        assert!((result - 50.0).abs() < 1e-9);
    }

    #[test]
    fn linearize_positive_m_positive_b() {
        let meta = meta(2, 10, 0, 0);
        // (2 * 5 + 10 * 1) * 1 = 20
        assert_eq!(linearize(&meta, 5), 20.0);
    }

    #[test]
    fn linearize_negative_m_positive_b() {
        let meta = meta(-1, 100, 0, 0);
        // (-1 * 50 + 100) * 1 = 50
        assert_eq!(linearize(&meta, 50), 50.0);
    }

    #[test]
    fn linearize_positive_m_negative_b() {
        let meta = meta(1, -20, 0, 0);
        // (1 * 30 + (-20)) * 1 = 10
        assert_eq!(linearize(&meta, 30), 10.0);
    }

    #[test]
    fn linearize_negative_m_negative_b() {
        let meta = meta(-2, -10, 0, 0);
        // (-2 * 10 + -10) * 1 = -30
        assert_eq!(linearize(&meta, 10), -30.0);
    }

    #[test]
    fn linearize_raw_zero() {
        let meta = meta(5, 3, 0, 0);
        // (5 * 0 + 3) = 3
        assert_eq!(linearize(&meta, 0), 3.0);
    }

    #[test]
    fn linearize_raw_255() {
        let meta = meta(1, 0, 0, 0);
        assert_eq!(linearize(&meta, 255), 255.0);
    }

    // ── decode_m ───────────────────────────────────────────────────────────────

    #[test]
    fn decode_m_positive() {
        // M = 1: b19=0x01, b20 upper 2 bits = 0b00
        assert_eq!(decode_m(0x01, 0x00), 1);
    }

    #[test]
    fn decode_m_all_zeros() {
        assert_eq!(decode_m(0x00, 0x00), 0);
    }

    #[test]
    fn decode_m_all_ones() {
        // 10-bit all-ones = 0x3ff = -1 in two's complement
        // b19 = 0xff, b20 bits[7:6] = 0b11 → b20 = 0b1100_0000 = 0xc0
        assert_eq!(decode_m(0xff, 0xc0), -1);
    }

    #[test]
    fn decode_m_negative_min() {
        // 10-bit minimum = 0x200 = -512
        // b19 = 0x00, b20 bits[7:6] = 0b10 → b20 = 0x80
        assert_eq!(decode_m(0x00, 0x80), -512);
    }

    #[test]
    fn decode_m_max_positive() {
        // 10-bit max positive = 0x1ff = 511
        // b19 = 0xff, b20 bits[7:6] = 0b01 → b20 = 0x40
        assert_eq!(decode_m(0xff, 0x40), 511);
    }

    // ── decode_b ───────────────────────────────────────────────────────────────

    #[test]
    fn decode_b_positive() {
        assert_eq!(decode_b(0x01, 0x00), 1);
    }

    #[test]
    fn decode_b_all_zeros() {
        assert_eq!(decode_b(0x00, 0x00), 0);
    }

    #[test]
    fn decode_b_all_ones() {
        assert_eq!(decode_b(0xff, 0xc0), -1);
    }

    #[test]
    fn decode_b_negative_min() {
        assert_eq!(decode_b(0x00, 0x80), -512);
    }

    #[test]
    fn decode_b_max_positive() {
        assert_eq!(decode_b(0xff, 0x40), 511);
    }

    // ── decode_exponents ───────────────────────────────────────────────────────

    #[test]
    fn decode_exponents_all_zeros() {
        let (r, b) = decode_exponents(0x00);
        assert_eq!(r, 0);
        assert_eq!(b, 0);
    }

    #[test]
    fn decode_exponents_positive_both() {
        // r_exp=3 (0b0011), b_exp=2 (0b0010) → byte = 0b0011_0010 = 0x32
        let (r, b) = decode_exponents(0x32);
        assert_eq!(r, 3);
        assert_eq!(b, 2);
    }

    #[test]
    fn decode_exponents_negative_both() {
        // r_exp=-1 (0b1111), b_exp=-2 (0b1110) → byte = 0b1111_1110 = 0xfe
        let (r, b) = decode_exponents(0xfe);
        assert_eq!(r, -1);
        assert_eq!(b, -2);
    }

    #[test]
    fn decode_exponents_all_ones() {
        // both nibbles = 0b1111 = -1 in 4-bit two's complement
        let (r, b) = decode_exponents(0xff);
        assert_eq!(r, -1);
        assert_eq!(b, -1);
    }

    #[test]
    fn decode_exponents_min_negative() {
        // 4-bit min = 0b1000 = -8; both nibbles = 0x88
        let (r, b) = decode_exponents(0x88);
        assert_eq!(r, -8);
        assert_eq!(b, -8);
    }

    #[test]
    fn decode_exponents_max_positive() {
        // 4-bit max positive = 0b0111 = 7; both nibbles = 0x77
        let (r, b) = decode_exponents(0x77);
        assert_eq!(r, 7);
        assert_eq!(b, 7);
    }

    // ── parse_full_sensor_record ─────────────────────────────────────────────────

    /// Field values for a synthetic Full Sensor Record. `m`/`b`/`exponents` are
    /// the already-encoded SDR bytes (`b19`/`b20` = M, `b21`/`b22` = B,
    /// `b24` = R_exp/B_exp), so tests can exercise the decoders end-to-end.
    struct RecordSpec<'a> {
        sensor_number: u8,
        /// Sensor-type code (body[7]): 0x01 = temperature, 0x04 = fan.
        sensor_type: u8,
        analog_format: AnalogFormat,
        linearization: u8,
        /// Base-unit code (body[16]): 0x01 = °C, 0x12 = RPM.
        base_unit: u8,
        m: (u8, u8),
        b: (u8, u8),
        exponents: u8,
        /// Normal-range max/min (body[27]/[28]).  These are NOT thresholds;
        /// they exist so tests can plant decoys and prove the parser ignores
        /// them.
        normal_max_raw: u8,
        normal_min_raw: u8,
        upper_critical_raw: u8,
        upper_noncritical_raw: u8,
        negative_hysteresis_raw: u8,
        str_type: u8,
        name: &'a str,
    }

    impl Default for RecordSpec<'_> {
        fn default() -> Self {
            // Defaults describe a temperature sensor with identity conversion.
            // Tests override only the fields they care about.
            Self {
                sensor_number: 0x05,
                sensor_type: 0x01, // temperature
                analog_format: AnalogFormat::Unsigned,
                linearization: 0x00,
                base_unit: 0x01, // degrees Celsius
                m: (0x01, 0x00), // M = 1
                b: (0x00, 0x00), // B = 0
                exponents: 0x00, // R_exp = B_exp = 0
                normal_max_raw: 0,
                normal_min_raw: 0,
                upper_critical_raw: 0, // unset by default
                upper_noncritical_raw: 0,
                negative_hysteresis_raw: 0,
                str_type: 0x03, // 8-bit ASCII
                name: "CPU1 Temp",
            }
        }
    }

    /// Encode an [`AnalogFormat`] back into the unit byte's bits [7:6].
    fn analog_format_byte(format: AnalogFormat) -> u8 {
        let bits = match format {
            AnalogFormat::Unsigned => 0b00,
            AnalogFormat::OnesComplement => 0b01,
            AnalogFormat::TwosComplement => 0b10,
            AnalogFormat::NotAnalog => 0b11,
        };
        bits << 6
    }

    /// Build a synthetic Full Sensor Record (type 0x01) byte buffer as it would
    /// appear in a `Get SDR` response *after* the leading next-record-id has
    /// been stripped (i.e. what `parse_full_sensor_record` receives).
    fn build_full_sensor_record(spec: &RecordSpec) -> Vec<u8> {
        // 5-byte header + body. Body must be ≥ 44 + name.len().
        let name_bytes = spec.name.as_bytes();
        // Body layout: fixed fields up to [42] (type_len), string from [43].
        let body_len = 43 + name_bytes.len();
        let mut record = vec![0u8; 5 + body_len];

        // Header: record_id(2), version(1), record type(1)=0x01, length(1).
        record[0] = 0x01; // record_id low (arbitrary)
        record[1] = 0x00; // record_id high
        record[2] = 0x51; // SDR version (arbitrary)
        record[3] = 0x01; // record type = Full Sensor Record
                          // body_len is 43 + a short test name, always < 256.
        #[allow(clippy::cast_possible_truncation)] // test record bodies are < 256 bytes
        let body_len_byte = body_len as u8;
        record[4] = body_len_byte;

        let body = &mut record[5..];
        body[2] = spec.sensor_number;
        body[7] = spec.sensor_type;
        body[15] = analog_format_byte(spec.analog_format);
        body[16] = spec.base_unit;
        body[18] = spec.linearization;
        body[19] = spec.m.0;
        body[20] = spec.m.1;
        body[21] = spec.b.0;
        body[22] = spec.b.1;
        body[24] = spec.exponents;
        // Normal-range max/min: decoys to ensure the parser ignores them.
        body[27] = spec.normal_max_raw;
        body[28] = spec.normal_min_raw;
        // Real upper thresholds (IPMI Table 43-1 offsets).
        body[32] = spec.upper_critical_raw;
        body[33] = spec.upper_noncritical_raw;
        body[38] = spec.negative_hysteresis_raw;
        // id string type/length byte at body[42]: type in bits[7:6], length in bits[5:0].
        #[allow(clippy::cast_possible_truncation)] // test names are short, length < 64
        let name_len = name_bytes.len() as u8;
        body[42] = ((spec.str_type & 0x03) << 6) | (name_len & 0x3f);
        body[43..43 + name_bytes.len()].copy_from_slice(name_bytes);

        record
    }

    #[test]
    fn parse_cpu_temp_identity_record() {
        // CPU1 Temp on this board: M=1, B=0, exps=0, identity conversion.
        let record = build_full_sensor_record(&RecordSpec::default());
        let (name, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert_eq!(name, "CPU1 Temp");
        assert_eq!(meta.sensor_number, 0x05);
        assert_eq!(meta.m, 1);
        assert_eq!(meta.b, 0);
        assert_eq!(meta.b_exp, 0);
        assert_eq!(meta.r_exp, 0);
        // Sanity: identity conversion through the parsed meta.
        assert_eq!(linearize(&meta, 48), 48.0);
    }

    #[test]
    fn parse_fan_multiplier_record() {
        // Fan: M=100 → b19=0x64,b20=0x00. Name "FAN1".
        let record = build_full_sensor_record(&RecordSpec {
            sensor_number: 0x41,
            m: (0x64, 0x00),
            name: "FAN1",
            ..RecordSpec::default()
        });
        let (name, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert_eq!(name, "FAN1");
        assert_eq!(meta.m, 100);
        assert_eq!(linearize(&meta, 71), 7100.0);
    }

    #[test]
    fn parse_extracts_upper_thresholds_identity() {
        // MB10G-like: identity conversion, unc=95, ucr=100.
        let record = build_full_sensor_record(&RecordSpec {
            upper_critical_raw: 100,
            upper_noncritical_raw: 95,
            ..RecordSpec::default()
        });
        let (_, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert_eq!(meta.upper_noncritical, Some(95.0));
        assert_eq!(meta.upper_critical, Some(100.0));
    }

    #[test]
    fn parse_ignores_normal_range_bytes() {
        // Regression: the parser must read the *threshold* bytes (body[32]/[33]),
        // not the normal-range bytes (body[27]/[28]).  Plant decoys in the
        // normal-range slots — including 0xFC (= -4 / 252) which previously
        // leaked through as a bogus 252 °C threshold.
        let record = build_full_sensor_record(&RecordSpec {
            normal_max_raw: 0xfd,
            normal_min_raw: 0xfc,
            upper_critical_raw: 87,
            upper_noncritical_raw: 82,
            ..RecordSpec::default()
        });
        let (_, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert_eq!(meta.upper_noncritical, Some(82.0));
        assert_eq!(meta.upper_critical, Some(87.0));
    }

    #[test]
    fn parse_decodes_signed_thresholds() {
        // 2's-complement sensor: thresholds well under 128 stay positive.
        let record = build_full_sensor_record(&RecordSpec {
            analog_format: AnalogFormat::TwosComplement,
            upper_noncritical_raw: 82,
            upper_critical_raw: 87,
            ..RecordSpec::default()
        });
        let (_, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert_eq!(meta.format, AnalogFormat::TwosComplement);
        assert_eq!(meta.upper_noncritical, Some(82.0));
        assert_eq!(meta.upper_critical, Some(87.0));
    }

    #[test]
    fn parse_extracts_negative_hysteresis_identity() {
        // Identity conversion: raw hysteresis 3 → 3.0 °C.
        let record = build_full_sensor_record(&RecordSpec {
            negative_hysteresis_raw: 3,
            ..RecordSpec::default()
        });
        let (_, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert!((meta.negative_hysteresis - 3.0).abs() < 1e-9);
    }

    #[test]
    fn parse_hysteresis_is_delta_without_b_offset() {
        // M=2, B=100 (large offset): hysteresis must apply M only, not B.
        let record = build_full_sensor_record(&RecordSpec {
            m: (0x02, 0x00),
            b: (0x64, 0x00),
            negative_hysteresis_raw: 3,
            ..RecordSpec::default()
        });
        let (_, meta) = parse_full_sensor_record(&record).expect("should parse");
        // 2 * 3 = 6, NOT (2*3 + 100).
        assert!((meta.negative_hysteresis - 6.0).abs() < 1e-9);
    }

    #[test]
    fn parse_hysteresis_zero_when_raw_zero() {
        let record = build_full_sensor_record(&RecordSpec::default());
        let (_, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert_eq!(meta.negative_hysteresis, 0.0);
    }

    #[test]
    fn parse_thresholds_none_when_raw_zero() {
        // Fan tachometers carry no upper-temperature threshold (raw 0x00).
        let record = build_full_sensor_record(&RecordSpec {
            sensor_number: 0x41,
            m: (0x64, 0x00),
            name: "FAN1",
            ..RecordSpec::default()
        });
        let (_, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert_eq!(meta.upper_noncritical, None);
        assert_eq!(meta.upper_critical, None);
    }

    #[test]
    fn parse_thresholds_linearized_with_multiplier() {
        // M=2 conversion: raw 40 → 80 °C. unc raw 40 should linearize to 80.
        let record = build_full_sensor_record(&RecordSpec {
            m: (0x02, 0x00),
            upper_noncritical_raw: 40,
            upper_critical_raw: 45,
            ..RecordSpec::default()
        });
        let (_, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert_eq!(meta.upper_noncritical, Some(80.0));
        assert_eq!(meta.upper_critical, Some(90.0));
    }

    #[test]
    fn parse_rejects_non_full_record_type() {
        // Record type 0x02 (Compact Sensor Record) must be skipped.
        let mut record = build_full_sensor_record(&RecordSpec::default());
        record[3] = 0x02;
        assert!(parse_full_sensor_record(&record).is_none());
    }

    #[test]
    fn parse_rejects_nonlinear_record() {
        // linearization byte != 0x00 → not a linear sensor → skip.
        let record = build_full_sensor_record(&RecordSpec {
            linearization: 0x07,
            ..RecordSpec::default()
        });
        assert!(parse_full_sensor_record(&record).is_none());
    }

    #[test]
    fn parse_rejects_non_ascii_id_string() {
        // str_type 0x00 (Unicode/6-bit-packed not handled) → skip.
        let record = build_full_sensor_record(&RecordSpec {
            str_type: 0x00,
            ..RecordSpec::default()
        });
        assert!(parse_full_sensor_record(&record).is_none());
    }

    #[test]
    fn parse_rejects_record_too_short_for_header() {
        // Fewer than 5 bytes → cannot even read the record type.
        assert!(parse_full_sensor_record(&[0x01, 0x00, 0x51, 0x01]).is_none());
    }

    #[test]
    fn parse_rejects_body_too_short_for_fixed_fields() {
        // type=0x01 but body shorter than 43 bytes → must not index out of bounds.
        let mut record = vec![0u8; 5 + 20];
        record[3] = 0x01;
        record[4] = 20;
        assert!(parse_full_sensor_record(&record).is_none());
    }

    #[test]
    fn parse_rejects_truncated_id_string() {
        // Claim a 63-char id string but provide no room for it past offset 43.
        let mut record = build_full_sensor_record(&RecordSpec::default());
        // Overwrite the type/length byte (body[42]) to claim length 63 ASCII,
        // but the body only holds "CPU1 Temp" (9 chars) after offset 43.
        let body_start = 5;
        record[body_start + 42] = (0x03 << 6) | 0x3f;
        assert!(parse_full_sensor_record(&record).is_none());
    }

    #[test]
    fn parse_decodes_negative_m() {
        // M = -1 → b19=0xff, b20 bits[7:6]=0b11 → 0xc0.
        let record = build_full_sensor_record(&RecordSpec {
            m: (0xff, 0xc0),
            ..RecordSpec::default()
        });
        let (_, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert_eq!(meta.m, -1);
    }

    // ── Stage 1: sensor_type, base_unit, SensorKind ───────────────────────────

    #[test]
    fn parse_temp_record_has_correct_type() {
        // Temperature sensor: sensor_type=0x01, base_unit=0x01 (°C).
        let record = build_full_sensor_record(&RecordSpec {
            sensor_type: 0x01,
            base_unit: 0x01,
            name: "CPU1 Temp",
            ..RecordSpec::default()
        });
        let (_, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert_eq!(meta.sensor_type, 0x01);
        assert_eq!(meta.base_unit, 0x01);
        assert_eq!(meta.kind(), SensorKind::Temperature);
    }

    #[test]
    fn parse_fan_record_has_correct_type() {
        // Fan sensor: sensor_type=0x04, base_unit=0x12 (RPM).
        let record = build_full_sensor_record(&RecordSpec {
            sensor_number: 0x41,
            sensor_type: 0x04,
            base_unit: 0x12, // RPM
            m: (0x64, 0x00),
            name: "FAN1",
            ..RecordSpec::default()
        });
        let (_, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert_eq!(meta.sensor_type, 0x04);
        assert_eq!(meta.base_unit, 0x12);
        assert_eq!(meta.kind(), SensorKind::Fan);
    }

    #[test]
    fn sensor_kind_voltage_is_other() {
        // Voltage sensor (type 0x02) classifies as Other.
        let record = build_full_sensor_record(&RecordSpec {
            sensor_type: 0x02,
            name: "12V Rail",
            ..RecordSpec::default()
        });
        let (_, meta) = parse_full_sensor_record(&record).expect("should parse");
        assert_eq!(meta.kind(), SensorKind::Other);
    }

    #[test]
    fn sensor_kind_covers_all_arms() {
        // Temperature sensor type 0x01 → Temperature.
        let temp_rec = build_full_sensor_record(&RecordSpec {
            sensor_type: 0x01,
            base_unit: 0x01,
            name: "T1",
            ..RecordSpec::default()
        });
        let (_, m) = parse_full_sensor_record(&temp_rec).expect("parse");
        assert_eq!(m.kind(), SensorKind::Temperature);

        // Fan sensor type 0x04 → Fan.
        let fan_rec = build_full_sensor_record(&RecordSpec {
            sensor_type: 0x04,
            base_unit: 0x12,
            name: "F1",
            ..RecordSpec::default()
        });
        let (_, m) = parse_full_sensor_record(&fan_rec).expect("parse");
        assert_eq!(m.kind(), SensorKind::Fan);

        // Sensor type 0x00 → Other.
        let other_rec = build_full_sensor_record(&RecordSpec {
            sensor_type: 0x00,
            base_unit: 0x00,
            name: "X1",
            ..RecordSpec::default()
        });
        let (_, m) = parse_full_sensor_record(&other_rec).expect("parse");
        assert_eq!(m.kind(), SensorKind::Other);

        // Voltage type 0x02 → Other.
        let volt_rec = build_full_sensor_record(&RecordSpec {
            sensor_type: 0x02,
            base_unit: 0x04, // Volts
            name: "V1",
            ..RecordSpec::default()
        });
        let (_, m) = parse_full_sensor_record(&volt_rec).expect("parse");
        assert_eq!(m.kind(), SensorKind::Other);

        // Unknown type but RPM base unit → Fan (secondary classification).
        let rpm_rec = build_full_sensor_record(&RecordSpec {
            sensor_type: 0xff,
            base_unit: 0x12, // RPM
            name: "R1",
            ..RecordSpec::default()
        });
        let (_, m) = parse_full_sensor_record(&rpm_rec).expect("parse");
        assert_eq!(m.kind(), SensorKind::Fan);
    }

    // ── FakeTransport-driven walk / read tests ───────────────────────────────────

    use std::collections::VecDeque;

    // `Transport` is already in scope via `use super::*`.

    /// A scripted [`Transport`] that returns pre-queued `(cc, data)` responses
    /// in order, recording every `(netfn, cmd)` it was asked for. Lets us drive
    /// `load_sensor_map` / `read_sensor` with no `/dev/ipmi0`.
    struct FakeTransport {
        responses: VecDeque<(u8, Vec<u8>)>,
        calls: Vec<(u8, u8)>,
    }

    impl FakeTransport {
        fn new(responses: Vec<(u8, Vec<u8>)>) -> Self {
            Self {
                responses: responses.into(),
                calls: Vec::new(),
            }
        }
    }

    impl Transport for FakeTransport {
        fn send_recv(
            &mut self,
            netfn: u8,
            cmd: u8,
            _data: &[u8],
        ) -> Result<(u8, Vec<u8>), io::Error> {
            self.calls.push((netfn, cmd));
            match self.responses.pop_front() {
                Some(resp) => Ok(resp),
                None => Err(io::Error::other("FakeTransport: no scripted response left")),
            }
        }
    }

    /// Wrap a parsed record into a `Get SDR` response body: `next_id(2)` + record.
    fn sdr_response(next_id: u16, record: &[u8]) -> Vec<u8> {
        let mut v = next_id.to_le_bytes().to_vec();
        v.extend_from_slice(record);
        v
    }

    #[test]
    fn load_sensor_map_walks_records_and_filters_by_type() {
        // Temperature sensor (type 0x01) — default RecordSpec.
        let cpu = build_full_sensor_record(&RecordSpec::default());
        // Fan sensor (type 0x04).
        let fan = build_full_sensor_record(&RecordSpec {
            sensor_number: 0x41,
            sensor_type: 0x04, // fan
            base_unit: 0x12,   // RPM
            m: (0x64, 0x00),
            name: "FAN1",
            ..RecordSpec::default()
        });
        // Voltage sensor (type 0x02) — must be excluded.
        let voltage = build_full_sensor_record(&RecordSpec {
            sensor_number: 0x09,
            sensor_type: 0x02, // voltage — SensorKind::Other
            name: "12V Rail",
            ..RecordSpec::default()
        });

        let mut fake = FakeTransport::new(vec![
            // Get SDR Repo Info → 2+ bytes
            (0x00, vec![0x51, 0x40]),
            // Reserve SDR Repo → reservation id (2 bytes)
            (0x00, vec![0xaa, 0xbb]),
            // Get SDR record 0 → CPU1 Temp (temperature), next_id=1
            (0x00, sdr_response(0x0001, &cpu)),
            // Get SDR record 1 → FAN1 (fan), next_id=2
            (0x00, sdr_response(0x0002, &fan)),
            // Get SDR record 2 → 12V Rail (voltage, excluded), next_id=0xffff
            (0x00, sdr_response(0xffff, &voltage)),
        ]);

        let map = load_sensor_map(&mut fake).expect("walk should succeed");
        assert_eq!(map.len(), 2);
        assert!(map.contains_key("CPU1 Temp"));
        assert!(map.contains_key("FAN1"));
        assert!(
            !map.contains_key("12V Rail"),
            "voltage sensor must be excluded"
        );
        assert_eq!(map["FAN1"].sensor_number, 0x41);
        assert_eq!(map["CPU1 Temp"].kind(), SensorKind::Temperature);
        assert_eq!(map["FAN1"].kind(), SensorKind::Fan);

        // Verify the command sequence: repo info, reserve, then 3 Get SDR calls.
        assert_eq!(fake.calls[0], (0x0a, 0x20));
        assert_eq!(fake.calls[1], (0x0a, 0x22));
        assert_eq!(fake.calls[2], (0x0a, 0x23));
        assert_eq!(fake.calls.len(), 5);
    }

    #[test]
    fn load_sensor_map_errors_on_repo_info_completion_code() {
        let mut fake = FakeTransport::new(vec![(0xc1, vec![])]);
        let err = load_sensor_map(&mut fake).expect_err("non-zero cc must error");
        assert!(err.to_string().contains("Get SDR Repo Info"));
    }

    fn make_test_meta(sensor_number: u8) -> SensorMeta {
        SensorMeta {
            sensor_number,
            m: 1,
            b: 0,
            b_exp: 0,
            r_exp: 0,
            format: AnalogFormat::Unsigned,
            upper_noncritical: None,
            upper_critical: None,
            negative_hysteresis: 0.0,
            sensor_type: 0x01,
            base_unit: 0x01,
        }
    }

    #[test]
    fn read_sensor_returns_value_when_available() {
        let meta = make_test_meta(0x05);
        // Get Sensor Reading: raw=48, byte[1]=0x00 (available).
        let mut fake = FakeTransport::new(vec![(0x00, vec![48, 0x00])]);
        let v = read_sensor(&mut fake, &meta).expect("ok");
        assert_eq!(v, Some(48.0));
        assert_eq!(fake.calls[0], (0x04, 0x2d));
    }

    #[test]
    fn read_sensor_returns_none_when_unavailable_bit_set() {
        let meta = make_test_meta(0x05);
        // byte[1] bit 5 (0x20) set → reading unavailable.
        let mut fake = FakeTransport::new(vec![(0x00, vec![0xff, 0x20])]);
        let v = read_sensor(&mut fake, &meta).expect("ok");
        assert_eq!(v, None);
    }

    #[test]
    fn read_sensor_errors_on_fatal_completion_code() {
        // 0xd4 (insufficient privilege) is a hard error — not a "sensor absent" code.
        let meta = make_test_meta(0x05);
        let mut fake = FakeTransport::new(vec![(0xd4, vec![])]);
        let err = read_sensor(&mut fake, &meta).expect_err("non-zero cc must error");
        assert!(err.to_string().contains("Get Sensor Reading"));
    }

    #[test]
    fn read_sensor_returns_none_for_sensor_not_present_cc() {
        // 0xcb = "requested sensor, data, or record not present" — the sensor
        // exists in the SDR but the BMC cannot read it right now (e.g. a fan
        // header not physically populated).  Treat as unavailable, not fatal.
        let meta = make_test_meta(0x05);
        let mut fake = FakeTransport::new(vec![(0xcb, vec![])]);
        let v = read_sensor(&mut fake, &meta).expect("0xcb must be Ok");
        assert_eq!(v, None, "0xcb sensor must map to Ok(None)");
    }

    #[test]
    fn read_sensor_returns_none_for_sensor_disabled_cc() {
        // 0xd5 = "cannot return requested number of data bytes" (sensor disabled).
        let meta = make_test_meta(0x05);
        let mut fake = FakeTransport::new(vec![(0xd5, vec![])]);
        let v = read_sensor(&mut fake, &meta).expect("0xd5 must be Ok");
        assert_eq!(v, None, "0xd5 sensor must map to Ok(None)");
    }

    // ── hardware-gated tests ───────────────────────────────────────────────────

    #[test]
    #[ignore = "requires /dev/ipmi0"]
    fn live_load_sensor_map() {
        use crate::ipmi::IpmiDevice;
        let mut dev = IpmiDevice::open("/dev/ipmi0").expect("open");
        let map = load_sensor_map(&mut dev).expect("load_sensor_map");
        // After type-based discovery, verify all entries are Temperature or Fan.
        assert!(!map.is_empty(), "sensor map must not be empty");
        for (name, meta) in &map {
            let k = meta.kind();
            assert!(
                k == SensorKind::Temperature || k == SensorKind::Fan,
                "sensor {name} has unexpected kind {k:?}"
            );
        }
    }

    /// Verify parsed upper thresholds against this board's known SDR values.
    ///
    /// Regression guard for the offset bug where `normal_min`/`normal_max`
    /// (body[27]/[28]) were read instead of the real thresholds (body[32]/[33]),
    /// producing a bogus 252 °C `unc` for every sensor.  Expected values are
    /// the live `ipmitool sdr get` thresholds on the X10DRG-HT.
    #[test]
    #[ignore = "requires /dev/ipmi0"]
    fn live_thresholds_match_known_values() {
        use crate::ipmi::IpmiDevice;
        let mut dev = IpmiDevice::open("/dev/ipmi0").expect("open");
        let map = load_sensor_map(&mut dev).expect("load_sensor_map");

        // (sensor, expected unc, expected ucr)
        let expected = [
            ("CPU1 Temp", 82.0, 87.0),
            ("CPU2 Temp", 82.0, 87.0),
            ("PCH Temp", 90.0, 95.0),
            ("Peripheral Temp", 80.0, 85.0),
            ("MB_10G Temp", 95.0, 100.0),
        ];
        for (name, unc, ucr) in expected {
            let meta = map
                .get(name)
                .unwrap_or_else(|| panic!("{name} missing from SDR map"));
            assert_eq!(
                meta.upper_noncritical,
                Some(unc),
                "{name} unc: got {:?}, want {unc}",
                meta.upper_noncritical
            );
            assert_eq!(
                meta.upper_critical,
                Some(ucr),
                "{name} ucr: got {:?}, want {ucr}",
                meta.upper_critical
            );
        }

        // Fan tachometers DO carry an upper non-critical threshold (a very high
        // RPM, e.g. ~25300), but it is in RPM, not °C.  The reflex only consumes
        // the temperature sensors, so a fan's RPM threshold is never used as a
        // temperature limit.  Assert it is well above any real fan speed so it
        // cannot plausibly be mistaken for a temperature.
        for fan in ["FAN1", "FAN3", "FANA", "FANC", "FANE"] {
            if let Some(meta) = map.get(fan) {
                if let Some(unc) = meta.upper_noncritical {
                    assert!(unc > 1000.0, "{fan} unc={unc} unexpectedly low for RPM");
                }
            }
        }
    }

    /// Cross-check our sensor readings against `ipmitool sensor` output.
    ///
    /// For each of the 10 target sensors we:
    ///   1. Read the value via our ioctl transport.
    ///   2. Parse the same value out of `ipmitool sensor` stdout (run
    ///      immediately after so the BMC hasn't had time to update).
    ///   3. Assert within a tolerance that accounts for the BMC update cadence:
    ///      - Temperatures: ±1 °C (one BMC update step at M=1).
    ///      - Fan RPMs: ±5 % of the ipmitool value (covers one tacho step
    ///        without being loose enough to hide a linearisation bug).
    ///
    /// A mismatch here means either our SDR decode is wrong (bad M/B/exponent
    /// extraction) or our raw-byte read is hitting the wrong sensor number.
    #[test]
    #[ignore = "requires /dev/ipmi0 and ipmitool in PATH"]
    fn live_values_match_ipmitool() {
        use std::collections::HashMap;
        use std::process::Command;

        use crate::ipmi::IpmiDevice;

        // ── Step 1: read all target sensors via our transport ─────────────────
        let mut dev = IpmiDevice::open("/dev/ipmi0").expect("open /dev/ipmi0");
        let map = load_sensor_map(&mut dev).expect("load_sensor_map");

        let mut ours: HashMap<String, f64> = HashMap::new();
        for (name, meta) in &map {
            if let Some(val) = read_sensor(&mut dev, meta).expect("read_sensor") {
                ours.insert(name.clone(), val);
            }
        }

        // ── Step 2: run ipmitool and parse its output ─────────────────────────
        let output = Command::new("ipmitool")
            .arg("sensor")
            .output()
            .expect("ipmitool not found in PATH");
        assert!(
            output.status.success(),
            "ipmitool exited with {}",
            output.status
        );
        let stdout = String::from_utf8_lossy(&output.stdout);

        // Parse lines of the form:
        //   "CPU1 Temp        | 48.000     | degrees C  | ok    | ..."
        // into a map of trimmed-name → f64 value, skipping "na" readings.
        let mut ipmitool: HashMap<String, f64> = HashMap::new();
        for line in stdout.lines() {
            let parts: Vec<&str> = line.splitn(3, '|').collect();
            if parts.len() < 2 {
                continue;
            }
            let name = parts[0].trim().to_string();
            let val_str = parts[1].trim();
            if val_str == "na" {
                continue;
            }
            if let Ok(v) = val_str.parse::<f64>() {
                ipmitool.insert(name, v);
            }
        }

        // ── Step 3: compare and assert ────────────────────────────────────────
        let mut failures: Vec<String> = Vec::new();
        let mut passed = 0usize;
        let total = ours.len();

        for (name, our_val) in &ours {
            let is_fan = name.starts_with("FAN");

            let ipmi_val = match ipmitool.get(name.as_str()) {
                Some(v) => *v,
                None => {
                    failures.push(format!(
                        "{name}: present in our map but missing from ipmitool output"
                    ));
                    continue;
                }
            };

            // Tolerance: ±1 °C for temps, ±5 % for fans.
            let tolerance = if is_fan { ipmi_val * 0.05 } else { 1.0 };
            let diff = (our_val - ipmi_val).abs();
            let ok = diff <= tolerance;

            println!(
                "  {name:<20} ours={our_val:>8.1}  ipmitool={ipmi_val:>8.1}  diff={diff:>5.1}  {}",
                if ok { "OK" } else { "FAIL" }
            );

            if ok {
                passed += 1;
            } else {
                failures.push(format!(
                    "{name}: ours={our_val:.1}  ipmitool={ipmi_val:.1}  diff={diff:.1}  tolerance=±{tolerance:.1}"
                ));
            }
        }

        println!("\n{passed} / {total} sensors within tolerance.");
        assert!(
            failures.is_empty(),
            "sensor value mismatches:\n  {}",
            failures.join("\n  ")
        );
    }

    // ── parse_dcmi_power_response ──────────────────────────────────────────────

    /// Build a synthetic DCMI Get Power Reading payload (18 bytes).
    fn dcmi_payload(cur: u16, min: u16, max: u16, avg: u16, state: u8) -> Vec<u8> {
        let mut p = vec![0u8; 18];
        p[0] = 0xdc; // group extension echo
        p[1..3].copy_from_slice(&cur.to_le_bytes());
        p[3..5].copy_from_slice(&min.to_le_bytes());
        p[5..7].copy_from_slice(&max.to_le_bytes());
        p[7..9].copy_from_slice(&avg.to_le_bytes());
        // p[9..13] = timestamp (zeroed)
        // p[13..17] = sampling period (zeroed)
        p[17] = state;
        p
    }

    #[test]
    fn dcmi_parse_typical_reading() {
        // Mirrors the live values captured from this machine: 216 W current.
        let payload = dcmi_payload(216, 108, 468, 175, 0x40);
        let reading = parse_dcmi_power_response(&payload).expect("should parse");
        assert_eq!(reading.current_w, 216);
        assert_eq!(reading.min_w, 108);
        assert_eq!(reading.max_w, 468);
        assert_eq!(reading.avg_w, 175);
        assert!(reading.activated);
    }

    #[test]
    fn dcmi_parse_deactivated_state() {
        // Bit 6 of state byte clear → not activated.
        let payload = dcmi_payload(100, 50, 200, 120, 0x00);
        let reading = parse_dcmi_power_response(&payload).expect("should parse");
        assert!(!reading.activated);
    }

    #[test]
    fn dcmi_parse_zero_watts() {
        let payload = dcmi_payload(0, 0, 0, 0, 0x40);
        let reading = parse_dcmi_power_response(&payload).expect("should parse");
        assert_eq!(reading.current_w, 0);
    }

    #[test]
    fn dcmi_parse_max_watts() {
        // u16::MAX = 65535 W — boundary check.
        let payload = dcmi_payload(u16::MAX, u16::MAX, u16::MAX, u16::MAX, 0x40);
        let reading = parse_dcmi_power_response(&payload).expect("should parse");
        assert_eq!(reading.current_w, u16::MAX);
    }

    #[test]
    fn dcmi_parse_rejects_wrong_group_byte() {
        let mut payload = dcmi_payload(200, 100, 400, 150, 0x40);
        payload[0] = 0xab; // not 0xdc
        assert!(parse_dcmi_power_response(&payload).is_none());
    }

    #[test]
    fn dcmi_parse_rejects_too_short() {
        let payload = dcmi_payload(200, 100, 400, 150, 0x40);
        // Truncate to 17 bytes (one short of minimum).
        assert!(parse_dcmi_power_response(&payload[..17]).is_none());
    }

    #[test]
    fn dcmi_parse_rejects_empty() {
        assert!(parse_dcmi_power_response(&[]).is_none());
    }

    #[test]
    fn dcmi_parse_little_endian_current() {
        // 0x00d8 = 216; stored as [0xd8, 0x00] little-endian.
        let payload = dcmi_payload(0x00d8, 0, 0, 0, 0x40);
        assert_eq!(payload[1], 0xd8);
        assert_eq!(payload[2], 0x00);
        let reading = parse_dcmi_power_response(&payload).expect("should parse");
        assert_eq!(reading.current_w, 216);
    }

    #[test]
    #[ignore = "requires /dev/ipmi0"]
    fn live_dcmi_power_reading() {
        let mut dev = crate::ipmi::IpmiDevice::open("/dev/ipmi0").expect("open");
        let reading = read_dcmi_power(&mut dev)
            .expect("read_dcmi_power")
            .expect("reading should be active");
        println!(
            "DCMI power: current={} W  min={} W  max={} W  avg={} W  activated={}",
            reading.current_w, reading.min_w, reading.max_w, reading.avg_w, reading.activated
        );
        // Sanity: a real server should draw at least 10 W and less than 5000 W.
        assert!(
            reading.current_w >= 10,
            "suspiciously low: {} W",
            reading.current_w
        );
        assert!(
            reading.current_w <= 5000,
            "suspiciously high: {} W",
            reading.current_w
        );
        assert!(reading.activated);
    }
}
