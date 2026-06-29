//! Simulated IPMI transport and sensor-map builder.
//!
//! [`SimTransport`] implements [`crate::ipmi::Transport`] backed by a
//! [`super::plant::ThermalPlant`], intercepting all IPMI commands the real
//! controller issues without touching hardware.

use std::collections::HashMap;
use std::io;

use crate::controller::MODE_MANUAL;
use crate::ipmi::Transport;

use super::plant::ThermalPlant;

// ── SimTransport ──────────────────────────────────────────────────────────────

/// What a simulated sensor number produces.
#[derive(Clone)]
enum SimSensor {
    /// Index into `plant.temps`.
    Temp(usize),
    /// Index into `plant.fan_rpms()`.
    Fan(usize),
}

/// IPMI `Transport` implementation backed by a [`ThermalPlant`].
///
/// | Command                    | netfn | cmd  | Handling                          |
/// |----------------------------|-------|------|-----------------------------------|
/// | Set fan mode               | 0x30  | 0x45 | Records mode; returns cc=0        |
/// | Set zone PWM               | 0x30  | 0x70 | Updates `plant.pwm[zone]`         |
/// | Read zone PWM              | 0x30  | 0x70 | Returns current `plant.pwm[zone]` |
/// | Get Sensor Reading         | 0x04  | 0x2d | Returns encoded temp/RPM          |
/// | DCMI Get Power Reading     | 0x2c  | 0x02 | Returns `plant.power_w()`         |
/// | Get SDR Repository Info    | 0x0a  | 0x20 | Returns count=0 (no SDR walk)     |
/// | Everything else            | —     | —    | Returns cc=0, empty body          |
pub struct SimTransport {
    pub plant: ThermalPlant,
    /// Current fan mode (0x01 = manual, 0x02 = IPMI/optimal).
    pub fan_mode: u8,
    sensor_map: HashMap<u8, SimSensor>,
}

impl SimTransport {
    /// Build a `SimTransport` with the given plant.
    pub fn new(plant: ThermalPlant) -> Self {
        let mut sensor_map = HashMap::new();
        for i in 0..5_u8 {
            sensor_map.insert(0x01 + i, SimSensor::Temp(i as usize));
        }
        for i in 0..5_u8 {
            sensor_map.insert(0x10 + i, SimSensor::Fan(i as usize));
        }
        Self {
            plant,
            fan_mode: MODE_MANUAL,
            sensor_map,
        }
    }

    /// Encode a physical value as a raw sensor byte using the identity SDR
    /// formula (M=1, B=0, exps=0) — raw = clamp(round(value), 0, 255).
    fn encode_raw(value: f64) -> u8 {
        value.round().clamp(0.0, 255.0) as u8
    }
}

impl Transport for SimTransport {
    fn send_recv(&mut self, netfn: u8, cmd: u8, data: &[u8]) -> Result<(u8, Vec<u8>), io::Error> {
        match (netfn, cmd) {
            (0x30, 0x45) if data.first() == Some(&0x01) => {
                self.fan_mode = *data.get(1).unwrap_or(&MODE_MANUAL);
                Ok((0x00, Vec::new()))
            }
            (0x30, 0x45) => Ok((0x00, vec![self.fan_mode])),

            (0x30, 0x70) if data.get(1) == Some(&0x01) => {
                let zone = *data.get(2).unwrap_or(&0) as usize;
                let pct = f64::from(*data.get(3).unwrap_or(&50));
                if zone < 3 {
                    self.plant.pwm[zone] = pct;
                }
                Ok((0x00, Vec::new()))
            }
            (0x30, 0x70) if data.get(1) == Some(&0x00) => {
                let zone = *data.get(2).unwrap_or(&0) as usize;
                let pct = if zone < 3 { self.plant.pwm[zone] } else { 0.0 };
                Ok((0x00, vec![pct as u8]))
            }

            (0x04, 0x2d) => {
                let sensor_num = *data.first().unwrap_or(&0);
                let raw = match self.sensor_map.get(&sensor_num) {
                    Some(SimSensor::Temp(i)) => Self::encode_raw(self.plant.temps[*i]),
                    Some(SimSensor::Fan(i)) => {
                        // RPM = 225 * raw * 10^(-1) = 22.5 * raw
                        let rpms = self.plant.fan_rpms();
                        let rpm = rpms.get(*i).copied().unwrap_or(1000.0);
                        (rpm / 22.5).round().clamp(0.0, 255.0) as u8
                    }
                    None => 0u8,
                };
                Ok((0x00, vec![raw, 0x00]))
            }

            (0x2c, 0x02) => {
                let power = self.plant.power_w() as u16;
                let mut payload = vec![0u8; 18];
                payload[0] = 0xdc;
                payload[1] = (power & 0xFF) as u8;
                payload[2] = (power >> 8) as u8;
                payload[3] = payload[1];
                payload[4] = payload[2];
                payload[5] = payload[1];
                payload[6] = payload[2];
                payload[7] = payload[1];
                payload[8] = payload[2];
                payload[17] = 0x40;
                Ok((0x00, payload))
            }

            (0x0a, 0x20) => Ok((0x00, vec![0u8; 8])),
            (0x0a, 0x22) => Ok((0x00, vec![0u8; 2])),
            (0x0a, 0x23) => Ok((0x00, Vec::new())),

            _ => Ok((0x00, Vec::new())),
        }
    }
}

// ── Sensor-map builder ────────────────────────────────────────────────────────

/// Build a `HashMap<String, SensorMeta>` from plant sensor numbers so the
/// real `poll_sensors` / `read_opt` path can call `read_sensor` correctly.
pub(super) fn build_sim_sensor_map() -> HashMap<String, crate::sdr::SensorMeta> {
    use crate::sdr::{AnalogFormat, SensorMeta};
    let mut map = HashMap::new();

    let temp_unc: [Option<f64>; 5] = [Some(82.0), Some(82.0), Some(90.0), Some(80.0), Some(95.0)];
    let temp_ucr: [Option<f64>; 5] = [Some(87.0), Some(87.0), Some(95.0), Some(85.0), Some(100.0)];

    for (i, name) in super::harness::SIM_TEMP_SENSORS.iter().enumerate() {
        map.insert(
            (*name).to_string(),
            SensorMeta {
                sensor_number: 0x01 + i as u8,
                m: 1,
                b: 0,
                b_exp: 0,
                r_exp: 0,
                format: AnalogFormat::Unsigned,
                upper_noncritical: temp_unc[i],
                upper_critical: temp_ucr[i],
                negative_hysteresis: 5.0,
                sensor_type: 0x01, // temperature
                base_unit: 0x01,   // degrees Celsius
            },
        );
    }

    for (i, name) in super::harness::SIM_FANS.iter().enumerate() {
        map.insert(
            (*name).to_string(),
            SensorMeta {
                sensor_number: 0x10 + i as u8,
                m: 225,
                b: 0,
                b_exp: 0,
                r_exp: -1,
                format: AnalogFormat::Unsigned,
                upper_noncritical: None,
                upper_critical: None,
                negative_hysteresis: 0.0,
                sensor_type: 0x04, // fan tachometer
                base_unit: 0x12,   // RPM
            },
        );
    }

    map
}
