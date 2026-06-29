//! HTTP monitoring dashboard.
//!
//! Routes
//! ------
//! | Method | Path                        | Description                        |
//! |--------|-----------------------------|------------------------------------|
//! | GET    | `/`                         | Embedded HTML dashboard            |
//! | GET    | `/api/status`               | Current snapshot as JSON           |
//! | GET    | `/api/history?hours=N`      | Downsampled history as JSON        |
//! | GET    | `/api/model`                | Learned thermal model (drives control)|
//! | GET    | `/api/control/status`       | `{"enabled": true/false}`          |
//! | POST   | `/api/control/enable`       | Enable PI fan control              |
//! | POST   | `/api/control/disable`      | Disable PI fan control (BMC auto)  |

use std::io;
use std::sync::{Arc, RwLock};

use serde::Serialize;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::db;
use crate::identify::Estimator;
use crate::sensor::Snapshot;

/// Shared, mutex-guarded estimator handle (matches `main::SharedEstimator`).
pub type SharedEstimator = Arc<std::sync::Mutex<Estimator>>;

const DASHBOARD_HTML: &str = include_str!("dashboard.html");

// ── API response types ────────────────────────────────────────────────────────

#[derive(Serialize)]
struct StatusResponse {
    /// Temperature readings keyed by sensor name.
    temps: std::collections::HashMap<String, Option<f64>>,
    /// Fan tachometer readings keyed by sensor name.
    fans: std::collections::HashMap<String, Option<f64>>,
    total_power_w: Option<f64>,
    /// Applied PWM duty (percent) per control zone, indexed by zone number.
    zone_pwm: Vec<Option<f64>>,
    stale: bool,
}

impl StatusResponse {
    fn from_snapshot(snap: &Snapshot, stale: bool) -> Self {
        Self {
            temps: snap.temps.iter().cloned().collect(),
            fans: snap.fans.iter().cloned().collect(),
            total_power_w: snap.total_power_w,
            zone_pwm: snap.zone_pwm.clone(),
            stale,
        }
    }
}

#[derive(Serialize)]
struct HistoryResponse {
    times: Vec<String>,
    /// Temperature time series keyed by sensor name: `temps[name][sample]`.
    temps: std::collections::HashMap<String, Vec<Option<f64>>>,
    /// Fan RPM time series keyed by sensor name: `fans[name][sample]`.
    fans: std::collections::HashMap<String, Vec<Option<i64>>>,
    total_power_w: Vec<Option<f64>>,
    /// Per-zone PWM time series: `zone_pwm[zone][sample]`.  Length follows the
    /// device's zone count, so the dashboard adapts without hardcoding.
    zone_pwm: Vec<Vec<Option<i64>>>,
}

impl HistoryResponse {
    fn from_rows(rows: &[db::HistoryRow]) -> Self {
        let times = rows
            .iter()
            .map(|r| {
                let h = (r.timestamp % 86400) / 3600;
                let m = (r.timestamp % 3600) / 60;
                format!("{h:02}:{m:02}")
            })
            .collect();

        let mut temps: std::collections::HashMap<String, Vec<Option<f64>>> =
            std::collections::HashMap::new();
        for row in rows {
            for (name, val) in &row.temps {
                temps.entry(name.clone()).or_default().push(*val);
            }
        }

        let mut fans: std::collections::HashMap<String, Vec<Option<i64>>> =
            std::collections::HashMap::new();
        for row in rows {
            for (name, val) in &row.fans {
                fans.entry(name.clone()).or_default().push(*val);
            }
        }

        Self {
            times,
            temps,
            fans,
            total_power_w: rows.iter().map(|r| r.total_power_w).collect(),
            zone_pwm: transpose_zone_pwm(rows),
        }
    }
}

/// Transpose per-row `zone_pwm` vectors into per-zone time series.
/// `out[zone][sample]`.  The zone count is taken from the widest row so a
/// partially-populated row never truncates the series.
fn transpose_zone_pwm(rows: &[db::HistoryRow]) -> Vec<Vec<Option<i64>>> {
    let n_zones = rows.iter().map(|r| r.zone_pwm.len()).max().unwrap_or(0);
    (0..n_zones)
        .map(|z| {
            rows.iter()
                .map(|r| r.zone_pwm.get(z).copied().flatten())
                .collect()
        })
        .collect()
}

#[derive(Serialize)]
struct ControlStatus {
    enabled: bool,
}

// ── Basic auth ────────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct Auth {
    encoded: String,
}

impl Auth {
    pub fn new(user: &str, password: &str) -> Self {
        Self {
            encoded: base64_encode(format!("{user}:{password}").as_bytes()),
        }
    }

    fn check(&self, req: &Request) -> bool {
        req.headers()
            .iter()
            .find(|h| h.field.equiv("Authorization"))
            .and_then(|h| h.value.as_str().strip_prefix("Basic "))
            .is_some_and(|creds| creds.trim() == self.encoded)
    }
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

// ── HTTP helpers ──────────────────────────────────────────────────────────────

fn header(name: &str, value: &str) -> Header {
    #[allow(clippy::expect_used)]
    Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("static header is valid")
}

fn respond_html(req: Request, body: &'static str) {
    let resp = Response::from_string(body)
        .with_header(header("Content-Type", "text/html; charset=utf-8"))
        .with_header(header("Cache-Control", "no-store"));
    if let Err(e) = req.respond(resp) {
        eprintln!("web: send error: {e}");
    }
}

fn respond_json(req: Request, body: String) {
    let resp = Response::from_string(body)
        .with_header(header("Content-Type", "application/json"))
        .with_header(header("Cache-Control", "no-store"));
    if let Err(e) = req.respond(resp) {
        eprintln!("web: send error: {e}");
    }
}

fn respond_json_str(req: Request, body: &'static str) {
    let resp = Response::from_string(body)
        .with_header(header("Content-Type", "application/json"))
        .with_header(header("Cache-Control", "no-store"));
    if let Err(e) = req.respond(resp) {
        eprintln!("web: send error: {e}");
    }
}

fn respond_401(req: Request) {
    let resp = Response::from_string("Unauthorized")
        .with_status_code(StatusCode(401))
        .with_header(header("WWW-Authenticate", "Basic realm=\"IPMI Monitor\""));
    if let Err(e) = req.respond(resp) {
        eprintln!("web: send error: {e}");
    }
}

fn respond_404(req: Request) {
    if let Err(e) =
        req.respond(Response::from_string("Not found").with_status_code(StatusCode(404)))
    {
        eprintln!("web: send error: {e}");
    }
}

fn respond_500(req: Request, msg: &str) {
    if let Err(e) = req.respond(
        Response::from_string(format!("Internal error: {msg}")).with_status_code(StatusCode(500)),
    ) {
        eprintln!("web: send error: {e}");
    }
}

fn parse_hours(url: &str) -> u32 {
    url.split_once('?')
        .and_then(|(_, qs)| {
            qs.split('&').find_map(|kv| {
                kv.strip_prefix("hours=")
                    .and_then(|v| v.parse::<u32>().ok())
            })
        })
        .unwrap_or(24)
        .clamp(1, 168)
}

// ── Server ────────────────────────────────────────────────────────────────────

/// Absent sensor lists shared between the poll loop and the web thread.
#[derive(Default, serde::Serialize)]
pub struct AbsentSensors {
    pub temps: Vec<String>,
    pub fans: Vec<String>,
}

impl AbsentSensors {
    /// Build from a [`crate::SensorLiveness`] snapshot.
    pub fn from_liveness(lv: &crate::SensorLiveness) -> Self {
        Self {
            temps: lv
                .absent_temp_names()
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            fans: lv
                .absent_fan_names()
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        }
    }
}

/// All state the web thread needs, bundled to keep `spawn_server` concise.
struct WebCtx {
    snapshot: Arc<RwLock<Snapshot>>,
    auth: Option<Auth>,
    db_path: String,
    stale_threshold: std::time::Duration,
    estimator: SharedEstimator,
    absent_sensors: Arc<RwLock<AbsentSensors>>,
}

/// Configuration bundle for [`spawn_server`].
pub struct ServerConfig {
    pub snapshot: Arc<RwLock<Snapshot>>,
    pub auth: Option<Auth>,
    pub db_path: String,
    pub port: u16,
    pub stale_threshold: std::time::Duration,
    pub estimator: SharedEstimator,
    pub absent_sensors: Arc<RwLock<AbsentSensors>>,
}

pub fn spawn_server(cfg: ServerConfig) -> io::Result<()> {
    let port = cfg.port;
    let server = Server::http(format!("0.0.0.0:{port}"))
        .map_err(|e| io::Error::other(format!("web: bind failed on port {port}: {e}")))?;
    eprintln!("Web dashboard listening on http://0.0.0.0:{port}/");

    let ctx = WebCtx {
        snapshot: cfg.snapshot,
        auth: cfg.auth,
        db_path: cfg.db_path,
        stale_threshold: cfg.stale_threshold,
        estimator: cfg.estimator,
        absent_sensors: cfg.absent_sensors,
    };

    std::thread::Builder::new()
        .name("web".into())
        .spawn(move || serve_loop(server, ctx))
        .map_err(|e| io::Error::other(format!("web: spawn failed: {e}")))?;

    Ok(())
}

#[allow(clippy::needless_pass_by_value)]
fn serve_loop(server: Server, ctx: WebCtx) {
    for req in server.incoming_requests() {
        if let Some(ref a) = ctx.auth {
            if !a.check(&req) {
                respond_401(req);
                continue;
            }
        }

        let method = req.method().clone();
        let url = req.url().to_owned();
        let path = url.split('?').next().unwrap_or("/");

        match (method, path) {
            // ── Dashboard ─────────────────────────────────────────────────────
            (Method::Get, "/") => respond_html(req, DASHBOARD_HTML),

            // ── Sensor status ─────────────────────────────────────────────────
            (Method::Get, "/api/status") => {
                let json = match ctx.snapshot.read() {
                    Err(e) => {
                        eprintln!("web: snapshot lock poisoned: {e}");
                        respond_500(req, "snapshot lock poisoned");
                        continue;
                    }
                    Ok(snap) => {
                        let stale = snap.is_stale(ctx.stale_threshold);
                        let resp = StatusResponse::from_snapshot(&snap, stale);
                        serde_json::to_string(&resp).unwrap_or_else(|e| {
                            eprintln!("web: serialise error: {e}");
                            "{}".into()
                        })
                    }
                };
                respond_json(req, json);
            }

            // ── History ───────────────────────────────────────────────────────
            (Method::Get, "/api/history") => {
                let hours = parse_hours(&url);
                match db::query_history(&ctx.db_path, hours, 600) {
                    Ok(rows) => {
                        let resp = HistoryResponse::from_rows(&rows);
                        match serde_json::to_string(&resp) {
                            Ok(json) => respond_json(req, json),
                            Err(e) => respond_500(req, &e.to_string()),
                        }
                    }
                    Err(e) => respond_500(req, &e.to_string()),
                }
            }

            // ── Learned thermal model (drives control) ───────────────────────────
            (Method::Get, "/api/model") => {
                let json = ctx.estimator.lock().map_or_else(
                    |_| "{\"error\":\"lock poisoned\"}".to_owned(),
                    |est| serde_json::to_string(&est.report()).unwrap_or_else(|_| "{}".to_owned()),
                );
                respond_json(req, json);
            }

            // ── Fan control toggle ────────────────────────────────────────────
            (Method::Get, "/api/control/status") => {
                let enabled = db::config_get(&ctx.db_path, "fan_control_enabled")
                    .ok()
                    .flatten()
                    .is_none_or(|v| v != "0");
                let resp = ControlStatus { enabled };
                match serde_json::to_string(&resp) {
                    Ok(json) => respond_json(req, json),
                    Err(e) => respond_500(req, &e.to_string()),
                }
            }

            (Method::Post, "/api/control/enable") => {
                match db::config_set(&ctx.db_path, "fan_control_enabled", "1") {
                    Ok(()) => respond_json_str(req, "{\"enabled\":true}"),
                    Err(e) => respond_500(req, &e.to_string()),
                }
            }

            (Method::Post, "/api/control/disable") => {
                match db::config_set(&ctx.db_path, "fan_control_enabled", "0") {
                    Ok(()) => respond_json_str(req, "{\"enabled\":false}"),
                    Err(e) => respond_500(req, &e.to_string()),
                }
            }

            // ── Absent sensors ────────────────────────────────────────────────
            (Method::Get, "/api/sensors/absent") => {
                let json = match ctx.absent_sensors.read() {
                    Ok(a) => serde_json::to_string(&*a).unwrap_or_else(|_| "{}".to_owned()),
                    Err(_) => "{\"temps\":[],\"fans\":[]}".to_owned(),
                };
                respond_json(req, json);
            }

            _ => respond_404(req),
        }
    }
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_snapshot(cpu1: f64, power: f64) -> crate::sensor::Snapshot {
        use std::time::Instant;
        crate::sensor::Snapshot {
            temps: vec![
                ("CPU1 Temp".to_string(), Some(cpu1)),
                ("CPU2 Temp".to_string(), Some(cpu1 - 1.0)),
                ("PCH Temp".to_string(), Some(45.0)),
                ("Peripheral Temp".to_string(), Some(41.0)),
                ("MB_10G Temp".to_string(), Some(53.0)),
            ],
            fans: vec![
                ("FAN1".to_string(), Some(7500.0)),
                ("FAN3".to_string(), Some(7400.0)),
                ("FANA".to_string(), Some(7400.0)),
                ("FANC".to_string(), Some(7500.0)),
                ("FANE".to_string(), Some(1200.0)),
            ],
            total_power_w: Some(power),
            zone_pwm: vec![Some(40.0), Some(45.0), Some(50.0)],
            sampled_at: Instant::now(),
        }
    }

    #[test]
    fn base64_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn base64_credentials() {
        assert_eq!(base64_encode(b"user:pass"), "dXNlcjpwYXNz");
        assert_eq!(base64_encode(b"admin:secret"), "YWRtaW46c2VjcmV0");
    }

    #[test]
    fn parse_hours_defaults_and_clamps() {
        assert_eq!(parse_hours("/api/history"), 24);
        assert_eq!(parse_hours("/api/history?hours=48"), 48);
        assert_eq!(parse_hours("/api/history?hours=0"), 1);
        assert_eq!(parse_hours("/api/history?hours=9999"), 168);
        assert_eq!(parse_hours("/api/history?x=1&hours=6"), 6);
    }

    #[test]
    fn status_response_serialises_correctly() {
        let snap = make_snapshot(49.0, 216.0);
        let resp = StatusResponse::from_snapshot(&snap, false);
        let json = serde_json::to_string(&resp).expect("serialise");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        // New JSON shape: temps and fans are name-keyed maps.
        assert_eq!(v["temps"]["CPU1 Temp"], 49.0);
        assert_eq!(v["temps"]["CPU2 Temp"], 48.0);
        assert_eq!(v["fans"]["FAN1"], 7500.0);
        assert_eq!(v["total_power_w"], 216.0);
        assert_eq!(v["zone_pwm"][0], 40.0);
        assert_eq!(v["zone_pwm"][1], 45.0);
        assert_eq!(v["stale"], false);
    }

    #[test]
    fn status_response_nulls_for_missing_sensors() {
        use std::time::Instant;
        let snap = crate::sensor::Snapshot {
            temps: vec![("CPU1 Temp".to_string(), None)],
            fans: vec![],
            total_power_w: None,
            zone_pwm: Vec::new(),
            sampled_at: Instant::now(),
        };
        let resp = StatusResponse::from_snapshot(&snap, true);
        let json = serde_json::to_string(&resp).expect("serialise");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert!(v["temps"]["CPU1 Temp"].is_null());
        assert_eq!(v["stale"], true);
    }

    #[test]
    fn history_response_empty() {
        let resp = HistoryResponse::from_rows(&[]);
        let json = serde_json::to_string(&resp).expect("serialise");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(v["times"], serde_json::json!([]));
        // With no rows, temps and fans are empty maps.
        assert_eq!(v["temps"], serde_json::json!({}));
    }

    #[test]
    fn history_response_formats_times_as_hhmm() {
        let row = db::HistoryRow {
            timestamp: 3661,
            temps: vec![
                ("CPU1 Temp".to_string(), Some(49.0)),
                ("CPU2 Temp".to_string(), None),
            ],
            fans: vec![("FAN1".to_string(), Some(7500)), ("FAN3".to_string(), None)],
            total_power_w: Some(216.0),
            zone_pwm: vec![Some(40), None, Some(50)],
        };
        let resp = HistoryResponse::from_rows(&[row]);
        let json = serde_json::to_string(&resp).expect("serialise");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(v["times"][0], "01:01");
        // temps is a map: sensor → [sample, ...].
        assert_eq!(v["temps"]["CPU1 Temp"][0], 49.0);
        assert!(v["temps"]["CPU2 Temp"][0].is_null());
        // fans similarly.
        assert_eq!(v["fans"]["FAN1"][0], 7500);
        assert!(v["fans"]["FAN3"][0].is_null());
        // zone_pwm is transposed to [zone][sample]; one sample here.
        assert_eq!(v["zone_pwm"][0][0], 40);
        assert!(v["zone_pwm"][1][0].is_null());
        assert_eq!(v["zone_pwm"][2][0], 50);
    }

    #[test]
    fn control_status_serialises() {
        let resp = ControlStatus { enabled: true };
        let json = serde_json::to_string(&resp).expect("serialise");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(v["enabled"], true);
    }
}
