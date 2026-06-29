//! `SQLite` persistence layer.
//!
//! # Threading model
//!
//! The writer thread owns the only read-write connection.  The poll loop sends
//! [`Snapshot`]s down an `mpsc` channel; the writer buffers 10 rows then
//! batch-inserts them.  Web requests use a separate read-only connection
//! opened per-query (cheap with WAL mode, no contention).
//!
//! # Schema
//!
//! A single `metrics` table with one row per poll tick.  The column layout is
//! derived at runtime from the discovered sensor/fan names passed to
//! [`spawn_writer`]: one REAL column per temperature sensor, one INTEGER column
//! per fan tachometer, one INTEGER column per PWM zone.  The schema rebuilds
//! automatically on any column-set change (old history is discarded).

use std::collections::HashMap;
use std::sync::mpsc;

/// Type alias for the sending end of the DB writer channel.
pub type WriterTx = mpsc::SyncSender<crate::sensor::Snapshot>;
use std::thread;
use std::time::SystemTime;

use rusqlite::{params, Connection, OpenFlags};
use serde::Serialize;

use crate::sensor::Snapshot;

pub const DB_PATH: &str = "metrics.db";

/// How many rows to buffer before flushing to disk.
const BATCH_SIZE: usize = 10;

/// Delete rows older than this many seconds (30 days).
const RETENTION_SECS: i64 = 30 * 24 * 3600;

// ── Schema helpers ────────────────────────────────────────────────────────────

/// Sanitize a sensor name into a valid `SQLite` column name:
/// lowercase, replace every non-alphanumeric character with `_`, collapse
/// consecutive underscores, strip leading/trailing underscores.
pub fn sanitize_col_name(name: &str) -> String {
    let mut out: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    // Collapse consecutive underscores.
    while out.contains("__") {
        out = out.replace("__", "_");
    }
    // Strip leading/trailing underscores.
    out = out.trim_matches('_').to_string();
    // Ensure non-empty.
    if out.is_empty() {
        out = "sensor".to_string();
    }
    out
}

/// Build a deduplicated list of sanitized column names.
/// Collisions get a `_2`, `_3`, … suffix.
pub fn sanitize_col_names(names: &[String]) -> Vec<String> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    names
        .iter()
        .map(|n| {
            let base = sanitize_col_name(n);
            let count = seen.entry(base.clone()).or_insert(0);
            *count += 1;
            if *count == 1 {
                base
            } else {
                format!("{base}_{count}")
            }
        })
        .collect()
}

/// Runtime schema descriptor: the ordered temp/fan names and zone count.
///
/// Owns both the original sensor names (for INSERT value lookup) and the
/// sanitized column names (for DDL/DML statements).
#[derive(Clone, Debug)]
pub struct SchemaInfo {
    /// Sanitized temperature column names, in order.
    pub temp_cols: Vec<String>,
    /// Original temperature sensor names, in the same order as `temp_cols`.
    pub temp_orig: Vec<String>,
    /// Sanitized fan RPM column names, in order.
    pub fan_cols: Vec<String>,
    /// Original fan sensor names, in the same order as `fan_cols`.
    pub fan_orig: Vec<String>,
    /// Number of PWM zones.
    pub n_zones: usize,
}

impl SchemaInfo {
    /// Build from discovered sensor lists.
    pub fn new(temp_names: &[String], fan_names: &[String], n_zones: usize) -> Self {
        Self {
            temp_cols: sanitize_col_names(temp_names),
            temp_orig: temp_names.to_vec(),
            fan_cols: sanitize_col_names(fan_names),
            fan_orig: fan_names.to_vec(),
            n_zones,
        }
    }

    /// The full ordered column list: timestamp, temps (REAL), fans (INTEGER),
    /// `total_power_w` (REAL), `zoneN_pwm` (INTEGER).
    fn expected_columns(&self) -> Vec<String> {
        let mut cols = vec!["timestamp".to_string()];
        cols.extend_from_slice(&self.temp_cols);
        cols.extend_from_slice(&self.fan_cols);
        cols.push("total_power_w".to_string());
        for z in 0..self.n_zones {
            cols.push(zone_pwm_column(z));
        }
        cols
    }

    /// `CREATE TABLE metrics (...)` DDL for this schema.
    fn create_sql(&self) -> String {
        let mut defs = vec!["timestamp INTEGER PRIMARY KEY".to_string()];
        for col in &self.temp_cols {
            defs.push(format!("{col} REAL"));
        }
        for col in &self.fan_cols {
            defs.push(format!("{col} INTEGER"));
        }
        defs.push("total_power_w REAL".to_string());
        for z in 0..self.n_zones {
            defs.push(format!("{} INTEGER", zone_pwm_column(z)));
        }
        format!("CREATE TABLE metrics ({})", defs.join(", "))
    }
}

/// Name of the PWM column for fan zone `z`.
pub fn zone_pwm_column(z: usize) -> String {
    format!("zone{z}_pwm")
}

fn open_rw_schema(path: &str, schema: &SchemaInfo) -> Result<Connection, rusqlite::Error> {
    let conn = Connection::open(path)?;
    conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
    ensure_metrics_schema(&conn, schema)?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS config (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );",
    )?;
    conn.execute_batch(
        "INSERT OR IGNORE INTO config (key, value) VALUES ('fan_control_enabled', '1');
         INSERT OR IGNORE INTO config (key, value) VALUES ('thermal_model', '{}');",
    )?;
    Ok(conn)
}

/// Read the current column names of the `metrics` table.
pub fn metrics_columns(conn: &Connection) -> Result<Vec<String>, rusqlite::Error> {
    let mut stmt = conn.prepare("PRAGMA table_info(metrics)")?;
    let cols: Vec<String> = stmt
        .query_map([], |row| row.get::<_, String>(1))?
        .filter_map(Result::ok)
        .collect();
    Ok(cols)
}

fn ensure_metrics_schema(conn: &Connection, schema: &SchemaInfo) -> Result<(), rusqlite::Error> {
    let expected = schema.expected_columns();
    let existing = metrics_columns(conn)?;
    let matches = existing.len() == expected.len()
        && existing.iter().zip(expected.iter()).all(|(a, b)| a == b);
    if !matches {
        if !existing.is_empty() {
            eprintln!(
                "db: metrics schema changed ({} cols → {} cols) — rebuilding table (history discarded)",
                existing.len(),
                expected.len()
            );
        }
        conn.execute_batch("DROP TABLE IF EXISTS metrics;")?;
        conn.execute_batch(&schema.create_sql())?;
    }
    Ok(())
}

// ── Config helpers (called from main / calibration threads) ───────────────────

/// Read a config value by key.  Returns `Ok(None)` if the key does not exist.
pub fn config_get(path: &str, key: &str) -> Result<Option<String>, rusqlite::Error> {
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let mut stmt = conn.prepare("SELECT value FROM config WHERE key = ?1")?;
    let mut rows = stmt.query(params![key])?;
    rows.next()?.map(|r| r.get(0)).transpose()
}

/// Write (upsert) a config value.
pub fn config_set(path: &str, key: &str, value: &str) -> Result<(), rusqlite::Error> {
    let conn = Connection::open(path)?;
    conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
    conn.execute(
        "INSERT INTO config (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![key, value],
    )?;
    Ok(())
}

/// Open a read-only connection for web queries.
pub fn open_ro(path: &str) -> Result<Connection, rusqlite::Error> {
    Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
}

// ── Writer thread ─────────────────────────────────────────────────────────────

/// Spawn the writer thread and return the sender end of the channel.
///
/// `temp_names` and `fan_names` are the stable ordered sensor name lists from
/// the SDR walk.  `n_zones` is the detected fan PWM zone count.
pub fn spawn_writer(
    path: &str,
    temp_names: &[String],
    fan_names: &[String],
    n_zones: u8,
) -> Result<mpsc::SyncSender<Snapshot>, rusqlite::Error> {
    let schema = SchemaInfo::new(temp_names, fan_names, n_zones as usize);
    let conn = open_rw_schema(path, &schema)?;

    let (tx, rx) = mpsc::sync_channel::<Snapshot>(120);
    let path = path.to_owned();

    if let Err(e) = thread::Builder::new()
        .name("db-writer".into())
        .spawn(move || writer_loop(conn, &rx, &path, &schema))
    {
        return Err(rusqlite::Error::InvalidParameterName(format!(
            "failed to spawn db-writer thread: {e}"
        )));
    }

    Ok(tx)
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| {
            #[allow(clippy::cast_possible_wrap)] // timestamps won't overflow i64 until year ~292B
            let s = d.as_secs() as i64;
            s
        })
}

fn writer_loop(
    mut conn: Connection,
    rx: &mpsc::Receiver<Snapshot>,
    path: &str,
    schema: &SchemaInfo,
) {
    let mut buf: Vec<Snapshot> = Vec::with_capacity(BATCH_SIZE);

    for snap in rx {
        buf.push(snap);
        if buf.len() >= BATCH_SIZE {
            if let Err(e) = flush(&mut conn, &buf, schema) {
                eprintln!("db-writer: flush error: {e}");
                if let Ok(fresh) = open_rw_schema(path, schema) {
                    conn = fresh;
                }
            }
            buf.clear();
        }
    }

    if !buf.is_empty() {
        if let Err(e) = flush(&mut conn, &buf, schema) {
            eprintln!("db-writer: final flush error: {e}");
        }
    }
}

/// Convert an RPM `f64` to `i64` for `SQLite` storage.
#[allow(clippy::cast_possible_truncation)] // max RPM 25500 fits i64 trivially
fn rpm_to_i64(v: f64) -> i64 {
    v as i64
}

/// Convert a PWM duty percentage (`0..=100`) to `i64` for `SQLite` storage.
#[allow(clippy::cast_possible_truncation)] // duty is 0..=100, fits i64 trivially
fn pwm_to_i64(v: f64) -> i64 {
    v as i64
}

fn flush(
    conn: &mut Connection,
    rows: &[Snapshot],
    schema: &SchemaInfo,
) -> Result<(), rusqlite::Error> {
    let cols = schema.expected_columns();
    let placeholders: Vec<String> = (1..=cols.len()).map(|i| format!("?{i}")).collect();
    let sql = format!(
        "INSERT OR REPLACE INTO metrics ({}) VALUES ({})",
        cols.join(", "),
        placeholders.join(",")
    );

    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare_cached(&sql)?;
        for snap in rows {
            let age_secs = snap.sampled_at.elapsed().as_secs();
            #[allow(clippy::cast_possible_wrap)] // timestamps fit i64 until year ~292B
            let ts = unix_now().saturating_sub(age_secs as i64);

            // Build a name→value lookup from the snapshot's dynamic vectors.
            let temp_map: HashMap<&str, Option<f64>> =
                snap.temps.iter().map(|(n, v)| (n.as_str(), *v)).collect();
            let fan_map: HashMap<&str, Option<f64>> =
                snap.fans.iter().map(|(n, v)| (n.as_str(), *v)).collect();

            let mut vals: Vec<Box<dyn rusqlite::types::ToSql>> = vec![Box::new(ts)];
            for orig in &schema.temp_orig {
                vals.push(Box::new(temp_map.get(orig.as_str()).copied().flatten()));
            }
            for orig in &schema.fan_orig {
                let rpm = fan_map
                    .get(orig.as_str())
                    .copied()
                    .flatten()
                    .map(rpm_to_i64);
                vals.push(Box::new(rpm));
            }
            vals.push(Box::new(snap.total_power_w));
            for z in 0..schema.n_zones {
                let pwm = snap.zone_pwm.get(z).copied().flatten().map(pwm_to_i64);
                vals.push(Box::new(pwm));
            }
            stmt.execute(rusqlite::params_from_iter(
                vals.iter().map(std::convert::AsRef::as_ref),
            ))?;
        }

        let cutoff = unix_now() - RETENTION_SECS;
        tx.execute("DELETE FROM metrics WHERE timestamp < ?1", params![cutoff])?;
    }
    tx.commit()
}

// ── History query (called from web thread) ────────────────────────────────────

/// A single downsampled history row returned to the web client.
#[derive(Debug, Serialize)]
pub struct HistoryRow {
    pub timestamp: i64,
    /// Temperature readings: `(sensor_name, value_°C)`.
    pub temps: Vec<(String, Option<f64>)>,
    /// Fan RPM readings: `(sensor_name, value_rpm)`.
    pub fans: Vec<(String, Option<i64>)>,
    pub total_power_w: Option<f64>,
    pub zone_pwm: Vec<Option<i64>>,
}

/// Query up to `hours` of history, downsampled to at most `max_points` rows.
pub fn query_history(
    path: &str,
    hours: u32,
    max_points: usize,
) -> Result<Vec<HistoryRow>, rusqlite::Error> {
    let conn = open_ro(path)?;
    let cutoff = unix_now() - i64::from(hours) * 3600;

    let all_cols = metrics_columns(&conn)?;
    if all_cols.is_empty() {
        return Ok(Vec::new());
    }

    // Classify columns by name pattern.
    // Temp columns: REAL non-zone columns (exclude timestamp, total_power_w, zoneN_pwm).
    // Fan columns: INTEGER non-zone columns (exclude timestamp, total_power_w, zoneN_pwm).
    // We re-derive this from the PRAGMA table_info to get types as well.
    let type_map = column_type_map(&conn)?;

    let temp_cols: Vec<(usize, String)> = all_cols
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            *c != "timestamp"
                && *c != "total_power_w"
                && !c.starts_with("zone")
                && type_map
                    .get(*c)
                    .is_some_and(|t| t.to_uppercase().contains("REAL"))
        })
        .map(|(i, c)| (i, c.clone()))
        .collect();

    let fan_cols: Vec<(usize, String)> = all_cols
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            *c != "timestamp"
                && *c != "total_power_w"
                && !c.starts_with("zone")
                && type_map
                    .get(*c)
                    .is_some_and(|t| t.to_uppercase().contains("INTEGER"))
        })
        .map(|(i, c)| (i, c.clone()))
        .collect();

    let power_idx = all_cols.iter().position(|c| c == "total_power_w");

    let zone_idxs: Vec<usize> = all_cols
        .iter()
        .enumerate()
        .filter(|(_, c)| c.starts_with("zone") && c.ends_with("_pwm"))
        .map(|(i, _)| i)
        .collect();

    let col_list = all_cols.join(", ");
    let sql = format!("SELECT {col_list} FROM metrics WHERE timestamp > ?1 ORDER BY timestamp ASC");
    let mut stmt = conn.prepare(&sql)?;

    // Reconstruct original sensor names from sanitized column names.
    // (We store sanitized names in the DB; we use them as display names too.)
    let all: Vec<HistoryRow> = stmt
        .query_map(params![cutoff], |row| {
            let timestamp = row.get::<_, i64>(0)?;

            let temps: Vec<(String, Option<f64>)> = temp_cols
                .iter()
                .map(|(idx, name)| {
                    let v: Result<Option<f64>, _> = row.get(*idx);
                    (name.clone(), v.unwrap_or(None))
                })
                .collect();

            let fans: Vec<(String, Option<i64>)> = fan_cols
                .iter()
                .map(|(idx, name)| {
                    let v: Result<Option<i64>, _> = row.get(*idx);
                    (name.clone(), v.unwrap_or(None))
                })
                .collect();

            let total_power_w = power_idx
                .map(|i| row.get::<_, Option<f64>>(i))
                .transpose()?
                .flatten();

            let mut zone_pwm = Vec::with_capacity(zone_idxs.len());
            for &zi in &zone_idxs {
                zone_pwm.push(row.get::<_, Option<i64>>(zi)?);
            }

            Ok(HistoryRow {
                timestamp,
                temps,
                fans,
                total_power_w,
                zone_pwm,
            })
        })?
        .filter_map(|r| r.map_err(|e| eprintln!("db: row error: {e}")).ok())
        .collect();

    if all.is_empty() || max_points == 0 {
        return Ok(all);
    }

    let stride = (all.len() / max_points).max(1);
    let out: Vec<HistoryRow> = all.into_iter().step_by(stride).collect();
    Ok(out)
}

/// Return a map of `column_name` → declared `SQLite` type string.
fn column_type_map(conn: &Connection) -> Result<HashMap<String, String>, rusqlite::Error> {
    let mut stmt = conn.prepare("PRAGMA table_info(metrics)")?;
    let map: HashMap<String, String> = stmt
        .query_map([], |row| {
            let name: String = row.get(1)?;
            let ty: String = row.get(2)?;
            Ok((name, ty))
        })?
        .filter_map(Result::ok)
        .collect();
    Ok(map)
}

// ── Model bootstrap query (called from main at startup) ───────────────────────

/// One raw historical observation for model replay: discovered temps, fan RPMs,
/// and load (watts).
#[derive(Debug, Clone)]
pub struct ReplayRow {
    /// `(sensor_name, value_°C)` in the column order of the `metrics` table.
    pub temps: Vec<(String, Option<f64>)>,
    /// `(sensor_name, value_rpm)` in the column order of the `metrics` table.
    pub fans: Vec<(String, Option<f64>)>,
    pub load: Option<f64>,
}

impl ReplayRow {
    /// Look up a temperature value by sensor name.
    pub fn temp(&self, name: &str) -> Option<f64> {
        self.temps
            .iter()
            .find(|(n, _)| n == name)
            .and_then(|(_, v)| *v)
    }

    /// Look up a fan RPM value by sensor name.
    pub fn fan(&self, name: &str) -> Option<f64> {
        self.fans
            .iter()
            .find(|(n, _)| n == name)
            .and_then(|(_, v)| *v)
    }
}

/// Read up to `limit` most-recent rows, returned **oldest→newest** so they can
/// be replayed through the estimator in chronological order.
pub fn query_replay_rows(path: &str, limit: usize) -> Result<Vec<ReplayRow>, rusqlite::Error> {
    let conn = open_ro(path)?;

    let all_cols = metrics_columns(&conn)?;
    if all_cols.is_empty() {
        return Ok(Vec::new());
    }

    let type_map = column_type_map(&conn)?;

    let temp_cols: Vec<(usize, String)> = all_cols
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            *c != "timestamp"
                && *c != "total_power_w"
                && !c.starts_with("zone")
                && type_map
                    .get(*c)
                    .is_some_and(|t| t.to_uppercase().contains("REAL"))
        })
        .map(|(i, c)| (i, c.clone()))
        .collect();

    let fan_cols: Vec<(usize, String)> = all_cols
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            *c != "timestamp"
                && *c != "total_power_w"
                && !c.starts_with("zone")
                && type_map
                    .get(*c)
                    .is_some_and(|t| t.to_uppercase().contains("INTEGER"))
        })
        .map(|(i, c)| (i, c.clone()))
        .collect();

    let power_idx = all_cols.iter().position(|c| c == "total_power_w");

    let col_list = all_cols.join(", ");
    let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
    let mut stmt = conn.prepare(&format!(
        "SELECT {col_list} FROM (SELECT * FROM metrics ORDER BY timestamp DESC LIMIT ?1)
         ORDER BY timestamp ASC"
    ))?;

    let rows = stmt
        .query_map(params![limit_i64], |row| {
            let temps: Vec<(String, Option<f64>)> = temp_cols
                .iter()
                .map(|(idx, name)| {
                    let v: Result<Option<f64>, _> = row.get(*idx);
                    (name.clone(), v.unwrap_or(None))
                })
                .collect();

            let fans: Vec<(String, Option<f64>)> = fan_cols
                .iter()
                .map(|(idx, name)| {
                    #[allow(clippy::cast_precision_loss)] // RPM ≤ ~30000, well within f64
                    let v = row
                        .get::<_, Option<i64>>(*idx)
                        .unwrap_or(None)
                        .map(|rpm| rpm as f64);
                    (name.clone(), v)
                })
                .collect();

            let load = power_idx
                .map(|i| row.get::<_, Option<f64>>(i))
                .transpose()?
                .flatten();

            Ok(ReplayRow { temps, fans, load })
        })?
        .filter_map(|r| r.map_err(|e| eprintln!("db: replay row error: {e}")).ok())
        .collect();
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    // ── Test fixtures ─────────────────────────────────────────────────────────

    /// Default 5-temp/5-fan schema for tests.
    fn default_schema(n_zones: usize) -> SchemaInfo {
        SchemaInfo::new(
            &[
                "CPU1 Temp".to_string(),
                "CPU2 Temp".to_string(),
                "PCH Temp".to_string(),
                "Peripheral Temp".to_string(),
                "MB_10G Temp".to_string(),
            ],
            &[
                "FAN1".to_string(),
                "FAN3".to_string(),
                "FANA".to_string(),
                "FANC".to_string(),
                "FANE".to_string(),
            ],
            n_zones,
        )
    }

    /// 3-sensor/2-fan schema used by "small board" round-trip tests.
    fn small_schema() -> SchemaInfo {
        SchemaInfo::new(
            &["T1".to_string(), "T2".to_string(), "T3".to_string()],
            &["F1".to_string(), "F2".to_string()],
            2,
        )
    }

    fn make_snapshot_aged(cpu1: f64, power: f64, age_secs: u64) -> Snapshot {
        Snapshot {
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
            sampled_at: Instant::now() - Duration::from_secs(age_secs),
        }
    }

    fn make_snapshot(cpu1: f64, power: f64) -> Snapshot {
        make_snapshot_aged(cpu1, power, 0)
    }

    // ── sanitize_col_name ──────────────────────────────────────────────────────

    #[test]
    fn sanitize_cpu1_temp() {
        assert_eq!(sanitize_col_name("CPU1 Temp"), "cpu1_temp");
    }

    #[test]
    fn sanitize_fan1() {
        assert_eq!(sanitize_col_name("FAN1"), "fan1");
    }

    #[test]
    fn sanitize_mb10g_temp() {
        assert_eq!(sanitize_col_name("MB_10G Temp"), "mb_10g_temp");
    }

    #[test]
    fn sanitize_special_chars() {
        assert_eq!(sanitize_col_name("A-B/C"), "a_b_c");
    }

    #[test]
    fn sanitize_collision_deduplication() {
        let names = vec!["A B".to_string(), "A_B".to_string()];
        let cols = sanitize_col_names(&names);
        assert_eq!(cols[0], "a_b");
        assert_eq!(cols[1], "a_b_2");
    }

    #[test]
    fn sanitize_empty_becomes_sensor() {
        assert_eq!(sanitize_col_name("___"), "sensor");
    }

    // ── schema build ──────────────────────────────────────────────────────────

    #[test]
    fn schema_expected_columns_correct_order() {
        let s = default_schema(2);
        let cols = s.expected_columns();
        assert_eq!(cols[0], "timestamp");
        // 5 temps
        assert!(cols[1..=5]
            .iter()
            .all(|c| c.contains("temp") || c.contains("10g")));
        // 5 fans
        assert!(cols[6..=10].iter().all(|c| c.starts_with("fan")
            || c.starts_with("fana")
            || c.starts_with("fanc")
            || c.starts_with("fane")));
        assert_eq!(cols[11], "total_power_w");
        assert_eq!(cols[12], "zone0_pwm");
        assert_eq!(cols[13], "zone1_pwm");
    }

    #[test]
    fn schema_create_sql_contains_all_columns() {
        let s = small_schema();
        let sql = s.create_sql();
        assert!(sql.contains("timestamp INTEGER PRIMARY KEY"));
        assert!(sql.contains("t1 REAL"));
        assert!(sql.contains("t2 REAL"));
        assert!(sql.contains("t3 REAL"));
        assert!(sql.contains("f1 INTEGER"));
        assert!(sql.contains("f2 INTEGER"));
        assert!(sql.contains("total_power_w REAL"));
        assert!(sql.contains("zone0_pwm INTEGER"));
        assert!(sql.contains("zone1_pwm INTEGER"));
    }

    // ── round-trip insert + query (3-sensor board) ────────────────────────────

    #[test]
    fn small_board_round_trip_flush_and_history() {
        let dir = std::env::temp_dir();
        let path = dir.join("ipmi_test_small_board.db");
        let path_str = path.to_str().expect("path");
        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));

        let schema = small_schema();
        let mut conn = open_rw_schema(path_str, &schema).expect("open");
        let snap = Snapshot {
            temps: vec![
                ("T1".to_string(), Some(30.0)),
                ("T2".to_string(), Some(35.0)),
                ("T3".to_string(), Some(40.0)),
            ],
            fans: vec![
                ("F1".to_string(), Some(2000.0)),
                ("F2".to_string(), Some(1500.0)),
            ],
            total_power_w: Some(100.0),
            zone_pwm: vec![Some(30.0), Some(50.0)],
            sampled_at: Instant::now() - Duration::from_secs(1),
        };
        flush(&mut conn, &[snap], &schema).expect("flush");
        drop(conn);

        let rows = query_history(path_str, 24, 600).expect("query");
        assert_eq!(rows.len(), 1);
        // Temps are returned by sanitized col name.
        let t1 = rows[0]
            .temps
            .iter()
            .find(|(n, _)| n == "t1")
            .map(|(_, v)| *v);
        assert_eq!(t1, Some(Some(30.0)));
        let t2 = rows[0]
            .temps
            .iter()
            .find(|(n, _)| n == "t2")
            .map(|(_, v)| *v);
        assert_eq!(t2, Some(Some(35.0)));
        assert_eq!(rows[0].zone_pwm, vec![Some(30), Some(50)]);
        assert_eq!(rows[0].total_power_w, Some(100.0));

        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));
    }

    // ── flush writes batch ────────────────────────────────────────────────────

    #[test]
    fn flush_writes_batch_to_temp_file() {
        let dir = std::env::temp_dir();
        let path = dir.join("ipmi_test_flush.db");
        let path_str = path.to_str().expect("path");
        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));

        let schema = default_schema(3);
        let mut conn = open_rw_schema(path_str, &schema).expect("open_rw");
        let snaps: Vec<Snapshot> = (0..5)
            .map(|i| make_snapshot_aged(48.0 + i as f64, 200.0 + i as f64 * 10.0, i as u64))
            .collect();
        flush(&mut conn, &snaps, &schema).expect("flush");

        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM metrics", [], |r| r.get(0))
            .expect("count");
        assert_eq!(count, 5);

        drop(conn);
        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));
    }

    #[test]
    fn retention_prunes_old_rows() {
        let dir = std::env::temp_dir();
        let path = dir.join("ipmi_test_retention.db");
        let path_str = path.to_str().expect("path");
        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));

        let schema = default_schema(3);
        let mut conn = open_rw_schema(path_str, &schema).expect("open_rw");

        conn.execute(
            "INSERT INTO metrics (timestamp, cpu1_temp) VALUES (?1, 50.0)",
            params![unix_now() - RETENTION_SECS - 100],
        )
        .expect("insert old");

        flush(&mut conn, &[make_snapshot(49.0, 216.0)], &schema).expect("flush");

        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM metrics", [], |r| r.get(0))
            .expect("count");
        assert_eq!(count, 1);

        drop(conn);
        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));
    }

    #[test]
    fn query_history_downsamples() {
        let dir = std::env::temp_dir();
        let path = dir.join("ipmi_test_history.db");
        let path_str = path.to_str().expect("path");
        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));

        let schema = default_schema(3);
        let conn = open_rw_schema(path_str, &schema).expect("open_rw");
        let now = unix_now();
        for i in 0i64..100 {
            conn.execute(
                "INSERT INTO metrics (timestamp, cpu1_temp, total_power_w) VALUES (?1, ?2, ?3)",
                params![now - (99 - i) * 60, 48.0 + i as f64 * 0.1, 200.0],
            )
            .expect("insert");
        }
        drop(conn);

        let rows = query_history(path_str, 24, 20).expect("query");
        assert!(!rows.is_empty());
        assert!(rows.len() <= 20, "got {} rows, expected ≤20", rows.len());

        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));
    }

    #[test]
    fn zone_pwm_round_trips_through_flush_and_history() {
        let dir = std::env::temp_dir();
        let path = dir.join("ipmi_test_pwm.db");
        let path_str = path.to_str().expect("path");
        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));

        let schema = default_schema(3);
        let mut conn = open_rw_schema(path_str, &schema).expect("open_rw");
        flush(&mut conn, &[make_snapshot(49.0, 216.0)], &schema).expect("flush");
        drop(conn);

        let rows = query_history(path_str, 24, 600).expect("query");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].zone_pwm, vec![Some(40), Some(45), Some(50)]);

        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));
    }

    #[test]
    fn legacy_schema_is_dropped_and_recreated() {
        let dir = std::env::temp_dir();
        let path = dir.join("ipmi_test_rebuild.db");
        let path_str = path.to_str().expect("path");
        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));

        // Create a legacy metrics table lacking PWM columns.
        let conn = Connection::open(path_str).expect("open");
        conn.execute_batch(
            "CREATE TABLE metrics (
                 timestamp INTEGER PRIMARY KEY, cpu1_temp REAL, cpu2_temp REAL,
                 pch_temp REAL, periph_temp REAL, mb_10g_temp REAL,
                 fan1 INTEGER, fan3 INTEGER, fana INTEGER,
                 fanc INTEGER, fane INTEGER, total_power_w REAL
             );
             INSERT INTO metrics (timestamp, cpu1_temp) VALUES (1, 50.0);",
        )
        .expect("legacy schema");
        drop(conn);

        let schema = default_schema(3);
        let _ = open_rw_schema(path_str, &schema).expect("first open_rw rebuilds");
        let conn = open_rw_schema(path_str, &schema).expect("second open_rw is a no-op");

        assert_eq!(
            metrics_columns(&conn).expect("cols"),
            schema.expected_columns()
        );
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM metrics", [], |r| r.get(0))
            .expect("count");
        assert_eq!(count, 0, "legacy history discarded on rebuild");

        drop(conn);
        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));
    }

    #[test]
    fn matching_schema_preserves_rows() {
        let dir = std::env::temp_dir();
        let path = dir.join("ipmi_test_preserve.db");
        let path_str = path.to_str().expect("path");
        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));

        let schema = default_schema(3);
        let conn = open_rw_schema(path_str, &schema).expect("open_rw");
        conn.execute(
            "INSERT INTO metrics (timestamp, cpu1_temp) VALUES (1, 50.0)",
            [],
        )
        .expect("insert");
        drop(conn);

        let conn = open_rw_schema(path_str, &schema).expect("reopen");
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM metrics", [], |r| r.get(0))
            .expect("count");
        assert_eq!(count, 1, "rows preserved when schema is unchanged");

        drop(conn);
        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));
    }

    #[test]
    fn query_replay_rows_returns_chronological_rows() {
        let dir = std::env::temp_dir();
        let path = dir.join("ipmi_test_replay.db");
        let path_str = path.to_str().expect("path");
        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));

        let schema = default_schema(3);
        let conn = open_rw_schema(path_str, &schema).expect("open_rw");
        let now = unix_now();
        for i in 0i64..5 {
            conn.execute(
                "INSERT INTO metrics (timestamp, cpu1_temp, fan1, total_power_w)
                 VALUES (?1, ?2, ?3, ?4)",
                params![now - (4 - i), 40.0 + i as f64, 1000 + i * 100, 200.0],
            )
            .expect("insert");
        }
        drop(conn);

        let rows = query_replay_rows(path_str, 100).expect("query");
        assert_eq!(rows.len(), 5);
        // Oldest first: cpu1 ascends 40→44.
        assert_eq!(rows[0].temps.first().and_then(|(_, v)| *v), Some(40.0));
        assert_eq!(rows[4].temps.first().and_then(|(_, v)| *v), Some(44.0));
        // Fan RPMs: 1000→1400.
        assert_eq!(rows[0].fans.first().and_then(|(_, v)| *v), Some(1000.0));
        assert_eq!(rows[4].fans.first().and_then(|(_, v)| *v), Some(1400.0));
        assert_eq!(rows[0].load, Some(200.0));
        // Other temp/fan columns are None.
        assert!(rows[0].temps.get(1).and_then(|(_, v)| *v).is_none());
        assert!(rows[0].fans.get(1).and_then(|(_, v)| *v).is_none());

        let _ = std::fs::remove_file(path_str);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));
    }

    // ── schema_creates_and_inserts (legacy inline schema) ─────────────────────

    #[test]
    fn schema_creates_and_inserts() {
        let conn = Connection::open_in_memory().expect("in-memory db");
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS metrics (
                 timestamp INTEGER PRIMARY KEY,
                 cpu1_temp REAL, cpu2_temp REAL, pch_temp REAL,
                 periph_temp REAL, mb_10g_temp REAL,
                 fan1 INTEGER, fan3 INTEGER, fana INTEGER,
                 fanc INTEGER, fane INTEGER, total_power_w REAL
             );",
        )
        .expect("schema");

        conn.execute(
            "INSERT INTO metrics (timestamp, cpu1_temp, total_power_w) VALUES (1, 49.0, 216.0)",
            [],
        )
        .expect("insert");

        let (cpu1, power): (f64, f64) = conn
            .query_row(
                "SELECT cpu1_temp, total_power_w FROM metrics WHERE timestamp = 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .expect("query");

        assert!((cpu1 - 49.0).abs() < 1e-9);
        assert!((power - 216.0).abs() < 1e-9);
    }
}
