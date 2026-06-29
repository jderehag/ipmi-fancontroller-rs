#!/usr/bin/env python3
"""
IPMI thermal system-identification data collector.

Runs a scripted matrix of (fan-PWM config, CPU-load) experiments and records
every sensor at 1 Hz to experiment.csv.

=== CSV structure ===
ts is the first column and the natural index:

    import pandas as pd
    df = pd.read_csv("experiment.csv", index_col=0)
    df.index = pd.to_datetime(df.index, unit="s", utc=True)

Each step is one (fan_config, load_phase) combination — 75 steps total
(25 fan configs × 3 load phases).  Steps are numbered 0–74 in the `step_id`
column.  The column `step_done` is 0 on every row except the very last row of
a successfully completed step, where it is 1.

=== Resumability ===
On restart the script scans experiment.csv for the highest step_id with
step_done="done", truncates the file to that byte offset (removing any partial rows
from the interrupted step), and continues from step_id+1.  A pre-cool gate
(fans 100%, wait for CPU < COOL_RESUME_C and EMA stable) runs before the first
load phase of each new fan_config block — i.e. when the fan PWM changes.

=== Safety ===
Three independent abort layers ensure fans are always restored to BMC
Optimal control on every exit path:
  1. atexit handler  — fires on any normal or exception exit
  2. SIGINT/SIGTERM  — fires on Ctrl-C or kill
  3. Hard abort      — any sensor hits the hard-abort threshold; BMC takes over

Usage:
    sudo python3 collect.py [--dry-run] [--csv PATH] [--log PATH]

    --dry-run   Poll sensors and log without changing fans or running stress.
    --csv       Output CSV (default: <script_dir>/experiment.csv).
    --log       Log file  (default: <script_dir>/run.log).

Hardware (Supermicro SYS-2028GR-TRHT, dual E5-2640 v3):
    Zone 0 -> FAN1, FAN3   (CPU zone)
    Zone 1 -> FANA, FANC   (peripheral/mid)
    Zone 2 -> FANE          (rear exhaust)
    CPU1 = NUMA node 0, taskset 0-7,16-23
    CPU2 = NUMA node 1, taskset 8-15,24-31
"""

import argparse
import atexit
import csv
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR  = Path(__file__).parent.resolve()
DEFAULT_CSV = SCRIPT_DIR / "experiment.csv"
DEFAULT_LOG = SCRIPT_DIR / "run.log"

# ---------------------------------------------------------------------------
# IPMI raw commands (Supermicro OEM)
# ---------------------------------------------------------------------------
MODE_MANUAL  = 0x01   # "Full" — software owns PWM
MODE_OPTIMAL = 0x02   # "Optimal" — BMC thermal curve

def _raw(*bytes_args):
    cmd = ["ipmitool", "raw"] + [hex(b) for b in bytes_args]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        raise RuntimeError(f"ipmitool raw {bytes_args!r} failed: {r.stderr.strip()}")
    return r.stdout.strip()

def get_fan_mode() -> int:
    return int(_raw(0x30, 0x45, 0x00), 16)

def set_fan_mode(mode: int):
    _raw(0x30, 0x45, 0x01, mode)

def set_zone_pwm(zone: int, pct: int):
    # 0x00 is silently ignored by this BMC (holds previous register value).
    # Clamp minimum to 1 so we always get a clean write.
    pct = max(1, min(100, pct))
    _raw(0x30, 0x70, 0x66, 0x01, zone, pct)

def read_zone_pwm(zone: int) -> int:
    return int(_raw(0x30, 0x70, 0x66, 0x00, zone), 16)

def set_all_zones(pcts: list):
    for z, p in enumerate(pcts):
        set_zone_pwm(z, p)

def read_all_zone_pwms() -> list:
    return [read_zone_pwm(z) for z in range(3)]

# ---------------------------------------------------------------------------
# Sensors
# ---------------------------------------------------------------------------
TEMP_SENSORS = [
    "CPU1 Temp", "CPU2 Temp", "PCH Temp", "System Temp", "Peripheral Temp",
    "MB_10G Temp",
    "Vcpu1VRM Temp", "Vcpu2VRM Temp",
    "VmemABVRM Temp", "VmemCDVRM Temp", "VmemEFVRM Temp", "VmemGHVRM Temp",
    "P1-DIMMA1 Temp", "P1-DIMMA2 Temp", "P1-DIMMB1 Temp", "P1-DIMMB2 Temp",
    "P1-DIMMC1 Temp", "P1-DIMMC2 Temp", "P1-DIMMD1 Temp", "P1-DIMMD2 Temp",
    "P2-DIMME1 Temp", "P2-DIMME2 Temp", "P2-DIMMF1 Temp", "P2-DIMMF2 Temp",
    "P2-DIMMG1 Temp", "P2-DIMMG2 Temp", "P2-DIMMH1 Temp", "P2-DIMMH2 Temp",
]
FAN_SENSORS = ["FAN1", "FAN3", "FANA", "FANC", "FANE"]

# Friendly CSV column names (spaces → underscores)
def _col(name: str) -> str:
    return name.replace(" ", "_").replace("-", "-")  # keep DIMM hyphens as-is

TEMP_COLS = [_col(s) for s in TEMP_SENSORS]
DT_COLS   = ["dT_" + _col(s) for s in TEMP_SENSORS]  # °C/s
FAN_COLS  = [_col(s) for s in FAN_SENSORS]

# ---------------------------------------------------------------------------
# Safety thresholds (°C)
# ---------------------------------------------------------------------------
# Soft abort: kill stress, ramp fans to 100%, cool down, then restart the
# current scenario from scratch (it will re-run idle → load → cooldown).
# Hard abort: hand back to BMC immediately, stop the entire run.
SENSOR_SOFT_ABORT = {
    "CPU1 Temp":      80.0,
    "CPU2 Temp":      80.0,
    "PCH Temp":       80.0,
    "System Temp":    72.0,
    "Peripheral Temp":72.0,
    "MB_10G Temp":    85.0,
    "Vcpu1VRM Temp":  85.0,
    "Vcpu2VRM Temp":  85.0,
    "VmemABVRM Temp": 85.0,
    "VmemCDVRM Temp": 85.0,
    "VmemEFVRM Temp": 85.0,
    "VmemGHVRM Temp": 85.0,
    **{f"P1-DIMM{s} Temp": 72.0
       for s in ["A1","A2","B1","B2","C1","C2","D1","D2"]},
    **{f"P2-DIMM{s} Temp": 72.0
       for s in ["E1","E2","F1","F2","G1","G2","H1","H2"]},
}
SENSOR_HARD_ABORT = {
    "CPU1 Temp":      82.0,
    "CPU2 Temp":      82.0,
    "PCH Temp":       88.0,
    "System Temp":    78.0,
    "Peripheral Temp":78.0,
    "MB_10G Temp":    92.0,
}

# Cool-baseline gate: before every scenario the system must reach this state
# (fans at 100%, sensors polled every second).
COOL_RESUME_C    = 50.0   # CPU sensors must be below this (°C)
COOL_TIMEOUT_S   = 600    # hard timeout; abort if not cool by then (s)

# Steady-state detection — both for load phases and the pre-cool gate.
#
# IPMI temperature sensors report integer °C at ~1.1 s poll intervals.
# A 1°C flip produces dT ≈ 0.9°C/s — well above any reasonable per-tick
# threshold, so per-tick dT never settles.  Instead we use a slow EMA of
# the raw temperature (α = 0.05, time constant ≈ 20 s) and declare
# steady state when the EMA has drifted less than STEADY_TEMP_DELTA °C
# over a STEADY_WINDOW-tick rolling window.  This smooths the integer
# quantisation hops out entirely.
STEADY_EMA_ALPHA   = 0.15   # EMA weight (τ ≈ 1/α ticks ≈ 7 s) — fast enough
                             # to track a trend over 15 ticks yet smooth enough
                             # to ignore individual 1°C quantisation hops
STEADY_TEMP_DELTA  = 0.8    # max EMA drift over the window to call "steady" (°C)
STEADY_WINDOW      = 15     # rolling window length (ticks ≈ 16 s)
STEADY_MIN_ELAPSED      = 0   # idle: window fill is the real guard (~15 ticks ≈ 16 s)
STEADY_MIN_LOAD_ELAPSED = 30  # load phases: allow temp to rise before declaring steady

# ---------------------------------------------------------------------------
# Experiment matrix
# ---------------------------------------------------------------------------
# Fan configurations to test.  Each entry: (label, [z0_pct, z1_pct, z2_pct]).
# Ordered from most informative (singles first) to richer combinations.
# Zone map: z0=FAN1/FAN3 (CPU), z1=FANA/FANC (peripheral), z2=FANE (rear).
FAN_CONFIGS = [
    # ── Reference floor ────────────────────────────────────────────────────
    # NOTE: 0x00 is silently ignored by this BMC — it holds the previous
    # register value instead of applying 0%.  Use 1 as the effective minimum;
    # the BMC enforces ~1100 RPM regardless, so 1% and 0% are thermally equal.
    ("all_min",      [  1,   1,   1]),

    # ── Singles at 30 % (isolate each zone's thermal effect) ───────────────
    ("z0_30",        [ 30,   1,   1]),
    ("z1_30",        [  1,  30,   1]),
    ("z2_30",        [  1,   1,  30]),

    # ── Singles at 60 % ────────────────────────────────────────────────────
    ("z0_60",        [ 60,   1,   1]),
    ("z1_60",        [  1,  60,   1]),
    ("z2_60",        [  1,   1,  60]),

    # ── Singles at 100 % ───────────────────────────────────────────────────
    ("z0_100",       [100,   1,   1]),
    ("z1_100",       [  1, 100,   1]),
    ("z2_100",       [  1,   1, 100]),

    # ── Symmetric pairs (two zones equal, third at min) ────────────────────
    ("z01_30",       [ 30,  30,   1]),
    ("z01_60",       [ 60,  60,   1]),
    ("z02_30",       [ 30,   1,  30]),
    ("z02_60",       [ 60,   1,  60]),
    ("z12_30",       [  1,  30,  30]),
    ("z12_60",       [  1,  60,  60]),

    # ── Asymmetric pairs (break collinearity between zones) ─────────────────
    ("z0hi_z1lo",    [ 60,  30,   1]),
    ("z0lo_z1hi",    [ 30,  60,   1]),
    ("z0hi_z2lo",    [ 60,   1,  30]),
    ("z0lo_z2hi",    [ 30,   1,  60]),
    ("z1hi_z2lo",    [  1,  60,  30]),
    ("z1lo_z2hi",    [  1,  30,  60]),

    # ── All three zones ─────────────────────────────────────────────────────
    ("all_30",       [ 30,  30,  30]),
    ("all_60",       [ 60,  60,  60]),
    ("all_100",      [100, 100, 100]),
]

# Load phases: (label, taskset, n_workers, cpu_load_pct)
# cpu_load_pct=0  → no --cpu-load flag (stress-ng defaults to 100%)
# cpu_load_pct=50 → --cpu-load 50 (steady half-duty across all workers)
# Cooldown is handled by the pre_cool gate before each scenario — no extra
# cooldown phase needed here.
LOAD_PHASES = [
    ("idle",    None,   0, 0),    # no stress — thermal baseline
    ("cpu_50",  "0-31", 32, 50),  # whole machine at ~50 % duty
    ("cpu_100", "0-31", 32, 0),   # whole machine at 100 %
]

SETTLE_S    = 120   # idle baseline duration (s)
LOAD_S      = 180   # load phase max duration (s)
MAX_STEP_S  = 300   # absolute hard cap per phase (s)

# ---------------------------------------------------------------------------
# CSV column layout (fixed order; scenario_done is the last meta column)
# ---------------------------------------------------------------------------
META_COLS = [
    "ts",                # Unix epoch float — index_col=0 in pandas
    "step_id",           # 0-based step number (fan_config_idx * n_phases + phase_idx)
    "fan_config",        # fan PWM label (e.g. "z0_30")
    "phase",             # load-phase label (e.g. "cpu_50")
    "stress_workers",
    "taskset",
    "elapsed_in_step_s",
    "planned_duration_s",
    "wall_dt_s",
    "poll_duration_s",
    "power_w",
    "cmd_pwm_z0", "cmd_pwm_z1", "cmd_pwm_z2",
    "act_pwm_z0", "act_pwm_z1", "act_pwm_z2",
    "step_done",         # "" normal rows; "done" completed; "aborted" soft-aborted
]
ALL_COLS = META_COLS + TEMP_COLS + DT_COLS + FAN_COLS

# ---------------------------------------------------------------------------
# CSV writer (one file, kept open for the duration of the run)
# ---------------------------------------------------------------------------
_csv_fh = None
_csv_w  = None

def csv_open(csv_path: Path):
    """Open (or re-open after truncation) the CSV for appending."""
    global _csv_fh, _csv_w
    if _csv_fh:
        _csv_fh.close()
    need_header = not csv_path.exists() or csv_path.stat().st_size == 0
    _csv_fh = csv_path.open("a", newline="")
    _csv_w  = csv.DictWriter(_csv_fh, fieldnames=ALL_COLS,
                              extrasaction="ignore")
    if need_header:
        _csv_w.writeheader()
        _csv_fh.flush()

def write_row(row: dict):
    _csv_w.writerow(row)
    _csv_fh.flush()

# ---------------------------------------------------------------------------
# Resume logic: scan CSV, find truncation point, return next scenario index
# ---------------------------------------------------------------------------
def resume_state(csv_path: Path) -> tuple:
    """
    Scan csv_path line by line.  Find the last row where step_done='done' or 'aborted'.
    Truncate the file to the byte offset immediately after that row,
    removing any partial rows from an interrupted step.

    Returns (next_step_id, truncated_to_bytes):
      - next_step_id:       step to start from (0 = beginning)
      - truncated_to_bytes: file size after truncation (for logging)
    """
    if not csv_path.exists():
        return 0, 0

    last_done_offset = 0
    last_done_step   = -1

    with csv_path.open("rb") as f:
        header_bytes = f.readline()
        try:
            header   = header_bytes.decode().strip().split(",")
            done_idx = header.index("step_done")
            sid_idx  = header.index("step_id")
        except ValueError:
            # Unrecognised header (e.g. old schema) — restart clean
            with csv_path.open("r+b") as fw:
                fw.truncate(len(header_bytes))
            return 0, len(header_bytes)

        for raw in f:
            offset_after = f.tell()
            try:
                row = raw.decode().strip().split(",")
                if len(row) > max(done_idx, sid_idx) and row[done_idx].strip() in ("done", "aborted"):
                    last_done_offset = offset_after
                    last_done_step   = int(row[sid_idx].strip())
            except Exception:
                pass

    if last_done_step < 0:
        # Nothing completed — truncate to header only and start from step 0
        with csv_path.open("r+b") as fw:
            fw.truncate(len(header_bytes))
        return 0, len(header_bytes)

    with csv_path.open("r+b") as fw:
        fw.truncate(last_done_offset)

    return last_done_step + 1, last_done_offset

# ---------------------------------------------------------------------------
# Sensor polling
# ---------------------------------------------------------------------------
def _parse_sensor_line(line: str):
    parts = line.split("|")
    if len(parts) < 2:
        return None, None
    name = parts[0].strip()
    val  = parts[1].strip()
    try:
        return name, float(val)
    except ValueError:
        return name, None

def poll_sensors() -> dict:
    r = subprocess.run(
        ["ipmitool", "sensor", "reading"] + TEMP_SENSORS + FAN_SENSORS,
        capture_output=True, text=True, timeout=15,
    )
    out = {}
    for line in r.stdout.splitlines():
        if "|" in line:
            name, val = _parse_sensor_line(line)
            if name:
                out[name] = val
    return out

def poll_power():
    try:
        r = subprocess.run(["ipmitool", "dcmi", "power", "reading"],
                           capture_output=True, text=True, timeout=10)
        for line in r.stdout.splitlines():
            if "Instantaneous" in line:
                m = re.search(r"([\d.]+)\s*Watts", line)
                if m:
                    return float(m.group(1))
    except Exception:
        pass
    return None

# ---------------------------------------------------------------------------
# Build one CSV row
# ---------------------------------------------------------------------------
def build_row(
    step_id: int,
    fan_config: str,
    phase: str,
    taskset,
    stress_workers: int,
    target_pwm: list,
    elapsed: float,
    planned_duration: float,
    prev_readings: dict,
    prev_ts: float,
    step_done: str = "",
) -> tuple:
    """
    Poll all sensors and return (row_dict, current_readings, current_ts).
    prev_readings / prev_ts may be None on the first tick of a step.
    """
    t0       = time.monotonic()
    readings = poll_sensors()
    power_w  = poll_power()
    act_pwm  = read_all_zone_pwms()
    ts       = time.time()
    poll_dur = time.monotonic() - t0

    wall_dt = (ts - prev_ts) if prev_ts is not None else None

    row = {
        "ts":                round(ts, 3),
        "step_id":           step_id,
        "fan_config":        fan_config,
        "phase":             phase,
        "stress_workers":    stress_workers,
        "taskset":           taskset or "",
        "elapsed_in_step_s": round(elapsed, 2),
        "planned_duration_s":planned_duration,
        "wall_dt_s":         round(wall_dt, 4) if wall_dt is not None else "",
        "poll_duration_s":   round(poll_dur, 3),
        "power_w":           power_w if power_w is not None else "",
        "cmd_pwm_z0":        target_pwm[0],
        "cmd_pwm_z1":        target_pwm[1],
        "cmd_pwm_z2":        target_pwm[2],
        "act_pwm_z0":        act_pwm[0],
        "act_pwm_z1":        act_pwm[1],
        "act_pwm_z2":        act_pwm[2],
        "step_done":         step_done,
    }
    for sensor, col in zip(TEMP_SENSORS, TEMP_COLS):
        v = readings.get(sensor)
        row[col] = v if v is not None else ""
    for sensor, col in zip(TEMP_SENSORS, DT_COLS):
        cur = readings.get(sensor)
        prv = prev_readings.get(sensor) if prev_readings else None
        if cur is not None and prv is not None and wall_dt and wall_dt > 0:
            row[col] = round((cur - prv) / wall_dt, 4)
        else:
            row[col] = ""
    for sensor, col in zip(FAN_SENSORS, FAN_COLS):
        v = readings.get(sensor)
        row[col] = v if v is not None else ""

    return row, readings, ts

# ---------------------------------------------------------------------------
# stress-ng
# ---------------------------------------------------------------------------
_stress_proc = None

def start_stress(taskset, n_workers, cpu_load_pct, dry_run):
    global _stress_proc
    stop_stress()
    if n_workers == 0 or dry_run or not taskset:
        return
    cmd = ["stress-ng", "--taskset", taskset,
           "--cpu", str(n_workers), "--cpu-method", "all", "--metrics-brief"]
    if cpu_load_pct and cpu_load_pct < 100:
        cmd += ["--cpu-load", str(cpu_load_pct)]
    _stress_proc = subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

def stop_stress():
    global _stress_proc
    if _stress_proc is not None:
        try:
            _stress_proc.terminate()
            _stress_proc.wait(timeout=5)
        except Exception:
            try:
                _stress_proc.kill()
            except Exception:
                pass
        _stress_proc = None

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
_log_fh = None

def init_log(log_path: Path):
    global _log_fh
    _log_fh = log_path.open("a")

def log(msg: str):
    """Timestamped line written to both stdout and the log file."""
    ts   = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if _log_fh:
        print(line, file=_log_fh, flush=True)

# ---------------------------------------------------------------------------
# Progress tracker (module-level so run_phase/wait_for_cool can read it)
# ---------------------------------------------------------------------------
_TOTAL_PHASES = len(FAN_CONFIGS) * len(LOAD_PHASES)  # 45
_progress_phase  = 0   # incremented at the start of each run_phase call
_scenario_start_wall: float | None = None   # wall time when current scenario began

def _phase_start_time() -> str:
    """HH:MM:SS of when the current scenario started (local time)."""
    if _scenario_start_wall is None:
        return "--:--:--"
    return datetime.fromtimestamp(_scenario_start_wall).strftime("%H:%M:%S")


def status(scenario: str, phase: str, elapsed: float,
           readings: dict, act_pwm: list, steady_ticks: int = 0):
    """
    One status line per poll tick printed to stdout only (not the log file).
    Format:
        [HH:MM:SS] [step/total] scenario/phase  +Ns  CPU1=XX°C  CPU2=XX°C  PWM z0=XX% z1=XX% z2=XX%  XXXXw  (steady N/20)
    """
    c1  = readings.get("CPU1 Temp")
    c2  = readings.get("CPU2 Temp")
    pwr = readings.get("__power__")

    c1_s  = f"{c1:3.0f}°C" if c1  is not None else " --°C"
    c2_s  = f"{c2:3.0f}°C" if c2  is not None else " --°C"
    pwr_s = f"{pwr:4.0f}W"  if pwr is not None else "  --W"

    z0, z1, z2  = act_pwm
    step_s      = f"[{_progress_phase:2d}/{_TOTAL_PHASES}]"
    start_s     = _phase_start_time()
    elapsed_s   = f"+{elapsed:4.0f}s"
    steady_s    = f"  steady {steady_ticks}/{STEADY_WINDOW}" if steady_ticks else ""

    line = (
        f"{start_s} {step_s} {scenario}/{phase}  {elapsed_s}  "
        f"CPU1={c1_s}  CPU2={c2_s}  "
        f"z0={z0:3d}% z1={z1:3d}% z2={z2:3d}%  "
        f"{pwr_s}{steady_s}"
    )
    print(line, flush=True)

# ---------------------------------------------------------------------------
# Safe shutdown — always restores BMC control
# ---------------------------------------------------------------------------
_fans_restored  = False
_dry_run_global = False

def restore_fans():
    global _fans_restored
    if _fans_restored:
        return
    _fans_restored = True
    stop_stress()
    if _dry_run_global:
        log("DRY-RUN: would restore fans to MODE_OPTIMAL")
        return
    for attempt in range(1, 4):
        try:
            set_fan_mode(MODE_OPTIMAL)
            log("Fans restored to BMC Optimal mode.")
            return
        except Exception as e:
            log(f"WARNING: restore attempt {attempt}/3 failed: {e}")
            time.sleep(0.5)
    log("ERROR: could not restore fan mode after 3 attempts — check BMC!")

atexit.register(restore_fans)

def _sig_handler(signum, frame):
    log(f"Received signal {signum}, shutting down cleanly.")
    restore_fans()
    sys.exit(1)

signal.signal(signal.SIGINT,  _sig_handler)
signal.signal(signal.SIGTERM, _sig_handler)

# ---------------------------------------------------------------------------
# Safety check
# ---------------------------------------------------------------------------
def check_safety(readings: dict) -> tuple:
    """Returns (soft_msg | None, hard_msg | None)."""
    hard = next(
        (f"{s}={v:.1f}C >= hard limit {lim}C"
         for s, lim in SENSOR_HARD_ABORT.items()
         if (v := readings.get(s)) is not None and v >= lim),
        None,
    )
    soft = next(
        (f"{s}={v:.1f}C >= soft limit {lim}C"
         for s, lim in SENSOR_SOFT_ABORT.items()
         if (v := readings.get(s)) is not None and v >= lim),
        None,
    )
    return soft, hard

def emergency_cool(dry_run: bool):
    if dry_run:
        log("DRY-RUN: emergency cool (skipped)")
        return
    try:
        set_fan_mode(MODE_MANUAL)
        set_all_zones([100, 100, 100])
        log("SAFETY: all fans set to 100%")
    except Exception as e:
        log(f"SAFETY ERROR during emergency_cool: {e}")

# ---------------------------------------------------------------------------
# Pre-scenario cool gate
# ---------------------------------------------------------------------------
def wait_for_cool_baseline(dry_run: bool, scenario_label: str) -> bool:
    """
    Ramp fans to 100% and wait until:
      - CPU1 and CPU2 are both below COOL_RESUME_C, AND
      - |dT| for both CPUs is below COOL_STEADY_DT for COOL_STEADY_TICKS
        consecutive ticks (temps have stopped moving — true steady state).

    Rows written during this gate are tagged phase="pre_cool".
    Returns True when the gate passes, False on timeout (COOL_TIMEOUT_S).
    """
    log(f"  [{scenario_label}] Waiting for cool steady-state baseline "
        f"(CPU < {COOL_RESUME_C}°C, EMA drift < {STEADY_TEMP_DELTA}°C "
        f"over {STEADY_WINDOW} ticks)...")

    if not dry_run:
        set_fan_mode(MODE_MANUAL)
        set_all_zones([100, 100, 100])

    start         = time.monotonic()
    prev_readings = None
    prev_ts       = None
    # Slow EMA + rolling window — same logic as SteadyDetector
    cool_ema:     dict[str, float] = {}
    cool_history: dict[str, list]  = {}

    while True:
        elapsed = time.monotonic() - start
        row, curr, curr_ts = build_row(
            step_id=-1, fan_config=scenario_label, phase="pre_cool",
            taskset=None, stress_workers=0,
            target_pwm=[100, 100, 100],
            elapsed=elapsed, planned_duration=COOL_TIMEOUT_S,
            prev_readings=prev_readings, prev_ts=prev_ts,
        )
        write_row(row)

        act_pwm = [row["act_pwm_z0"], row["act_pwm_z1"], row["act_pwm_z2"]]
        status_r = dict(curr)
        status_r["__power__"] = row.get("power_w") or None
        # Show steady window fill progress in the status line
        hist_len = min((len(v) for v in cool_history.values()), default=0)
        status(scenario_label, "pre_cool", elapsed,
               status_r, act_pwm, hist_len)

        # Safety check
        _, hard = check_safety(curr)
        if hard:
            print()
            log(f"  HARD ABORT during pre_cool: {hard}")
            return False

        cpu1 = curr.get("CPU1 Temp", 999)
        cpu2 = curr.get("CPU2 Temp", 999)
        cool_enough = cpu1 < COOL_RESUME_C and cpu2 < COOL_RESUME_C

        # Slow-EMA steady check (same as SteadyDetector but inline here)
        all_steady = cool_enough
        for sensor in ("CPU1 Temp", "CPU2 Temp"):
            t = curr.get(sensor)
            if t is None:
                all_steady = False
                continue
            ema = cool_ema.get(sensor, t)
            ema = (1 - STEADY_EMA_ALPHA) * ema + STEADY_EMA_ALPHA * t
            cool_ema[sensor] = ema
            hist = cool_history.setdefault(sensor, [])
            hist.append(ema)
            if len(hist) > STEADY_WINDOW:
                hist.pop(0)
            if len(hist) < STEADY_WINDOW:
                all_steady = False
                continue
            if max(hist) - min(hist) >= STEADY_TEMP_DELTA:
                all_steady = False

        if all_steady:
            print()
            log(f"  [{scenario_label}] Baseline reached: "
                f"CPU1={cpu1:.0f}°C  CPU2={cpu2:.0f}°C  "
                f"(after {elapsed:.0f}s)")
            return True

        if elapsed >= COOL_TIMEOUT_S:
            print()
            log(f"  [{scenario_label}] TIMEOUT waiting for baseline "
                f"({COOL_TIMEOUT_S}s): CPU1={cpu1:.0f}°C  CPU2={cpu2:.0f}°C")
            return False

        prev_readings = curr
        prev_ts       = curr_ts
        time.sleep(max(0.0, 1.0 - row["poll_duration_s"]))

# ---------------------------------------------------------------------------
# Steady-state detector (for load phases)
# ---------------------------------------------------------------------------
class SteadyDetector:
    """
    Declares steady state when the slow EMA of CPU1 and CPU2 temperatures
    has drifted less than STEADY_TEMP_DELTA °C over a STEADY_WINDOW-tick
    rolling window.

    Using a slow EMA instead of per-tick dT eliminates false negatives from
    1°C IPMI quantisation: a single integer flip (dT ≈ 0.9°C/s) barely
    nudges the EMA, whereas a genuine trend (e.g. +3°C over 30 ticks) moves
    it well above the threshold.
    """
    PRIMARY      = ["CPU1 Temp", "CPU2 Temp"]
    PRIMARY_COLS = ["CPU1_Temp", "CPU2_Temp"]   # CSV column names

    def __init__(self):
        self._ema:     dict[str, float] = {}   # current slow EMA per sensor
        self._history: dict[str, list]  = {}   # ring buffer of past EMA values

    @property
    def _count(self) -> int:
        """Expose a tick count for the status display (min history length)."""
        if not self._history:
            return 0
        return min(len(v) for v in self._history.values())

    def update(self, row: dict) -> bool:
        """
        Feed one poll row.  Returns True when all primary sensors are steady.
        Uses the CSV column names (CPU1_Temp, CPU2_Temp) from the row dict.
        """
        all_steady = True
        for sensor, col in zip(self.PRIMARY, self.PRIMARY_COLS):
            raw = row.get(col)
            if raw == "" or raw is None:
                all_steady = False
                continue
            t = float(raw)

            # Update slow EMA
            ema = self._ema.get(sensor, t)
            ema = (1 - STEADY_EMA_ALPHA) * ema + STEADY_EMA_ALPHA * t
            self._ema[sensor] = ema

            # Maintain rolling window of EMA values
            hist = self._history.setdefault(sensor, [])
            hist.append(ema)
            if len(hist) > STEADY_WINDOW:
                hist.pop(0)

            # Need a full window before declaring steady
            if len(hist) < STEADY_WINDOW:
                all_steady = False
                continue

            # Steady when EMA range across the window is small
            drift = max(hist) - min(hist)
            if drift >= STEADY_TEMP_DELTA:
                all_steady = False

        return all_steady

# ---------------------------------------------------------------------------
# Flat step list: every (fan_config, load_phase) pair in order
# ---------------------------------------------------------------------------
def build_step_list() -> list:
    """
    Returns a list of dicts, one per (fan_config × load_phase) combination.
    step_id is 0-based and stable across runs.
    """
    steps = []
    for fc_idx, (fc_label, pwm_targets) in enumerate(FAN_CONFIGS):
        for ph_idx, (ph_label, taskset, n_workers, cpu_load_pct) in enumerate(LOAD_PHASES):
            steps.append({
                "step_id":       fc_idx * len(LOAD_PHASES) + ph_idx,
                "fan_config":    fc_label,
                "fan_config_idx":fc_idx,
                "phase":         ph_label,
                "phase_idx":     ph_idx,
                "pwm_targets":   pwm_targets,
                "taskset":       taskset,
                "n_workers":     n_workers,
                "cpu_load_pct":  cpu_load_pct,
                "duration":      SETTLE_S if ph_label == "idle" else LOAD_S,
            })
    return steps


# ---------------------------------------------------------------------------
# Run one step  (one fan_config × one load_phase)
# ---------------------------------------------------------------------------
def run_step(step: dict, dry_run: bool) -> str:
    """
    Execute a single step.  Returns "ok", "soft_abort", or "hard_abort".
    """
    global _progress_phase, _scenario_start_wall

    sid        = step["step_id"]
    fc_label   = step["fan_config"]
    phase      = step["phase"]
    pwm        = step["pwm_targets"]
    taskset    = step["taskset"]
    n_workers  = step["n_workers"]
    cpu_load   = step["cpu_load_pct"]
    duration   = step["duration"]
    label      = f"{fc_label}/{phase}  [{sid+1}/{_TOTAL_PHASES}]"
    # Pre-cool gate: only when fan_config changes (phase_idx == 0)
    if step["phase_idx"] == 0:
        _scenario_start_wall = time.time()
        print()
        log(f"=== FAN CONFIG {fc_label}  pwm={pwm} ===")
        ok = wait_for_cool_baseline(dry_run, fc_label)
        if not ok:
            return "hard_abort"

    if not dry_run:
        set_fan_mode(MODE_MANUAL)
        set_all_zones(pwm)

    start_stress(taskset, n_workers, cpu_load, dry_run)
    _progress_phase = sid + 1

    print()
    log(f"  START {label}  workers={n_workers}  planned={duration:.0f}s")

    step_start    = time.monotonic()
    prev_readings = None
    prev_ts       = None
    steady        = SteadyDetector()
    result        = "ok"

    while True:
        elapsed = time.monotonic() - step_start

        row, curr_readings, curr_ts = build_row(
            step_id=sid, fan_config=fc_label, phase=phase,
            taskset=taskset, stress_workers=n_workers,
            target_pwm=pwm, elapsed=elapsed, planned_duration=duration,
            prev_readings=prev_readings, prev_ts=prev_ts,
            step_done="",  # patched to "done" on the final row of a completed step
        )

        act_pwm = [row["act_pwm_z0"], row["act_pwm_z1"], row["act_pwm_z2"]]
        sr = dict(curr_readings)
        sr["__power__"] = row.get("power_w") or None
        status(fc_label, phase, elapsed, sr, act_pwm, steady._count)

        # Safety
        soft, hard = check_safety(curr_readings)
        if hard:
            print()
            log(f"  HARD ABORT {label}: {hard}")
            stop_stress()
            emergency_cool(dry_run)
            write_row(row)
            result = "hard_abort"
            break
        if soft:
            print()
            log(f"  SOFT ABORT {label}: {soft}")
            stop_stress()
            emergency_cool(dry_run)
            row["step_done"] = "aborted"
            write_row(row)
            result = "soft_abort"
            break

        # Steady-state early advance (all phases)
        min_el = STEADY_MIN_LOAD_ELAPSED if phase != "idle" else STEADY_MIN_ELAPSED
        if elapsed >= min_el and steady.update(row):
            print()
            log(f"  {label}  steady at t={elapsed:.0f}s")
            row["step_done"] = "done"
            write_row(row)
            break

        # Time-based advance
        if elapsed >= duration or elapsed >= MAX_STEP_S:
            if elapsed >= MAX_STEP_S:
                print()
                log(f"  {label}  hard time cap {MAX_STEP_S}s")
            row["step_done"] = "done"
            write_row(row)
            break

        write_row(row)
        prev_readings = curr_readings
        prev_ts       = curr_ts
        time.sleep(max(0.0, 1.0 - row["poll_duration_s"]))

    stop_stress()
    print()
    log(f"  END {label}  result={result}  elapsed={time.monotonic()-step_start:.0f}s")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global _dry_run_global

    ap = argparse.ArgumentParser(description="IPMI thermal sysid collector")
    ap.add_argument("--dry-run", action="store_true",
                    help="Poll without changing fans or running stress")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                    help=f"Output CSV (default: {DEFAULT_CSV})")
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG,
                    help=f"Log file (default: {DEFAULT_LOG})")
    args = ap.parse_args()

    _dry_run_global = args.dry_run
    init_log(args.log)

    mode = "DRY-RUN" if args.dry_run else "LIVE"
    log(f"=== IPMI thermal collector starting ({mode}) ===")
    log(f"CSV: {args.csv}")
    log(f"Log: {args.log}")

    try:
        m = get_fan_mode()
        log(f"BMC fan mode: 0x{m:02x} "
            f"({'Optimal' if m == 0x02 else 'Manual/Other'})")
    except Exception as e:
        log(f"FATAL: IPMI unavailable: {e}")
        sys.exit(1)

    steps = build_step_list()

    # Resume: find last completed step_id, truncate partial rows
    next_step_id, trunc_bytes = resume_state(args.csv)
    if next_step_id > 0:
        prev = steps[next_step_id - 1]
        nxt  = steps[next_step_id] if next_step_id < len(steps) else None
        log(f"Resuming after step {next_step_id-1} "
            f"({prev['fan_config']}/{prev['phase']}), "
            f"truncated CSV to {trunc_bytes} bytes")
        if nxt:
            log(f"Next step: {next_step_id} "
                f"({nxt['fan_config']}/{nxt['phase']})")
    else:
        log("Starting from the beginning")

    if next_step_id >= len(steps):
        log("All steps complete — nothing to do.")
        restore_fans()
        return

    # Open CSV for appending (after truncation)
    csv_open(args.csv)

    log(f"Total steps: {len(steps)}  "
        f"Remaining: {len(steps) - next_step_id}")

    for step in steps[next_step_id:]:
        result = run_step(step, args.dry_run)

        if result == "hard_abort":
            log("Hard abort — stopping.")
            restore_fans()
            sys.exit(2)

        if result == "soft_abort":
            # Step incomplete — stress-ng already stopped, fans at 100%.
            # Cool back to baseline then skip to the next step.
            log(f"Soft abort on step {step['step_id']} "
                f"({step['fan_config']}/{step['phase']}) — skipping.")
            ok = wait_for_cool_baseline(args.dry_run, step["fan_config"] + "_postcool")
            if not ok:
                log("Could not cool in time — stopping.")
                restore_fans()
                sys.exit(3)

    log("=== All steps complete ===")
    restore_fans()


if __name__ == "__main__":
    main()
