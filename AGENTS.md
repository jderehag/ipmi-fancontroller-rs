# AGENTS.md — Coding Agent Instructions

This is a **pure Rust** binary crate. There is no Python, no JavaScript, no
build script, no proc-macro. Every instruction in this file applies exclusively
to the Rust code under `src/`.

---

## Repository layout

```
ipmi-fancontroller-rs/
├── Cargo.toml                        # runtime deps: libc, rusqlite, tiny_http,
│                                     #   serde, serde_json, nalgebra
│                                     # dev-deps: cargo-husky
├── Cargo.lock                        # committed; binary crate
├── .gitignore                        # /target
├── .cargo-husky/hooks/pre-commit     # fmt + clippy + test; installed on first test run
├── AGENTS.md                         # this file
├── README.md                         # user-facing documentation
├── collect/                          # data-collection tooling (Python, NOT Rust)
│   ├── collect.py                    # records live IPMI sensor data to CSV
│   ├── fit_plant.py                  # exploratory plant fitting (reference only)
│   └── run.log                       # log from the original collection run
└── src/
    ├── main.rs          # binary entry point; poll loop; install/uninstall subcommands
    ├── controller.rs    # IPMI fan-mode and zone-PWM commands; PWM_MIN/PWM_MAX constants
    ├── db.rs            # SQLite persistence; dynamic schema (SchemaInfo); writer thread; 30-day rolling retention
    ├── identify.rs      # online ARX/RLS thermal-model estimator; ModelReport
    ├── ipmi.rs          # hand-rolled /dev/ipmi0 ioctl transport; Transport trait
    ├── reflex.rs        # model-independent safety reflex; SDR-threshold trip/reset
    ├── regulate.rs      # PI fan regulator; slew limiter; deadband; PiState
    ├── sdr.rs           # SDR enumeration; classify by type; Full Sensor Record linearization
    ├── sensor.rs        # Snapshot struct; dynamic temps/fans vectors; named_temps helper
    ├── web.rs           # HTTP dashboard (tiny_http); JSON API routes
    ├── dashboard.html   # embedded single-page dashboard (include_str!)
    └── simulation/      # hardware-free test harness — cfg(test) ONLY
        ├── mod.rs       # submodule declarations; architecture doc
        ├── plant.rs     # ARX thermal plant; OLS/NNLS fitting from experiment.csv
        ├── transport.rs # SimTransport: fake IPMI device backed by ThermalPlant
        ├── harness.rs   # SimLoop; run_closed_loop; TickRecord; shared constants
        ├── scenario.rs  # PI scenario runner; metrics; permuted-board synthetic test
        ├── tests.rs     # all #[test] functions (29 simulation tests)
        └── data/
            ├── experiment.csv       # 5485-row real hardware experiment (plant fitting)
            └── metrics_replay.csv   # 3097-row idle replay (plant accuracy validation)
```

### Module responsibilities

| Module | Role |
|---|---|
| `main.rs` | Poll loop (1 Hz), startup/shutdown, signal handling, CLI subcommands |
| `controller.rs` | IPMI OEM commands: set/read fan mode, set/read zone PWM duty |
| `ipmi.rs` | Character-device `/dev/ipmi0` transport via `ioctl`; `Transport` trait |
| `sdr.rs` | Walk the SDR; classify sensors by type code (`0x01`=temp, `0x04`=fan); decode Full Sensor Record |
| `sensor.rs` | `Snapshot` — dynamic `temps`/`fans` vectors, keyed by discovered sensor name |
| `identify.rs` | Per-sensor recursive RLS estimator; `ModelReport` (τ, affinity, fan_zone) |
| `regulate.rs` | PI control law; sensor→zone assignment; slew + deadband post-processing |
| `reflex.rs` | Hard-coded-free thermal reflex: trip on UNC, reset after hysteresis |
| `db.rs` | Async SQLite writer thread; dynamic schema (`SchemaInfo`, `sanitize_col_name`); read-only query helpers |
| `web.rs` | HTTP server on port 8080; `/api/status`, `/api/history`, `/api/model` |
| `simulation/` | `#[cfg(test)]` only — never in release binary |

---

## Control architecture

```
poll_tick() — runs at 1 Hz
  ├── poll_sensors()
  │     read SDR-linearized temps + fan RPMs + DCMI power via /dev/ipmi0
  │
  ├── update_control()
  │     regulate::compute_pi_slew()
  │       ├── zone_sensor_assignments()  ← from identify::ModelReport.affinity
  │       ├── compute_pi_pwm()           ← PI law per zone, anti-windup
  │       ├── apply_deadband()           ← suppress tiny changes near setpoint
  │       └── apply_slew()              ← rate-limit vs. plant τ
  │
  ├── feed_estimator()
  │     identify::Estimator::update()   ← RLS per sensor, informative-gate filtered
  │     (persists model to DB every 5 min)
  │
  └── reflex::Reflex::evaluate()        ← trip if any sensor ≥ UNC
        if tripped → set_fan_mode(MODE_IPMI)  (BMC takes over)
        if cleared → set_fan_mode(MODE_MANUAL) (PI resumes, pi_state reset)
```

The PI controller needs only the **sign/structure** of sensor→zone coupling
(`affinity`) and the thermal time constant (`τ`).  Both emerge passively from
normal operation — no deliberate dither, step tests, or calibration phase.

Before identification has converged, `zone_sensor_assignments` falls back to
assigning every sensor to every zone — so the controller is always active and
always safe, never waiting for a learned model.

---

## Mandatory workflow: Test-Driven Development

**Write the failing test first. Then write the minimum code to pass it.**

No production code is added without a corresponding test that was red before
the code existed.  Exceptions: `main.rs` wiring and hardware I/O (guard those
with `#[ignore]`).

### Red-green-refactor cycle

1. Write `#[test] fn name_describes_behaviour()` in the `#[cfg(test)]` module
   of the same file as the code under test, or in `src/simulation/tests.rs` for
   closed-loop integration scenarios.
2. Run `cargo test` — the new test **must fail** (red).
3. Write the minimum production code to make it pass (green).
4. Refactor while keeping `cargo test` green.
5. Run `cargo fmt` and `cargo clippy -- -D warnings` — both must be clean
   before committing.

### Where tests live

| What | Where |
|---|---|
| Pure-function unit tests | Inline `#[cfg(test)] mod tests` in the same `.rs` file |
| Closed-loop PI scenarios | `src/simulation/tests.rs` |
| Hardware I/O | Inline, marked `#[ignore = "requires /dev/ipmi0"]` |

### Test targets for new code

- **`regulate.rs`** — any new PI tuning parameter or slew/deadband change must
  have a corresponding unit test in `regulate.rs` and a scenario test in
  `simulation/tests.rs`.
- **`identify.rs`** — new gate conditions or RLS parameters need unit tests for
  convergence rate and sign correctness.
- **`sdr.rs`** — SDR field decoders need exhaustive edge-case tests (two's
  complement, all-zeros, all-ones, raw=0/255).
- **`reflex.rs`** — trip/clear/hysteresis state machine tested in `reflex.rs`.
- **`db.rs`** — schema migration and query helpers tested without hardware.

### Hardware-gated tests

```rust
#[test]
#[ignore = "requires /dev/ipmi0"]
fn live_fan_mode_read() {
    let mut dev = IpmiDevice::open("/dev/ipmi0").expect("open");
    let (cc, data) = dev.send_recv(0x30, 0x45, &[0x00]).expect("send");
    assert_eq!(cc, 0x00);
    assert!(!data.is_empty());
}
```

Run on the server as root:

```
cargo test -- --include-ignored
```

---

## Simulation harness (`src/simulation/`)

The simulation is **test-only** (`#[cfg(test)]`).  It compiles to zero bytes in
the release binary — verified by `nm target/release/... | grep -i plant`.

### Layout

| File | Contents |
|---|---|
| `plant.rs` | `ThermalPlant`: ARX first-order dynamics; `fit_plant()`: OLS/NNLS fit from `experiment.csv` |
| `transport.rs` | `SimTransport`: implements `Transport` backed by the plant (no hardware) |
| `harness.rs` | `SimLoop` (tick-by-tick), `run_closed_loop` (batch), result types, shared constants |
| `scenario.rs` | `run_scenario`, `run_all_scenarios`, scenario definitions, `permuted_board` synthetic topology |
| `tests.rs` | All `#[test]` functions — safety, convergence, efficiency, fan-zone map, PI validation |
| `data/` | CSV fixtures embedded via `include_bytes!` / `include_str!` |

### Adding a new scenario test

```rust
// In src/simulation/tests.rs
#[test]
fn my_new_scenario() {
    let r = run_closed_loop(fit_plant(), idle_init(), 0.5, |_| 0.5, 1000);
    // assert safety
    for tick in &r.ticks[300..] {
        for (s, &unc) in SENSOR_UNC.iter().enumerate() {
            assert!(tick.temps[s] <= unc, "{} exceeded UNC", SENSOR_NAMES[s]);
        }
    }
    // assert efficiency
    assert!(r.total_pwm_energy(900..1000) < 300.0 * 3.0);
}
```

### What the simulation exercises

- `regulate::compute_pi_slew` — the actual production regulator
- `identify::Estimator::update` — the actual online ARX learner
- `reflex::Reflex::evaluate` — the actual threshold safety reflex
- `db::spawn_writer` — the actual SQLite writer (via temp file)

Nothing in the simulation is stubbed or mocked beyond the IPMI transport itself.

---

## Linting and formatting

```
cargo fmt                    # fix in place
cargo fmt --check            # verify (pre-commit hook + CI)
cargo clippy -- -D warnings  # zero warnings policy
```

Crate-level attributes in `src/main.rs`:

```rust
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![warn(clippy::pedantic)]
#![allow(clippy::module_name_repetitions)]
```

Rules:
- `unwrap()` and `expect()` are forbidden outside `#[cfg(test)]` — propagate
  with `?`.
- `#[allow(...)]` requires an inline comment explaining why on the same line.
- `#[allow(dead_code)]` is never acceptable — remove the unused item.
- `unsafe` requires a `// SAFETY:` comment explaining the invariants upheld.

---

## Git hooks (cargo-husky)

`.cargo-husky/hooks/pre-commit` is committed.  `cargo-husky` installs it into
`.git/hooks/` automatically on the first `cargo test` run — no manual setup.

The hook runs:

```sh
#!/bin/sh
set -e
cargo fmt --check
cargo clippy -- -D warnings
cargo test
```

---

## Running tests

```
cargo test                        # all unit + simulation tests (~196, ~35 s)
cargo test -- --include-ignored   # + hardware-gated live tests (run as root on server)
cargo test -- --nocapture         # show eprintln! output (scenario metrics tables)
cargo test simulation::           # simulation tests only
cargo test sdr::                  # SDR unit tests only
cargo test regulate::             # PI unit tests only
```

---

## Commit message convention

```
<type>(<scope>): <short summary (≤72 chars)>

Types : feat | fix | refactor | test | chore | docs
Scopes: ipmi | sdr | regulate | identify | reflex | db | web | controller | simulation | ci
```

Examples:

```
feat(regulate): add deadband suppression around setpoint
test(simulation): add high-load safety scenario for permuted board
fix(identify): correct informative-gate threshold for low-gain sensors
chore(ci): add cargo fmt and clippy steps to GitHub Actions
docs(readme): update installation instructions for systemd
```

No emoji. No `WIP` commits on `main`. One logical change per commit.

---

## What agents must NOT do

- Do not add runtime dependencies without explicit approval.  Dev-dependencies
  (e.g. `cargo-husky`) are exempt.
- Do not use `unwrap()` or `expect()` outside `#[cfg(test)]`.
- Do not suppress clippy lints with `#[allow(...)]` without an inline comment.
- Do not use `#[allow(dead_code)]` — remove the unused item.
- Do not open `/dev/ipmi0` in unit tests — guard with `#[ignore]`.
- Do not set fan PWM above `PWM_MAX` (100 %) in any code path.
- Do not set fan PWM to 0 %: the BMC enforces a minimum hardware duty
  regardless of the written value (on the reference board, ~1100 RPM).
  `PWM_MIN` (currently 1 %) is the software floor; the reflex, not a static
  PWM floor, is the safety backstop.
- Do not hardcode machine-specific paths — use constants or CLI arguments.
- Do not introduce `unsafe` without a `// SAFETY:` comment.
- Do not add code to `simulation/` that runs outside `#[cfg(test)]`.
- Do not touch the Python scripts in `collect/` — they are data-collection
  tooling, not part of the Rust crate.

---

## Quick reference

```
cargo fmt                          # format
cargo fmt --check                  # check formatting
cargo clippy -- -D warnings        # lint (zero-warning policy)
cargo test                         # test (also installs git hook on first run)
cargo test -- --include-ignored    # + hardware-gated tests
cargo build --release              # release binary (~3.4 MB, no sim code)
sudo ./target/release/ipmi-fancontroller-rs install   # install systemd service
```
