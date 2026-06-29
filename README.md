# ipmi-fancontroller-rs

A self-tuning IPMI fan controller for Linux servers.  It learns the thermal
behaviour of the board from normal operation — no calibration procedure, no
hand-coded zone maps — and keeps temperatures near their setpoints with the
minimum fan speed required.

Developed and tested on a Supermicro `SYS-2028GR-TRHT` (X10DRG-H dual-socket
board, BMC firmware 3.88).  The identification and control logic is
board-agnostic; only the IPMI OEM command set (Supermicro 0x30 fan-control
group) is vendor-specific.

---

## How it works

### 1 Hz poll loop

Every second the daemon:

1. **Polls sensors** — reads CPU, PCH, peripheral, and 10GbE temperatures plus
   fan RPMs and system power via `/dev/ipmi0`.
2. **Regulates fans** — computes per-zone PWM duty via a PI control law and
   writes it to the BMC.
3. **Learns the plant** — updates a per-sensor recursive least-squares model
   from the observed temperature/PWM/power data.
4. **Evaluates the safety reflex** — if any sensor reaches its SDR
   upper-non-critical threshold the fans are handed back to the BMC's optimal
   control mode until temperatures recover.

### Online identification (no calibration phase)

The estimator fits a discrete first-order ARX model for each temperature sensor:

```
T(t) = α·T(t−1) + β₀ + Σ_z β_z·PWM_z(t−1) + β_load·W(t−1)
```

From the estimated parameters it derives:

- **τ** (thermal time constant) — used to set PI gains via an IMC formula and
  to rate-limit fan commands relative to how fast the plant responds.
- **affinity** (sign of each zone's cooling gain for each sensor) — determines
  which sensor feeds which zone's PI loop.

The model converges passively from normal operation.  No dither, step tests, or
calibration runs are required.  Before convergence the controller falls back to
assigning every sensor to every zone, which is always safe.

### PI regulator

Each fan zone runs an independent PI loop tracking the hottest sensor assigned
to it:

```
error(t)  = max(assigned sensor temps) − setpoint
integral += error · dt           (anti-windup clamped to ±50 %)
PWM(t)    = Kp·error + Ki·integral
```

Output passes through:

- **Slew limiter** — caps the per-tick PWM change at a fraction of τ so fans
  don't chase short temperature spikes.
- **Deadband** — suppresses adjustments smaller than 2 % when temperatures are
  comfortable (more than 1 °C below setpoint).

Gains are derived from the identified τ via the IMC formula.  Default gains are
conservative enough to be stable on any board where the model hasn't converged yet.

### Safety reflex

Entirely independent of the PI controller and the learned model.  If any sensor
reaches its SDR-provided upper-non-critical threshold the BMC resumes full
control.  Software control re-engages only after every sensor falls below its
threshold by the SDR-specified hysteresis margin.  This ensures the BMC's
complete thermal curve always protects the system during cold-start, model
mis-convergence, or unexpected load spikes.

### Dashboard

An embedded single-page web UI is served on port 8080 with live temperature,
fan RPM, power, and PWM charts, plus a view of the learned thermal model.

---

## Requirements

- Linux with `/dev/ipmi0` accessible (load `ipmi_devintf` and `ipmi_si`)
- A BMC that supports the Supermicro OEM fan-control commands (netfn `0x30`)
- `root` or a user in the `ipmi` group
- Rust toolchain (stable, 2021 edition) — only needed to build from source

---

## Building

```sh
cargo build --release
```

The release binary is self-contained (~3.4 MB, statically links SQLite).
No system libraries beyond `libc` are required at runtime.

---

## Installation

```sh
sudo ./target/release/ipmi-fancontroller-rs install
```

This copies the binary to `/usr/local/sbin/ipmi-fancontroller`, writes a
systemd unit to `/etc/systemd/system/ipmi-fancontroller.service`, and enables
the service.  The working directory is `/var/lib/ipmi-fancontroller`.

**Optional:** place credentials for the web dashboard in
`/var/lib/ipmi-fancontroller/.env`:

```
WEB_USER=admin
WEB_PASSWORD=changeme
```

Start the service:

```sh
systemctl start ipmi-fancontroller
systemctl status ipmi-fancontroller
```

To uninstall:

```sh
sudo ./target/release/ipmi-fancontroller-rs uninstall
```

Data in `/var/lib/ipmi-fancontroller` (the SQLite history database and any
learned model) is left in place.

---

## Dashboard

Open `http://<server>:8080/` in a browser.  The JSON API is also available
directly:

| Endpoint | Description |
|---|---|
| `GET /api/status` | Current sensor snapshot — `{ temps: {name: value}, fans: {name: value}, … }` |
| `GET /api/history?hours=N` | Downsampled history — `{ temps: {name: […]}, fans: {name: […]}, … }` |
| `GET /api/model` | Learned thermal model (τ, affinity, fan→zone map) |
| `GET /api/control/status` | `{"enabled": true/false}` |
| `POST /api/control/enable` | Enable PI control |
| `POST /api/control/disable` | Hand fans back to BMC |

---

## Configuration

All tuning parameters are compile-time constants in the source.  The most
relevant ones:

| Constant | File | Default | Meaning |
|---|---|---|---|
| `SETPOINT_MARGIN` | `regulate.rs` | 15 °C | Target = UNC − margin |
| `KP_DEFAULT` | `regulate.rs` | 2.0 | Proportional gain (% PWM / °C) |
| `KI_DEFAULT` | `regulate.rs` | 0.05 | Integral gain (% PWM / °C·s) |
| `IMAX` | `regulate.rs` | 50 % | Anti-windup clamp |
| `DEADBAND_TEMP` | `regulate.rs` | 1 °C | Suppress output if within this of setpoint |
| `DEADBAND_PWM` | `regulate.rs` | 2 % | Suppress output if change is smaller than this |
| `SLEW_FRACTION` | `regulate.rs` | 0.15 | Max PWM change per tick as fraction of τ |
| `PWM_MIN` | `controller.rs` | 1 % | Software floor (BMC enforces its own minimum) |
| `PWM_MAX` | `controller.rs` | 100 % | Hard ceiling |
| `MODEL_SAVE_INTERVAL` | `main.rs` | 300 s | How often to persist the learned model |
| `BOOTSTRAP_HISTORY_ROWS` | `main.rs` | 1800 | History rows replayed at startup (~30 min) |
| `STALE_THRESHOLD` | `main.rs` | 20 s | Age at which a snapshot is treated as stale |

---

## Repository layout

```
src/
├── main.rs          # entry point; poll loop; CLI subcommands
├── config.rs        # .env loader; web-auth resolver
├── systemd.rs       # systemd service installer / uninstaller
├── controller.rs    # IPMI OEM fan-control commands
├── db.rs            # SQLite persistence; dynamic schema; 30-day rolling retention
├── identify.rs      # online ARX/RLS thermal-model estimator
├── ipmi.rs          # /dev/ipmi0 ioctl transport; Transport trait
├── reflex.rs        # model-independent SDR-threshold safety reflex
├── regulate.rs      # PI regulator; slew limiter; deadband
├── sdr.rs           # SDR enumeration; sensor classification by type; linearization
├── sensor.rs        # Snapshot struct; dynamic temps/fans vectors
├── web.rs           # HTTP dashboard
├── dashboard.html   # embedded single-page UI
└── simulation/      # hardware-free test harness (cfg(test) only)
    ├── plant.rs     # ARX thermal plant; OLS/NNLS fitting
    ├── transport.rs # fake IPMI device backed by the plant
    ├── harness.rs   # SimLoop; run_closed_loop; result types
    ├── scenario.rs  # scenario runner; metrics; synthetic board
    ├── tests.rs     # all integration tests (29 simulation scenarios)
    └── data/        # embedded CSV fixtures
collect/             # Python data-collection tooling (not part of the Rust build)
```

---

## Porting to a different board

**PWM zones** are discovered at runtime — the controller probes the BMC at
startup and adapts automatically.

**Temperature sensors and fans** are discovered fully automatically at startup
by walking the IPMI Sensor Data Repository (SDR).  The controller reads every
Full Sensor Record, classifies each sensor by its IPMI type code
(`0x01` = temperature, `0x04` = fan), and builds the control tables at runtime.
No board-specific configuration file is needed.  The DB schema and web API
adapt to whatever sensors the SDR reports.

To port to a different board:

1. Connect the board, start the daemon.  It will enumerate all temperature and
   fan sensors from the SDR automatically.
2. Run `cargo test` — the simulation tests will fail until the plant data
   in `src/simulation/data/` is replaced with data recorded from the new
   board.

---

## Testing

The test suite runs entirely without hardware:

```sh
cargo test                        # ~196 tests, ~35 s
cargo test -- --nocapture         # show scenario metrics tables
cargo test simulation::           # simulation tests only
cargo test -- --include-ignored   # + hardware-gated tests (run as root on server)
```

The simulation harness fits a thermal plant from real hardware data
(`src/simulation/data/experiment.csv`), then runs the production PI regulator,
RLS estimator, and safety reflex in a closed loop.  Tests cover safety (sensors
below UNC post-convergence), convergence speed, fan-zone map learning, and
robustness on a synthetic board with a permuted topology that the controller
must discover from scratch.  The DB writer is also exercised via a temp-file
connection.

The release binary contains zero simulation code — verified by
`nm target/release/ipmi-fancontroller-rs | grep -i plant`.

---

## Development

```sh
cargo fmt                    # format
cargo fmt --check            # check (also runs in pre-commit hook)
cargo clippy -- -D warnings  # lint
cargo test                   # test (installs pre-commit hook on first run)
cargo build --release        # release build
```

The pre-commit hook (`cargo fmt --check && cargo clippy -- -D warnings && cargo test`)
is installed automatically by `cargo-husky` on the first `cargo test` run.

See `AGENTS.md` for coding-agent instructions (TDD workflow, module
responsibilities, what agents must not do).
