//! Systemd service installer / uninstaller.
//!
//! Invoked via the `install` / `uninstall` CLI subcommands.  Has no
//! relationship to the fan-control logic; it lives here so the binary is
//! self-contained and can register itself as a service without an external
//! Makefile or package manager.

const SERVICE_NAME: &str = "ipmi-fancontroller";
const INSTALL_BIN: &str = "/usr/local/sbin/ipmi-fancontroller";
const SERVICE_FILE: &str = "/etc/systemd/system/ipmi-fancontroller.service";
const SERVICE_WORKDIR: &str = "/var/lib/ipmi-fancontroller";

const UNIT_CONTENTS: &str = "\
[Unit]
Description=IPMI Fan Controller
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/var/lib/ipmi-fancontroller
ExecStart=/usr/local/sbin/ipmi-fancontroller
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
";

pub fn cmd_install() -> Result<(), Box<dyn std::error::Error>> {
    let self_path = std::env::current_exe()?;
    std::fs::create_dir_all(SERVICE_WORKDIR)?;
    eprintln!("Created {SERVICE_WORKDIR}");
    std::fs::copy(&self_path, INSTALL_BIN)?;
    eprintln!("Installed binary → {INSTALL_BIN}");
    std::fs::write(SERVICE_FILE, UNIT_CONTENTS)?;
    eprintln!("Wrote unit → {SERVICE_FILE}");
    for argv in &[
        vec!["systemctl", "daemon-reload"],
        vec!["systemctl", "enable", SERVICE_NAME],
    ] {
        let status = std::process::Command::new(argv[0])
            .args(&argv[1..])
            .status()?;
        if !status.success() {
            return Err(format!("`{}` failed", argv.join(" ")).into());
        }
    }
    eprintln!("\nInstalled and enabled.  Start with:");
    eprintln!("  systemctl start {SERVICE_NAME}");
    eprintln!("\nPlace credentials in {SERVICE_WORKDIR}/.env:");
    eprintln!("  WEB_USER=admin");
    eprintln!("  WEB_PASSWORD=changeme");
    Ok(())
}

pub fn cmd_uninstall() -> Result<(), Box<dyn std::error::Error>> {
    for argv in &[
        vec!["systemctl", "disable", "--now", SERVICE_NAME],
        vec!["systemctl", "daemon-reload"],
    ] {
        let _ = std::process::Command::new(argv[0])
            .args(&argv[1..])
            .status();
    }
    for path in &[SERVICE_FILE, INSTALL_BIN] {
        if std::path::Path::new(path).exists() {
            std::fs::remove_file(path)?;
            eprintln!("Removed {path}");
        }
    }
    eprintln!("Uninstalled.  Data in {SERVICE_WORKDIR} was left in place.");
    Ok(())
}
