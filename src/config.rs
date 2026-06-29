//! Runtime configuration: `.env` file loader and web-auth resolver.

use std::collections::HashMap;

/// Load `KEY=VALUE` pairs from a `.env` file in the current working directory.
///
/// Lines starting with `#` and blank lines are ignored.  Values may be
/// optionally quoted with `"` or `'`; the quotes are stripped.  Missing file
/// is silently treated as an empty config.
pub fn load_dotenv() -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Ok(contents) = std::fs::read_to_string(".env") else {
        return map;
    };
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((key, val)) = line.split_once('=') {
            let key = key.trim().to_owned();
            let val = val.trim();
            let val = val
                .strip_prefix('"')
                .and_then(|v| v.strip_suffix('"'))
                .or_else(|| val.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')))
                .unwrap_or(val)
                .to_owned();
            map.insert(key, val);
        }
    }
    map
}

/// Resolve HTTP Basic Auth credentials from the environment map.
///
/// Returns `Some(Auth)` when both `WEB_USER` and `WEB_PASSWORD` are non-empty,
/// otherwise warns and returns `None` (dashboard open to all).
pub fn resolve_auth(env: &HashMap<String, String>) -> Option<crate::web::Auth> {
    match (env.get("WEB_USER"), env.get("WEB_PASSWORD")) {
        (Some(u), Some(p)) if !u.is_empty() && !p.is_empty() => {
            eprintln!("Basic auth enabled for user '{u}'");
            Some(crate::web::Auth::new(u, p))
        }
        _ => {
            eprintln!("WARNING: No WEB_USER/WEB_PASSWORD in .env — dashboard is open to anyone");
            None
        }
    }
}
