//! Cleanup registry. Scratch folders delete themselves when dropped, but Ctrl+C ends the process
//! without running destructors, so every scratch folder and the session's container name prefix
//! are recorded here, and [`run`] removes them from the signal handler.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};

struct Registry {
    scratch_dirs: Vec<PathBuf>,
    container_prefixes: Vec<String>,
}

fn registry() -> &'static Mutex<Registry> {
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        Mutex::new(Registry {
            scratch_dirs: Vec::new(),
            container_prefixes: Vec::new(),
        })
    })
}

/// Remember scratch folder so Ctrl+C can delete it
pub fn register_scratch(dir: &Path) {
    if let Ok(mut r) = registry().lock() {
        r.scratch_dirs.push(dir.to_path_buf());
    }
}

/// Forget scratch folder (it was deleted normally)
pub fn unregister_scratch(dir: &Path) {
    if let Ok(mut r) = registry().lock() {
        r.scratch_dirs.retain(|d| d != dir);
    }
}

/// Remember a container name prefix (one per sandbox) so Ctrl+C can kill its containers.
pub fn register_container_prefix(prefix: &str) {
    if let Ok(mut r) = registry().lock() {
        r.container_prefixes.push(prefix.to_string());
    }
}

/// Kill every running container whose name starts with `prefix`
pub fn kill_containers(prefix: &str) {
    let Ok(out) = Command::new("docker")
        .args(["ps", "-q", "--filter", &format!("name=^{prefix}")])
        .stderr(Stdio::null())
        .output()
    else {
        return; // no docker: nothing can be running
    };
    let ids: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .map(str::to_string)
        .collect();
    if !ids.is_empty() {
        let _ = Command::new("docker")
            .arg("kill")
            .args(&ids)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// Kill the session's containers and delete every registered scratch folder. Returns what it removed,
/// as (containers prefixes, scratch folders), for the exit message and tests.
pub fn run() -> (usize, usize) {
    let (dirs, prefixes) = match registry().lock() {
        Ok(mut r) => (
            std::mem::take(&mut r.scratch_dirs),
            r.container_prefixes.clone(),
        ),
        Err(_) => return (0, 0),
    };
    for prefix in &prefixes {
        kill_containers(prefix);
    }
    let mut removed = 0;
    for dir in &dirs {
        if std::fs::remove_dir_all(dir).is_ok() {
            removed += 1;
        }
    }
    (prefixes.len(), removed)
}
