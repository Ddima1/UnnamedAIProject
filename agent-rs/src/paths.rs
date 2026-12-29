// keeps every read and write inside the project, and spots likely secrets
//! Path rules: the agent only reads and writes inside the project folder (after resolving
//! symlinks and `..`), skips folders that are never source (virtualenvs, caches, `.git`), and
//! never sends likely secrets (`.env`, private keys, credential files) to the model.
//!
//! Credit for the idea: my overly-paranoid Dad.

use std::path::{Component, Path, PathBuf};

/// Folders never copied, searched or edited: version control, virtualenvs, caches, build output.
pub const SKIP_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    "venv",
    ".venv",
    "env",
    ".env",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    "target",
    "dist",
    "build",
    ".idea",
    ".vscode",
    ".eggs",
];

/// True if a folder name is one of [`SKIP_DIRS`] (or a `*.egg-info` folder).
pub fn is_skipped_dir(name: &str) -> bool {
    SKIP_DIRS.contains(&name) || name.ends_with(".egg-info")
}

/// True for files that likely hold secrets: they are never sent to the model.
pub fn is_secret(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower == ".env"
        || lower.starts_with(".env.")
        || lower.ends_with(".env")
        || lower.starts_with("id_rsa")
        || lower.starts_with("id_dsa")
        || lower.starts_with("id_ecdsa")
        || lower.starts_with("id_ed25519")
        || [".pem", ".key", ".p12", ".pfx", ".keystore", ".jks", ".kdbx"]
            .iter()
            .any(|ext| lower.ends_with(ext))
        || [
            ".netrc",
            ".pypirc",
            ".npmrc",
            "credentials",
            "credentials.json",
            "secrets.json",
            "secrets.toml",
            "secrets.yaml",
            "secrets.yml",
            ".git-credentials",
        ]
        .contains(&lower.as_str())
}

/// A project-relative path the agent may use: relative, no `..`, no root or drive prefix.
pub fn is_safe_relative(rel: &Path) -> bool {
    !rel.as_os_str().is_empty() && rel.components().all(|c| matches!(c, Component::Normal(_)))
}

/// Resolve `rel` inside `root` and make sure the result (symlinks resolved) is still inside it.
/// `root` must already be canonical. The file itself may not exist yet (its parent must).
pub fn resolve_inside(root: &Path, rel: &Path) -> Result<PathBuf, String> {
    if !is_safe_relative(rel) {
        return Err(format!(
            "{} is not a plain path inside the project",
            rel.display()
        ));
    }
    let joined = root.join(rel);
    let resolved = match joined.canonicalize() {
        Ok(p) => p,
        Err(_) => {
            // not there yet: resolve the parent, then add the file name
            let parent = joined
                .parent()
                .ok_or("no parent folder")?
                .canonicalize()
                .map_err(|e| e.to_string())?;
            parent.join(joined.file_name().ok_or("no file name")?)
        }
    };
    if resolved.starts_with(root) {
        Ok(resolved)
    } else {
        Err(format!("{} resolves outside the project", rel.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secrets_are_recognised() {
        for name in [
            ".env",
            ".env.local",
            "prod.env",
            "id_rsa",
            "id_ed25519.pub",
            "server.pem",
            "x.key",
            ".netrc",
            "credentials.json",
        ] {
            assert!(is_secret(Path::new(name)), "{name}");
        }
        for name in ["calc.py", "environment.py", "keys.py", "README.md"] {
            assert!(!is_secret(Path::new(name)), "{name}");
        }
    }

    #[test]
    fn only_plain_relative_paths_are_safe() {
        assert!(is_safe_relative(Path::new("pkg/calc.py")));
        assert!(!is_safe_relative(Path::new("../etc/passwd")));
        assert!(!is_safe_relative(Path::new("/etc/passwd")));
        assert!(!is_safe_relative(Path::new("pkg/../../x")));
        assert!(!is_safe_relative(Path::new("")));
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_out_of_the_project_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("proj");
        std::fs::create_dir(&root).unwrap();
        std::fs::write(dir.path().join("outside.py"), "x = 1\n").unwrap();
        std::os::unix::fs::symlink(dir.path().join("outside.py"), root.join("link.py")).unwrap();
        std::fs::write(root.join("inside.py"), "y = 2\n").unwrap();
        let root = root.canonicalize().unwrap();
        assert!(resolve_inside(&root, Path::new("inside.py")).is_ok());
        assert!(resolve_inside(&root, Path::new("new_file.py")).is_ok());
        assert!(resolve_inside(&root, Path::new("link.py"))
            .unwrap_err()
            .contains("outside"));
    }
}
