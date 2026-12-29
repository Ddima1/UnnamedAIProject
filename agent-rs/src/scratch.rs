//! Scratch copy of a project. The agent never edits the user's files directly: it copies the
//! working tree (uncommitted changes included, `.gitignore`d files and [`paths::SKIP_DIRS`] left
//! out, symlinks skipped) into a temporary folder and edits that. The bytes of every file it edits
//! are remembered as they were at copy time, so applying can refuse a file the user changed since.

use crate::{cleanup, paths};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// A project bigger than this isn't copied (it would take long and fill the sandbox's tmpfs).
pub const MAX_PROJECT_BYTES: u64 = 200 * 1024 * 1024;

/// A temporary copy of a project. Deleted when dropped (and by [`cleanup::run`] on Ctrl+C).
pub struct Scratch {
    dir: Option<tempfile::TempDir>,
    project_root: PathBuf,
    originals: HashMap<PathBuf, Vec<u8>>, // project-relative path -> bytes at copy time
    files_copied: usize,
}

impl Scratch {
    /// Copy `project_root` (canonical) into a new temporary folder.
    pub fn create(project_root: &Path) -> Result<Self, String> {
        let dir = tempfile::Builder::new()
            .prefix("camilla-agent-")
            .tempdir()
            .map_err(|e| format!("can't create a scratch folder: {e}"))?;
        cleanup::register_scratch(dir.path());
        let mut scratch = Self {
            dir: Some(dir),
            project_root: project_root.to_path_buf(),
            originals: HashMap::new(),
            files_copied: 0,
        };
        scratch.copy_tree()?;
        Ok(scratch)
    }

    fn copy_tree(&mut self) -> Result<(), String> {
        let dest_root = self.path().to_path_buf();
        let walker = ignore::WalkBuilder::new(&self.project_root)
            .hidden(false) // keep dotfiles like .camilla.toml; .gitignore still applies
            .follow_links(false)
            .require_git(false) // honour .gitignore even outside a git repo
            .filter_entry(|e| {
                !(e.file_type().is_some_and(|t| t.is_dir())
                    && e.file_name().to_str().is_some_and(paths::is_skipped_dir))
            })
            .build();
        let mut total = 0u64;
        for entry in walker {
            let entry = entry.map_err(|e| format!("can't read the project: {e}"))?;
            let Some(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_symlink() || !kind.is_file() {
                continue; // symlinks could point outside the project
            }
            let rel = entry
                .path()
                .strip_prefix(&self.project_root)
                .map_err(|e| e.to_string())?;
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            total += size;
            if total > MAX_PROJECT_BYTES {
                return Err(format!(
                    "the project is over {} MB (without ignored files); too big to copy",
                    MAX_PROJECT_BYTES / 1024 / 1024
                ));
            }
            let dest = dest_root.join(rel);
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            std::fs::copy(entry.path(), &dest)
                .map_err(|e| format!("can't copy {}: {e}", rel.display()))?;
            self.files_copied += 1;
        }
        Ok(())
    }

    /// The scratch folder.
    pub fn path(&self) -> &Path {
        self.dir
            .as_ref()
            .map(|d| d.path())
            .unwrap_or_else(|| Path::new(""))
    }

    /// The project this is a copy of.
    pub fn project_root(&self) -> &Path {
        &self.project_root
    }

    /// How many files were copied.
    pub fn files_copied(&self) -> usize {
        self.files_copied
    }

    /// Read a project-relative file from the scratch copy.
    pub fn read(&self, rel: &Path) -> Result<String, String> {
        let p =
            paths::resolve_inside(&self.path().canonicalize().map_err(|e| e.to_string())?, rel)?;
        std::fs::read_to_string(&p).map_err(|e| format!("can't read {}: {e}", rel.display()))
    }

    /// Overwrite a file in the scratch copy, remembering its copy-time bytes the first time.
    pub fn write(&mut self, rel: &Path, content: &str) -> Result<(), String> {
        let root = self.path().canonicalize().map_err(|e| e.to_string())?;
        let p = paths::resolve_inside(&root, rel)?;
        if !self.originals.contains_key(rel) {
            let before = std::fs::read(&p).unwrap_or_default();
            self.originals.insert(rel.to_path_buf(), before);
        }
        std::fs::write(&p, content).map_err(|e| format!("can't write {}: {e}", rel.display()))
    }

    /// Put an edited file back the way it was at copy time.
    pub fn restore(&mut self, rel: &Path) -> Result<(), String> {
        if let Some(bytes) = self.originals.get(rel) {
            let root = self.path().canonicalize().map_err(|e| e.to_string())?;
            std::fs::write(paths::resolve_inside(&root, rel)?, bytes).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// The bytes an edited file had when the copy was made (None if it was never edited).
    pub fn original(&self, rel: &Path) -> Option<&[u8]> {
        self.originals.get(rel).map(Vec::as_slice)
    }

    /// Write the scratch version of `rel` over the user's file, but only if the user's file still
    /// has the bytes it had at copy time. The write is atomic (temp file + rename), keeping the
    /// file's permissions, so an interruption leaves the old or the new file, never half of one.
    pub fn apply(&self, rel: &Path) -> Result<(), String> {
        let original = self
            .originals
            .get(rel)
            .ok_or_else(|| format!("{} wasn't edited", rel.display()))?;
        let target = paths::resolve_inside(&self.project_root, rel)?;
        let current = std::fs::read(&target)
            .map_err(|e| format!("can't read your {}: {e}", rel.display()))?;
        if &current != original {
            return Err(format!(
                "{} changed since I made my copy, so I didn't overwrite it. Your version is untouched; \
                 run the task again to work from it.",
                rel.display()
            ));
        }
        let new = std::fs::read(self.path().join(rel)).map_err(|e| e.to_string())?;
        let parent = target.parent().ok_or("no parent folder")?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)
            .map_err(|e| format!("can't write next to {}: {e}", rel.display()))?;
        std::io::Write::write_all(&mut tmp, &new).map_err(|e| e.to_string())?;
        if let Ok(meta) = std::fs::metadata(&target) {
            let _ = std::fs::set_permissions(tmp.path(), meta.permissions());
        }
        tmp.persist(&target)
            .map_err(|e| format!("can't replace {}: {e}", rel.display()))?;
        Ok(())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Some(dir) = self.dir.take() {
            cleanup::unregister_scratch(dir.path());
            let _ = dir.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("calc.py"),
            "def add(a, b):\n    return a - b\n",
        )
        .unwrap();
        std::fs::create_dir(d.path().join("venv")).unwrap();
        std::fs::write(d.path().join("venv").join("big.py"), "x").unwrap();
        std::fs::write(d.path().join(".gitignore"), "ignored.txt\n").unwrap();
        std::fs::write(d.path().join("ignored.txt"), "x").unwrap();
        d
    }

    #[test]
    fn copies_the_working_tree_without_skipped_or_ignored_files() {
        let p = project();
        let root = p.path().canonicalize().unwrap();
        let s = Scratch::create(&root).unwrap();
        assert!(s.path().join("calc.py").exists());
        assert!(!s.path().join("venv").exists());
        assert!(!s.path().join("ignored.txt").exists());
        let dir = s.path().to_path_buf();
        drop(s);
        assert!(!dir.exists(), "scratch folder deleted on drop");
    }

    #[test]
    fn apply_refuses_a_file_changed_since_the_copy() {
        let p = project();
        let root = p.path().canonicalize().unwrap();
        let mut s = Scratch::create(&root).unwrap();
        s.write(Path::new("calc.py"), "def add(a, b):\n    return a + b\n")
            .unwrap();
        std::fs::write(root.join("calc.py"), "# the user edited this meanwhile\n").unwrap();
        let err = s.apply(Path::new("calc.py")).unwrap_err();
        assert!(err.contains("changed since"), "{err}");
        assert_eq!(
            std::fs::read_to_string(root.join("calc.py")).unwrap(),
            "# the user edited this meanwhile\n"
        );
    }

    #[test]
    fn apply_writes_the_scratch_version() {
        let p = project();
        let root = p.path().canonicalize().unwrap();
        let mut s = Scratch::create(&root).unwrap();
        s.write(Path::new("calc.py"), "def add(a, b):\n    return a + b\n")
            .unwrap();
        s.apply(Path::new("calc.py")).unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("calc.py")).unwrap(),
            "def add(a, b):\n    return a + b\n"
        );
    }
}
