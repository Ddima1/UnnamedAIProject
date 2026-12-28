//  Commit of an accepted change on a new camilla/<task> branch
//! Git, only after the user accepts a change and says yes to committing. Commands are fixed
//! argument lists (no shell), and nothing in them comes from the model: the branch name and the
//! message are built from the user's task. The commit always goes on a new `camilla/<task>`
//! branch, never the current one, so `main` is never committed to; only the changed file is committed.
//! Git hooks and fsmonitor are switched off: they would run programs on the host.

use std::path::Path;
use std::process::Command;

fn git(root: &Path, args: &[&str]) -> Result<String, String> {
    // no hooks or fsmonitor: those run programs named by the repo's config, on the host
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args([
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
        ])
        .args(args)
        .output()
        .map_err(|e| format!("can't run git: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

/// True if `root` is inside a git work tree.
pub fn is_repo(root: &Path) -> bool {
    git(root, &["rev-parse", "--is-inside-work-tree"]).is_ok_and(|s| s == "true")
}

/// The current branch name (None when detached).
pub fn current_branch(root: &Path) -> Option<String> {
    git(root, &["symbolic-ref", "--quiet", "--short", "HEAD"]).ok()
}

/// True if the committed version of `rel` has exactly these bytes (so a commit would contain only
/// the agent's change, not edits the user hadn't committed yet).
pub fn head_matches(root: &Path, rel: &Path, bytes: &[u8]) -> bool {
    let spec = format!("HEAD:./{}", rel.to_string_lossy());
    Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["show", &spec])
        .output()
        .is_ok_and(|o| o.status.success() && o.stdout == bytes)
}

/// A branch-name-safe slug of the task's first words: lowercase letters, digits and dashes.
pub fn slug(task: &str) -> String {
    let mut s = String::new();
    for c in task.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c.to_ascii_lowercase());
        } else if !s.ends_with('-') && !s.is_empty() {
            s.push('-');
        }
        if s.len() >= 40 {
            break;
        }
    }
    let s = s.trim_matches('-').to_string();
    if s.is_empty() {
        "fix".into()
    } else {
        s
    }
}

/// Create `camilla/<slug>` (or `-2`, `-3`, ... if taken) from the current commit, switch to it,
/// and commit only `rel` there. Returns the branch name.
pub fn commit_on_branch(root: &Path, rel: &Path, task: &str) -> Result<String, String> {
    let base = format!("camilla/{}", slug(task));
    let mut branch = base.clone();
    let mut n = 2;
    while git(
        root,
        &[
            "rev-parse",
            "--verify",
            "--quiet",
            &format!("refs/heads/{branch}"),
        ],
    )
    .is_ok()
    {
        branch = format!("{base}-{n}");
        n += 1;
    }
    git(root, &["switch", "-c", &branch])?;
    let path = rel.to_string_lossy().to_string();
    let first_line: String = task.lines().next().unwrap_or("").chars().take(72).collect();
    let message = format!("camilla-agent: {first_line}");
    git(root, &["add", "--", &path])?;
    git(
        root,
        &["commit", "--no-verify", "-m", &message, "--", &path],
    )?; // hooks are off (see `git`)
    Ok(branch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugs_are_branch_safe() {
        assert_eq!(slug("Fix add() in calc.py!"), "fix-add-in-calc-py");
        assert_eq!(slug("../../etc"), "etc");
        assert_eq!(slug("???"), "fix");
        assert!(slug(&"word ".repeat(30)).len() <= 40);
    }
}
