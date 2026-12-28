//! Context selection. The file is chosen from what the task names (a file, a function) and where
//! the failing tests' tracebacks point; test files are never chosen (tests are the user's, and
//! the yardstick), and likely secrets are never read.
//!
//! The model sees the whole file if it fits comfortably in the prompt budget; otherwise only the
//! target functions in full plus the other functions' `def` lines. If even that doesn't fit, the
//! task is "too big" and the user is asked to narrow it, rather than the code being cut off.

use crate::paths;
use crate::python::{self, FuncDef};
use crate::sandbox::{TestRun, TestStatus};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// What the model is shown for one task.
#[derive(Clone, Debug)]
pub struct Context {
    /// The source file being fixed, relative to the project.
    pub file: PathBuf,
    /// The code shown to the model (the whole file, or targets plus signatures).
    pub code: String,
    /// True if `code` is the whole file.
    pub whole_file: bool,
    /// The functions the task is about (`name` or `Class.name`), in file order; may be empty.
    pub targets: Vec<String>,
    /// Source of the failing tests, for reference (read-only for the model); may be empty.
    pub tests: String,
    /// The failing tests' output before any change, trimmed; empty if nothing failed.
    pub failure: String,
}

/// Rough token count: about 3 characters per token for code (errs on the side of "too big").
pub fn estimate_tokens(s: &str) -> usize {
    s.len() / 3 + 1
}

/// Lines of failure output kept for the model.
pub const FAILURE_LINES: usize = 40;

fn is_test_file(rel: &Path) -> bool {
    let name = rel.file_name().and_then(|n| n.to_str()).unwrap_or("");
    name.starts_with("test_")
        || name.ends_with("_test.py")
        || name == "conftest.py"
        || rel
            .components()
            .any(|c| matches!(c.as_os_str().to_str(), Some("tests" | "test")))
}

/// Every `.py` file in the project (relative paths), skipping [`paths::SKIP_DIRS`], ignored files and secrets.
pub fn python_files(root: &Path) -> Vec<PathBuf> {
    let walker = ignore::WalkBuilder::new(root)
        .hidden(false)
        .follow_links(false)
        .require_git(false)
        .filter_entry(|e| {
            !(e.file_type().is_some_and(|t| t.is_dir())
                && e.file_name().to_str().is_some_and(paths::is_skipped_dir))
        })
        .build();
    let mut out: Vec<PathBuf> = walker
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
        .filter(|e| e.path().extension().is_some_and(|x| x == "py"))
        .filter(|e| !paths::is_secret(e.path()))
        .filter_map(|e| e.path().strip_prefix(root).ok().map(Path::to_path_buf))
        .collect();
    out.sort();
    out
}

/// Words in the task that could name a file or function (`calc.py`, `add`, `Stack.top`, `add()`).
fn task_words(task: &str) -> Vec<String> {
    task.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.' || c == '/'))
        .map(|w| w.trim_matches('.').to_string())
        .filter(|w| !w.is_empty())
        .collect()
}

/// (file, function) frames from tracebacks: pytest's `calc.py:5: in add` and Python's
/// `File "calc.py", line 5, in add`.
pub fn traceback_frames(output: &str) -> Vec<(PathBuf, String)> {
    let mut frames = Vec::new();
    for line in output.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("File \"") {
            // File "pkg/calc.py", line 5, in add
            if let Some((path, tail)) = rest.split_once('"') {
                if let Some(func) = tail.rsplit_once(", in ").map(|(_, f)| f.trim()) {
                    frames.push((
                        PathBuf::from(path.trim_start_matches("./")),
                        func.to_string(),
                    ));
                }
            }
        } else if let Some(idx) = line.find(".py:") {
            // pkg/calc.py:5: in add
            let path = &line[..idx + 3];
            let tail = &line[idx + 4..];
            let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
            if digits.is_empty() || path.contains(' ') {
                continue;
            }
            if let Some(func) = tail[digits.len()..].strip_prefix(": in ") {
                frames.push((
                    PathBuf::from(path.trim_start_matches("./")),
                    func.trim().to_string(),
                ));
            }
        }
    }
    frames
}

/// The failure part of a test run's output (pytest's FAILURES/ERRORS sections), last `max_lines` lines.
pub fn trim_failure(output: &str, max_lines: usize) -> String {
    let start = ["= FAILURES =", "= ERRORS =", "FAILURES", "ERRORS"]
        .iter()
        .find_map(|m| output.find(m))
        .unwrap_or(0);
    let start = output[..start].rfind('\n').map(|i| i + 1).unwrap_or(0); // from the start of that line
    let end = output
        .rfind("short test summary info")
        .map(|i| output[..i].rfind('\n').unwrap_or(i))
        .unwrap_or(output.len());
    let section = if start < end {
        &output[start..end]
    } else {
        output
    };
    let lines: Vec<&str> = section.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut kept = lines[lines.len().saturating_sub(max_lines)..].join("\n");
    if lines.len() > max_lines {
        kept = format!(
            "[... {} earlier lines cut ...]\n{kept}",
            lines.len() - max_lines
        );
    }
    kept
}

fn short(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

/// The header of a definition: its decorators and `def` line(s), up to the line ending in `:`.
fn header(src: &str, f: &FuncDef) -> String {
    let text = &src[f.start..f.end];
    let mut out = Vec::new();
    for line in text.lines() {
        out.push(line);
        let t = line.trim();
        if !t.starts_with('@') && t.ends_with(':') {
            break; // the end of the (possibly multi-line) def line
        }
    }
    let body = out.join("\n");
    format!("{}{body} ...", f.indent)
}

/// The code shown for `src`: the whole file if it fits in 60% of the budget (the rest is for the
/// task, tests, errors and instructions), else the `targets` in full plus the other functions'
/// `def` lines. Returns `(code, whole_file)`, or an error if even that is too big.
pub fn view(
    file: &Path,
    src: &str,
    targets: &[String],
    budget_tokens: usize,
) -> Result<(String, bool), String> {
    let code_budget = budget_tokens * 6 / 10;
    if estimate_tokens(src) <= code_budget {
        return Ok((src.to_string(), true));
    }
    if targets.is_empty() {
        return Err(format!(
            "{} is too big to show the model whole. Name the function to fix.",
            file.display()
        ));
    }
    let mut parts = vec![format!(
        "# {} (only the functions to fix are shown in full)",
        file.display()
    )];
    for f in python::functions(src) {
        parts.push(if targets.contains(&f.name) {
            format!("{}{}", f.indent, &src[f.start..f.end])
        } else {
            header(src, &f)
        });
    }
    let code = parts.join("\n\n");
    if estimate_tokens(&code) > code_budget {
        return Err(format!(
            "The functions to fix in {} are too big for the model's context ({} tokens of about {code_budget}). \
             Split the task into smaller pieces.",
            file.display(),
            estimate_tokens(&code)
        ));
    }
    Ok((code, false))
}

/// Choose the file and build the [`Context`] for a task. `root` is the scratch copy.
pub fn gather(
    root: &Path,
    task: &str,
    baseline: Option<&TestRun>,
    budget_tokens: usize,
) -> Result<Context, String> {
    let files = python_files(root);
    let sources: Vec<&PathBuf> = files.iter().filter(|f| !is_test_file(f)).collect();
    if sources.is_empty() {
        return Err("I found no Python source files (outside tests) in this project.".into());
    }
    let words = task_words(task);
    let failing: Vec<&str> = baseline
        .map(|b| b.with_status(TestStatus::Failed))
        .unwrap_or_default();
    let frames = baseline
        .filter(|_| !failing.is_empty())
        .map(|b| traceback_frames(&b.output))
        .unwrap_or_default();

    // score each source file: named in the task, functions named in the task, traceback frames in it
    let mut parsed: BTreeMap<&PathBuf, (String, Vec<FuncDef>)> = BTreeMap::new();
    let mut scores: Vec<(i32, &PathBuf)> = Vec::new();
    for rel in &sources {
        let Ok(src) = std::fs::read_to_string(root.join(rel)) else {
            continue;
        };
        let funcs = python::functions(&src);
        let rel_str = rel.to_string_lossy();
        let name = rel.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let stem = rel.file_stem().and_then(|n| n.to_str()).unwrap_or("");
        let mut score = 0;
        if words.iter().any(|w| w == &*rel_str || w == name) {
            score += 5;
        } else if words.iter().any(|w| w == stem) {
            score += 2; // "the calc module"
        }
        for f in &funcs {
            if words.iter().any(|w| w == &f.name || w == short(&f.name)) {
                score += 3;
            }
        }
        score += 2 * frames.iter().filter(|(p, _)| p == *rel).count() as i32;
        scores.push((score, rel));
        parsed.insert(rel, (src, funcs));
    }
    scores.sort_by_key(|s| std::cmp::Reverse(s.0));
    let file: PathBuf = match scores.as_slice() {
        [] => return Err("I couldn't read any Python source file.".into()),
        [(_, only)] => (*only).clone(),
        [(s0, f0), (s1, _), ..] if *s0 > 0 && s0 > s1 => (*f0).clone(),
        [(s0, _), ..] if *s0 > 0 => {
            let tied: Vec<String> = scores.iter().filter(|(s, _)| s == s0).map(|(_, f)| f.display().to_string()).collect();
            return Err(format!("The task could be about {}. Name the file in the task (for example \"fix add in calc.py\").", tied.join(" or ")));
        }
        _ => return Err("I can't tell which file the task is about. Name the file or function (for example \"fix add in calc.py\").".into()),
    };
    let (src, funcs) = parsed.remove(&file).ok_or("file vanished")?;

    // the target functions: named in the task, or on the failing tests' tracebacks
    let mut targets: Vec<String> = funcs
        .iter()
        .filter(|f| {
            words.iter().any(|w| w == &f.name || w == short(&f.name))
                || frames
                    .iter()
                    .any(|(p, func)| *p == file && func == short(&f.name))
        })
        .map(|f| f.name.clone())
        .collect();
    targets.dedup();

    let (code, whole_file) = view(&file, &src, &targets, budget_tokens)?;

    // failing tests' source (reference only), as much as fits
    let mut tests = String::new();
    let test_budget = budget_tokens * 2 / 10;
    for id in &failing {
        let mut parts = id.split("::");
        let (Some(path), Some(func)) = (parts.next(), parts.last()) else {
            continue;
        };
        let func = func.split('[').next().unwrap_or(func); // parametrized: test_x[1-2]
        let rel = Path::new(path);
        if !paths::is_safe_relative(rel) || paths::is_secret(rel) {
            continue;
        }
        let Ok(tsrc) = std::fs::read_to_string(root.join(rel)) else {
            continue;
        };
        if let Some(t) = python::functions(&tsrc)
            .into_iter()
            .find(|t| short(&t.name) == func)
        {
            let piece = format!("# {path}\n{}\n", &tsrc[t.start..t.end]);
            if estimate_tokens(&tests) + estimate_tokens(&piece) > test_budget {
                break;
            }
            if !tests.contains(&piece) {
                tests.push_str(&piece);
                tests.push('\n');
            }
        }
    }
    let failure = match baseline {
        Some(b) if !failing.is_empty() => trim_failure(&b.output, FAILURE_LINES),
        _ => String::new(),
    };
    Ok(Context {
        file,
        code,
        whole_file,
        targets,
        tests: tests.trim_end().to_string(),
        failure,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(files: &[(&str, &str)]) -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        for (name, body) in files {
            let p = d.path().join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, body).unwrap();
        }
        d
    }

    #[test]
    fn tracebacks_are_parsed() {
        let out = "calc.py:5: in add\n    return a - b\n  File \"pkg/util.py\", line 3, in helper\ntest_calc.py:8: AssertionError\n";
        assert_eq!(
            traceback_frames(out),
            [
                (PathBuf::from("calc.py"), "add".to_string()),
                (PathBuf::from("pkg/util.py"), "helper".to_string())
            ]
        );
    }

    #[test]
    fn a_single_source_file_is_picked_and_tests_are_never_picked() {
        let d = project(&[
            ("calc.py", "def add(a, b):\n    return a - b\n"),
            (
                "test_calc.py",
                "def test_add():\n    assert add(1, 2) == 3\n",
            ),
        ]);
        let c = gather(d.path(), "fix it", None, 3000).unwrap();
        assert_eq!(c.file, PathBuf::from("calc.py"));
        assert!(c.whole_file);
    }

    #[test]
    fn the_named_function_decides_the_file() {
        let d = project(&[
            ("a.py", "def add(a, b):\n    return a - b\n"),
            ("b.py", "def mul(a, b):\n    return a + b\n"),
        ]);
        let c = gather(d.path(), "mul() adds instead of multiplying", None, 3000).unwrap();
        assert_eq!(c.file, PathBuf::from("b.py"));
        assert_eq!(c.targets, ["mul"]);
        let err = gather(d.path(), "something is off", None, 3000).unwrap_err();
        assert!(err.contains("Name the file"), "{err}");
    }

    #[test]
    fn secrets_are_never_read() {
        let d = project(&[
            ("calc.py", "def add(a, b):\n    return a - b\n"),
            (".env", "TOKEN=x\n"),
        ]);
        assert_eq!(python_files(d.path()), [PathBuf::from("calc.py")]);
    }

    #[test]
    fn big_files_show_targets_and_signatures_or_are_refused() {
        let filler: String = (0..200)
            .map(|i| format!("def f{i}(x):\n    return x + {i}\n\n"))
            .collect();
        let src = format!("{filler}def add(a, b):\n    return a - b\n");
        let d = project(&[("calc.py", &src)]);
        let c = gather(d.path(), "fix add", None, 3000).unwrap();
        assert!(!c.whole_file);
        assert!(c.code.contains("def add(a, b):\n    return a - b"));
        assert!(c.code.contains("def f7(x): ..."));
        assert!(!c.code.contains("return x + 7"));
        assert!(gather(d.path(), "fix it", None, 3000)
            .unwrap_err()
            .contains("too big"));
    }

    #[test]
    fn failure_output_is_trimmed_to_the_failures_section() {
        let out = "collected 2 items\n=== FAILURES ===\nE assert 4 == 2\n=== short test summary info ===\nFAILED x\n";
        assert_eq!(trim_failure(out, 40), "=== FAILURES ===\nE assert 4 == 2");
    }
}
