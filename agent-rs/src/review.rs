// the diff and the before/after test comparison shown for review
//! Review: the unified diff the agent builds itself (never one written by the model), and the
//! test results sorted into fixed, still failing, broken (passed before, fails now) and passing.

use crate::sandbox::{TestRun, TestStatus};
use std::path::{Path, PathBuf};

/// Before/after test comparison.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Comparison {
    /// Failed before, pass now.
    pub fixed: Vec<String>,
    /// Failed before, still fail.
    pub still_failing: Vec<String>,
    /// Passed before, fail now: regressions.
    pub broken: Vec<String>,
    /// Passed before and now.
    pub passing: Vec<String>,
    /// Tests that weren't in the first run, failing now (e.g. a module that no longer imports).
    pub new_failing: Vec<String>,
}

/// How a checked change turned out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Every test that failed before passes, and nothing broke.
    Fixed,
    /// Nothing failed before and everything still passes: the fix itself isn't checked by any test.
    NothingFailedBefore,
    /// Some failures fixed, some remain; nothing broke.
    Partial,
    /// No failing test was fixed; nothing broke.
    NotFixed,
    /// A test that passed before fails now.
    Broken,
    /// The changed file doesn't compile.
    SyntaxError(String),
    /// Not run: the reason.
    Untested(String),
}

impl Verdict {
    /// True if the change can be applied without a warning.
    pub fn is_success(&self) -> bool {
        matches!(self, Self::Fixed | Self::NothingFailedBefore)
    }

    /// One line for the user.
    pub fn describe(&self) -> String {
        match self {
            Self::Fixed => "Tests pass: every test that failed before now passes, and nothing else broke.".into(),
            Self::NothingFailedBefore => "All tests pass, but none failed before, so no test checks the fix itself. Read the diff carefully.".into(),
            Self::Partial => "Partly fixed: some tests that failed still fail.".into(),
            Self::NotFixed => "Not fixed: the failing tests still fail.".into(),
            Self::Broken => "This change breaks tests that passed before.".into(),
            Self::SyntaxError(_) => "The changed file doesn't compile.".into(),
            Self::Untested(why) => format!("UNTESTED: {why}. Nothing was run; check the change yourself."),
        }
    }
}

/// Compare a run before the change with one after it.
pub fn compare(before: &TestRun, after: &TestRun) -> Comparison {
    let mut c = Comparison::default();
    for (id, now) in &after.results {
        let was = before.results.get(id);
        let bucket = match (was, now) {
            (_, TestStatus::Skipped) => continue,
            (Some(TestStatus::Failed), TestStatus::Passed) => &mut c.fixed,
            (Some(TestStatus::Failed), TestStatus::Failed) => &mut c.still_failing,
            (Some(TestStatus::Passed), TestStatus::Failed) => &mut c.broken,
            (Some(_), TestStatus::Passed) => &mut c.passing,
            (None, TestStatus::Failed) | (Some(TestStatus::Skipped), TestStatus::Failed) => {
                &mut c.new_failing
            }
            (None, TestStatus::Passed) => &mut c.passing,
        };
        bucket.push(id.clone());
    }
    // a test that failed before and vanished (collection broke) still counts as failing
    for (id, was) in &before.results {
        if *was == TestStatus::Failed && !after.results.contains_key(id) {
            c.still_failing.push(id.clone());
        }
        if *was == TestStatus::Passed && !after.results.contains_key(id) {
            c.broken.push(id.clone());
        }
    }
    c
}

/// The verdict for a change, from the comparison (or why there isn't one).
pub fn verdict(before: Option<&TestRun>, after: &TestRun) -> Verdict {
    let Some(before) = before else {
        return Verdict::Untested("there was no test run before the change".into());
    };
    if after.no_tests {
        return Verdict::Untested("the project has no tests".into());
    }
    let c = compare(before, after);
    let failed_before = before.results.values().any(|s| *s == TestStatus::Failed);
    if !c.broken.is_empty() || (!failed_before && !c.new_failing.is_empty()) {
        Verdict::Broken
    } else if !failed_before {
        Verdict::NothingFailedBefore
    } else if c.still_failing.is_empty() && c.new_failing.is_empty() {
        Verdict::Fixed
    } else if !c.fixed.is_empty() {
        Verdict::Partial
    } else {
        Verdict::NotFixed
    }
}

/// A sortable score, to keep the best of several attempts: compiles, breaks nothing, fixes most.
pub fn score(
    before: Option<&TestRun>,
    after: Option<&TestRun>,
    syntax_ok: bool,
) -> (bool, bool, usize, usize) {
    match (before, after) {
        (Some(b), Some(a)) => {
            let c = compare(b, a);
            (
                syntax_ok,
                c.broken.is_empty(),
                c.fixed.len(),
                c.passing.len(),
            )
        }
        _ => (syntax_ok, true, 0, 0),
    }
}

/// Unified diff of one file, `a/<rel>` against `b/<rel>`, 3 lines of context.
pub fn diff(rel: &Path, old: &str, new: &str) -> String {
    let name = rel.to_string_lossy().replace('\\', "/");
    similar::TextDiff::from_lines(old, new)
        .unified_diff()
        .context_radius(3)
        .header(&format!("a/{name}"), &format!("b/{name}"))
        .to_string()
}

/// Colour a unified diff for a terminal (green additions, red removals, cyan hunk headers).
pub fn colorize(diff: &str) -> String {
    diff.lines()
        .map(|l| {
            if l.starts_with("+++") || l.starts_with("---") {
                format!("\x1b[1m{l}\x1b[0m")
            } else if l.starts_with('+') {
                format!("\x1b[32m{l}\x1b[0m")
            } else if l.starts_with('-') {
                format!("\x1b[31m{l}\x1b[0m")
            } else if l.starts_with("@@") {
                format!("\x1b[36m{l}\x1b[0m")
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The model's explanation: its reply without code blocks, trimmed and capped. Shown as unchecked.
pub fn explanation(reply: &str) -> String {
    let mut out = Vec::new();
    let mut in_fence = false;
    for line in reply.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        if line.trim_start().starts_with("Corrected code:") {
            break; // Camilla's format: the code follows
        }
        out.push(line);
    }
    let text = out.join("\n").trim().to_string();
    if text.chars().count() > 1200 {
        format!("{}...", text.chars().take(1200).collect::<String>())
    } else {
        text
    }
}

/// Everything the user sees before deciding.
#[derive(Clone, Debug)]
pub struct Review {
    pub file: PathBuf,
    pub diff: String,
    /// Functions changed or added (`add`, `_helper (new)`).
    pub changed: Vec<String>,
    pub verdict: Verdict,
    /// None if the change wasn't tested.
    pub comparison: Option<Comparison>,
    /// The model's own words, unchecked.
    pub explanation: String,
    /// Attempts made in the round that produced this change.
    pub attempts: usize,
    pub model: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn run(results: &[(&str, TestStatus)]) -> TestRun {
        TestRun {
            results: results
                .iter()
                .map(|(k, v)| (k.to_string(), *v))
                .collect::<BTreeMap<_, _>>(),
            ..Default::default()
        }
    }

    #[test]
    fn results_are_sorted_into_buckets() {
        use TestStatus::*;
        let before = run(&[("a", Failed), ("b", Failed), ("c", Passed), ("d", Passed)]);
        let after = run(&[
            ("a", Passed),
            ("b", Failed),
            ("c", Failed),
            ("d", Passed),
            ("e", Failed),
        ]);
        let c = compare(&before, &after);
        assert_eq!(
            (c.fixed, c.still_failing, c.broken, c.passing, c.new_failing),
            (
                vec!["a".to_string()],
                vec!["b".to_string()],
                vec!["c".to_string()],
                vec!["d".to_string()],
                vec!["e".to_string()]
            )
        );
        assert_eq!(verdict(Some(&before), &after), Verdict::Broken);
    }

    #[test]
    fn verdicts() {
        use TestStatus::*;
        let before = run(&[("a", Failed), ("b", Passed)]);
        assert_eq!(
            verdict(Some(&before), &run(&[("a", Passed), ("b", Passed)])),
            Verdict::Fixed
        );
        assert_eq!(
            verdict(Some(&before), &run(&[("a", Failed), ("b", Passed)])),
            Verdict::NotFixed
        );
        let all_pass = run(&[("a", Passed)]);
        assert_eq!(
            verdict(Some(&all_pass), &all_pass),
            Verdict::NothingFailedBefore
        );
        let gone = run(&[("b", Passed)]); // "a" vanished: still counts as failing
        assert_eq!(verdict(Some(&before), &gone), Verdict::NotFixed);
    }

    #[test]
    fn the_diff_is_unified() {
        let d = diff(
            Path::new("calc.py"),
            "def add(a, b):\n    return a - b\n",
            "def add(a, b):\n    return a + b\n",
        );
        assert!(d.starts_with("--- a/calc.py\n+++ b/calc.py\n@@"), "{d}");
        assert!(d.contains("-    return a - b\n+    return a + b\n"));
    }

    #[test]
    fn explanations_drop_code() {
        assert_eq!(
            explanation("It subtracts.\n```python\ndef add(): pass\n```\n"),
            "It subtracts."
        );
        assert_eq!(
            explanation("It subtracts.\n\nCorrected code:\ndef add(): pass\n"),
            "It subtracts."
        );
    }
}
