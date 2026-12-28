//! Each test copies `tests/fixtures/sample_project` to a temporary folder and runs one task
//! through [`Agent::run_task`]. The fake sandbox "runs the tests" by reading `calc.py`: `test_add`
//! passes once `add` returns `a + b`, and `test_mul` passes while `mul` still returns `a * b`.

use camilla_agent::cancel::Cancel;
use camilla_agent::config::Config;
use camilla_agent::fake::{FakeModel, FakeSandbox};
use camilla_agent::python;
use camilla_agent::review::{Review, Verdict};
use camilla_agent::sandbox::{CheckOutcome, TestRun, TestStatus};
use camilla_agent::session::{Agent, Decision, Frontend, Outcome};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const FIX: &str =
    "add subtracted instead of adding.\n```python\ndef add(a, b):\n    return a + b\n```\n";
const FIX_WITH_DOC: &str =
    "```python\ndef add(a, b):\n    \"\"\"Return a + b.\"\"\"\n    return a + b\n```\n";
const NO_FIX: &str = "```python\ndef add(a, b):\n    return a - b + 0\n```\n";
const BREAKS_MUL: &str =
    "```python\ndef add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return a + b\n```\n";
const SNIPPET: &str = "Change line 5 to `return a + b`.";

/// A copy of the fixture project in a temporary folder.
fn project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sample_project");
    for name in ["calc.py", "test_calc.py"] {
        std::fs::copy(src.join(name), dir.path().join(name)).unwrap();
    }
    dir
}

/// Judge `calc.py` like pytest would, without running it.
fn judge(dir: &Path, _changed: &[PathBuf]) -> CheckOutcome {
    let src = std::fs::read_to_string(dir.join("calc.py")).unwrap();
    if let Some(at) = python::syntax_error(&src) {
        return CheckOutcome {
            syntax_error: Some(format!("SyntaxError at {at}")),
            tests: None,
        };
    }
    let status = |ok: bool| {
        if ok {
            TestStatus::Passed
        } else {
            TestStatus::Failed
        }
    };
    let add_ok = src.contains("return a + b\n\n\ndef mul")
        || src.contains("return a + b\n") && !src.contains("def mul(a, b):\n    return a + b");
    let mul_ok = src.contains("def mul(a, b):\n    return a * b");
    let mut results = BTreeMap::new();
    results.insert("test_calc.py::test_add".to_string(), status(add_ok));
    results.insert("test_calc.py::test_mul".to_string(), status(mul_ok));
    let mut output = String::from("=== FAILURES ===\n");
    if !add_ok {
        output.push_str("E       assert -1 == 5\ntest_calc.py:6: AssertionError\n");
    }
    if !mul_ok {
        output.push_str("E       assert 5 == 6\ntest_calc.py:10: AssertionError\n");
    }
    let code = if add_ok && mul_ok { 0 } else { 1 };
    CheckOutcome {
        syntax_error: None,
        tests: Some(TestRun {
            results,
            output,
            exit_code: Some(code),
            timed_out: false,
            no_tests: false,
        }),
    }
}

/// A front end that answers from a script and records what it was shown.
#[derive(Default)]
struct ScriptedUi {
    decisions: VecDeque<Decision>,
    confirms: VecDeque<bool>,
    reviews: Vec<Review>,
    questions: Vec<String>,
    messages: Vec<String>,
    cancel_on: Option<(String, Arc<Cancel>)>, // cancel when a message contains this text
}

impl Frontend for ScriptedUi {
    fn info(&mut self, msg: &str) {
        self.messages.push(msg.to_string());
        if let Some((needle, cancel)) = &self.cancel_on {
            if msg.contains(needle.as_str()) {
                cancel.cancel();
            }
        }
    }
    fn review(&mut self, review: &Review) -> Decision {
        self.reviews.push(review.clone());
        self.decisions.pop_front().unwrap_or(Decision::Reject)
    }
    fn confirm(&mut self, question: &str) -> bool {
        self.questions.push(question.to_string());
        self.confirms.pop_front().unwrap_or(false)
    }
}

fn ui(decisions: Vec<Decision>, confirms: Vec<bool>) -> ScriptedUi {
    ScriptedUi {
        decisions: decisions.into(),
        confirms: confirms.into(),
        ..Default::default()
    }
}

#[test]
fn accept_writes_the_tested_fix() {
    let p = project();
    let cfg = Config::default();
    let model = FakeModel::new([FIX]);
    let sandbox = FakeSandbox::new(judge);
    let agent = Agent::new(&cfg, p.path(), &model, &sandbox, Cancel::new()).unwrap();
    let mut ui = ui(vec![Decision::Accept], vec![]);
    let outcome = agent.run_task("add() in calc.py returns the wrong sum", &mut ui);
    assert_eq!(
        outcome,
        Outcome::Applied {
            file: PathBuf::from("calc.py"),
            branch: None
        }
    );
    let calc = std::fs::read_to_string(p.path().join("calc.py")).unwrap();
    assert!(
        calc.contains("def add(a, b):\n    return a + b\n"),
        "{calc}"
    );
    let r = &ui.reviews[0];
    assert_eq!(r.verdict, Verdict::Fixed);
    assert_eq!(
        r.comparison.as_ref().unwrap().fixed,
        ["test_calc.py::test_add"]
    );
    assert!(
        r.diff.contains("-    return a - b\n+    return a + b\n"),
        "{}",
        r.diff
    );
    assert_eq!(r.explanation, "add subtracted instead of adding.");
    assert_eq!(*sandbox.runs.lock().unwrap(), 2, "baseline + one attempt");
    // Camilla's raw format, with the failing output in the question
    let req = &model.requests.lock().unwrap()[0];
    assert!(
        req.prompt.starts_with("### Code:\n# 🟢 new file"),
        "{}",
        req.prompt
    );
    assert!(req.prompt.contains("assert -1 == 5"));
}

#[test]
fn reject_leaves_the_project_byte_for_byte() {
    let p = project();
    let before: Vec<Vec<u8>> = ["calc.py", "test_calc.py"]
        .iter()
        .map(|f| std::fs::read(p.path().join(f)).unwrap())
        .collect();
    let cfg = Config::default();
    let model = FakeModel::new([FIX]);
    let sandbox = FakeSandbox::new(judge);
    let agent = Agent::new(&cfg, p.path(), &model, &sandbox, Cancel::new()).unwrap();
    let outcome = agent.run_task("fix add", &mut ui(vec![Decision::Reject], vec![]));
    assert_eq!(outcome, Outcome::Rejected);
    let after: Vec<Vec<u8>> = ["calc.py", "test_calc.py"]
        .iter()
        .map(|f| std::fs::read(p.path().join(f)).unwrap())
        .collect();
    assert_eq!(before, after);
    let mut names: Vec<String> = std::fs::read_dir(p.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(
        names,
        ["calc.py", "test_calc.py"],
        "nothing added to the project (no caches, no temp files)"
    );
}

#[test]
fn failed_attempts_feed_back_and_retry() {
    let p = project();
    let cfg = Config::default();
    let model = FakeModel::new([SNIPPET, BREAKS_MUL, FIX]);
    let requests = model.requests.clone();
    let sandbox = FakeSandbox::new(judge);
    let agent = Agent::new(&cfg, p.path(), &model, &sandbox, Cancel::new()).unwrap();
    let mut ui = ui(vec![Decision::Accept], vec![]);
    let outcome = agent.run_task("fix add in calc.py", &mut ui);
    assert!(matches!(outcome, Outcome::Applied { .. }), "{outcome:?}");
    let reqs = requests.lock().unwrap();
    assert_eq!(reqs.len(), 3);
    assert!(
        reqs[1].prompt.contains("no complete function"),
        "the snippet's problem is fed back"
    );
    assert!(
        reqs[2].prompt.contains("assert 5 == 6"),
        "the broken test's output is fed back"
    );
    assert_eq!(ui.reviews[0].attempts, 3);
    assert_eq!(ui.reviews[0].verdict, Verdict::Fixed);
}

#[test]
fn could_not_fix_offers_the_best_attempt_and_warns_before_applying() {
    let p = project();
    let before = std::fs::read(p.path().join("calc.py")).unwrap();
    let cfg = Config::default();
    let model = FakeModel::new([BREAKS_MUL, NO_FIX, NO_FIX]);
    let sandbox = FakeSandbox::new(judge);
    let agent = Agent::new(&cfg, p.path(), &model, &sandbox, Cancel::new()).unwrap();
    // accept, decline the warning (back to the review), then reject
    let mut ui = ui(vec![Decision::Accept, Decision::Reject], vec![false]);
    let outcome = agent.run_task("fix add", &mut ui);
    assert_eq!(outcome, Outcome::Rejected);
    assert_eq!(ui.reviews.len(), 2);
    assert_eq!(
        ui.reviews[0].verdict,
        Verdict::NotFixed,
        "breaking nothing beats fixing one and breaking one"
    );
    assert!(ui.questions[0].contains("Apply it anyway?"));
    assert!(ui
        .messages
        .iter()
        .any(|m| m.contains("couldn't fully fix it in 3 attempts")));
    assert_eq!(std::fs::read(p.path().join("calc.py")).unwrap(), before);
}

#[test]
fn revise_starts_from_the_change_shown_with_the_users_feedback() {
    let p = project();
    let cfg = Config::default();
    let model = FakeModel::new([FIX, FIX_WITH_DOC]);
    let requests = model.requests.clone();
    let sandbox = FakeSandbox::new(judge);
    let agent = Agent::new(&cfg, p.path(), &model, &sandbox, Cancel::new()).unwrap();
    let mut ui = ui(
        vec![Decision::Revise("add a docstring".into()), Decision::Accept],
        vec![],
    );
    let outcome = agent.run_task("fix add", &mut ui);
    assert!(matches!(outcome, Outcome::Applied { .. }), "{outcome:?}");
    let reqs = requests.lock().unwrap();
    assert!(reqs[1].prompt.contains("add a docstring"));
    assert!(
        reqs[1].prompt.contains("return a + b"),
        "the revise round shows the first change"
    );
    let calc = std::fs::read_to_string(p.path().join("calc.py")).unwrap();
    assert!(calc.contains("\"\"\"Return a + b.\"\"\""));
    assert!(
        ui.reviews[1].diff.contains("-    return a - b"),
        "the diff is always against the user's file"
    );
}

#[test]
fn without_a_sandbox_the_change_is_untested_and_nothing_runs() {
    let p = project();
    let cfg = Config::default();
    let model = FakeModel::new([FIX]);
    let sandbox = FakeSandbox::unavailable("Docker isn't installed");
    let agent = Agent::new(&cfg, p.path(), &model, &sandbox, Cancel::new()).unwrap();
    let mut ui = ui(vec![Decision::Accept], vec![true]);
    let outcome = agent.run_task("fix add", &mut ui);
    assert!(matches!(outcome, Outcome::Applied { .. }), "{outcome:?}");
    assert_eq!(
        ui.reviews[0].verdict,
        Verdict::Untested("Docker isn't installed".into())
    );
    assert!(ui.reviews[0].verdict.describe().starts_with("UNTESTED"));
    assert!(
        ui.questions[0].contains("UNTESTED"),
        "accepting an untested change asks first"
    );
    assert_eq!(*sandbox.runs.lock().unwrap(), 0);
}

#[test]
fn ctrl_c_mid_task_cancels_and_changes_nothing() {
    let p = project();
    let before = std::fs::read(p.path().join("calc.py")).unwrap();
    let cfg = Config::default();
    let model = FakeModel::new([FIX]);
    let requests = model.requests.clone();
    let sandbox = FakeSandbox::new(judge);
    let cancel = Cancel::new();
    let agent = Agent::new(&cfg, p.path(), &model, &sandbox, cancel.clone()).unwrap();
    let mut ui = ScriptedUi {
        cancel_on: Some(("Attempt 1 of".into(), cancel)),
        ..Default::default()
    };
    assert_eq!(agent.run_task("fix add", &mut ui), Outcome::Cancelled);
    assert!(
        requests.lock().unwrap().is_empty(),
        "the model is never asked after a cancel"
    );
    assert_eq!(std::fs::read(p.path().join("calc.py")).unwrap(), before);
}

#[test]
fn the_user_file_changing_meanwhile_blocks_the_apply() {
    let p = project();
    let cfg = Config::default();
    let model = FakeModel::new([FIX]);
    let calc = p.path().join("calc.py");
    let sandbox = FakeSandbox::new(move |dir: &Path, changed: &[PathBuf]| {
        if !changed.is_empty() {
            std::fs::write(&calc, "# edited by the user meanwhile\n").unwrap(); // the user saves during the test run
        }
        judge(dir, changed)
    });
    let agent = Agent::new(&cfg, p.path(), &model, &sandbox, Cancel::new()).unwrap();
    let outcome = agent.run_task("fix add", &mut ui(vec![Decision::Accept], vec![]));
    assert!(
        matches!(&outcome, Outcome::Failed(m) if m.contains("changed since")),
        "{outcome:?}"
    );
    assert_eq!(
        std::fs::read_to_string(p.path().join("calc.py")).unwrap(),
        "# edited by the user meanwhile\n"
    );
}

#[test]
fn accepted_changes_can_be_committed_on_a_new_branch_only() {
    let p = project();
    let git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(p.path())
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    git(&["init", "-q", "-b", "main"]);
    git(&["add", "."]);
    git(&["commit", "-q", "-m", "init"]);
    git(&["config", "user.name", "Test"]);
    git(&["config", "user.email", "test@example.invalid"]);
    let main_before = git(&["rev-parse", "main"]);
    let cfg = Config::default();
    let model = FakeModel::new([FIX]);
    let sandbox = FakeSandbox::new(judge);
    let agent = Agent::new(&cfg, p.path(), &model, &sandbox, Cancel::new()).unwrap();
    let mut ui = ui(vec![Decision::Accept], vec![true]);
    let outcome = agent.run_task("Fix add in calc.py", &mut ui);
    assert_eq!(
        outcome,
        Outcome::Applied {
            file: PathBuf::from("calc.py"),
            branch: Some("camilla/fix-add-in-calc-py".into())
        }
    );
    assert_eq!(
        git(&["rev-parse", "main"]),
        main_before,
        "main is never committed to"
    );
    assert_eq!(
        git(&["branch", "--show-current"]),
        "camilla/fix-add-in-calc-py"
    );
    assert_eq!(
        git(&["show", "--name-only", "--format=%s", "HEAD"]),
        "camilla-agent: Fix add in calc.py\n\ncalc.py"
    );
}
