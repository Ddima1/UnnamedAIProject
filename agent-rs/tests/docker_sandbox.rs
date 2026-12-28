//! Runs the fixture project's tests in the real sandbox (`camilla-agent --setup-sandbox` builds
//! the image). Checks the per-test results, the syntax check, the lockdown (no network, not root,
//! no capabilities, read-only project) and the timeout.

use camilla_agent::config::{DEFAULT_SANDBOX_IMAGE, DEFAULT_TEST_COMMAND};
use camilla_agent::sandbox::{docker_status, DockerSandbox, Sandbox, TestStatus};
use std::path::{Path, PathBuf};
use std::time::Duration;

fn ready() -> bool {
    match docker_status(DEFAULT_SANDBOX_IMAGE) {
        Ok(()) => true,
        Err(why) => {
            eprintln!("SKIPPED: {why}");
            false
        }
    }
}

fn project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sample_project");
    for name in ["calc.py", "test_calc.py"] {
        std::fs::copy(src.join(name), dir.path().join(name)).unwrap();
    }
    dir
}

#[test]
fn runs_pytest_and_reports_each_test() {
    if !ready() {
        return;
    }
    let p = project();
    let sb = DockerSandbox::new(DEFAULT_SANDBOX_IMAGE);
    let o = sb
        .check(
            p.path(),
            &[],
            DEFAULT_TEST_COMMAND,
            Duration::from_secs(120),
        )
        .unwrap();
    let t = o.tests.expect("tests ran");
    assert_eq!(
        t.results.get("test_calc.py::test_add"),
        Some(&TestStatus::Failed),
        "{}",
        t.output
    );
    assert_eq!(
        t.results.get("test_calc.py::test_mul"),
        Some(&TestStatus::Passed)
    );
    assert!(t.output.contains("assert -1 == 5"), "{}", t.output);
    assert!(
        !p.path().join(".pytest_cache").exists() && !p.path().join("__pycache__").exists(),
        "the project copy stays clean"
    );
}

#[test]
fn syntax_errors_stop_before_the_tests() {
    if !ready() {
        return;
    }
    let p = project();
    std::fs::write(
        p.path().join("calc.py"),
        "def add(a, b)\n    return a + b\n",
    )
    .unwrap();
    let sb = DockerSandbox::new(DEFAULT_SANDBOX_IMAGE);
    let o = sb
        .check(
            p.path(),
            &[PathBuf::from("calc.py")],
            DEFAULT_TEST_COMMAND,
            Duration::from_secs(60),
        )
        .unwrap();
    assert!(
        o.syntax_error
            .as_deref()
            .unwrap_or("")
            .contains("SyntaxError"),
        "{o:?}"
    );
    assert!(o.tests.is_none());
}

#[test]
fn the_sandbox_is_locked_down() {
    if !ready() {
        return;
    }
    let p = project();
    let probe = r#"import os, socket, pathlib
def test_not_root():
    assert os.getuid() != 0
def test_no_capabilities():
    eff = [l for l in open('/proc/self/status') if l.startswith('CapEff')][0].split()[1]
    assert int(eff, 16) == 0
def test_no_network():
    s = socket.socket(); s.settimeout(2)
    try:
        s.connect(('1.1.1.1', 53)); assert False, 'network reachable'
    except OSError:
        pass
def test_project_mount_is_read_only():
    try:
        pathlib.Path('/src/x').write_text('x'); assert False, 'wrote to /src'
    except OSError:
        pass
"#;
    std::fs::write(p.path().join("test_probe.py"), probe).unwrap();
    let sb = DockerSandbox::new(DEFAULT_SANDBOX_IMAGE);
    let t = sb
        .check(
            p.path(),
            &[],
            DEFAULT_TEST_COMMAND,
            Duration::from_secs(120),
        )
        .unwrap()
        .tests
        .unwrap();
    for name in [
        "test_not_root",
        "test_no_capabilities",
        "test_no_network",
        "test_project_mount_is_read_only",
    ] {
        assert_eq!(
            t.results.get(&format!("test_probe.py::{name}")),
            Some(&TestStatus::Passed),
            "{name}\n{}",
            t.output
        );
    }
}

#[test]
fn endless_loops_time_out() {
    if !ready() {
        return;
    }
    let p = project();
    std::fs::write(
        p.path().join("calc.py"),
        "def add(a, b):\n    while True:\n        pass\n\ndef mul(a, b):\n    return a * b\n",
    )
    .unwrap();
    let sb = DockerSandbox::new(DEFAULT_SANDBOX_IMAGE);
    let started = std::time::Instant::now();
    let t = sb
        .check(p.path(), &[], DEFAULT_TEST_COMMAND, Duration::from_secs(8))
        .unwrap()
        .tests
        .unwrap();
    assert!(t.timed_out);
    assert!(started.elapsed() < Duration::from_secs(30));
    assert!(
        t.results.values().all(|s| *s != TestStatus::Passed)
            || t.results.is_empty()
            || t.results.contains_key("(test command)")
    );
}

#[test]
fn a_whole_task_with_the_real_sandbox_and_a_scripted_model() {
    use camilla_agent::session::{Agent, Decision, Frontend, Outcome};
    use camilla_agent::{
        cancel::Cancel,
        config::Config,
        fake::FakeModel,
        review::{Review, Verdict},
    };
    if !ready() {
        return;
    }
    struct Accept(Vec<Verdict>);
    impl Frontend for Accept {
        fn info(&mut self, _: &str) {}
        fn review(&mut self, r: &Review) -> Decision {
            self.0.push(r.verdict.clone());
            Decision::Accept
        }
        fn confirm(&mut self, _: &str) -> bool {
            false
        }
    }
    let p = project();
    let cfg = Config::default();
    // first a fix that breaks mul (retried), then the real fix
    let model = FakeModel::new([
        "```python\ndef add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return a + b\n```",
        "```python\ndef add(a, b):\n    return a + b\n```",
    ]);
    let sb = DockerSandbox::new(&cfg.sandbox_image);
    let agent = Agent::new(&cfg, p.path(), &model, &sb, Cancel::new()).unwrap();
    let mut ui = Accept(Vec::new());
    let outcome = agent.run_task("fix add in calc.py", &mut ui);
    assert!(matches!(outcome, Outcome::Applied { .. }), "{outcome:?}");
    assert_eq!(ui.0, [Verdict::Fixed]);
    let calc = std::fs::read_to_string(p.path().join("calc.py")).unwrap();
    assert!(
        calc.contains("return a + b") && calc.contains("return a * b"),
        "{calc}"
    );
}
