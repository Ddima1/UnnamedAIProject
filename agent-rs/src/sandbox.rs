// Runs the syntax check and the project's tests in a locked-down Docker container
//! The sandbox: where project code runs, and the only place it runs. Never on the host: if Docker
//! or the sandbox image is missing, [`Sandbox::check`] fails and the change is shown as untested.
//!
//! [`DockerSandbox`] uses the GRPO reward's limits (`ml/training/testset_reward.py`): no network,
//! 512 MB memory and no swap, 1 CPU, 128 processes, a read-only root, no capabilities, no privilege
//! gain, and a timeout. The scratch copy is mounted read-only and copied into a tmpfs inside the
//! container, so pytest's caches and `__pycache__` have somewhere to go and the copy stays clean.
//! It runs as the user's own uid (not root): the scratch folder is private to that user, and
//! making it readable for `nobody` would mean exposing their code to every local account.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::cleanup;

/// The outcome of one test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TestStatus {
    Passed,
    Failed,
    Skipped,
}

/// One run of the project's test command.
#[derive(Clone, Debug, Default)]
pub struct TestRun {
    /// Test id (e.g. `test_calc.py::test_add`) to outcome.
    pub results: BTreeMap<String, TestStatus>,
    /// Everything the test command printed (paths shown relative to the project).
    pub output: String,
    /// The command's exit code; None if it was killed (timeout, out of memory).
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    /// pytest found no tests (exit code 5).
    pub no_tests: bool,
}

impl TestRun {
    /// Ids of the tests with this outcome.
    pub fn with_status(&self, status: TestStatus) -> Vec<&str> {
        self.results
            .iter()
            .filter(|(_, s)| **s == status)
            .map(|(id, _)| id.as_str())
            .collect()
    }
}

/// The result of checking one version of the project.
#[derive(Clone, Debug, Default)]
pub struct CheckOutcome {
    /// The compile error, if a changed file doesn't compile (then the tests weren't run).
    pub syntax_error: Option<String>,
    /// The test run, if the syntax check passed.
    pub tests: Option<TestRun>,
}

/// Something that can check a project folder in isolation.
pub trait Sandbox: Send + Sync {
    /// Ok if checks can run; otherwise a plain-language reason (shown with "untested").
    fn available(&self) -> Result<(), String>;
    /// Syntax-check `changed` (project-relative), then run `test_command`, in a copy of `project_dir`.
    /// Err means the sandbox itself failed (not the project).
    fn check(
        &self,
        project_dir: &Path,
        changed: &[PathBuf],
        test_command: &str,
        timeout: Duration,
    ) -> Result<CheckOutcome, String>;
}

/// The sandbox image's recipe, built by [`setup_image`].
pub const DOCKERFILE: &str = include_str!("../sandbox/Dockerfile.python");

/// Docker-based sandbox.
pub struct DockerSandbox {
    image: String,
    prefix: String,
    runs: AtomicUsize,
}

impl DockerSandbox {
    /// A sandbox using `image`. Its containers are named `<prefix>-<n>` and killed on Ctrl+C.
    pub fn new(image: &str) -> Self {
        let prefix = format!("camilla-agent-{}-{}", std::process::id(), nonce() % 100_000);
        cleanup::register_container_prefix(&prefix);
        Self {
            image: image.to_string(),
            prefix,
            runs: AtomicUsize::new(0),
        }
    }
}

/// A value that differs between runs (marks the sandbox's own output lines). Not cryptographic:
/// it only has to make an accidental collision with test output unlikely.
fn nonce() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0),
    );
    h.finish()
}

/// Quote a string for `sh` (single quotes, with embedded quotes escaped).
pub fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

#[cfg(unix)]
fn user_flag(dir: &Path) -> String {
    use std::os::unix::fs::MetadataExt;
    match std::fs::metadata(dir) {
        Ok(m) => format!("{}:{}", m.uid(), m.gid()),
        Err(_) => "65534:65534".into(),
    }
}

#[cfg(not(unix))]
fn user_flag(_dir: &Path) -> String {
    "65534:65534".into()
}

/// Why Docker can't be used, in words for the user; Ok if `image` is there.
pub fn docker_status(image: &str) -> Result<(), String> {
    let out = Command::new("docker")
        .args(["image", "inspect", image])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output();
    match out {
        Err(_) => Err("Docker isn't installed, so I can't run your code safely".into()),
        Ok(o) if o.status.success() => Ok(()),
        Ok(o) => {
            let err = String::from_utf8_lossy(&o.stderr).to_lowercase();
            if err.contains("cannot connect")
                || err.contains("permission denied")
                || err.contains("is the docker daemon running")
            {
                Err(
                    "Docker isn't running (or you can't use it), so I can't run your code safely"
                        .into(),
                )
            } else {
                Err(format!("the sandbox image {image} isn't built yet; run `camilla-agent --setup-sandbox` once (it needs internet)"))
            }
        }
    }
}

/// Build the sandbox image from [`DOCKERFILE`] (needs internet once, for pip).
pub fn setup_image(image: &str) -> Result<(), String> {
    let mut child = Command::new("docker")
        .args(["build", "-t", image, "-"])
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("can't run docker: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        std::io::Write::write_all(&mut stdin, DOCKERFILE.as_bytes()).map_err(|e| e.to_string())?;
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("docker build failed ({status})"))
    }
}

impl Sandbox for DockerSandbox {
    fn available(&self) -> Result<(), String> {
        docker_status(&self.image)
    }

    fn check(
        &self,
        project_dir: &Path,
        changed: &[PathBuf],
        test_command: &str,
        timeout: Duration,
    ) -> Result<CheckOutcome, String> {
        self.available()?;
        let n = self.runs.fetch_add(1, Ordering::SeqCst);
        let name = format!("{}-{n}", self.prefix);
        let mark = format!("@@CAMILLA_{:016x}", nonce());
        let mut script = String::from(
            "exec 2>&1\ncp -r /src /tmp/p && cd /tmp/p || exit 97\n\
             export HOME=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/.pycache\n",
        );
        for rel in changed {
            let q = sh_quote(&rel.to_string_lossy());
            script.push_str(&format!(
                "python -m py_compile {q} || {{ echo '{mark}_SYNTAX@@'; exit 0; }}\n"
            ));
        }
        script.push_str(&format!(
            "echo '{mark}_TESTS@@'\n{test_command}\necho \"{mark}_EXIT $?@@\"\n"
        ));

        let mount = format!("{}:/src:ro", project_dir.display());
        let mut child = Command::new("docker")
            .args([
                "run",
                "--rm",
                "--name",
                &name,
                "--user",
                &user_flag(project_dir),
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--network",
                "none",
                "--memory",
                "512m",
                "--memory-swap",
                "512m",
                "--cpus",
                "1",
                "--pids-limit",
                "128",
                "--read-only",
                "--tmpfs",
                "/tmp:exec,size=256m,mode=1777",
                "-v",
                &mount,
                "-w",
                "/tmp",
                &self.image,
                "sh",
                "-c",
                &script,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("can't run docker: {e}"))?;
        // read both pipes on threads, so a chatty test run can't fill a pipe and stall
        let mut out_pipe = child.stdout.take().ok_or("no stdout")?;
        let mut err_pipe = child.stderr.take().ok_or("no stderr")?;
        let out_reader = std::thread::spawn(move || {
            let mut s = Vec::new();
            let _ = out_pipe.read_to_end(&mut s);
            s
        });
        let err_reader = std::thread::spawn(move || {
            let mut s = Vec::new();
            let _ = err_pipe.read_to_end(&mut s);
            s
        });
        let deadline = Instant::now() + timeout;
        let mut timed_out = false;
        let status = loop {
            if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                break status;
            }
            if Instant::now() >= deadline {
                timed_out = true;
                let _ = Command::new("docker")
                    .args(["kill", &name])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
                break child.wait().map_err(|e| e.to_string())?;
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        let stdout =
            String::from_utf8_lossy(&out_reader.join().unwrap_or_default()).replace("/tmp/p/", "");
        let stderr = String::from_utf8_lossy(&err_reader.join().unwrap_or_default()).to_string();
        if !timed_out && status.code() == Some(125) {
            return Err(format!(
                "docker couldn't start the sandbox: {}",
                stderr.trim()
            ));
        }
        Ok(parse_run(&stdout, &mark, timed_out))
    }
}

/// Turn the container's output into a [`CheckOutcome`] (split out so it can be tested without Docker).
pub fn parse_run(stdout: &str, mark: &str, timed_out: bool) -> CheckOutcome {
    let syntax_mark = format!("{mark}_SYNTAX@@");
    let tests_mark = format!("{mark}_TESTS@@");
    if let Some(i) = stdout.find(&syntax_mark) {
        let err: Vec<&str> = stdout[..i]
            .lines()
            .filter(|l| !l.trim().is_empty())
            .collect();
        let tail = err[err.len().saturating_sub(15)..].join("\n");
        return CheckOutcome {
            syntax_error: Some(if tail.is_empty() {
                "the file doesn't compile".into()
            } else {
                tail
            }),
            tests: None,
        };
    }
    let section = stdout
        .find(&tests_mark)
        .map(|i| &stdout[i + tests_mark.len()..])
        .unwrap_or(stdout);
    let exit_mark = format!("{mark}_EXIT ");
    let (output, exit_code) = match section.rfind(&exit_mark) {
        Some(i) => {
            let code = section[i + exit_mark.len()..]
                .split("@@")
                .next()
                .and_then(|c| c.trim().parse().ok());
            (&section[..i], code)
        }
        None => (section, None), // killed before the command finished: timeout or out of memory
    };
    let mut results = parse_pytest(output);
    let no_tests = exit_code == Some(5) && results.is_empty();
    if results.is_empty() && !no_tests {
        // not pytest's format (a custom test command): one result for the whole command
        let status = if exit_code == Some(0) {
            TestStatus::Passed
        } else {
            TestStatus::Failed
        };
        results.insert("(test command)".into(), status);
    }
    CheckOutcome {
        syntax_error: None,
        tests: Some(TestRun {
            results,
            output: output.trim().to_string(),
            exit_code,
            timed_out,
            no_tests,
        }),
    }
}

/// Per-test outcomes from pytest's `-rA` "short test summary info" section. Only that final
/// section is read, so lines a test prints itself (shown earlier) can't fake a result.
pub fn parse_pytest(output: &str) -> BTreeMap<String, TestStatus> {
    let mut results = BTreeMap::new();
    let Some(start) = output.rfind("short test summary info") else {
        return results;
    };
    for line in output[start..].lines().skip(1) {
        let line = line.trim();
        let parsed = [
            ("PASSED ", TestStatus::Passed),
            ("FAILED ", TestStatus::Failed),
            ("ERROR ", TestStatus::Failed),
            ("XPASS ", TestStatus::Failed),
            ("XFAIL ", TestStatus::Passed),
            ("SKIPPED ", TestStatus::Skipped),
        ]
        .into_iter()
        .find_map(|(prefix, status)| line.strip_prefix(prefix).map(|rest| (rest, status)));
        if let Some((rest, status)) = parsed {
            let id = rest.split(" - ").next().unwrap_or(rest).trim().to_string();
            if !id.is_empty() {
                results.insert(id, status);
            }
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    const PYTEST: &str = "F.\n=== FAILURES ===\n___ test_sub ___\n    def test_sub():\n>       assert sub(3, 1) == 2\nE       assert 4 == 2\n\
test_calc.py:6: AssertionError\n----- Captured stdout call -----\nPASSED test_calc.py::test_sub\n\
=== short test summary info ===\nPASSED test_calc.py::test_add\nFAILED test_calc.py::test_sub - assert 4 == 2\n=== 1 failed, 1 passed in 0.01s ===\n";

    #[test]
    fn reads_only_the_summary_section() {
        let r = parse_pytest(PYTEST);
        assert_eq!(r.get("test_calc.py::test_add"), Some(&TestStatus::Passed));
        assert_eq!(
            r.get("test_calc.py::test_sub"),
            Some(&TestStatus::Failed),
            "the printed fake PASSED line is ignored"
        );
        assert_eq!(r.len(), 2);
    }

    #[test]
    fn parses_a_whole_run() {
        let mark = "@@CAMILLA_00";
        let out = format!("{mark}_TESTS@@\n{PYTEST}{mark}_EXIT 1@@\n");
        let o = parse_run(&out, mark, false);
        let t = o.tests.unwrap();
        assert_eq!(t.exit_code, Some(1));
        assert_eq!(
            t.with_status(TestStatus::Failed),
            ["test_calc.py::test_sub"]
        );
    }

    #[test]
    fn reports_syntax_errors_and_missing_tests() {
        let mark = "@@CAMILLA_00";
        let o = parse_run(
            &format!("  File \"calc.py\", line 2\nSyntaxError: invalid syntax\n{mark}_SYNTAX@@\n"),
            mark,
            false,
        );
        assert!(o.syntax_error.unwrap().contains("SyntaxError"));
        let o = parse_run(
            &format!("{mark}_TESTS@@\nno tests ran\n{mark}_EXIT 5@@\n"),
            mark,
            false,
        );
        assert!(o.tests.unwrap().no_tests);
    }

    #[test]
    fn custom_commands_get_one_result() {
        let mark = "@@CAMILLA_00";
        let o = parse_run(
            &format!("{mark}_TESTS@@\nok\n{mark}_EXIT 0@@\n"),
            mark,
            false,
        );
        assert_eq!(
            o.tests.unwrap().results.get("(test command)"),
            Some(&TestStatus::Passed)
        );
    }

    #[test]
    fn quoting_survives_quotes() {
        assert_eq!(sh_quote("it's.py"), "'it'\\''s.py'");
    }
}
