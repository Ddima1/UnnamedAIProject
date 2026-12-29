//! One task from start to finish. Front ends implement [`Frontend`]; everything else is shared.

use crate::cancel::Cancel;
use crate::config::Config;
use crate::context::{self, Context, FAILURE_LINES};
use crate::git;
use crate::model::{Model, ModelError};
use crate::prompt::{self, PromptInput};
use crate::python;
use crate::review::{self, Review, Verdict};
use crate::sandbox::{CheckOutcome, Sandbox, TestRun, TestStatus};
use crate::scratch::Scratch;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The user's answer to a review.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Write the change to the project.
    Accept,
    /// Try again with this feedback (3 new attempts, starting from the change shown).
    Revise(String),
    /// Throw the change away; the project stays as it was.
    Reject,
}

/// How a task ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The change was written; `branch` if it was also committed.
    Applied {
        file: PathBuf,
        branch: Option<String>,
    },
    /// The user rejected it; nothing was written.
    Rejected,
    /// Ctrl+C; nothing was written.
    Cancelled,
    /// The task couldn't be done; nothing was written. The reason, for the user.
    Failed(String),
}

/// What a front end must provide.
pub trait Frontend {
    /// A status or result message.
    fn info(&mut self, msg: &str);
    /// Show a change and get the user's decision.
    fn review(&mut self, review: &Review) -> Decision;
    /// A yes/no question; no is the safe answer.
    fn confirm(&mut self, question: &str) -> bool;
}

/// One attempt's result.
struct Attempt {
    content: String,
    changed: Vec<String>,
    reply: String,
    outcome: Option<CheckOutcome>, // None = not tested
    verdict: Verdict,
}

/// The agent: settings, model, sandbox and the project it works on.
pub struct Agent<'a> {
    cfg: &'a Config,
    root: PathBuf,
    model: &'a dyn Model,
    sandbox: &'a dyn Sandbox,
    cancel: Arc<Cancel>,
}

fn count(run: &TestRun, status: TestStatus) -> usize {
    run.results.values().filter(|s| **s == status).count()
}

impl<'a> Agent<'a> {
    /// An agent for the project at `root` (made canonical here, so path checks compare like with like).
    pub fn new(
        cfg: &'a Config,
        root: &Path,
        model: &'a dyn Model,
        sandbox: &'a dyn Sandbox,
        cancel: Arc<Cancel>,
    ) -> Result<Self, String> {
        let root = root
            .canonicalize()
            .map_err(|e| format!("can't open the project folder {}: {e}", root.display()))?;
        if !root.is_dir() {
            return Err(format!("{} is not a folder", root.display()));
        }
        Ok(Self {
            cfg,
            root,
            model,
            sandbox,
            cancel,
        })
    }

    /// The project folder.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Run one task. Nothing in the project changes unless the user accepts.
    pub fn run_task(&self, task: &str, ui: &mut dyn Frontend) -> Outcome {
        match self.run_inner(task, ui) {
            Ok(o) | Err(o) => o,
        }
    }

    fn cancelled(&self) -> Result<(), Outcome> {
        if self.cancel.is_cancelled() {
            Err(Outcome::Cancelled)
        } else {
            Ok(())
        }
    }

    fn run_inner(&self, task: &str, ui: &mut dyn Frontend) -> Result<Outcome, Outcome> {
        if task.trim().is_empty() {
            return Err(Outcome::Failed("The task is empty.".into()));
        }
        ui.info("Copying the project to a scratch folder (your files aren't touched until you accept)...");
        let mut scratch = Scratch::create(&self.root).map_err(Outcome::Failed)?;
        self.cancelled()?;

        // step 3: what fails before any change
        let mut untested = self.sandbox.available().err();
        let mut baseline: Option<TestRun> = None;
        if untested.is_none() {
            ui.info("Running your tests first, to see what fails now...");
            match self.sandbox.check(
                scratch.path(),
                &[],
                &self.cfg.test_command,
                self.cfg.test_timeout,
            ) {
                Ok(o) => baseline = o.tests,
                Err(e) => untested = Some(e),
            }
        }
        self.cancelled()?;
        match (&baseline, &untested) {
            (Some(b), _) if b.no_tests => {
                ui.info("The project has no tests, so I can only check that the code compiles.")
            }
            (Some(b), _) if b.timed_out => {
                ui.info("Your tests timed out before any change; I'll compare against that.")
            }
            (Some(b), _) => {
                let (p, f) = (count(b, TestStatus::Passed), count(b, TestStatus::Failed));
                ui.info(&format!("Before any change: {p} passed, {f} failed."));
                if f == 0 {
                    ui.info("No test fails now, so no test can confirm the fix itself; I'll check that nothing breaks.");
                }
            }
            (None, Some(why)) => ui.info(&format!(
                "I can't run your code safely ({why}). Any change will be shown UNTESTED."
            )),
            (None, None) => {}
        }

        // step 4 of the loop: choose what the model sees
        let ctx = context::gather(
            scratch.path(),
            task,
            baseline.as_ref(),
            self.cfg.prompt_budget_tokens(),
        )
        .map_err(Outcome::Failed)?;
        let what = if ctx.targets.is_empty() {
            String::new()
        } else {
            format!(" ({})", ctx.targets.join(", "))
        };
        ui.info(&format!("Working on {}{what}.", ctx.file.display()));
        let original = scratch.read(&ctx.file).map_err(Outcome::Failed)?;

        let mut base = original.clone();
        let mut user_feedback: Option<String> = None;
        let mut best: Option<(Attempt, usize)> = None; // (attempt, attempts used in its round)
        loop {
            // after a revise the model sees its own last change, in the same whole-or-partial view
            let (code, whole_file) = context::view(
                &ctx.file,
                &base,
                &ctx.targets,
                self.cfg.prompt_budget_tokens(),
            )
            .map_err(Outcome::Failed)?;
            let base_ctx = Context {
                code,
                whole_file,
                ..ctx.clone()
            };
            match self.round(&mut scratch, &base_ctx, &base, task, baseline.as_ref(), &mut untested, user_feedback.as_deref(), ui)? {
                Ok(found) => best = Some(found),
                Err(problem) if best.is_none() => {
                    return Ok(Outcome::Failed(format!("I couldn't produce a usable change: {problem}. Your project is unchanged.")));
                }
                Err(problem) => ui.info(&format!("That round produced nothing usable ({problem}); showing the previous change again.")),
            }
            let (attempt, used) = best.as_ref().expect("set above");
            scratch
                .write(&ctx.file, &attempt.content)
                .map_err(Outcome::Failed)?;
            if !attempt.verdict.is_success() && !matches!(attempt.verdict, Verdict::Untested(_)) {
                ui.info(&format!(
                    "I couldn't fully fix it in {used} attempts. Here is my best attempt."
                ));
            }
            let rev = Review {
                file: ctx.file.clone(),
                diff: review::diff(&ctx.file, &original, &attempt.content),
                changed: attempt.changed.clone(),
                verdict: attempt.verdict.clone(),
                comparison: match (
                    &baseline,
                    attempt.outcome.as_ref().and_then(|o| o.tests.as_ref()),
                ) {
                    (Some(b), Some(a)) => Some(review::compare(b, a)),
                    _ => None,
                },
                explanation: review::explanation(&attempt.reply),
                attempts: *used,
                model: self.model.name(),
            };
            loop {
                self.cancelled()?;
                match ui.review(&rev) {
                    Decision::Reject => return Ok(Outcome::Rejected),
                    Decision::Revise(fb) => {
                        base = attempt.content.clone();
                        user_feedback = Some(fb);
                        break;
                    }
                    Decision::Accept => {
                        if !rev.verdict.is_success() {
                            let q = format!("{} Apply it anyway?", rev.verdict.describe());
                            if !ui.confirm(&q) {
                                continue; // back to the review
                            }
                        }
                        return Ok(self.apply(&scratch, &ctx.file, task, ui));
                    }
                }
            }
        }
    }

    /// Up to `max_attempts` attempts from `base`. Ok(best attempt) or Err(last problem); the outer
    /// Err is an early end (cancel, model unavailable).
    #[allow(clippy::too_many_arguments)]
    fn round(
        &self,
        scratch: &mut Scratch,
        ctx: &Context,
        base: &str,
        task: &str,
        baseline: Option<&TestRun>,
        untested: &mut Option<String>,
        user_feedback: Option<&str>,
        ui: &mut dyn Frontend,
    ) -> Result<Result<(Attempt, usize), String>, Outcome> {
        let mut problem: Option<String> = None;
        let mut best: Option<Attempt> = None;
        let max = self.cfg.max_attempts.max(1);
        let mut used = 0;
        for n in 1..=max {
            self.cancelled()?;
            used = n;
            ui.info(&format!(
                "Attempt {n} of {max}: asking {}...",
                self.model.name()
            ));
            let req = prompt::build(
                self.cfg.style(),
                &PromptInput {
                    task,
                    ctx,
                    code: &ctx.code,
                    problem: problem.as_deref(),
                    user_feedback,
                },
            );
            let reply = match self.model.generate(&req, &self.cancel) {
                Ok(r) => r,
                Err(ModelError::Cancelled) => return Err(Outcome::Cancelled),
                Err(ModelError::Unavailable(m)) => {
                    return Err(Outcome::Failed(format!("{m}. Your project is unchanged.")))
                }
                Err(e) => {
                    ui.info(&format!("Attempt {n}: {e}."));
                    problem = Some(e.to_string());
                    continue;
                }
            };
            self.cancelled()?;
            let spliced = python::extract_code(&reply)
                .ok_or(python::SpliceError::NoFunction)
                .and_then(|code| python::splice(base, &code));
            let (content, changed) = match spliced {
                Ok(x) => x,
                Err(e) => {
                    ui.info(&format!("Attempt {n}: {e}."));
                    problem = Some(e.to_string());
                    continue;
                }
            };
            scratch
                .write(&ctx.file, &content)
                .map_err(Outcome::Failed)?;

            if let Some(why) = untested.clone() {
                // no sandbox: no feedback to retry with; show this one, untested
                return Ok(Ok((
                    Attempt {
                        content,
                        changed,
                        reply,
                        outcome: None,
                        verdict: Verdict::Untested(why),
                    },
                    n,
                )));
            }
            ui.info(&format!(
                "Attempt {n}: testing the change in the sandbox..."
            ));
            let outcome = match self.sandbox.check(
                scratch.path(),
                std::slice::from_ref(&ctx.file),
                &self.cfg.test_command,
                self.cfg.test_timeout,
            ) {
                Ok(o) => o,
                Err(e) => {
                    *untested = Some(format!("the sandbox stopped working ({e})"));
                    let why = untested.clone().unwrap_or_default();
                    return Ok(Ok((
                        Attempt {
                            content,
                            changed,
                            reply,
                            outcome: None,
                            verdict: Verdict::Untested(why),
                        },
                        n,
                    )));
                }
            };
            self.cancelled()?;
            let verdict = match (&outcome.syntax_error, &outcome.tests) {
                (Some(err), _) => Verdict::SyntaxError(err.clone()),
                (None, Some(t)) => review::verdict(baseline, t),
                (None, None) => Verdict::Untested("the tests didn't run".into()),
            };
            ui.info(&format!("Attempt {n}: {}", verdict.describe()));
            problem = match (&verdict, &outcome) {
                (Verdict::SyntaxError(err), _) => Some(format!("the code doesn't compile:\n{err}")),
                (_, CheckOutcome { tests: Some(t), .. }) if t.timed_out => {
                    Some("the tests timed out (an endless loop?)".into())
                }
                (_, CheckOutcome { tests: Some(t), .. }) => {
                    Some(context::trim_failure(&t.output, FAILURE_LINES))
                }
                _ => None,
            };
            let attempt = Attempt {
                content,
                changed,
                reply,
                outcome: Some(outcome),
                verdict,
            };
            let success =
                attempt.verdict.is_success() || matches!(attempt.verdict, Verdict::Untested(_));
            if best.as_ref().is_none_or(|b| better(&attempt, b, baseline)) {
                best = Some(attempt);
            }
            if success {
                break;
            }
        }
        Ok(best
            .map(|b| (b, used))
            .ok_or_else(|| problem.unwrap_or_else(|| "no attempt was made".into())))
    }

    fn apply(&self, scratch: &Scratch, file: &Path, task: &str, ui: &mut dyn Frontend) -> Outcome {
        let original = scratch
            .original(file)
            .map(<[u8]>::to_vec)
            .unwrap_or_default();
        if let Err(e) = scratch.apply(file) {
            return Outcome::Failed(e);
        }
        ui.info(&format!("Wrote {}.", file.display()));
        let mut branch = None;
        if git::is_repo(&self.root) {
            let extra = if git::head_matches(&self.root, file, &original) {
                String::new()
            } else {
                format!(
                    " The commit will also include the changes you hadn't committed yet in {}.",
                    file.display()
                )
            };
            let q = format!(
                "Commit it on a new branch camilla/{}?{extra}",
                git::slug(task)
            );
            if ui.confirm(&q) {
                let previous =
                    git::current_branch(&self.root).unwrap_or_else(|| "a detached HEAD".into());
                match git::commit_on_branch(&self.root, file, task) {
                    Ok(b) => {
                        ui.info(&format!(
                            "Committed on {b}. You're on that branch now (you were on {previous})."
                        ));
                        branch = Some(b);
                    }
                    Err(e) => ui.info(&format!(
                        "The change is written, but the commit failed: {e}"
                    )),
                }
            }
        }
        Outcome::Applied {
            file: file.to_path_buf(),
            branch,
        }
    }
}

/// True if `a` beats `b`: compiles, breaks nothing, fixes more, passes more.
fn better(a: &Attempt, b: &Attempt, baseline: Option<&TestRun>) -> bool {
    let key = |x: &Attempt| {
        let syntax_ok = !matches!(x.verdict, Verdict::SyntaxError(_));
        review::score(
            baseline,
            x.outcome.as_ref().and_then(|o| o.tests.as_ref()),
            syntax_ok,
        )
    };
    key(a) > key(b)
}
