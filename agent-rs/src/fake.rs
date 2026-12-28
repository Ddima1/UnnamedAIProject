//  A scripted model and sandbox, so the tests run without Ollama or Docker
//! Test doubles. [`FakeModel`] returns scripted replies and records every prompt it was sent;
//! [`FakeSandbox`] judges a project folder with a closure instead of running anything (or is
//! unavailable, to test the "untested" path). Both are public so later phases' tests can use them.

use crate::cancel::Cancel;
use crate::model::{Model, ModelError, ModelRequest};
use crate::sandbox::{CheckOutcome, Sandbox};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// A model that answers from a script.
pub struct FakeModel {
    replies: Mutex<VecDeque<String>>,
    /// Every request received, in order (shared, so a test can read it after handing the model over).
    pub requests: Arc<Mutex<Vec<ModelRequest>>>,
}

impl FakeModel {
    /// A model that gives these replies, one per call.
    pub fn new<S: Into<String>>(replies: impl IntoIterator<Item = S>) -> Self {
        Self {
            replies: Mutex::new(replies.into_iter().map(Into::into).collect()),
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl Model for FakeModel {
    fn name(&self) -> String {
        "fake".into()
    }

    fn generate(&self, req: &ModelRequest, cancel: &Cancel) -> Result<String, ModelError> {
        if cancel.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        self.requests.lock().unwrap().push(req.clone());
        self.replies
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| ModelError::Failed("the fake model ran out of replies".into()))
    }
}

type Judge = dyn Fn(&Path, &[PathBuf]) -> CheckOutcome + Send + Sync;

/// A sandbox that judges the project folder with a closure (or is unavailable).
pub struct FakeSandbox {
    judge: Option<Box<Judge>>,
    reason: String,
    /// How many checks ran.
    pub runs: Arc<Mutex<usize>>,
}

impl FakeSandbox {
    /// A sandbox whose checks return `judge(project_dir, changed_files)`.
    pub fn new(judge: impl Fn(&Path, &[PathBuf]) -> CheckOutcome + Send + Sync + 'static) -> Self {
        Self {
            judge: Some(Box::new(judge)),
            reason: String::new(),
            runs: Arc::new(Mutex::new(0)),
        }
    }

    /// A sandbox that is never available, with this reason.
    pub fn unavailable(reason: &str) -> Self {
        Self {
            judge: None,
            reason: reason.into(),
            runs: Arc::new(Mutex::new(0)),
        }
    }
}

impl Sandbox for FakeSandbox {
    fn available(&self) -> Result<(), String> {
        if self.judge.is_some() {
            Ok(())
        } else {
            Err(self.reason.clone())
        }
    }

    fn check(
        &self,
        project_dir: &Path,
        changed: &[PathBuf],
        _cmd: &str,
        _timeout: Duration,
    ) -> Result<CheckOutcome, String> {
        let judge = self.judge.as_ref().ok_or_else(|| self.reason.clone())?;
        *self.runs.lock().unwrap() += 1;
        Ok(judge(project_dir, changed))
    }
}
