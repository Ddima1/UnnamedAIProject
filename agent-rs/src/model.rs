//! What the agent needs from a model: complete a prompt, stoppable by a cancel. The model only
//! ever returns text; it can't run commands or choose them.

use crate::cancel::Cancel;
use crate::config::PromptStyle;

/// One request, already formatted for the model's prompt style.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelRequest {
    pub style: PromptStyle,
    /// System message (chat style only).
    pub system: Option<String>,
    /// The raw prompt (raw style) or the user message (chat style).
    pub prompt: String,
    /// Stop strings (raw style).
    pub stop: Vec<String>,
}

/// Why a model call produced no answer.
#[derive(Debug, PartialEq, Eq)]
pub enum ModelError {
    /// The user cancelled (Ctrl+C).
    Cancelled,
    /// The answer took longer than the configured timeout.
    Timeout,
    /// The model can't be reached or doesn't exist (a setup problem, not worth retrying).
    Unavailable(String),
    /// The model answered with an error.
    Failed(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => write!(f, "cancelled"),
            Self::Timeout => write!(f, "the model took too long to answer"),
            Self::Unavailable(m) | Self::Failed(m) => write!(f, "{m}"),
        }
    }
}

/// A text model.
pub trait Model: Send {
    /// A name for messages and results ("camilla", "fake", ...).
    fn name(&self) -> String;
    /// Complete the request; blocks until done, failed, timed out or cancelled.
    fn generate(&self, req: &ModelRequest, cancel: &Cancel) -> Result<String, ModelError>;
}
