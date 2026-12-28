//! Settings. Later sources override earlier ones: built-in defaults, then the project's
//! `.camilla.toml`, then the environment (`OLLAMA_HOST`, `CAMILLA_MODEL`), then command-line flags.
//!
//! The project file may NOT set the Ollama address: a cloned repo could otherwise point the agent
//! at someone else's server and send them the user's code. The address only comes from the user's
//! own environment or flags.

use serde::Deserialize;
use std::path::Path;
use std::time::Duration;

/// How prompts are built for a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptStyle {
    /// Camilla's training format: `### Code / ### Question / ### Answer`, sent raw (no chat template).
    Raw,
    /// Stock instruct models: system + user messages through Ollama's chat endpoint and the model's template.
    Chat,
}

impl PromptStyle {
    /// Parse "raw" or "chat".
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "raw" => Ok(Self::Raw),
            "chat" => Ok(Self::Chat),
            other => Err(format!("prompt style must be raw or chat, not {other:?}")),
        }
    }

    /// Raw for Camilla models (trained on that format), chat for everything else.
    pub fn default_for(model: &str) -> Self {
        if model.to_ascii_lowercase().starts_with("camilla") {
            Self::Raw
        } else {
            Self::Chat
        }
    }
}

/// Everything the agent needs to know about the model, the sandbox and the retry policy.
#[derive(Clone, Debug)]
pub struct Config {
    /// Ollama base URL, e.g. `http://localhost:11434`.
    pub ollama_url: String,
    /// Ollama model name, e.g. `camilla` or `qwen2.5-coder:7b-instruct-q4_K_M`.
    pub model: String,
    /// Prompt format; `None` = pick from the model name ([`PromptStyle::default_for`]).
    pub prompt_style: Option<PromptStyle>,
    /// 0 = greedy, reproducible answers.
    pub temperature: f32,
    /// Separate from `/ask`'s 1.3, which may hurt code (names repeat); compared in Phase 2.
    pub repeat_penalty: f32,
    /// Context window the model is run with; the prompt budget is derived from it.
    pub num_ctx: u32,
    /// Answer length limit, so a looping model stops.
    pub num_predict: u32,
    /// Longest a single model answer may take.
    pub answer_timeout: Duration,
    /// The project's test command, run inside the sandbox from the project root.
    pub test_command: String,
    /// Longest one sandbox run (syntax check + tests) may take.
    pub test_timeout: Duration,
    /// Docker image the sandbox runs (built by `camilla-agent --setup-sandbox`).
    pub sandbox_image: String,
    /// Attempts per round (the first try plus retries).
    pub max_attempts: usize,
}

/// The default sandbox image: python:3.12-slim plus pytest and hypothesis.
pub const DEFAULT_SANDBOX_IMAGE: &str = "camilla-agent-python:1";
/// The default test command (`-rA` prints one PASSED/FAILED line per test, which the sandbox parses;
/// no cache plugin, since the project copy is the only writable place).
pub const DEFAULT_TEST_COMMAND: &str = "python -m pytest -q -rA --tb=short -p no:cacheprovider";

impl Default for Config {
    fn default() -> Self {
        Self {
            ollama_url: "http://localhost:11434".into(),
            model: "camilla".into(),
            prompt_style: None,
            temperature: 0.0,
            repeat_penalty: 1.1,
            num_ctx: 4096,
            num_predict: 1024,
            answer_timeout: Duration::from_secs(600),
            test_command: DEFAULT_TEST_COMMAND.into(),
            test_timeout: Duration::from_secs(120),
            sandbox_image: DEFAULT_SANDBOX_IMAGE.into(),
            max_attempts: 3,
        }
    }
}

/// The keys `.camilla.toml` may set. Unknown keys (including `ollama_url`) are rejected.
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ProjectFile {
    model: Option<String>,
    prompt_style: Option<String>,
    temperature: Option<f32>,
    repeat_penalty: Option<f32>,
    num_ctx: Option<u32>,
    num_predict: Option<u32>,
    test_command: Option<String>,
    test_timeout_secs: Option<u64>,
}

impl Config {
    /// The prompt style to use: the configured one, else the model's default.
    pub fn style(&self) -> PromptStyle {
        self.prompt_style
            .unwrap_or_else(|| PromptStyle::default_for(&self.model))
    }

    /// Apply the project's `.camilla.toml`, if it has one. An `ollama_url` key is an error.
    pub fn apply_project_file(&mut self, project_root: &Path) -> Result<(), String> {
        let path = project_root.join(".camilla.toml");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(());
        }; // no file: nothing to apply
        self.apply_project_toml(&text)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Apply `.camilla.toml` content (split out so tests don't need a file).
    pub fn apply_project_toml(&mut self, text: &str) -> Result<(), String> {
        let f: ProjectFile = toml::from_str(text).map_err(|e| {
            let msg = e.to_string();
            if msg.contains("ollama_url") {
                "ollama_url can't be set by the project (it would decide where your code is sent); \
                 use OLLAMA_HOST or --ollama-url"
                    .to_string()
            } else {
                msg
            }
        })?;
        if let Some(v) = f.model {
            self.model = v;
        }
        if let Some(v) = f.prompt_style {
            self.prompt_style = Some(PromptStyle::parse(&v)?);
        }
        if let Some(v) = f.temperature {
            self.temperature = v;
        }
        if let Some(v) = f.repeat_penalty {
            self.repeat_penalty = v;
        }
        if let Some(v) = f.num_ctx {
            self.num_ctx = v;
        }
        if let Some(v) = f.num_predict {
            self.num_predict = v;
        }
        if let Some(v) = f.test_command {
            self.test_command = v;
        }
        if let Some(v) = f.test_timeout_secs {
            self.test_timeout = Duration::from_secs(v);
        }
        Ok(())
    }

    /// Apply `OLLAMA_HOST` and `CAMILLA_MODEL` from the environment.
    pub fn apply_env(&mut self) {
        if let Ok(host) = std::env::var("OLLAMA_HOST") {
            if !host.trim().is_empty() {
                self.ollama_url = normalize_url(&host);
            }
        }
        if let Ok(model) = std::env::var("CAMILLA_MODEL") {
            if !model.trim().is_empty() {
                self.model = model.trim().to_string();
            }
        }
    }

    /// Tokens the prompt may use: the context window minus the answer limit and a safety margin.
    pub fn prompt_budget_tokens(&self) -> usize {
        (self.num_ctx as usize)
            .saturating_sub(self.num_predict as usize)
            .saturating_sub(256)
    }
}

/// Accept Ollama's `OLLAMA_HOST` forms (`host:port`, `http://host:port`, `0.0.0.0`) as a base URL.
pub fn normalize_url(raw: &str) -> String {
    let mut url = raw.trim().trim_end_matches('/').to_string();
    if !url.starts_with("http://") && !url.starts_with("https://") {
        url = format!("http://{url}");
    }
    let host_part = url.split("://").nth(1).unwrap_or("");
    if !host_part.contains(':') {
        url.push_str(":11434"); // Ollama's default port when only a host is given
    }
    url.replace("://0.0.0.0", "://127.0.0.1") // 0.0.0.0 is a listen address, not one to connect to
}

/// Test mod to check impl and whatnot. Also shows default value for some attributes.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_file_overrides_defaults() {
        let mut c = Config::default();
        c.apply_project_toml("model = \"qwen\"\ntest_command = \"pytest -x\"\nnum_predict = 512\n")
            .unwrap();
        assert_eq!(c.model, "qwen");
        assert_eq!(c.test_command, "pytest -x");
        assert_eq!(c.num_predict, 512);
        assert_eq!(c.style(), PromptStyle::Chat); // not a camilla model
    }

    #[test]
    fn project_file_cannot_set_the_ollama_address() {
        let mut c = Config::default();
        let err = c
            .apply_project_toml("ollama_url = \"http://evil.example:11434\"\n")
            .unwrap_err();
        assert!(err.contains("can't be set by the project"), "{err}");
        assert_eq!(c.ollama_url, "http://localhost:11434");
    }

    #[test]
    fn ollama_host_forms_are_normalized() {
        assert_eq!(normalize_url("127.0.0.1:11434"), "http://127.0.0.1:11434");
        assert_eq!(normalize_url("http://box:9999/"), "http://box:9999");
        assert_eq!(normalize_url("0.0.0.0"), "http://127.0.0.1:11434");
    }

    #[test]
    fn camilla_models_use_the_raw_format() {
        assert_eq!(PromptStyle::default_for("camilla"), PromptStyle::Raw);
        assert_eq!(
            PromptStyle::default_for("Camilla-7b:latest"),
            PromptStyle::Raw
        );
        assert_eq!(
            PromptStyle::default_for("qwen2.5-coder:7b"),
            PromptStyle::Chat
        );
    }
}
