//! Ollama client. Unlike `serve-rs`'s `ask()`, it buffers the raw bytes and only parses complete lines,
//! so neither a JSON line nor a multi-byte character can be cut at a chunk edge. Every answer has a
//! token limit (`num_predict`), a timeout, and stops as soon as the cancel flag is set.

use crate::cancel::Cancel;
use crate::config::{Config, PromptStyle};
use crate::model::{Model, ModelError, ModelRequest};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::time::Duration;

/// Splits a byte stream into complete newline-terminated lines (Ollama's NDJSON).
#[derive(Default)]
pub struct LineDecoder {
    buf: Vec<u8>,
}

impl LineDecoder {
    /// Add a chunk; returns every line it completed (without the newline, empty lines skipped).
    pub fn push(&mut self, chunk: &[u8]) -> Vec<Vec<u8>> {
        self.buf.extend_from_slice(chunk);
        let mut lines = Vec::new();
        while let Some(pos) = self.buf.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.buf.drain(..=pos).collect();
            let line = &line[..line.len() - 1];
            if !line.iter().all(u8::is_ascii_whitespace) {
                lines.push(line.to_vec());
            }
        }
        lines
    }

    /// Whatever is left once the stream ends (a last line without a newline), if anything.
    pub fn finish(self) -> Option<Vec<u8>> {
        (!self.buf.iter().all(u8::is_ascii_whitespace)).then_some(self.buf)
    }
}

/// Text from one decoded Ollama line: `(text, done)`; an `error` field becomes an Err.
fn read_line(line: &[u8]) -> Result<(String, bool), ModelError> {
    let v: Value = serde_json::from_slice(line)
        .map_err(|e| ModelError::Failed(format!("unreadable reply from Ollama: {e}")))?;
    if let Some(err) = v.get("error").and_then(Value::as_str) {
        return Err(ModelError::Failed(format!("Ollama: {err}")));
    }
    let text = v
        .get("response")
        .and_then(Value::as_str) // /api/generate
        .or_else(|| {
            v.get("message")
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
        }) // /api/chat
        .unwrap_or("")
        .to_string();
    Ok((
        text,
        v.get("done").and_then(Value::as_bool).unwrap_or(false),
    ))
}

/// A model served by Ollama.
pub struct OllamaModel {
    cfg: Config,
    client: reqwest::Client,
    rt: tokio::runtime::Handle,
}

impl OllamaModel {
    /// A client for `cfg.model` at `cfg.ollama_url`, running its requests on `rt`.
    pub fn new(cfg: &Config, rt: tokio::runtime::Handle) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            cfg: cfg.clone(),
            client,
            rt,
        })
    }

    /// Check that Ollama answers and has the model, before the user types a task.
    pub fn check(&self) -> Result<(), String> {
        let url = format!("{}/api/tags", self.cfg.ollama_url);
        let model = self.cfg.model.clone();
        self.rt.block_on(async {
            let resp = self.client.get(&url).timeout(Duration::from_secs(10)).send().await
                .map_err(|e| format!("can't reach Ollama at {} ({e}). Is it running?", self.cfg.ollama_url))?;
            let v: Value = resp.json().await.map_err(|e| format!("unexpected reply from Ollama: {e}"))?;
            let names: Vec<String> = v.get("models").and_then(Value::as_array).into_iter().flatten()
                .filter_map(|m| m.get("name").and_then(Value::as_str).map(str::to_string))
                .collect();
            let wanted = if model.contains(':') { model.clone() } else { format!("{model}:latest") };
            if names.iter().any(|n| *n == model || *n == wanted) {
                Ok(())
            } else {
                Err(format!("Ollama has no model {model:?} (it has: {}). For Camilla: ollama create camilla -f Modelfile",
                            if names.is_empty() { "none".into() } else { names.join(", ") }))
            }
        })
    }

    fn body(&self, req: &ModelRequest) -> (String, Value) {
        let mut options = json!({
            "temperature": self.cfg.temperature,
            "repeat_penalty": self.cfg.repeat_penalty,
            "num_ctx": self.cfg.num_ctx,
            "num_predict": self.cfg.num_predict,
        });
        match req.style {
            PromptStyle::Raw => {
                options["stop"] = json!(req.stop);
                (
                    format!("{}/api/generate", self.cfg.ollama_url),
                    json!({"model": self.cfg.model, "prompt": req.prompt, "raw": true, "stream": true, "options": options}),
                )
            }
            PromptStyle::Chat => {
                let mut messages = Vec::new();
                if let Some(system) = &req.system {
                    messages.push(json!({"role": "system", "content": system}));
                }
                messages.push(json!({"role": "user", "content": req.prompt}));
                (
                    format!("{}/api/chat", self.cfg.ollama_url),
                    json!({"model": self.cfg.model, "messages": messages, "stream": true, "options": options}),
                )
            }
        }
    }

    async fn stream(&self, req: &ModelRequest) -> Result<String, ModelError> {
        let (url, body) = self.body(req);
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| {
                ModelError::Unavailable(format!(
                    "can't reach Ollama at {} ({e}). Is it running?",
                    self.cfg.ollama_url
                ))
            })?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            let msg = serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|v| v.get("error").and_then(Value::as_str).map(str::to_string))
                .unwrap_or(text);
            return Err(if status == reqwest::StatusCode::NOT_FOUND {
                ModelError::Unavailable(format!("Ollama: {msg}"))
            } else {
                ModelError::Failed(format!("Ollama returned {status}: {msg}"))
            });
        }
        let mut decoder = LineDecoder::default();
        let mut answer = String::new();
        let mut bytes = resp.bytes_stream();
        while let Some(chunk) = bytes.next().await {
            let chunk = chunk.map_err(|e| {
                ModelError::Failed(format!("the stream from Ollama broke off: {e}"))
            })?;
            for line in decoder.push(&chunk) {
                let (text, done) = read_line(&line)?;
                answer.push_str(&text);
                if done {
                    return Ok(answer);
                }
            }
        }
        if let Some(rest) = decoder.finish() {
            answer.push_str(&read_line(&rest)?.0);
        }
        Ok(answer)
    }
}

impl Model for OllamaModel {
    fn name(&self) -> String {
        self.cfg.model.clone()
    }

    fn generate(&self, req: &ModelRequest, cancel: &Cancel) -> Result<String, ModelError> {
        if cancel.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        self.rt.block_on(async {
            tokio::select! {
                _ = cancel.cancelled() => Err(ModelError::Cancelled),   // dropping the request closes the connection
                r = tokio::time::timeout(self.cfg.answer_timeout, self.stream(req)) => r.unwrap_or(Err(ModelError::Timeout)),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_split_across_chunks_are_kept_whole() {
        let mut d = LineDecoder::default();
        let full =
            "{\"response\":\"caf\u{e9} \"}\n{\"response\":\"ok\",\"done\":true}\n".as_bytes();
        let mut lines = Vec::new();
        for chunk in full.chunks(3) {
            // splits JSON lines and the 2-byte é
            lines.extend(d.push(chunk));
        }
        assert!(d.finish().is_none());
        let texts: Vec<String> = lines.iter().map(|l| read_line(l).unwrap().0).collect();
        assert_eq!(texts.concat(), "caf\u{e9} ok");
    }

    #[test]
    fn a_last_line_without_newline_is_read() {
        let mut d = LineDecoder::default();
        assert!(d.push(b"{\"response\":\"x\"}").is_empty());
        assert_eq!(read_line(&d.finish().unwrap()).unwrap().0, "x");
    }

    #[test]
    fn chat_lines_and_errors() {
        assert_eq!(
            read_line(br#"{"message":{"role":"assistant","content":"hi"},"done":false}"#).unwrap(),
            ("hi".into(), false)
        );
        assert!(matches!(
            read_line(br#"{"error":"model not found"}"#),
            Err(ModelError::Failed(_))
        ));
    }
}
