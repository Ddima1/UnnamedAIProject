mod parse_command;

use std::path::PathBuf;
use axum::{routing::{get, post}, Router, Json, response::Response, body::Body};
use serde::{Deserialize, Serialize};
use tower_http::services::ServeDir;
use futures_util::StreamExt;

#[derive(Deserialize)]
struct AskRequest { code: String, question: Option<String>, language: Option<String> }
#[derive(Serialize)]
struct OllamaRequest { model: String, prompt: String, raw: bool, stream: bool, options: OllamaOptions }
#[derive(Serialize)]
struct OllamaOptions { temperature: f32, repeat_penalty: f32 }

// one streamed line from Ollama
#[derive(Deserialize)]
struct OllamaChunk { #[serde(default)] response: String, #[serde(default)] error: Option<String> }

async fn ask(Json(req): Json<AskRequest>) -> Response {
    let question = req.question
        .unwrap_or_else(|| "What is wrong with this code and why?".to_string());
    let header = match req.language.as_deref() {   // first-line comment naming the language, sent as part of the code
        Some("python") => "# This is a program in Python\n",
        Some("c")      => "// This is a program in C\n",
        _              => "",
    };

    let prompt = format!(
        "### Code:\n{}{}\n\n### Question:\n{}\n\n### Answer:\n",
        header, req.code,
        question
        // change the second element to 'question' in prod else "What is wrong with this code and
        // why?"
    );

    let ollama_req = OllamaRequest {
        model: "camilla".to_string(),
        prompt,
        raw: true,
        stream: true,
        options: OllamaOptions { temperature: 0.0, repeat_penalty: 1.3 },
    };

    let ollama = match reqwest::Client::new()
        .post("http://localhost:11434/api/generate")
        .json(&ollama_req)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => return error_response(format!("could not reach Ollama at localhost:11434 ({e}). Is it running?")),
    };
    if !ollama.status().is_success() {
        let status = ollama.status();
        let body = ollama.text().await.unwrap_or_default();
        let msg = serde_json::from_str::<OllamaChunk>(&body).ok().and_then(|c| c.error).unwrap_or(body);
        return error_response(format!("Ollama returned {status}: {msg}"));
    }

    // turn Ollama's NDJSON byte-stream into a stream of plain answer-text chunks
    let stream = ollama.bytes_stream().map(|chunk| {
        let bytes = chunk.map_err(std::io::Error::other)?;
        let text = String::from_utf8_lossy(&bytes);
        let mut out = String::new();
        for line in text.lines() {
            if let Ok(c) = serde_json::from_str::<OllamaChunk>(line) {
                out.push_str(&c.response);
                if let Some(err) = c.error {
                    out.push_str(&format!("\n[Ollama error: {err}]"));
                }
            }
        }
        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(out))
    });

    Response::builder()
        .header("Content-Type", "text/plain; charset=utf-8")
        .body(Body::from_stream(stream))
        .unwrap()
}

/// 502 Bad Gateway with a plain-text message the page shows to the user.
fn error_response(msg: String) -> Response {
    Response::builder()
        .status(axum::http::StatusCode::BAD_GATEWAY)
        .header("Content-Type", "text/plain; charset=utf-8")
        .body(Body::from(msg))
        .unwrap()
}

/// The app's routes: POST /ask, POST /command, and the page's static files.
pub fn router(static_dir: impl Into<PathBuf>) -> Router {
    Router::new()
        .route("/ask", post(ask))
        .route("/command", post(parse_command::command))
        .route("/pwd", get(parse_command::pwd))
        .fallback_service(ServeDir::new(static_dir.into()))
}

/// Serve the app on an already-bound listener (the desktop app binds a random port first).
pub async fn serve(listener: std::net::TcpListener, static_dir: impl Into<PathBuf>) -> std::io::Result<()> {
    listener.set_nonblocking(true)?; // Tokio needs a non-blocking port
    let listener = tokio::net::TcpListener::from_std(listener)?;
    axum::serve(listener, router(static_dir)).await
}
