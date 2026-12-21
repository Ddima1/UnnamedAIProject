mod parse_command;

use axum::{routing::post, Router, Json, response::Response, body::Body};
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
struct OllamaChunk { #[serde(default)] response: String }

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

    let ollama = reqwest::Client::new()
        .post("http://localhost:11434/api/generate")
        .json(&ollama_req)
        .send()
        .await
        .expect("Ollama request failed");

    // turn Ollama's NDJSON byte-stream into a stream of plain answer-text chunks
    let stream = ollama.bytes_stream().map(|chunk| {
        let bytes = chunk.map_err(std::io::Error::other)?;
        let text = String::from_utf8_lossy(&bytes);
        let mut out = String::new();
        for line in text.lines() {
            if let Ok(c) = serde_json::from_str::<OllamaChunk>(line) {
                out.push_str(&c.response);
            }
        }
        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(out))
    });

    Response::builder()
        .header("Content-Type", "text/plain; charset=utf-8")
        .body(Body::from_stream(stream))
        .unwrap()
}

#[tokio::main]
async fn main() {
    let app = Router::new()
        .route("/ask", post(ask))
        .route("/command", post(parse_command::command))
        .fallback_service(ServeDir::new("static"));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:8080").await.unwrap();
    println!("UAIP serving on http://127.0.0.1:8080");
    axum::serve(listener, app).await.unwrap();
}