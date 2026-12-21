// Camilla desktop app.
// Starts the serve-rs server (POST /ask, POST /command, static page) on a random

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")] // no console window on Windows

use std::path::PathBuf;
use tauri::{path::BaseDirectory, Manager, WebviewUrl, WebviewWindowBuilder};

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let static_dir = resolve_static_dir(app)?;

            let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            let addr = listener.local_addr()?;

            tauri::async_runtime::spawn(async move {
                if let Err(e) = serve_rs::serve(listener, static_dir).await {
                    eprintln!("[camilla] server stopped: {e}");
                }
            });

            let url = format!("http://{addr}/").parse()?;
            WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                .title("Camilla · UAIP")
                .inner_size(1280.0, 800.0)
                .min_inner_size(720.0, 480.0)
                .build()?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running Camilla");
}

/// Where the page's files are: the bundled resource dir, or serve-rs/static in a dev checkout.
fn resolve_static_dir(app: &tauri::App) -> tauri::Result<PathBuf> {
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../serve-rs/static");
    if cfg!(debug_assertions) && source.join("index.html").exists() {
        return Ok(source);
    }
    let bundled = app.path().resolve("static", BaseDirectory::Resource)?;
    if bundled.join("index.html").exists() {
        return Ok(bundled);
    }
    Ok(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../serve-rs/static")) // dev fallback: `cargo run` from a checkout
}
