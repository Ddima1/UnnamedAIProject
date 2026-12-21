//  Handlers and routes moved to src/lib.rs
// Tauri desktop app (desktop/) can run the same server.
// This binary still serves the browser UI on :8080.

#[tokio::main]
async fn main() {
    let listener = std::net::TcpListener::bind("127.0.0.1:8080").unwrap(); // std listener, handed to serve_rs::serve
    println!("UAIP serving on http://127.0.0.1:8080");
    serve_rs::serve(listener, "static").await.unwrap();
}
