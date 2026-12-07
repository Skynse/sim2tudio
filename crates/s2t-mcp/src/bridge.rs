//! `sim2tudio mcp`: for MCP clients that only start stdio servers. It pipes the client's stdio to the window's HTTP
//! endpoint (rmcp's Streamable HTTP client does the sessions). It never opens the studio: with no studio open it says so
//! and exits, and the client can reconnect once the studio is up.
//! Nothing but the protocol may reach stdout.

use rmcp::service::{RoleClient, RoleServer};
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::{IntoTransport, StreamableHttpClientTransport, Transport};

use crate::endpoint::{self, Endpoint};

pub fn run() -> i32 {
    let runtime = match tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("sim2tudio mcp: {e}");
            return 1;
        }
    };
    runtime.block_on(async {
        let endpoint = match reach().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("sim2tudio mcp: {e}");
                return 1;
            }
        };
        pipe(endpoint).await;
        0
    })
}

/// Copies messages both ways until either side closes.
async fn pipe(endpoint: Endpoint) {
    let config = StreamableHttpClientTransportConfig::with_uri(endpoint.url).auth_header(endpoint.token);
    let mut studio: StreamableHttpClientTransport<reqwest::Client> = StreamableHttpClientTransport::from_config(config);
    let mut client = IntoTransport::<RoleServer, _, _>::into_transport((tokio::io::stdin(), tokio::io::stdout()));
    loop {
        tokio::select! {
            msg = Transport::<RoleServer>::receive(&mut client) => match msg {
                Some(msg) => if Transport::<RoleClient>::send(&mut studio, msg).await.is_err() { break },
                None => break,
            },
            msg = Transport::<RoleClient>::receive(&mut studio) => match msg {
                Some(msg) => if Transport::<RoleServer>::send(&mut client, msg).await.is_err() { break },
                None => break,
            },
        }
    }
    let _ = Transport::<RoleClient>::close(&mut studio).await;
}

/// The open window's endpoint.
async fn reach() -> Result<Endpoint, String> {
    let port = endpoint::port();
    if tokio::net::TcpStream::connect(("127.0.0.1", port)).await.is_err() {
        return Err(format!(
            "sim2tudio isn't open (nothing on 127.0.0.1:{port}). Start it (cargo run --release -p s2t-ui), then reconnect."
        ));
    }
    endpoint::read().ok_or_else(|| format!("sim2tudio is listening but {} is missing", endpoint::info_path().display()))
}
