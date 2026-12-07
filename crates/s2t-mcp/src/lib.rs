//! sim2tudio's MCP extension. The studio serves MCP over Streamable HTTP on `127.0.0.1` (port 47341, or
//! `S2T_MCP_PORT`), and writes its URL and bearer token to `mcp.json` in `~/.sim2tudio`; the status bar shows
//! whether it's serving and what an agent is doing. `sim2tudio mcp` is the stdio side for clients that only start
//! stdio servers: it pipes to that endpoint while the studio is open. Everything it does goes through `s2t_api`, so
//! an agent's edits are undoable like the user's.
//!
//! `S2T_MCP=0` keeps the studio from serving.

mod args;
mod bridge;
mod endpoint;
mod monitor;
mod server;
mod tools;

use std::sync::Arc;

use s2t_api::{Extension, StudioApi};

/// The MCP extension, for the studio's extension list.
pub struct Mcp;

impl Extension for Mcp {
    fn name(&self) -> &'static str {
        "mcp"
    }

    fn run_cli(&self, args: &[String]) -> Option<i32> {
        (args.first().map(String::as_str) == Some("mcp")).then(bridge::run)
    }

    fn start(&self, api: Arc<dyn StudioApi>) {
        if std::env::var_os("S2T_MCP").is_some_and(|v| v == "0") {
            return;
        }
        server::spawn(api);
    }
}
