use anyhow::Context;
use clap::Args;

#[derive(Debug, Args)]
pub struct McpAvatarArgs {}

/// Run the offline/headless stdio MCP server for avatar motion control.
/// A live console UI (browser SSE subscriber) must connect to `rusty-ai web`'s `/mcp` endpoint
/// instead, because stdio owns a separate in-process bus.
pub fn run_mcp(_args: McpAvatarArgs) -> anyhow::Result<()> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("failed to build tokio runtime for avatar MCP")?;
    let host = rusty_ai_avatar::AvatarHost::new();
    rt.block_on(rusty_ai_avatar::serve_stdio(host))
        .context("avatar MCP stdio server failed")?;
    Ok(())
}
