mod avatar_cmd;
mod curiosity_cmd;
mod doctor;
mod explore_cmd;
mod heartbeat_cmd;
mod hook;
mod items_cmd;
mod loop_cmd;
mod memory_cmd;
mod mind_cmd;
mod outbox_cmd;
mod proactive_cmd;
mod proxy_cmd;
mod release_cmd;
mod render_cmd;
mod runtime_cmd;
mod sandbox_cmd;
mod trace_cmd;
mod web_cmd;

use clap::{Parser, Subcommand};
use std::process::ExitCode;

#[derive(Debug, Parser)]
#[command(
    name = "rusty-ai",
    version,
    about = "Cross-platform Rust control plane for rusty-ai"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Read-only environment, GPU, repo, release, and DB health audit.
    Doctor(doctor::DoctorArgs),
    /// Release manifest and artifact integrity checks.
    Release(release_cmd::ReleaseArgs),
    /// Cross-platform Git safety hooks.
    Hook(hook::HookArgs),
    /// Event-sourced HITL items tracker stored in state.db.
    Items(items_cmd::ItemsArgs),
    /// List, inspect, check status of, and resume anti-rot loop runs in state.db.
    Loop(loop_cmd::LoopArgs),
    /// Start supervised llama-server and/or loopback trace proxy.
    Start(runtime_cmd::StartArgs),
    /// Stop supervised runtime components cleanly and report reclaimed VRAM.
    Stop(runtime_cmd::StopArgs),
    /// Inspect live supervisor/inference/proxy identity, health, VRAM, and crash-brake state.
    Status(runtime_cmd::StatusArgs),
    /// Run the standalone loopback OpenAI-compatible trace & safety proxy.
    Proxy(proxy_cmd::ProxyArgs),
    /// List, inspect, tag, and export captured LLM traces.
    Trace(trace_cmd::TraceArgs),
    /// Run the stdio JSON-RPC 2.0 MCP server for Git-safe hybrid memory and HITL items.
    McpMemory(memory_cmd::McpMemoryArgs),
    /// Run the stdio JSON-RPC 2.0 MCP server for avatar motion control (offline/headless; live UI uses `rusty-ai web` `/mcp`).
    McpAvatar(avatar_cmd::McpAvatarArgs),
    /// Direct CLI helpers for CPU-only hybrid memory indexing, search, read, forget, and migration.
    Memory(memory_cmd::MemoryArgs),
    /// Inspect Rusty's sovereign identity, live mind state, and assembled system prompt.
    Mind(mind_cmd::MindArgs),
    /// Render gitignored dsh configs pointing to rusty-ai-proxy and rusty-ai mcp-memory only.
    RenderConfigs(render_cmd::RenderConfigsArgs),
    /// Run tool-free nightly memory reflection onto a non-main branch (or --dry-run).
    Reflect(proactive_cmd::ReflectArgs),
    /// Run a read-only proactive daily brief with optional --precheck gate.
    Brief(proactive_cmd::BriefArgs),
    /// Manage Rusty's persistent curiosity queue in state.db.
    Curiosity(curiosity_cmd::CuriosityArgs),
    /// Run an autonomous, read-only-evidence curiosity exploration pulse.
    Explore(explore_cmd::ExploreArgs),
    /// Run a unified autonomous heartbeat pulse (optional precheck, optional explore, initiative gate).
    Heartbeat(heartbeat_cmd::HeartbeatArgs),
    /// Inspect, read, dismiss, or clear Rusty's proactive outbox pings.
    Outbox(outbox_cmd::OutboxArgs),
    /// Generate-only OS scheduler templates (never auto-registers tasks).
    Schedule(proactive_cmd::ScheduleArgs),
    /// Manage and run commands inside the isolated bwrap execution sandbox.
    Sandbox(sandbox_cmd::SandboxArgs),
    /// Run the localhost web API and streaming chat backend (loopback-only by default).
    Web(web_cmd::WebArgs),
    /// Internal detached supervisor process entry point.
    #[command(hide = true)]
    Supervise(runtime_cmd::SuperviseArgs),
}

fn run() -> anyhow::Result<bool> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Doctor(args) => doctor::run(args),
        Commands::Release(args) => release_cmd::run(args),
        Commands::Hook(args) => hook::run(args),
        Commands::Items(args) => items_cmd::run(args).map(|()| true),
        Commands::Loop(args) => loop_cmd::run(args).map(|()| true),
        Commands::Start(args) => runtime_cmd::run_start(args),
        Commands::Stop(args) => runtime_cmd::run_stop(args),
        Commands::Status(args) => runtime_cmd::run_status(args),
        Commands::Proxy(args) => proxy_cmd::run(args).map(|()| true),
        Commands::Trace(args) => trace_cmd::run(args).map(|()| true),
        Commands::McpMemory(args) => memory_cmd::run_mcp(args).map(|()| true),
        Commands::McpAvatar(args) => avatar_cmd::run_mcp(args).map(|()| true),
        Commands::Memory(args) => memory_cmd::run_memory(args).map(|()| true),
        Commands::Mind(args) => mind_cmd::run(args).map(|()| true),
        Commands::RenderConfigs(args) => render_cmd::run(args).map(|()| true),
        Commands::Reflect(args) => proactive_cmd::run_reflect_cmd(args).map(|()| true),
        Commands::Brief(args) => proactive_cmd::run_brief_cmd(args).map(|()| true),
        Commands::Curiosity(args) => curiosity_cmd::run(args).map(|()| true),
        Commands::Explore(args) => explore_cmd::run(args).map(|()| true),
        Commands::Heartbeat(args) => heartbeat_cmd::run(args).map(|()| true),
        Commands::Outbox(args) => outbox_cmd::run(args).map(|()| true),
        Commands::Schedule(args) => proactive_cmd::run_schedule_cmd(args).map(|()| true),
        Commands::Sandbox(args) => sandbox_cmd::run(args),
        Commands::Web(args) => web_cmd::run(args).map(|()| true),
        Commands::Supervise(args) => runtime_cmd::run_supervise(args),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(err) => {
            eprintln!("ERROR: {err:#}");
            ExitCode::from(1)
        }
    }
}
