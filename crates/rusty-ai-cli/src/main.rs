mod doctor;
mod hook;
mod items_cmd;
mod proxy_cmd;
mod release_cmd;
mod runtime_cmd;
mod trace_cmd;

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
        Commands::Start(args) => runtime_cmd::run_start(args),
        Commands::Stop(args) => runtime_cmd::run_stop(args),
        Commands::Status(args) => runtime_cmd::run_status(args),
        Commands::Proxy(args) => proxy_cmd::run(args).map(|()| true),
        Commands::Trace(args) => trace_cmd::run(args).map(|()| true),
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
