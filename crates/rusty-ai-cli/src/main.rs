mod doctor;
mod hook;
mod items_cmd;
mod release_cmd;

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
}

fn run() -> anyhow::Result<bool> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Doctor(args) => doctor::run(args),
        Commands::Release(args) => release_cmd::run(args),
        Commands::Hook(args) => hook::run(args),
        Commands::Items(args) => items_cmd::run(args).map(|()| true),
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
