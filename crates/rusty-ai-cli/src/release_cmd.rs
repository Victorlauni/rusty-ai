use clap::{Args, Subcommand};
use rusty_ai_core::config::{display_path, strip_verbatim_prefix, EnvStore, WorkspacePaths};
use rusty_ai_core::release::{ArtifactVerificationReport, ReleaseManifest};
use serde::Serialize;
use std::path::PathBuf;

#[derive(Debug, Args)]
pub struct ReleaseArgs {
    #[command(subcommand)]
    pub command: ReleaseCommands,
}

#[derive(Debug, Subcommand)]
pub enum ReleaseCommands {
    /// Validate agent-release.yaml and verify pinned artifact SHA-256 digests.
    Check(ReleaseCheckArgs),
}

#[derive(Debug, Args)]
pub struct ReleaseCheckArgs {
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
struct ReleaseCheckReport {
    ok: bool,
    manifest_path: PathBuf,
    release_id: String,
    model_alias: String,
    verification: ArtifactVerificationReport,
}

pub fn run(args: ReleaseArgs) -> anyhow::Result<bool> {
    match args.command {
        ReleaseCommands::Check(check_args) => run_check(check_args),
    }
}

fn run_check(args: ReleaseCheckArgs) -> anyhow::Result<bool> {
    let base_paths = WorkspacePaths::resolve(args.root.as_deref())?;
    let env = EnvStore::load(&base_paths.env_file)?;
    let paths = base_paths.with_env(&env);

    let manifest = ReleaseManifest::load(&paths.release_manifest)?;
    manifest.validate()?;

    let mut verification = manifest.verify_artifacts(&paths.agent_dir, false);
    for check in &mut verification.checks {
        check.path = strip_verbatim_prefix(&check.path);
    }
    let report = ReleaseCheckReport {
        ok: verification.ok,
        manifest_path: strip_verbatim_prefix(&paths.release_manifest),
        release_id: manifest.release_id,
        model_alias: manifest.inference.model_alias,
        verification,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "=== rusty-ai Release Check ({}) ===",
            report.release_id
        );
        println!("Manifest: {}", display_path(&report.manifest_path));
        println!("Model:    {}", report.model_alias);
        for c in &report.verification.checks {
            println!(
                "  [{}] {}: {} ({})",
                c.status.to_ascii_uppercase(),
                c.name,
                c.detail,
                display_path(&c.path)
            );
        }
        println!(
            "Result: {}",
            if report.ok { "PASS" } else { "FAIL" }
        );
    }

    Ok(report.ok)
}
