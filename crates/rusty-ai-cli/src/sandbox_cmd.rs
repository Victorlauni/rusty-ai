use anyhow::{bail, Context};
use clap::{Args, Subcommand};
use rusty_ai_sandbox::{run_check, run_sandboxed, SandboxConfig, SandboxProfile};
use std::path::PathBuf;
use std::time::Duration;

#[derive(Debug, Args)]
pub struct SandboxArgs {
    #[command(subcommand)]
    pub command: SandboxCommand,
}

#[derive(Debug, Subcommand)]
pub enum SandboxCommand {
    /// Run a self-check probe against the host bwrap runtime.
    Check(CheckArgs),
    /// Execute a command inside the isolated bwrap sandbox.
    Exec(ExecArgs),
    /// Serve the SSRF-hardened egress proxy over a Unix domain socket.
    #[cfg(unix)]
    ProxyServe(ProxyServeArgs),
}

#[derive(Debug, Args)]
pub struct CheckArgs {
    /// WSL2 distribution name (Windows only; defaults to FedoraLinux-43).
    #[arg(long)]
    pub wsl_distro: Option<String>,
    /// Emit JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct ExecArgs {
    /// Sandbox network profile: 'offline' (default) or 'egress'.
    #[arg(long, default_value = "offline")]
    pub profile: String,
    /// Optional host directory to bind-mount at /work.
    #[arg(long)]
    pub workdir: Option<PathBuf>,
    /// Mount --workdir read-only inside the jail.
    #[arg(long)]
    pub readonly: bool,
    /// Allowed egress hostname or '*.example.com' suffix (repeatable).
    #[arg(long = "allow-host")]
    pub allow_hosts: Vec<String>,
    /// Wall-clock timeout in seconds (clamped to 1..=600).
    #[arg(long, default_value_t = 30)]
    pub timeout_secs: u64,
    /// Maximum captured bytes per output stream (clamped to 1024..=1048576).
    #[arg(long, default_value_t = 65536)]
    pub max_output_bytes: usize,
    /// WSL2 distribution name (Windows only; defaults to FedoraLinux-43).
    #[arg(long)]
    pub wsl_distro: Option<String>,
    /// Emit JSON output.
    #[arg(long)]
    pub json: bool,
    /// Command and arguments to execute inside the sandbox.
    #[arg(last = true, required = true)]
    pub cmd: Vec<String>,
}

#[cfg(unix)]
#[derive(Debug, Args)]
pub struct ProxyServeArgs {
    /// Path to the Unix domain socket (created with mode 0600).
    #[arg(long)]
    pub socket: PathBuf,
    /// Allowed egress hostname or '*.example.com' suffix (repeatable).
    #[arg(long = "allow-host")]
    pub allow_hosts: Vec<String>,
}

pub fn run(args: SandboxArgs) -> anyhow::Result<bool> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("failed to initialize tokio runtime")?;

    match args.command {
        SandboxCommand::Check(check_args) => rt.block_on(run_check_cmd(check_args)),
        SandboxCommand::Exec(exec_args) => rt.block_on(run_exec_cmd(exec_args)),
        #[cfg(unix)]
        SandboxCommand::ProxyServe(proxy_args) => {
            rt.block_on(run_proxy_serve_cmd(proxy_args)).map(|()| true)
        }
    }
}

async fn run_check_cmd(args: CheckArgs) -> anyhow::Result<bool> {
    let mut cfg = SandboxConfig::default();
    if let Some(d) = args.wsl_distro {
        cfg.wsl_distro = d;
    }
    let report = run_check(&cfg).await;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("backend: {}", report.backend);
        if let Some(d) = &report.wsl_distro {
            println!("wsl_distro: {d}");
        }
        println!(
            "bwrap: {}",
            report.bwrap_version.as_deref().unwrap_or("missing")
        );
        println!(
            "socat: {}",
            report.socat_version.as_deref().unwrap_or("missing")
        );
        if let Some(ns) = report.max_user_namespaces {
            println!("max_user_namespaces: {ns}");
        }
        println!(
            "isolation: mnt_c_absent={} wsl_run_absent={} work_writable={} usr_readonly={} network_unreachable={}",
            report.mnt_c_absent,
            report.wsl_run_absent,
            report.work_writable,
            report.usr_readonly,
            report.network_unreachable
        );
        println!("offline_ready: {}", report.offline_ready);
        println!(
            "egress_ready: {} ({})",
            report.egress_ready, report.egress_note
        );
        for err in &report.errors {
            eprintln!("error: {err}");
        }
    }
    Ok(report.offline_ready)
}

async fn run_exec_cmd(args: ExecArgs) -> anyhow::Result<bool> {
    let profile: SandboxProfile = args.profile.parse()?;
    let mut cfg = SandboxConfig {
        profile,
        workdir: args.workdir,
        workdir_writable: !args.readonly,
        allow_hosts: args.allow_hosts,
        timeout: Duration::from_secs(args.timeout_secs),
        max_output_bytes: args.max_output_bytes,
        ..SandboxConfig::default()
    };
    if let Some(d) = args.wsl_distro {
        cfg.wsl_distro = d;
    }

    let result = run_sandboxed(&cfg, &args.cmd).await?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&result)?);
    } else {
        if !result.stdout.is_empty() {
            print!("{}", result.stdout);
            if !result.stdout.ends_with('\n') {
                println!();
            }
        }
        if !result.stderr.is_empty() {
            eprint!("{}", result.stderr);
            if !result.stderr.ends_with('\n') {
                eprintln!();
            }
        }
        if result.timed_out {
            bail!("sandbox command timed out after {}ms", result.duration_ms);
        }
    }
    Ok(!result.timed_out && result.exit_code == 0)
}

#[cfg(unix)]
async fn run_proxy_serve_cmd(args: ProxyServeArgs) -> anyhow::Result<()> {
    // On Linux, ensure proxy-serve dies immediately if its parent wrapper exits.
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn prctl(option: i32, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> i32;
        }
        const PR_SET_PDEATHSIG: i32 = 1;
        const SIGKILL: usize = 9;
        unsafe {
            let _ = prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0);
        }
    }
    let mut normalized = Vec::with_capacity(args.allow_hosts.len());
    for h in &args.allow_hosts {
        normalized.push(rusty_ai_sandbox::validate_allow_host(h)?);
    }
    let policy = rusty_ai_sandbox::EgressPolicy::new(normalized);
    rusty_ai_sandbox::EgressProxy::serve_unix_socket(&args.socket, policy).await?;
    Ok(())
}
