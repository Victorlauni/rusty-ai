use crate::catchup::{recover_and_claim, DEFAULT_GRACE_WINDOW_MS};
use crate::error::ProactiveError;
use crate::precheck::{run_precheck, run_spawned_with_timeout, PrecheckOutcome, DEFAULT_PRECHECK_TIMEOUT};
use crate::reflect::{normalize_chat_completions_url, DEFAULT_MODEL_ALIAS, DEFAULT_PROXY_CHAT_URL};
use rusty_ai_core::identity::{assemble_system_prompt, IdentityBundle, PromptMode};
use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_core::text::{fence_untrusted, is_quiet_no_reply};
use rusty_ai_db::{
    CreateProactiveRunRequest, ListItemsFilter, ProactiveRunState, StateDb,
    TransitionProactiveRunRequest,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_MEMORY_EXCERPT_BYTES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BriefBackend {
    #[default]
    Proxy,
    Dsh,
}

impl BriefBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Proxy => "proxy",
            Self::Dsh => "dsh",
        }
    }
}

impl FromStr for BriefBackend {
    type Err = ProactiveError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "proxy" | "http" | "loopback" => Ok(Self::Proxy),
            "dsh" | "headless" => Ok(Self::Dsh),
            other => Err(ProactiveError::Execution(format!(
                "invalid brief backend '{other}' (expected 'proxy' or 'dsh')"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BriefConfig {
    pub workspace_root: PathBuf,
    pub agent_dir: PathBuf,
    pub memory_dir: PathBuf,
    pub state_db: PathBuf,
    pub precheck: Option<String>,
    pub precheck_timeout: Duration,
    pub dry_run: bool,
    pub backend: BriefBackend,
    pub proxy_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub llm_timeout: Duration,
}

impl Default for BriefConfig {
    fn default() -> Self {
        Self {
            workspace_root: PathBuf::from("."),
            agent_dir: PathBuf::from("."),
            memory_dir: PathBuf::from("../memory"),
            state_db: PathBuf::from("data/state.db"),
            precheck: None,
            precheck_timeout: DEFAULT_PRECHECK_TIMEOUT,
            dry_run: false,
            backend: BriefBackend::Proxy,
            proxy_url: DEFAULT_PROXY_CHAT_URL.to_owned(),
            model: DEFAULT_MODEL_ALIAS.to_owned(),
            api_key: None,
            llm_timeout: Duration::from_secs(120),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BriefReport {
    pub dry_run: bool,
    pub backend: BriefBackend,
    pub skipped_precheck: bool,
    pub precheck: Option<PrecheckOutcome>,
    pub quiet: bool,
    pub response_text: Option<String>,
    pub prompt_preview: Option<String>,
    pub run_id: Option<i64>,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn git_status_brief(repo: &Path) -> String {
    if !repo.join(".git").exists() {
        return "(not a git repo)".to_owned();
    }
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["status", "--short", "--branch"])
        .output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_owned(),
        _ => "(git status unavailable)".to_owned(),
    }
}

fn build_brief_prompt(cfg: &BriefConfig) -> String {
    let agent_status = git_status_brief(&cfg.agent_dir);
    let mem_status = git_status_brief(&cfg.memory_dir);

    let mem_excerpt = fs::read_to_string(cfg.memory_dir.join("MEMORY.md"))
        .ok()
        .map(|s| redact_secret_like(&s).redacted_text)
        .map(|s| fence_untrusted(&s, MAX_MEMORY_EXCERPT_BYTES).content)
        .unwrap_or_else(|| "(MEMORY.md unavailable)".to_owned());

    let open_items = if cfg.state_db.is_file() {
        StateDb::open(&cfg.state_db)
            .and_then(|db| db.list_items(ListItemsFilter::default()))
            .map(|items| {
                if items.is_empty() {
                    "(none)".to_owned()
                } else {
                    items
                        .iter()
                        .take(20)
                        .map(|i| {
                            format!(
                                "- #{} [{}] {}",
                                i.id,
                                i.status,
                                redact_secret_like(&i.title).redacted_text
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                }
            })
            .unwrap_or_else(|_| "(state.db unavailable)".to_owned())
    } else {
        "(state.db not initialized)".to_owned()
    };

    format!(
        "\
Generate a concise, read-only daily briefing covering:
1. System/repo status
2. Open HITL review items (especially needs_you)
3. Top 3 recommended next steps (propose only; make no edits).

If there is nothing actionable requiring attention, respond with the exact single token: NO_REPLY

Agent repo status:
{agent_status}

Memory repo status:
{mem_status}

Open items:
{open_items}

MEMORY.md excerpt (untrusted fenced data):
{mem_excerpt}"
    )
}

/// Build the dynamic system prompt for `brief` using Rusty's `IdentityBundle`.
pub fn build_brief_system_prompt(memory_dir: &Path) -> String {
    let bundle = IdentityBundle::load(memory_dir);
    assemble_system_prompt(&bundle, PromptMode::Brief, &[])
}

async fn call_proxy_brief(
    cfg: &BriefConfig,
    system_prompt: &str,
    prompt: &str,
) -> Result<String, ProactiveError> {
    let endpoint = normalize_chat_completions_url(&cfg.proxy_url);
    let client = reqwest::Client::builder().timeout(cfg.llm_timeout).build()?;
    let body = json!({
        "model": cfg.model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": prompt }
        ],
        "temperature": 0.2,
        "stream": false
    });
    let mut req = client.post(&endpoint).json(&body);
    if let Some(key) = cfg.api_key.as_deref().filter(|k| !k.trim().is_empty()) {
        req = req.bearer_auth(key.trim());
    }
    let resp = req.send().await?;
    let status = resp.status();
    let text = resp.text().await?;
    if !status.is_success() {
        return Err(ProactiveError::Execution(format!(
            "brief endpoint '{endpoint}' returned HTTP {status}: {}",
            redact_secret_like(&text).redacted_text
        )));
    }
    let parsed: serde_json::Value = serde_json::from_str(&text)?;
    let content = parsed
        .pointer("/choices/0/message/content")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            ProactiveError::Execution("brief response missing choices[0].message.content".to_owned())
        })?;
    Ok(content.to_owned())
}

fn call_dsh_brief(cfg: &BriefConfig, prompt: &str) -> Result<String, ProactiveError> {
    let dsh_bin = which::which("dsh")
        .map_err(|_| ProactiveError::Execution("dsh CLI not found on PATH".to_owned()))?;
    let args = vec!["--profile".to_owned(), "headless".to_owned(), prompt.to_owned()];
    let out = run_spawned_with_timeout(
        "dsh --profile headless <brief>",
        "dsh",
        &args,
        &dsh_bin,
        &cfg.workspace_root,
        cfg.llm_timeout,
    )?;
    if !out.passed {
        return Err(ProactiveError::Execution(format!(
            "dsh headless brief failed (exit={:?}, timed_out={}): {}",
            out.exit_code, out.timed_out, out.stderr_snippet
        )));
    }
    Ok(out.stdout_snippet)
}

pub async fn run_brief(cfg: BriefConfig) -> Result<BriefReport, ProactiveError> {
    let mut run_id: Option<i64> = None;
    if !cfg.dry_run {
        let mut db = StateDb::open(&cfg.state_db)?;
        let now = now_ms();
        let decision = recover_and_claim(&mut db, "brief", now, DEFAULT_GRACE_WINDOW_MS, Vec::new())?;
        if let Some(claimed) = decision.claimed_run {
            run_id = Some(claimed.id);
        } else {
            let created = db.create_proactive_run(CreateProactiveRunRequest {
                job_name: "brief".to_owned(),
                scheduled_for_ms: now,
                initial_state: ProactiveRunState::Dispatching,
                summary: Some(format!("brief backend={}", cfg.backend.as_str())),
                created_at_ms: Some(now),
            })?;
            run_id = Some(created.id);
        }
    }

    // 1. Optional zero-LLM --precheck gate runs BEFORE touching llama-server/proxy/dsh.
    let mut precheck_outcome: Option<PrecheckOutcome> = None;
    if let Some(ref cmd) = cfg.precheck {
        let outcome = match run_precheck(cmd, &cfg.workspace_root, cfg.precheck_timeout) {
            Ok(o) => o,
            Err(err) => {
                if let Some(id) = run_id {
                    if let Ok(mut db) = StateDb::open(&cfg.state_db) {
                        let _ = db.transition_proactive_run(TransitionProactiveRunRequest {
                            id,
                            expected_from: Some(ProactiveRunState::Dispatching),
                            to_state: ProactiveRunState::Failed,
                            precheck_exit: None,
                            summary: Some(redact_secret_like(&err.to_string()).redacted_text),
                            quiet: Some(false),
                            finished_at_ms: Some(now_ms()),
                        });
                    }
                }
                return Err(err);
            }
        };
        if !outcome.passed {
            if let Some(id) = run_id {
                if let Ok(mut db) = StateDb::open(&cfg.state_db) {
                    let msg = if outcome.timed_out {
                        format!("precheck timed out: {}", outcome.command)
                    } else {
                        format!(
                            "precheck exited {:?}: {}",
                            outcome.exit_code, outcome.command
                        )
                    };
                    let _ = db.transition_proactive_run(TransitionProactiveRunRequest {
                        id,
                        expected_from: Some(ProactiveRunState::Dispatching),
                        to_state: ProactiveRunState::SkippedPrecheck,
                        precheck_exit: outcome.exit_code,
                        summary: Some(msg),
                        quiet: Some(true),
                        finished_at_ms: Some(now_ms()),
                    });
                }
            }
            return Ok(BriefReport {
                dry_run: cfg.dry_run,
                backend: cfg.backend,
                skipped_precheck: true,
                precheck: Some(outcome),
                quiet: true,
                response_text: None,
                prompt_preview: None,
                run_id,
            });
        }
        precheck_outcome = Some(outcome);
    }

    let system_prompt = build_brief_system_prompt(&cfg.memory_dir);
    let prompt = build_brief_prompt(&cfg);
    if cfg.dry_run {
        return Ok(BriefReport {
            dry_run: true,
            backend: cfg.backend,
            skipped_precheck: false,
            precheck: precheck_outcome,
            quiet: true,
            response_text: None,
            prompt_preview: Some(format!("{system_prompt}\n\n=== Brief Request ===\n{prompt}")),
            run_id: None,
        });
    }

    let raw_reply = match cfg.backend {
        BriefBackend::Proxy => call_proxy_brief(&cfg, &system_prompt, &prompt).await,
        BriefBackend::Dsh => call_dsh_brief(&cfg, &prompt),
    };
    let raw_reply = match raw_reply {
        Ok(r) => r,
        Err(err) => {
            if let Some(id) = run_id {
                if let Ok(mut db) = StateDb::open(&cfg.state_db) {
                    let _ = db.transition_proactive_run(TransitionProactiveRunRequest {
                        id,
                        expected_from: Some(ProactiveRunState::Dispatching),
                        to_state: ProactiveRunState::Failed,
                        precheck_exit: precheck_outcome.as_ref().and_then(|p| p.exit_code),
                        summary: Some(redact_secret_like(&err.to_string()).redacted_text),
                        quiet: Some(false),
                        finished_at_ms: Some(now_ms()),
                    });
                }
            }
            return Err(err);
        }
    };

    let redacted_reply = redact_secret_like(&raw_reply).redacted_text;
    let quiet = is_quiet_no_reply(&redacted_reply);

    if let Some(id) = run_id {
        if let Ok(mut db) = StateDb::open(&cfg.state_db) {
            let summary = if quiet {
                "brief completed quietly (NO_REPLY)".to_owned()
            } else {
                let first_line = redacted_reply.lines().next().unwrap_or("").trim();
                format!("brief completed: {}", first_line.chars().take(120).collect::<String>())
            };
            let _ = db.transition_proactive_run(TransitionProactiveRunRequest {
                id,
                expected_from: Some(ProactiveRunState::Dispatching),
                to_state: ProactiveRunState::Completed,
                precheck_exit: precheck_outcome.as_ref().and_then(|p| p.exit_code),
                summary: Some(summary),
                quiet: Some(quiet),
                finished_at_ms: Some(now_ms()),
            });
        }
    }

    Ok(BriefReport {
        dry_run: false,
        backend: cfg.backend,
        skipped_precheck: false,
        precheck: precheck_outcome,
        quiet,
        response_text: Some(redacted_reply),
        prompt_preview: None,
        run_id,
    })
}
