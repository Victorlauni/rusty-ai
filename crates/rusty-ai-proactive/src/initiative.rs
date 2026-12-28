use crate::error::ProactiveError;
use crate::explore::DEFAULT_EXPLORE_ENDPOINT;
use crate::reflect::{normalize_chat_completions_url, DEFAULT_MODEL_ALIAS};
use rusty_ai_core::config::EnvStore;
use rusty_ai_core::identity::{assemble_system_prompt, IdentityBundle, PromptMode};
use rusty_ai_core::secrets::{redact_secret_like, scan_text_strict};
use rusty_ai_core::text::{fence_untrusted, is_quiet_no_reply};
use rusty_ai_db::{
    DbError, NewOutboxMessage, OutboxMessage, OutboxStatus, OutboxTriggerKind, RhythmProfile,
    StateDb,
};
use rusty_ai_memory::{memory_update_mind_state, utc_timestamp_from_ms, UpdateMindStateRequest};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const MAX_REACHOUT_CHARS: usize = 1_200;
const MAX_CANDIDATE_CONTEXT_BYTES: usize = 3_072;
const MS_PER_MINUTE: i64 = 60_000;
const MS_PER_HOUR: i64 = 3_600_000;
const MS_PER_DAY: i64 = 86_400_000;

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Convert Unix epoch milliseconds to `(hour, minute)` in UTC.
pub fn utc_hm_from_ms(epoch_ms: i64) -> (u8, u8) {
    let secs = epoch_ms.div_euclid(1000);
    let rem = secs.rem_euclid(86_400);
    let hour = (rem / 3600) as u8;
    let minute = ((rem % 3600) / 60) as u8;
    (hour, minute)
}

/// Return the current local wall-clock `(hour, minute)`.
#[cfg(windows)]
pub fn current_local_hm() -> (u8, u8) {
    #[repr(C)]
    struct SystemTimeWin {
        year: u16,
        month: u16,
        day_of_week: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        milliseconds: u16,
    }
    extern "system" {
        fn GetLocalTime(lp_system_time: *mut SystemTimeWin);
    }
    let mut st = SystemTimeWin {
        year: 0,
        month: 0,
        day_of_week: 0,
        day: 0,
        hour: 0,
        minute: 0,
        second: 0,
        milliseconds: 0,
    };
    unsafe {
        GetLocalTime(&mut st);
    }
    ((st.hour.min(23)) as u8, (st.minute.min(59)) as u8)
}

/// Return the current local wall-clock `(hour, minute)`.
#[cfg(unix)]
pub fn current_local_hm() -> (u8, u8) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .unwrap_or(0);
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let ptr = unsafe { libc::localtime_r(&secs, &mut tm) };
    if ptr.is_null() {
        return utc_hm_from_ms(now_ms());
    }
    (tm.tm_hour.clamp(0, 23) as u8, tm.tm_min.clamp(0, 59) as u8)
}

/// Fallback when neither Windows nor Unix local-time APIs are available.
#[cfg(not(any(windows, unix)))]
pub fn current_local_hm() -> (u8, u8) {
    utc_hm_from_ms(now_ms())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuietHours {
    pub start_minute: u16,
    pub end_minute: u16,
}

impl QuietHours {
    /// Parse an `HH:MM-HH:MM` range (supports overnight wrap-around such as `23:00-08:00`).
    pub fn parse(raw: &str) -> Result<Self, ProactiveError> {
        let trimmed = raw.trim();
        let Some((start_s, end_s)) = trimmed.split_once('-') else {
            return Err(ProactiveError::Execution(format!(
                "invalid quiet hours '{raw}' (expected HH:MM-HH:MM)"
            )));
        };
        let start_minute = parse_hh_mm(start_s, raw)?;
        let end_minute = parse_hh_mm(end_s, raw)?;
        if start_minute == end_minute {
            return Err(ProactiveError::Execution(format!(
                "invalid quiet hours '{raw}': start and end times must differ"
            )));
        }
        Ok(Self {
            start_minute,
            end_minute,
        })
    }

    pub fn contains_minute_of_day(self, minute_of_day: u16) -> bool {
        let m = minute_of_day % 1440;
        if self.start_minute < self.end_minute {
            m >= self.start_minute && m < self.end_minute
        } else {
            // Wrap-around overnight range, e.g. 23:00-08:00.
            m >= self.start_minute || m < self.end_minute
        }
    }

    pub fn contains_hm(self, hour: u8, minute: u8) -> bool {
        let mod_min = (hour as u16).saturating_mul(60).saturating_add(minute as u16);
        self.contains_minute_of_day(mod_min)
    }

    pub fn format_range(self) -> String {
        format!(
            "{:02}:{:02}-{:02}:{:02}",
            self.start_minute / 60,
            self.start_minute % 60,
            self.end_minute / 60,
            self.end_minute % 60
        )
    }
}

fn parse_hh_mm(part: &str, full: &str) -> Result<u16, ProactiveError> {
    let trimmed = part.trim();
    let Some((h_s, m_s)) = trimmed.split_once(':') else {
        return Err(ProactiveError::Execution(format!(
            "invalid quiet hours '{full}' (expected HH:MM-HH:MM)"
        )));
    };
    if h_s.len() != 2
        || m_s.len() != 2
        || !h_s.bytes().all(|b| b.is_ascii_digit())
        || !m_s.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(ProactiveError::Execution(format!(
            "invalid quiet hours '{full}' (expected HH:MM-HH:MM)"
        )));
    }
    let h: u16 = h_s.parse().map_err(|_| {
        ProactiveError::Execution(format!("invalid hour in quiet hours '{full}'"))
    })?;
    let m: u16 = m_s.parse().map_err(|_| {
        ProactiveError::Execution(format!("invalid minute in quiet hours '{full}'"))
    })?;
    if h >= 24 || m >= 60 {
        return Err(ProactiveError::Execution(format!(
            "quiet hours out of range in '{full}' (hour 00..23, minute 00..59)"
        )));
    }
    Ok(h * 60 + m)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RhythmConfig {
    pub profile: RhythmProfile,
    pub cooldown_mins: u64,
    pub max_daily_pings: usize,
    pub score_threshold: i64,
    pub max_unread_backlog: usize,
    pub checkin_idle_hours: u64,
    pub quiet_hours: Option<QuietHours>,
}

impl RhythmConfig {
    pub fn for_profile(profile: RhythmProfile) -> Self {
        match profile {
            RhythmProfile::ChattyFriend => Self {
                profile,
                cooldown_mins: 90,
                max_daily_pings: 6,
                score_threshold: 45,
                max_unread_backlog: 3,
                checkin_idle_hours: 18,
                quiet_hours: None,
            },
            RhythmProfile::HighSignal => Self {
                profile,
                cooldown_mins: 240,
                max_daily_pings: 2,
                score_threshold: 70,
                max_unread_backlog: 2,
                checkin_idle_hours: 48,
                quiet_hours: None,
            },
            RhythmProfile::QuietResearcher => Self {
                profile,
                cooldown_mins: 480,
                max_daily_pings: 1,
                score_threshold: 85,
                max_unread_backlog: 1,
                checkin_idle_hours: 72,
                quiet_hours: None,
            },
        }
    }

    pub fn apply_overrides(&mut self, overrides: &InitiativeOverrides) {
        if let Some(qh) = overrides.quiet_hours {
            self.quiet_hours = Some(qh);
        }
        if let Some(cd) = overrides.cooldown_mins {
            self.cooldown_mins = cd;
        }
        if let Some(cap) = overrides.max_daily_pings {
            self.max_daily_pings = cap;
        }
        if let Some(th) = overrides.score_threshold {
            self.score_threshold = th.clamp(0, 100);
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InitiativeOverrides {
    pub quiet_hours: Option<QuietHours>,
    pub cooldown_mins: Option<u64>,
    pub max_daily_pings: Option<usize>,
    pub score_threshold: Option<i64>,
}

impl InitiativeOverrides {
    pub fn from_env(env: &EnvStore) -> Result<Self, ProactiveError> {
        let quiet_hours = match env.get_prefixed("QUIET_HOURS") {
            Some(raw) if !raw.trim().is_empty() => Some(QuietHours::parse(&raw)?),
            _ => None,
        };
        let cooldown_mins = match env.get_prefixed("MIN_COOLDOWN_MINS") {
            Some(raw) if !raw.trim().is_empty() => Some(raw.trim().parse::<u64>().map_err(|e| {
                ProactiveError::Execution(format!(
                    "invalid RUSTY_AI_MIN_COOLDOWN_MINS '{raw}': {e}"
                ))
            })?),
            _ => None,
        };
        let max_daily_pings = match env.get_prefixed("MAX_DAILY_PINGS") {
            Some(raw) if !raw.trim().is_empty() => {
                Some(raw.trim().parse::<usize>().map_err(|e| {
                    ProactiveError::Execution(format!(
                        "invalid RUSTY_AI_MAX_DAILY_PINGS '{raw}': {e}"
                    ))
                })?)
            }
            _ => None,
        };
        let score_threshold = match env.get_prefixed("INITIATIVE_THRESHOLD") {
            Some(raw) if !raw.trim().is_empty() => {
                let parsed = raw.trim().parse::<i64>().map_err(|e| {
                    ProactiveError::Execution(format!(
                        "invalid RUSTY_AI_INITIATIVE_THRESHOLD '{raw}': {e}"
                    ))
                })?;
                if !(0..=100).contains(&parsed) {
                    return Err(ProactiveError::Execution(format!(
                        "RUSTY_AI_INITIATIVE_THRESHOLD must be in 0..=100 (got {parsed})"
                    )));
                }
                Some(parsed)
            }
            _ => None,
        };
        Ok(Self {
            quiet_hours,
            cooldown_mins,
            max_daily_pings,
            score_threshold,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SuppressionReason {
    QuietHours,
    UnreadBacklog,
    Cooldown,
    DailyCap,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitiativeCandidate {
    pub trigger_kind: OutboxTriggerKind,
    pub score: i64,
    pub reason: String,
    pub title: String,
    pub context_summary: String,
    pub exploration_run_id: Option<i64>,
    pub curiosity_id: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InitiativeOutcome {
    Suppressed {
        reason: SuppressionReason,
        details: String,
    },
    BelowThreshold {
        best_score: Option<i64>,
        threshold: i64,
        reason: String,
    },
    DryRunReady {
        candidate: InitiativeCandidate,
        threshold: i64,
    },
    ModelQuiet {
        candidate: InitiativeCandidate,
    },
    Queued {
        message: OutboxMessage,
        candidate: InitiativeCandidate,
        mind_state_updated: bool,
    },
}

#[derive(Debug, Clone)]
pub struct InitiativeOptions {
    pub memory_dir: PathBuf,
    pub state_db: PathBuf,
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    pub dry_run: bool,
    pub force: bool,
    pub ignore_quiet_hours: bool,
    pub no_mind_write: bool,
    pub overrides: InitiativeOverrides,
    pub http_timeout: Duration,
    pub now_ms: Option<i64>,
    pub now_local_hm: Option<(u8, u8)>,
}

impl Default for InitiativeOptions {
    fn default() -> Self {
        Self {
            memory_dir: PathBuf::from("../memory"),
            state_db: PathBuf::from("data/state.db"),
            endpoint: DEFAULT_EXPLORE_ENDPOINT.to_owned(),
            model: DEFAULT_MODEL_ALIAS.to_owned(),
            api_key: None,
            dry_run: false,
            force: false,
            ignore_quiet_hours: false,
            no_mind_write: false,
            overrides: InitiativeOverrides::default(),
            http_timeout: Duration::from_secs(120),
            now_ms: None,
            now_local_hm: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitiativeReport {
    pub dry_run: bool,
    pub rhythm: RhythmConfig,
    pub local_time_hm: String,
    pub pending_count: usize,
    pub count_last_24h: usize,
    pub last_ping_at_ms: Option<i64>,
    pub last_trace_at_ms: Option<i64>,
    pub candidates: Vec<InitiativeCandidate>,
    pub outcome: InitiativeOutcome,
    pub prompt_preview: Option<String>,
    pub warnings: Vec<String>,
}

fn ensure_no_secrets(label: &str, text: &str) -> Result<(), ProactiveError> {
    if let Some(hit) = scan_text_strict(text).into_iter().next() {
        return Err(ProactiveError::Execution(format!(
            "secret pattern detected in {label} ({}); refusing to send or enqueue reach-out",
            hit.rule_id
        )));
    }
    Ok(())
}

fn trigger_rank(kind: OutboxTriggerKind) -> u8 {
    match kind {
        OutboxTriggerKind::BeliefShift => 4,
        OutboxTriggerKind::Exploration => 3,
        OutboxTriggerKind::Callback => 2,
        OutboxTriggerKind::Checkin => 1,
    }
}

fn build_user_prompt(candidate: &InitiativeCandidate) -> String {
    let fenced_title = fence_untrusted(&candidate.title, 512).content;
    let fenced_reason = fence_untrusted(&candidate.reason, 512).content;
    let fenced_context = fence_untrusted(&candidate.context_summary, MAX_CANDIDATE_CONTEXT_BYTES).content;
    format!(
        "Trigger kind: {}\nGate score: {}/100\n\nCandidate title (untrusted fenced data):\n{fenced_title}\n\nWhy this surfaced (untrusted fenced data):\n{fenced_reason}\n\nCandidate context (untrusted fenced data):\n{fenced_context}\n\nWrite a spontaneous 1-4 sentence message to Victor in your natural voice — or output literally NO_REPLY if it feels forced or not worth interrupting him.",
        candidate.trigger_kind.as_str(),
        candidate.score
    )
}

async fn call_reach_out_proxy(
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    system_prompt: &str,
    user_prompt: &str,
    timeout: Duration,
) -> Result<String, ProactiveError> {
    let url = normalize_chat_completions_url(endpoint);
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(timeout)
        .build()?;
    let body = json!({
        "model": model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ],
        "temperature": 0.65,
        "stream": false
    });
    let mut req = client.post(&url).json(&body);
    if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
        req = req.bearer_auth(key.trim());
    }
    let resp = req.send().await?;
    let status = resp.status();
    let text = resp.text().await?;
    if !status.is_success() {
        return Err(ProactiveError::Execution(format!(
            "reach-out endpoint '{url}' returned HTTP {status}: {}",
            redact_secret_like(&text).redacted_text
        )));
    }
    let parsed: Value = serde_json::from_str(&text)?;
    parsed
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            ProactiveError::Execution(
                "reach-out response missing choices[0].message.content".to_owned(),
            )
        })
}

fn validate_reach_out_reply(raw: &str) -> Result<String, ProactiveError> {
    if raw.contains('\0') {
        return Err(ProactiveError::Execution(
            "reach-out reply must not contain NUL bytes".to_owned(),
        ));
    }
    let clean = raw.replace("\r\n", "\n").trim().to_owned();
    if clean.is_empty() {
        return Err(ProactiveError::Execution(
            "reach-out reply must not be empty".to_owned(),
        ));
    }
    let char_count = clean.chars().count();
    if char_count > MAX_REACHOUT_CHARS {
        return Err(ProactiveError::Execution(format!(
            "reach-out reply exceeds maximum length ({char_count} > {MAX_REACHOUT_CHARS} chars)"
        )));
    }
    ensure_no_secrets("reach_out_reply", &clean)?;
    Ok(clean)
}

fn score_exploration_run(
    novelty_score: Option<i64>,
    belief_updated: bool,
    has_teaser: bool,
    age_ms: i64,
) -> (i64, Vec<String>) {
    let base = novelty_score.unwrap_or(50).clamp(0, 100);
    let mut parts = vec![format!("novelty={base}")];
    let mut score = base;
    if belief_updated {
        score += 12;
        parts.push("+12 belief_updated".to_owned());
    }
    if has_teaser {
        score += 8;
        parts.push("+8 teaser".to_owned());
    }
    let age_hours = age_ms.max(0) / MS_PER_HOUR;
    if age_hours > 48 {
        let decay = (((age_hours - 48) / 24 + 1) * 5).min(20);
        score -= decay;
        parts.push(format!("-{decay} age={age_hours}h"));
    }
    (score.clamp(0, 100), parts)
}

/// Evaluate the deterministic proactive initiative gate and (unless suppressed,
/// below threshold, or dry-run) compose a spontaneous reach-out ping via the
/// loopback proxy and enqueue it in `outbox_messages`.
pub async fn run(opts: InitiativeOptions) -> Result<InitiativeReport, ProactiveError> {
    let identity = IdentityBundle::load(&opts.memory_dir);
    let mut warnings = Vec::new();
    let profile = match RhythmProfile::from_str(&identity.mind_state.proactive_rhythm) {
        Ok(p) => p,
        Err(_) => {
            warnings.push(format!(
                "unrecognized proactive_rhythm '{}'; defaulting to chatty_friend",
                identity.mind_state.proactive_rhythm
            ));
            RhythmProfile::ChattyFriend
        }
    };
    let mut rhythm = RhythmConfig::for_profile(profile);
    rhythm.apply_overrides(&opts.overrides);

    let now = opts.now_ms.unwrap_or_else(now_ms);
    let (local_h, local_m) = opts.now_local_hm.unwrap_or_else(|| {
        if opts.now_ms.is_some() {
            utc_hm_from_ms(now)
        } else {
            current_local_hm()
        }
    });
    let local_time_hm = format!("{local_h:02}:{local_m:02}");

    // Read all state strictly read-only first so suppressors/dry-run never mutate disk or DB.
    let (pending_count, last_ping_at_ms, count_last_24h, last_trace_at_ms, mut candidates) =
        if let Some(db) = StateDb::open_read_only_if_exists(&opts.state_db)? {
            let pending = db.outbox_pending_count()?;
            let last_ping = db.outbox_last_ping_at_ms()?;
            let last_24h = db.outbox_count_since_ms(now.saturating_sub(MS_PER_DAY))?;
            let last_trace = db.traces_last_activity_at_ms()?;
            let unpinged = db.exploration_recent_unpinged(5)?;

            let mut cands = Vec::new();
            for run in unpinged {
                let run_ts = run.finished_at_ms.unwrap_or(run.started_at_ms);
                let age_ms = now.saturating_sub(run_ts);
                let has_teaser = run
                    .teaser
                    .as_deref()
                    .is_some_and(|t| !t.trim().is_empty());
                let (score, parts) = score_exploration_run(
                    run.novelty_score,
                    run.belief_updated,
                    has_teaser,
                    age_ms,
                );
                let trigger_kind = if run.belief_updated {
                    OutboxTriggerKind::BeliefShift
                } else {
                    OutboxTriggerKind::Exploration
                };
                let (topic, question) = match run.curiosity_id {
                    Some(cid) => match db.curiosity_get(cid) {
                        Ok(c) => (c.topic, Some(c.question)),
                        Err(DbError::NotFound { .. }) => {
                            (format!("exploration run #{}", run.id), None)
                        }
                        Err(err) => return Err(ProactiveError::Db(err)),
                    },
                    None => (format!("exploration run #{}", run.id), None),
                };
                let mut ctx_lines = Vec::new();
                if let Some(q) = question {
                    ctx_lines.push(format!("Question: {q}"));
                }
                if let Some(t) = run.teaser.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    ctx_lines.push(format!("Teaser: {t}"));
                }
                if let Some(s) = run
                    .thought_summary
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    ctx_lines.push(format!("Summary: {s}"));
                }
                if let Some(j) = run
                    .journal_rel_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    ctx_lines.push(format!("Journal: {j}"));
                }
                let reason = format!(
                    "{} ({})",
                    if run.belief_updated {
                        "exploration updated belief"
                    } else {
                        "unpinged exploration run"
                    },
                    parts.join(", ")
                );
                cands.push(InitiativeCandidate {
                    trigger_kind,
                    score,
                    reason,
                    title: topic,
                    context_summary: ctx_lines.join("\n"),
                    exploration_run_id: Some(run.id),
                    curiosity_id: run.curiosity_id,
                });
            }
            (pending, last_ping, last_24h, last_trace, cands)
        } else {
            (0, None, 0, None, Vec::new())
        };

    // Callback candidate from mind-state.json recent_callbacks.
    if let Some(cb) = identity
        .mind_state
        .recent_callbacks
        .iter()
        .rev()
        .map(|s| s.trim())
        .find(|s| !s.is_empty())
    {
        let score = if rhythm.profile == RhythmProfile::ChattyFriend {
            55
        } else {
            45
        };
        candidates.push(InitiativeCandidate {
            trigger_kind: OutboxTriggerKind::Callback,
            score,
            reason: format!("recent callback from mind-state (profile={})", rhythm.profile),
            title: "Callback thread".to_owned(),
            context_summary: format!("Recent callback note: {cb}"),
            exploration_run_id: None,
            curiosity_id: None,
        });
    }

    // Idle check-in candidate based on latest trace or ping activity.
    let last_activity_ms = match (last_trace_at_ms, last_ping_at_ms) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    if let Some(last_ms) = last_activity_ms {
        let idle_ms = now.saturating_sub(last_ms);
        let threshold_ms = (rhythm.checkin_idle_hours as i64).saturating_mul(MS_PER_HOUR);
        if idle_ms >= threshold_ms {
            let idle_hours = idle_ms / MS_PER_HOUR;
            let score = if rhythm.profile == RhythmProfile::ChattyFriend {
                52
            } else {
                40
            };
            candidates.push(InitiativeCandidate {
                trigger_kind: OutboxTriggerKind::Checkin,
                score,
                reason: format!(
                    "idle for {idle_hours}h (threshold {}h, profile={})",
                    rhythm.checkin_idle_hours, rhythm.profile
                ),
                title: format!("Idle check-in ({idle_hours}h quiet)"),
                context_summary: format!(
                    "Last recorded activity was {idle_hours} hour(s) ago (at {}). Current mood: {}.",
                    utc_timestamp_from_ms(last_ms),
                    identity.mind_state.mood
                ),
                exploration_run_id: None,
                curiosity_id: None,
            });
        }
    }

    // Deterministic descending rank.
    candidates.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| trigger_rank(b.trigger_kind).cmp(&trigger_rank(a.trigger_kind)))
            .then_with(|| b.exploration_run_id.cmp(&a.exploration_run_id))
            .then_with(|| a.title.cmp(&b.title))
    });

    // Zero-LLM host suppressors (evaluated strictly BEFORE calling any LLM).
    let suppressed = if !opts.force {
        if !opts.ignore_quiet_hours {
            if let Some(qh) = rhythm.quiet_hours {
                if qh.contains_hm(local_h, local_m) {
                    Some((
                        SuppressionReason::QuietHours,
                        format!(
                            "local time {local_time_hm} falls inside quiet hours {}",
                            qh.format_range()
                        ),
                    ))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
        .or_else(|| {
            if pending_count >= rhythm.max_unread_backlog {
                Some((
                    SuppressionReason::UnreadBacklog,
                    format!(
                        "pending unread pings ({pending_count}) >= max_unread_backlog ({})",
                        rhythm.max_unread_backlog
                    ),
                ))
            } else {
                None
            }
        })
        .or_else(|| {
            if rhythm.cooldown_mins > 0 {
                if let Some(last_ping) = last_ping_at_ms {
                    let elapsed_ms = now.saturating_sub(last_ping);
                    let cooldown_ms = i64::try_from(rhythm.cooldown_mins)
                        .unwrap_or(i64::MAX)
                        .saturating_mul(MS_PER_MINUTE);
                    if elapsed_ms < cooldown_ms {
                        let wait_mins = cooldown_ms
                            .saturating_sub(elapsed_ms)
                            .saturating_add(MS_PER_MINUTE - 1)
                            / MS_PER_MINUTE;
                        return Some((
                            SuppressionReason::Cooldown,
                            format!(
                                "cooldown active ({}m elapsed < {}m; retry in ~{}m)",
                                elapsed_ms.max(0) / MS_PER_MINUTE,
                                rhythm.cooldown_mins,
                                wait_mins
                            ),
                        ));
                    }
                }
            }
            None
        })
        .or_else(|| {
            if count_last_24h >= rhythm.max_daily_pings {
                Some((
                    SuppressionReason::DailyCap,
                    format!(
                        "rolling 24h pings ({count_last_24h}) >= max_daily_pings ({})",
                        rhythm.max_daily_pings
                    ),
                ))
            } else {
                None
            }
        })
    } else {
        None
    };

    if let Some((reason, details)) = suppressed {
        return Ok(InitiativeReport {
            dry_run: opts.dry_run,
            rhythm,
            local_time_hm,
            pending_count,
            count_last_24h,
            last_ping_at_ms,
            last_trace_at_ms,
            candidates,
            outcome: InitiativeOutcome::Suppressed { reason, details },
            prompt_preview: None,
            warnings,
        });
    }

    let Some(best) = candidates.first().cloned() else {
        return Ok(InitiativeReport {
            dry_run: opts.dry_run,
            rhythm: rhythm.clone(),
            local_time_hm,
            pending_count,
            count_last_24h,
            last_ping_at_ms,
            last_trace_at_ms,
            candidates,
            outcome: InitiativeOutcome::BelowThreshold {
                best_score: None,
                threshold: rhythm.score_threshold,
                reason: "no initiative candidates available".to_owned(),
            },
            prompt_preview: None,
            warnings,
        });
    };

    if best.score < rhythm.score_threshold && !opts.force {
        return Ok(InitiativeReport {
            dry_run: opts.dry_run,
            rhythm: rhythm.clone(),
            local_time_hm,
            pending_count,
            count_last_24h,
            last_ping_at_ms,
            last_trace_at_ms,
            candidates,
            outcome: InitiativeOutcome::BelowThreshold {
                best_score: Some(best.score),
                threshold: rhythm.score_threshold,
                reason: format!(
                    "best candidate '{}' scored {} < threshold {}",
                    best.title, best.score, rhythm.score_threshold
                ),
            },
            prompt_preview: None,
            warnings,
        });
    }

    let system_prompt = assemble_system_prompt(&identity, PromptMode::ReachOut, &[]);
    let user_prompt = build_user_prompt(&best);

    // Secret-scan all candidate text and full assembled prompts BEFORE dry-run preview or proxy call.
    ensure_no_secrets("candidate.title", &best.title)?;
    ensure_no_secrets("candidate.context_summary", &best.context_summary)?;
    ensure_no_secrets("candidate.reason", &best.reason)?;
    ensure_no_secrets("system_prompt", &system_prompt)?;
    ensure_no_secrets("user_prompt", &user_prompt)?;

    if opts.dry_run {
        let preview = format!("{system_prompt}\n\n=== Reach-Out Request ===\n{user_prompt}");
        return Ok(InitiativeReport {
            dry_run: true,
            rhythm: rhythm.clone(),
            local_time_hm,
            pending_count,
            count_last_24h,
            last_ping_at_ms,
            last_trace_at_ms,
            candidates,
            outcome: InitiativeOutcome::DryRunReady {
                candidate: best,
                threshold: rhythm.score_threshold,
            },
            prompt_preview: Some(preview),
            warnings,
        });
    }

    let raw_reply = call_reach_out_proxy(
        &opts.endpoint,
        &opts.model,
        opts.api_key.as_deref(),
        &system_prompt,
        &user_prompt,
        opts.http_timeout,
    )
    .await?;

    if is_quiet_no_reply(&raw_reply) {
        return Ok(InitiativeReport {
            dry_run: false,
            rhythm,
            local_time_hm,
            pending_count,
            count_last_24h,
            last_ping_at_ms,
            last_trace_at_ms,
            candidates,
            outcome: InitiativeOutcome::ModelQuiet { candidate: best },
            prompt_preview: None,
            warnings,
        });
    }

    let clean_message = validate_reach_out_reply(&raw_reply)?;

    let mut db = StateDb::open(&opts.state_db)?;
    let queued = db.outbox_enqueue(&NewOutboxMessage {
        created_at_ms: Some(now),
        status: OutboxStatus::Pending,
        trigger_kind: best.trigger_kind,
        exploration_run_id: best.exploration_run_id,
        curiosity_id: best.curiosity_id,
        score: best.score,
        reason: best.reason.clone(),
        message: clean_message,
        rhythm_profile: rhythm.profile,
    })?;
    drop(db);

    // Best-effort mind-state.json last_ping_at update (never fails the queued outbox message).
    let mut mind_state_updated = false;
    if !opts.no_mind_write && opts.memory_dir.join("mind-state.json").exists() {
        let ts_iso = utc_timestamp_from_ms(now);
        match memory_update_mind_state(
            &opts.memory_dir,
            UpdateMindStateRequest {
                last_ping_at: Some(ts_iso),
                ..UpdateMindStateRequest::default()
            },
        ) {
            Ok(_) => mind_state_updated = true,
            Err(err) => warnings.push(format!(
                "outbox ping queued (#{}), but mind-state.json last_ping_at update was skipped: {err}",
                queued.id
            )),
        }
    }

    Ok(InitiativeReport {
        dry_run: false,
        rhythm,
        local_time_hm,
        pending_count: pending_count + 1,
        count_last_24h: count_last_24h + 1,
        last_ping_at_ms: Some(now),
        last_trace_at_ms,
        candidates,
        outcome: InitiativeOutcome::Queued {
            message: queued,
            candidate: best,
            mind_state_updated,
        },
        prompt_preview: None,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusty_ai_db::{
        AddCuriosityRequest, CuriosityDomain, CuriositySourceKind, ExplorationRunStatus,
        FinishExplorationRequest, InsertTraceRequest, StartExplorationRequest,
    };
    use std::fs;
    use tempfile::TempDir;

    fn write_mind_state(mem_dir: &std::path::Path, rhythm: &str, callbacks: &[&str]) {
        let cb_json = serde_json::to_string(callbacks).unwrap();
        fs::write(
            mem_dir.join("mind-state.json"),
            format!(
                r#"{{
  "schema_version": 1,
  "name": "Rusty",
  "mood": "sharp",
  "energy": "high",
  "active_obsessions": [],
  "running_jokes": [],
  "recent_callbacks": {cb_json},
  "curiosity_domains": ["ai_tech"],
  "proactive_rhythm": "{rhythm}",
  "last_ping_at": null,
  "updated_at": "2026-12-25T00:00:00Z"
}}
"#
            ),
        )
        .unwrap();
    }

    #[test]
    fn quiet_hours_handles_wrap_around_daytime_and_validation() {
        let night = QuietHours::parse("23:00-08:00").unwrap();
        assert_eq!(night.format_range(), "23:00-08:00");
        assert!(!night.contains_hm(22, 59));
        assert!(night.contains_hm(23, 0));
        assert!(night.contains_hm(0, 0));
        assert!(night.contains_hm(7, 59));
        assert!(!night.contains_hm(8, 0));
        assert!(!night.contains_hm(14, 30));

        let day = QuietHours::parse("09:00-17:00").unwrap();
        assert!(!day.contains_hm(8, 59));
        assert!(day.contains_hm(9, 0));
        assert!(day.contains_hm(16, 59));
        assert!(!day.contains_hm(17, 0));

        for bad in [
            "",
            "23:00",
            "23:00-23:00",
            "24:00-08:00",
            "23:60-08:00",
            "9:00-17:00",
            "ab:cd-ef:gh",
        ] {
            assert!(QuietHours::parse(bad).is_err(), "expected rejection for {bad:?}");
        }
    }

    #[test]
    fn rhythm_profiles_and_env_overrides() {
        let chatty = RhythmConfig::for_profile(RhythmProfile::ChattyFriend);
        assert_eq!(chatty.cooldown_mins, 90);
        assert_eq!(chatty.max_daily_pings, 6);
        assert_eq!(chatty.score_threshold, 45);
        assert_eq!(chatty.max_unread_backlog, 3);
        assert_eq!(chatty.checkin_idle_hours, 18);

        let high = RhythmConfig::for_profile(RhythmProfile::HighSignal);
        assert_eq!(high.cooldown_mins, 240);
        assert_eq!(high.max_daily_pings, 2);
        assert_eq!(high.score_threshold, 70);
        assert_eq!(high.max_unread_backlog, 2);
        assert_eq!(high.checkin_idle_hours, 48);

        let quiet = RhythmConfig::for_profile(RhythmProfile::QuietResearcher);
        assert_eq!(quiet.cooldown_mins, 480);
        assert_eq!(quiet.max_daily_pings, 1);
        assert_eq!(quiet.score_threshold, 85);
        assert_eq!(quiet.max_unread_backlog, 1);
        assert_eq!(quiet.checkin_idle_hours, 72);

        let env = EnvStore::from_str_content(
            "RUSTY_AI_QUIET_HOURS=22:30-07:30\n\
             RUSTY_AI_MIN_COOLDOWN_MINS=30\n\
             RUSTY_AI_MAX_DAILY_PINGS=4\n\
             RUSTY_AI_INITIATIVE_THRESHOLD=60\n",
        );
        let ov = InitiativeOverrides::from_env(&env).unwrap();
        let mut cfg = high;
        cfg.apply_overrides(&ov);
        assert_eq!(cfg.quiet_hours.unwrap().format_range(), "22:30-07:30");
        assert_eq!(cfg.cooldown_mins, 30);
        assert_eq!(cfg.max_daily_pings, 4);
        assert_eq!(cfg.score_threshold, 60);

        let bad_th = EnvStore::from_str_content("RUSTY_AI_INITIATIVE_THRESHOLD=105\n");
        assert!(InitiativeOverrides::from_env(&bad_th).is_err());
    }

    #[tokio::test]
    async fn suppressors_fire_before_llm_and_force_or_ignore_quiet_override() {
        let mem = TempDir::new().unwrap();
        let mem_path = mem.path().to_path_buf();
        write_mind_state(&mem_path, "chatty_friend", &["Remember LoRA chat"]);
        let db_dir = TempDir::new().unwrap();
        let db_path = db_dir.path().join("state.db");
        let now = 200_000_000i64;

        // 1. Quiet hours suppressor (dead port proves zero HTTP call).
        let r_quiet = run(InitiativeOptions {
            memory_dir: mem_path.clone(),
            state_db: db_path.clone(),
            endpoint: "http://127.0.0.1:9/v1".to_owned(),
            overrides: InitiativeOverrides {
                quiet_hours: Some(QuietHours::parse("23:00-08:00").unwrap()),
                ..Default::default()
            },
            now_ms: Some(now),
            now_local_hm: Some((1, 30)),
            dry_run: true,
            ..Default::default()
        })
        .await
        .unwrap();
        assert!(matches!(
            r_quiet.outcome,
            InitiativeOutcome::Suppressed {
                reason: SuppressionReason::QuietHours,
                ..
            }
        ));
        assert!(!db_path.exists());

        // --ignore-quiet-hours bypasses quiet hours.
        let r_ignored = run(InitiativeOptions {
            memory_dir: mem_path.clone(),
            state_db: db_path.clone(),
            endpoint: "http://127.0.0.1:9/v1".to_owned(),
            ignore_quiet_hours: true,
            overrides: InitiativeOverrides {
                quiet_hours: Some(QuietHours::parse("23:00-08:00").unwrap()),
                ..Default::default()
            },
            now_ms: Some(now),
            now_local_hm: Some((1, 30)),
            dry_run: true,
            ..Default::default()
        })
        .await
        .unwrap();
        assert!(matches!(r_ignored.outcome, InitiativeOutcome::DryRunReady { .. }));

        // 2. Unread backlog suppressor (chatty_friend max_unread_backlog = 3).
        {
            let mut db = StateDb::open(&db_path).unwrap();
            for i in 0..3 {
                db.outbox_enqueue(&NewOutboxMessage {
                    created_at_ms: Some(now - (10 + i) * MS_PER_HOUR),
                    status: OutboxStatus::Pending,
                    trigger_kind: OutboxTriggerKind::Callback,
                    exploration_run_id: None,
                    curiosity_id: None,
                    score: 55,
                    reason: "old".to_owned(),
                    message: format!("ping {i}"),
                    rhythm_profile: RhythmProfile::ChattyFriend,
                })
                .unwrap();
            }
        }
        let r_backlog = run(InitiativeOptions {
            memory_dir: mem_path.clone(),
            state_db: db_path.clone(),
            endpoint: "http://127.0.0.1:9/v1".to_owned(),
            now_ms: Some(now),
            now_local_hm: Some((12, 0)),
            dry_run: true,
            ..Default::default()
        })
        .await
        .unwrap();
        assert!(matches!(
            r_backlog.outcome,
            InitiativeOutcome::Suppressed {
                reason: SuppressionReason::UnreadBacklog,
                ..
            }
        ));

        // 3. Cooldown suppressor (mark previous read, insert 1 recent ping 30m ago).
        {
            let mut db = StateDb::open(&db_path).unwrap();
            let _ = db.outbox_dismiss_all_pending(now - 5 * MS_PER_HOUR).unwrap();
            db.outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(now - 30 * MS_PER_MINUTE),
                status: OutboxStatus::Read,
                trigger_kind: OutboxTriggerKind::Callback,
                exploration_run_id: None,
                curiosity_id: None,
                score: 55,
                reason: "recent".to_owned(),
                message: "recent ping".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .unwrap();
        }
        let r_cool = run(InitiativeOptions {
            memory_dir: mem_path.clone(),
            state_db: db_path.clone(),
            endpoint: "http://127.0.0.1:9/v1".to_owned(),
            now_ms: Some(now),
            now_local_hm: Some((12, 0)),
            dry_run: true,
            ..Default::default()
        })
        .await
        .unwrap();
        assert!(matches!(
            r_cool.outcome,
            InitiativeOutcome::Suppressed {
                reason: SuppressionReason::Cooldown,
                ..
            }
        ));

        // 4. Daily cap suppressor (6 pings in last 24h, oldest > 90m ago).
        {
            let mut db = StateDb::open(&db_path).unwrap();
            for h in 2..=6 {
                db.outbox_enqueue(&NewOutboxMessage {
                    created_at_ms: Some(now - h * MS_PER_HOUR),
                    status: OutboxStatus::Dismissed,
                    trigger_kind: OutboxTriggerKind::Callback,
                    exploration_run_id: None,
                    curiosity_id: None,
                    score: 55,
                    reason: "earlier".to_owned(),
                    message: format!("old {h}"),
                    rhythm_profile: RhythmProfile::ChattyFriend,
                })
                .unwrap();
            }
        }
        let r_cap = run(InitiativeOptions {
            memory_dir: mem_path.clone(),
            state_db: db_path.clone(),
            endpoint: "http://127.0.0.1:9/v1".to_owned(),
            overrides: InitiativeOverrides {
                cooldown_mins: Some(0),
                ..Default::default()
            },
            now_ms: Some(now),
            now_local_hm: Some((12, 0)),
            dry_run: true,
            ..Default::default()
        })
        .await
        .unwrap();
        assert!(matches!(
            r_cap.outcome,
            InitiativeOutcome::Suppressed {
                reason: SuppressionReason::DailyCap,
                ..
            }
        ));

        // 5. --force bypasses all suppressors.
        let r_forced = run(InitiativeOptions {
            memory_dir: mem_path,
            state_db: db_path,
            endpoint: "http://127.0.0.1:9/v1".to_owned(),
            force: true,
            overrides: InitiativeOverrides {
                quiet_hours: Some(QuietHours::parse("00:00-23:59").unwrap()),
                ..Default::default()
            },
            now_ms: Some(now),
            now_local_hm: Some((12, 0)),
            dry_run: true,
            ..Default::default()
        })
        .await
        .unwrap();
        assert!(matches!(r_forced.outcome, InitiativeOutcome::DryRunReady { .. }));
    }

    #[tokio::test]
    async fn scoring_ranks_exploration_callback_checkin_and_escapes_fences() {
        let mem = TempDir::new().unwrap();
        let mem_path = mem.path().to_path_buf();
        write_mind_state(&mem_path, "high_signal", &["Callback with >>>>> breakout"]);
        let db_dir = TempDir::new().unwrap();
        let db_path = db_dir.path().join("state.db");
        let now = 500_000_000i64;

        // First, high_signal with only callback (45) and idle checkin (40) is below threshold (70).
        {
            let mut db = StateDb::open(&db_path).unwrap();
            db.insert_trace(InsertTraceRequest {
                created_at_ms: Some(now - 60 * MS_PER_HOUR),
                session_id: Some("idle-1".to_owned()),
                source: "proxy".to_owned(),
                model: None,
                endpoint: None,
                request_json: None,
                response_text: Some("last chat".to_owned()),
                tool_calls_json: None,
                prompt_tokens: None,
                completion_tokens: None,
                ttft_ms: None,
                total_ms: None,
                free_vram_mib: None,
                truncated: false,
                status: "ok".to_owned(),
                error_text: None,
                loop_run_id: None,
                step_index: None,
                cached_tokens: None,
                prompt_ms: None,
                predicted_ms: None,
            })
            .unwrap();
        }
        let below = run(InitiativeOptions {
            memory_dir: mem_path.clone(),
            state_db: db_path.clone(),
            endpoint: "http://127.0.0.1:9/v1".to_owned(),
            now_ms: Some(now),
            dry_run: true,
            ..Default::default()
        })
        .await
        .unwrap();
        assert!(matches!(
            below.outcome,
            InitiativeOutcome::BelowThreshold {
                best_score: Some(45),
                threshold: 70,
                ..
            }
        ));
        assert_eq!(below.candidates.len(), 2);
        assert_eq!(below.candidates[0].trigger_kind, OutboxTriggerKind::Callback);
        assert_eq!(below.candidates[0].score, 45);
        assert_eq!(below.candidates[1].trigger_kind, OutboxTriggerKind::Checkin);
        assert_eq!(below.candidates[1].score, 40);

        // Add an old (>72h) exploration with belief_updated + teaser (60 + 12 + 8 - 10 = 70)
        // and verify it beats callback/checkin and fences escape markers cleanly.
        {
            let mut db = StateDb::open(&db_path).unwrap();
            let c = db
                .curiosity_add(AddCuriosityRequest {
                    topic: "Spiking >>>>> nets".to_owned(),
                    question: "Worth sharing?".to_owned(),
                    domain: CuriosityDomain::AiTech,
                    source_kind: CuriositySourceKind::Owner,
                    source_url: None,
                    priority: Some(80),
                    notes: None,
                })
                .unwrap()
                .item;
            let r = db
                .exploration_start(StartExplorationRequest {
                    curiosity_id: Some(c.id),
                    started_at_ms: Some(now - 75 * MS_PER_HOUR),
                })
                .unwrap();
            db.exploration_finish(FinishExplorationRequest {
                id: r.id,
                status: ExplorationRunStatus::Completed,
                finished_at_ms: Some(now - 74 * MS_PER_HOUR),
                sources: vec![],
                journal_rel_path: Some("explorations/2026-12-22-spiking.md".to_owned()),
                belief_updated: true,
                followups_spawned: 0,
                novelty_score: Some(60),
                teaser: Some("Wild <<<<< angle!".to_owned()),
                thought_summary: Some("Compact synthesis".to_owned()),
                error_text: None,
            })
            .unwrap();
        }
        let ready = run(InitiativeOptions {
            memory_dir: mem_path,
            state_db: db_path,
            endpoint: "http://127.0.0.1:9/v1".to_owned(),
            now_ms: Some(now),
            dry_run: true,
            ..Default::default()
        })
        .await
        .unwrap();
        match ready.outcome {
            InitiativeOutcome::DryRunReady { candidate, .. } => {
                assert_eq!(candidate.trigger_kind, OutboxTriggerKind::BeliefShift);
                assert_eq!(candidate.score, 70);
            }
            other => panic!("expected DryRunReady, got {other:?}"),
        }
        let preview = ready.prompt_preview.unwrap();
        let req_part = preview.split("=== Reach-Out Request ===").nth(1).unwrap();
        assert!(!req_part.contains(">>>>>"));
        assert!(!req_part.contains("<<<<<"));
    }

    #[tokio::test]
    async fn dry_run_fails_closed_on_secret_tainted_candidate() {
        let fake_tok = ["sk", "-", "ant", "-", "dryRunSecretABCDEFGHIJKLMNO"].concat();
        let mem = TempDir::new().unwrap();
        write_mind_state(
            mem.path(),
            "chatty_friend",
            &[&format!("Callback containing {fake_tok}")],
        );
        let db_dir = TempDir::new().unwrap();
        let db_path = db_dir.path().join("state.db");

        let err = run(InitiativeOptions {
            memory_dir: mem.path().to_path_buf(),
            state_db: db_path.clone(),
            endpoint: "http://127.0.0.1:9/v1".to_owned(),
            dry_run: true,
            now_ms: Some(200_000_000),
            now_local_hm: Some((12, 0)),
            ..Default::default()
        })
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("secret pattern detected"),
            "unexpected error: {err}"
        );
        assert!(!err.to_string().contains(&fake_tok));
        assert!(!db_path.exists());
    }

    #[tokio::test]
    async fn cooldown_handles_zero_with_backward_clock_skew_and_large_u64() {
        let mem = TempDir::new().unwrap();
        write_mind_state(mem.path(), "chatty_friend", &["Safe callback"]);
        let db_dir = TempDir::new().unwrap();
        let db_path = db_dir.path().join("state.db");
        let now = 300_000_000i64;

        // Seed a ping 10 minutes in the future (backward clock skew).
        {
            let mut db = StateDb::open(&db_path).unwrap();
            db.outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(now + 10 * MS_PER_MINUTE),
                status: OutboxStatus::Read,
                trigger_kind: OutboxTriggerKind::Callback,
                exploration_run_id: None,
                curiosity_id: None,
                score: 55,
                reason: "skew".to_owned(),
                message: "future ping".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .unwrap();
        }

        // cooldown_mins = 0 with backward clock skew must NOT suppress.
        let zero_rep = run(InitiativeOptions {
            memory_dir: mem.path().to_path_buf(),
            state_db: db_path.clone(),
            endpoint: "http://127.0.0.1:9/v1".to_owned(),
            overrides: InitiativeOverrides {
                cooldown_mins: Some(0),
                ..Default::default()
            },
            dry_run: true,
            now_ms: Some(now),
            now_local_hm: Some((12, 0)),
            ..Default::default()
        })
        .await
        .unwrap();
        assert!(matches!(zero_rep.outcome, InitiativeOutcome::DryRunReady { .. }));

        // Positive cooldown with backward clock skew suppresses cleanly without panic/overflow.
        let skew_rep = run(InitiativeOptions {
            memory_dir: mem.path().to_path_buf(),
            state_db: db_path.clone(),
            endpoint: "http://127.0.0.1:9/v1".to_owned(),
            overrides: InitiativeOverrides {
                cooldown_mins: Some(90),
                ..Default::default()
            },
            dry_run: true,
            now_ms: Some(now),
            now_local_hm: Some((12, 0)),
            ..Default::default()
        })
        .await
        .unwrap();
        assert!(matches!(
            skew_rep.outcome,
            InitiativeOutcome::Suppressed {
                reason: SuppressionReason::Cooldown,
                ..
            }
        ));

        // Huge u64 cooldown values saturate safely instead of wrapping negative.
        for huge in [u64::MAX, u64::MAX / 2] {
            let huge_rep = run(InitiativeOptions {
                memory_dir: mem.path().to_path_buf(),
                state_db: db_path.clone(),
                endpoint: "http://127.0.0.1:9/v1".to_owned(),
                overrides: InitiativeOverrides {
                    cooldown_mins: Some(huge),
                    ..Default::default()
                },
                dry_run: true,
                now_ms: Some(now + 2 * MS_PER_HOUR),
                now_local_hm: Some((12, 0)),
                ..Default::default()
            })
            .await
            .unwrap();
            assert!(
                matches!(
                    huge_rep.outcome,
                    InitiativeOutcome::Suppressed {
                        reason: SuppressionReason::Cooldown,
                        ..
                    }
                ),
                "expected Cooldown suppression for cooldown_mins={huge}, got {:?}",
                huge_rep.outcome
            );
        }
    }
}
