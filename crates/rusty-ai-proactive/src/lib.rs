pub mod brief;
pub mod catchup;
pub mod error;
pub mod explore;
pub mod heartbeat;
pub mod initiative;
pub mod loop_engine;
pub mod precheck;
pub mod reflect;
pub mod sandbox_fetch;
pub mod schedule;

pub use brief::{run_brief, BriefBackend, BriefConfig, BriefReport};
pub use catchup::{
    compute_owed_slots, format_catchup_note, recover_and_claim, DEFAULT_GRACE_WINDOW_MS,
};
pub use error::ProactiveError;
pub use explore::{
    run as run_explore, BeliefUpdateDraft, ExploreOptions, ExploreReport, ExploreSourceSummary,
    ExploreSynthesis, FollowUpCuriosityDraft, DEFAULT_EXPLORE_ENDPOINT, DEFAULT_MAX_SOURCES,
    HARD_CAP_MAX_SOURCES,
};
pub use heartbeat::{run as run_heartbeat, HeartbeatOptions, HeartbeatReport, HEARTBEAT_JOB_NAME};
pub use initiative::{
    current_local_hm, run as run_initiative, utc_hm_from_ms, InitiativeCandidate,
    InitiativeOptions, InitiativeOutcome, InitiativeOverrides, InitiativeReport, QuietHours,
    RhythmConfig, SuppressionReason, MAX_REACHOUT_CHARS,
};
pub use precheck::{run_precheck, split_command_line, PrecheckOutcome, DEFAULT_PRECHECK_TIMEOUT};
pub use reflect::{
    line_short_hash, normalize_chat_completions_url, number_and_hash_memory_lines, parse_utc_date,
    run_reflect, strip_json_code_fence, today_utc_date, validate_reflect_plan, NumberedLine,
    ReflectConfig, ReflectOp, ReflectPlan, ReflectReport, UtcDate, ValidatedReflectPlan,
    DEFAULT_MAX_TRACES, DEFAULT_MODEL_ALIAS, DEFAULT_PROXY_CHAT_URL,
};
pub use sandbox_fetch::{
    decode_html_entities, extract_html_text, fetch_public_url, is_blocked_ip, parse_feed,
    validate_public_url, FeedItem, FetchConfig, FetchedDocument, SandboxFetchError,
    DEFAULT_FETCH_TIMEOUT, DEFAULT_MAX_FENCED_BYTES, DEFAULT_MAX_RESPONSE_BYTES,
    EXPLORER_USER_AGENT, MAX_REDIRECT_HOPS,
};
pub use schedule::{render_schedules, RenderedScheduleFile, ScheduleBundle, ScheduleOs};
