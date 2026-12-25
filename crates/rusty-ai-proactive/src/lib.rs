pub mod brief;
pub mod catchup;
pub mod error;
pub mod precheck;
pub mod reflect;
pub mod schedule;

pub use brief::{run_brief, BriefBackend, BriefConfig, BriefReport};
pub use catchup::{
    compute_owed_slots, format_catchup_note, recover_and_claim, DEFAULT_GRACE_WINDOW_MS,
};
pub use error::ProactiveError;
pub use precheck::{run_precheck, split_command_line, PrecheckOutcome, DEFAULT_PRECHECK_TIMEOUT};
pub use reflect::{
    line_short_hash, normalize_chat_completions_url, number_and_hash_memory_lines, parse_utc_date,
    run_reflect, strip_json_code_fence, today_utc_date, validate_reflect_plan, NumberedLine,
    ReflectConfig, ReflectOp, ReflectPlan, ReflectReport, UtcDate, ValidatedReflectPlan,
    DEFAULT_MAX_TRACES, DEFAULT_MODEL_ALIAS, DEFAULT_PROXY_CHAT_URL,
};
pub use schedule::{render_schedules, RenderedScheduleFile, ScheduleBundle, ScheduleOs};
