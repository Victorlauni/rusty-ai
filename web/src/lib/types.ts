// TypeScript mirrors of the exact JSON / SSE payloads emitted by `rusty-ai-web`
// (crates/rusty-ai-web/src/routes/*.rs and the serde types of rusty-ai-db / -core / -proactive).

// ---------------------------------------------------------------------------
// Errors (ApiError::into_response)
// ---------------------------------------------------------------------------
export interface ApiErrorBody {
  error: string;
  code: string;
}

// ---------------------------------------------------------------------------
// GET /api/health
// ---------------------------------------------------------------------------
export interface Health {
  status: 'ok' | 'degraded';
  bind_addr: string;
  proxy_url: string;
  proxy_reachable: boolean;
  embedder_active: string;
  embedder_dim: number;
  db_present: boolean;
  memory_dir_present: boolean;
}

// ---------------------------------------------------------------------------
// GET /api/mind
// ---------------------------------------------------------------------------
export interface MindState {
  schema_version: number;
  name: string;
  mood: string;
  energy: string;
  active_obsessions: string[];
  running_jokes: string[];
  recent_callbacks: string[];
  curiosity_domains: string[];
  proactive_rhythm: string;
  last_ping_at: string | null;
  updated_at: string;
}

export interface EpisodeHighlight {
  rel_path: string;
  heading: string;
  excerpt: string;
}

export interface EmbedderProbe {
  requested_backend: string;
  active_kind: string;
  active_name: string;
  active_dim: number;
  onnx_feature_compiled: boolean;
  onnx_assets_ready: boolean;
  fallback_to_hash: boolean;
  model_path: string | null;
  tokenizer_path: string | null;
  ort_dylib_path: string | null;
  searched_model_dirs: string[];
  searched_ort_paths: string[];
  missing_components: string[];
  diagnostic: string;
}

export interface MindResponse {
  memory_dir_present: boolean;
  db_present: boolean;
  name: string;
  mood: string;
  energy: string;
  proactive_rhythm: string;
  active_obsessions: string[];
  running_jokes: string[];
  recent_callbacks: string[];
  curiosity_domains: string[];
  soul_present: boolean;
  soul_preview: string | null;
  values_present: boolean;
  values_preview: string | null;
  beliefs_present: boolean;
  beliefs_text: string | null;
  belief_count: number;
  mind_state_present: boolean;
  mind_state_error: string | null;
  mind_state: MindState;
  recent_episodes: EpisodeHighlight[];
  episode_count: number;
  episode_files: string[];
  identity_proposal_branches: string[];
  pending_pings: number;
  queued_curiosities: number;
  exploration_runs: number;
  last_ping_at: string | null;
  active_embedder: EmbedderProbe;
  warnings: string[];
  truncated_sections: string[];
}

// ---------------------------------------------------------------------------
// GET /api/diffs
// ---------------------------------------------------------------------------
export interface GitCommitDiff {
  sha: string;
  short_sha: string;
  author: string;
  date: string;
  subject: string;
  patch: string;
  truncated: boolean;
}

export interface GitDiffsReport {
  memory_dir_present: boolean;
  is_git_repo: boolean;
  branch: string | null;
  dirty: boolean;
  changed_files: string[];
  commits: GitCommitDiff[];
  total_patch_bytes: number;
  truncated: boolean;
  warnings: string[];
}

// ---------------------------------------------------------------------------
// Outbox (GET /api/outbox, POST /api/outbox/:id/read|dismiss|clear)
// ---------------------------------------------------------------------------
export type OutboxStatus = 'pending' | 'delivered' | 'read' | 'dismissed' | 'suppressed';
export type OutboxTriggerKind = 'exploration' | 'callback' | 'checkin' | 'belief_shift';
export type RhythmProfile = 'chatty_friend' | 'high_signal' | 'quiet_researcher';

export interface OutboxMessage {
  id: number;
  created_at_ms: number;
  delivered_at_ms: number | null;
  read_at_ms: number | null;
  dismissed_at_ms: number | null;
  status: OutboxStatus;
  trigger_kind: OutboxTriggerKind;
  exploration_run_id: number | null;
  curiosity_id: number | null;
  score: number;
  reason: string;
  message: string;
  rhythm_profile: RhythmProfile;
}

export interface OutboxListResponse {
  db_present: boolean;
  messages: OutboxMessage[];
}

export interface OutboxClearResponse {
  dismissed: number;
}

// ---------------------------------------------------------------------------
// Curiosity queue & explorations
// ---------------------------------------------------------------------------
export type CuriosityDomain = 'ai_tech' | 'philosophy' | 'culture' | 'owner_notes' | 'serendipity';
export type CuriositySourceKind = 'seed' | 'conversation' | 'followup' | 'owner';
export type CuriosityStatus = 'queued' | 'exploring' | 'explored' | 'parked' | 'dropped';
export type ExplorationRunStatus = 'running' | 'completed' | 'skipped' | 'failed';

export interface CuriosityItem {
  id: number;
  topic: string;
  question: string;
  domain: CuriosityDomain;
  source_kind: CuriositySourceKind;
  source_url: string | null;
  priority: number;
  status: CuriosityStatus;
  attempts: number;
  last_explored_at_ms: number | null;
  created_at_ms: number;
  updated_at_ms: number;
  notes: string | null;
}

export interface CuriosityListResponse {
  db_present: boolean;
  items: CuriosityItem[];
}

/** POST /api/curiosity body (`topic` + `question` required). */
export interface CuriosityAddBody {
  topic: string;
  question: string;
  domain?: CuriosityDomain;
  priority?: number;
  source_url?: string;
  notes?: string;
}

/** 201 Created, or 200 OK when deduplicated. */
export interface CuriosityAddResult {
  item: CuriosityItem;
  deduplicated: boolean;
}

export interface ExplorationRun {
  id: number;
  curiosity_id: number | null;
  started_at_ms: number;
  finished_at_ms: number | null;
  status: ExplorationRunStatus;
  sources_json: string;
  journal_rel_path: string | null;
  belief_updated: boolean;
  followups_spawned: number;
  novelty_score: number | null;
  teaser: string | null;
  thought_summary: string | null;
  error_text: string | null;
}

export interface ExplorationsResponse {
  db_present: boolean;
  runs: ExplorationRun[];
}

export interface JournalResponse {
  run_id: number;
  journal_rel_path: string;
  content: string;
  truncated: boolean;
}

// ---------------------------------------------------------------------------
// Traces & tagging
// ---------------------------------------------------------------------------
export type TraceTagKind = 'gold' | 'edited' | 'rejected';

/**
 * Opaque trace reference accepted by `POST /api/traces/:ref/tag`. The backend accepts both
 * the numeric SQLite trace row id and the proxy's UUID session id (`x-rusty-ai-trace-id`).
 */
export type TraceRef = string;

export interface TraceTag {
  id: number;
  trace_id: number;
  tag: TraceTagKind;
  edited_response: string | null;
  note: string | null;
  created_at_ms: number;
}

export interface TraceSummary {
  id: number;
  created_at_ms: number;
  session_id: string | null;
  source: string;
  model: string | null;
  endpoint: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  ttft_ms: number | null;
  total_ms: number | null;
  free_vram_mib: number | null;
  truncated: boolean;
  status: string;
  error_text: string | null;
  response_preview: string | null;
  preview_truncated: boolean;
  latest_tag: TraceTagKind | null;
  tags: TraceTag[];
}

export interface TracesResponse {
  db_present: boolean;
  traces: TraceSummary[];
}

/** POST /api/traces/:id/tag body. */
export interface TraceTagBody {
  tag: TraceTagKind;
  edited_response?: string;
  note?: string;
}

// ---------------------------------------------------------------------------
// Action triggers: POST /api/explore, POST /api/heartbeat
// ---------------------------------------------------------------------------
export interface ExploreTriggerBody {
  topic?: string;
  curiosity_id?: number;
  no_web?: boolean;
  dry_run?: boolean;
  max_sources?: number;
}

export interface HeartbeatTriggerBody {
  explore?: boolean;
  no_web?: boolean;
  dry_run?: boolean;
  force?: boolean;
  ignore_quiet_hours?: boolean;
  max_sources?: number;
}

export interface ExploreSourceSummary {
  kind: string;
  reference: string;
  title: string | null;
  bytes: number;
  truncated: boolean;
}

export interface ExploreReport {
  status: string;
  dry_run: boolean;
  run_id: number | null;
  curiosity_id: number | null;
  topic: string | null;
  question: string | null;
  sources: ExploreSourceSummary[];
  journal_rel_path: string | null;
  belief_updated: boolean;
  mind_state_updated: boolean;
  followups_spawned: number;
  novelty_score: number | null;
  teaser: string | null;
  thought_summary: string | null;
  prompt_summary: string | null;
  reindexed: boolean;
  warnings: string[];
}

export interface InitiativeCandidate {
  trigger_kind: OutboxTriggerKind;
  score: number;
  reason: string;
  title: string;
  context_summary: string;
  exploration_run_id: number | null;
  curiosity_id: number | null;
}

/** `#[serde(tag = "kind", rename_all = "snake_case")]` - only the fields the UI reads are typed. */
export type InitiativeOutcome =
  | { kind: 'suppressed'; reason: string; details: string }
  | { kind: 'below_threshold'; best_score: number | null; threshold: number; reason: string }
  | { kind: 'dry_run_ready'; candidate: InitiativeCandidate; threshold: number }
  | { kind: 'model_quiet'; candidate: InitiativeCandidate }
  | { kind: 'queued'; message: OutboxMessage; candidate: InitiativeCandidate; mind_state_updated: boolean }
  | { kind: string; [key: string]: unknown };

export interface InitiativeReport {
  dry_run: boolean;
  pending_count: number;
  count_last_24h: number;
  last_ping_at_ms: number | null;
  last_trace_at_ms: number | null;
  candidates: InitiativeCandidate[];
  outcome: InitiativeOutcome;
  prompt_preview: string | null;
  warnings: string[];
  [key: string]: unknown;
}

export interface HeartbeatReport {
  status: string;
  dry_run: boolean;
  run_id: number | null;
  already_running_run_id: number | null;
  skipped_precheck: boolean;
  precheck: Record<string, unknown> | null;
  explore: ExploreReport | null;
  initiative: InitiativeReport | null;
  warnings: string[];
}

// ---------------------------------------------------------------------------
// POST /api/chat request + SSE events
// ---------------------------------------------------------------------------
export interface ChatMessageInput {
  role: 'user' | 'assistant';
  content: string;
}

export interface ChatRequest {
  messages: ChatMessageInput[];
  session_id?: string;
  recall_top_k?: number;
}

export interface RecalledMemory {
  rel_path: string;
  heading: string;
  kind: string;
  score: number;
  snippet: string;
}

/** `event: meta` - sent once, first. `trace_id` comes from `x-rusty-ai-trace-id`. */
export interface SseMeta {
  trace_id: string | null;
  recalled: RecalledMemory[];
}

/** `event: delta` */
export interface SseDelta {
  content: string;
}

/** `event: done` */
export interface SseDone {
  trace_id: string | null;
  finish_reason: string | null;
}

/** `event: error` (terminal) */
export interface SseError {
  error: string;
}