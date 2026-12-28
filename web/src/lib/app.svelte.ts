// Shared reactive application state (Svelte 5 runes). One small module instead of a store
// library keeps the bundle tiny.
import {
  ApiError,
  dismissOutbox,
  getHealth,
  getMind,
  getOutbox,
  markOutboxRead,
  tagTrace,
  triggerExplore,
  triggerHeartbeat
} from './api';
import { streamChat } from './sse';
import type {
  ChatMessageInput,
  ExploreReport,
  Health,
  HeartbeatReport,
  MindResponse,
  OutboxMessage,
  RecalledMemory,
  TraceTagKind
} from './types';

export type Theme = 'dark' | 'light';
export type InspectorTab = 'mind' | 'curiosity' | 'diffs' | 'traces' | 'avatar';
export type PaneView = 'chat' | 'inspector';
export type ActionKind = 'explore' | 'heartbeat';
export type NoticeKind = 'info' | 'success' | 'warn' | 'error';

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  /** `streaming` while SSE deltas arrive. */
  status: 'streaming' | 'done' | 'error' | 'aborted';
  recalled: RecalledMemory[];
  traceId: string | null;
  finishReason: string | null;
  error: string | null;
  /** Show a "backend offline" hint (HTTP 502 / network failure). */
  offline: boolean;
  /** Pulled-in proactive ping (rendered with an "Amadeus calling" marker). */
  ping: { id: number; trigger: string; score: number } | null;
  tag: TraceTagKind | null;
  tagError: string | null;
}

export interface Notice {
  kind: NoticeKind;
  text: string;
}

const THEME_KEY = 'rusty-ai.theme';

function loadTheme(): Theme {
  try {
    const stored = localStorage.getItem(THEME_KEY);
    if (stored === 'light' || stored === 'dark') return stored;
  } catch {
    /* storage unavailable */
  }
  return 'dark';
}

function uid(): string {
  return typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export const app = $state({
  theme: loadTheme() as Theme,
  health: null as Health | null,
  healthError: null as string | null,
  mind: null as MindResponse | null,
  mindError: null as string | null,
  pings: [] as OutboxMessage[],
  tab: 'mind' as InspectorTab,
  pane: 'chat' as PaneView,
  /** Bumped after any state-changing action so inspector tabs refetch. */
  dataVersion: 0,
  action: null as ActionKind | null,
  notice: null as Notice | null,
  sessionId: uid(),
  messages: [] as ChatMessage[],
  streaming: false
});

// --- Theme --------------------------------------------------------------------------------
export function applyTheme(theme: Theme): void {
  app.theme = theme;
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    /* ignore */
  }
}

export function toggleTheme(): void {
  applyTheme(app.theme === 'dark' ? 'light' : 'dark');
}

// --- Notices ------------------------------------------------------------------------------
let noticeTimer: ReturnType<typeof setTimeout> | undefined;

export function notify(kind: NoticeKind, text: string, ttlMs = 14_000): void {
  app.notice = { kind, text };
  clearTimeout(noticeTimer);
  if (ttlMs > 0) noticeTimer = setTimeout(() => (app.notice = null), ttlMs);
}

export function clearNotice(): void {
  clearTimeout(noticeTimer);
  app.notice = null;
}

export function errText(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return String(err);
}

// --- Live data polling --------------------------------------------------------------------
export async function refreshHealth(): Promise<void> {
  try {
    app.health = await getHealth();
    app.healthError = null;
  } catch (err) {
    app.health = null;
    app.healthError = errText(err);
  }
}

export async function refreshMind(): Promise<void> {
  try {
    app.mind = await getMind();
    app.mindError = null;
  } catch (err) {
    app.mindError = errText(err);
  }
}

export async function refreshPings(): Promise<void> {
  try {
    const res = await getOutbox('pending', 20);
    app.pings = res.messages;
  } catch {
    /* keep the last known pings */
  }
}

export async function refreshAll(): Promise<void> {
  await Promise.all([refreshHealth(), refreshMind(), refreshPings()]);
}

export function bumpData(): void {
  app.dataVersion += 1;
}

let pollTimer: ReturnType<typeof setInterval> | undefined;

export function startPolling(intervalMs = 10_000): () => void {
  void refreshAll();
  const tick = () => {
    if (document.visibilityState === 'visible') void refreshAll();
  };
  pollTimer = setInterval(tick, intervalMs);
  document.addEventListener('visibilitychange', tick);
  return () => {
    clearInterval(pollTimer);
    document.removeEventListener('visibilitychange', tick);
  };
}

// --- Explore / heartbeat triggers ---------------------------------------------------------
function summarizeExplore(r: ExploreReport): string {
  const bits = [`Exploration ${r.status}`];
  if (r.topic) bits.push(`on "${r.topic}"`);
  if (r.novelty_score !== null) bits.push(`(novelty ${r.novelty_score})`);
  if (r.teaser) bits.push(`- ${r.teaser}`);
  if (r.dry_run) bits.push('[dry run]');
  return bits.join(' ');
}

function summarizeHeartbeat(r: HeartbeatReport): string {
  if (r.status === 'already_running') return 'A heartbeat is already running elsewhere.';
  const bits = [`Heartbeat ${r.status}`];
  const outcome = r.initiative?.outcome;
  if (outcome) bits.push(`- initiative: ${outcome.kind.replace(/_/g, ' ')}`);
  if (r.explore) bits.push(`- ${summarizeExplore(r.explore)}`);
  return bits.join(' ');
}

export async function runAction(kind: ActionKind): Promise<void> {
  if (app.action) return;
  app.action = kind;
  clearNotice();
  try {
    if (kind === 'explore') {
      const report = await triggerExplore({});
      notify(report.status === 'failed' ? 'warn' : 'success', summarizeExplore(report));
    } else {
      const report = await triggerHeartbeat({});
      notify('success', summarizeHeartbeat(report));
    }
  } catch (err) {
    if (err instanceof ApiError && err.isBusy) {
      notify('warn', 'Rusty is already busy with an explore or heartbeat run - try again in a moment.');
    } else if (err instanceof ApiError && err.isUpstreamDown) {
      notify('error', `The local model proxy is unreachable or the run failed: ${err.message}`);
    } else {
      notify('error', errText(err));
    }
  } finally {
    app.action = null;
    await refreshAll();
    bumpData();
  }
}

// --- Proactive pings ----------------------------------------------------------------------
export async function pullPingIntoChat(ping: OutboxMessage): Promise<void> {
  try {
    await markOutboxRead(ping.id);
  } catch (err) {
    notify('error', `Could not mark ping as read: ${errText(err)}`);
    return;
  }
  app.messages.push({
    id: uid(),
    role: 'assistant',
    content: ping.message,
    status: 'done',
    recalled: [],
    traceId: null,
    finishReason: null,
    error: null,
    offline: false,
    ping: { id: ping.id, trigger: ping.trigger_kind, score: ping.score },
    tag: null,
    tagError: null
  });
  app.pane = 'chat';
  await refreshPings();
  void refreshMind();
}

export async function dismissPing(ping: OutboxMessage): Promise<void> {
  try {
    await dismissOutbox(ping.id);
  } catch (err) {
    notify('error', `Could not dismiss ping: ${errText(err)}`);
  }
  await refreshPings();
  void refreshMind();
}

// --- Chat ---------------------------------------------------------------------------------
const MAX_HISTORY_MESSAGES = 40;
let chatAbort: AbortController | null = null;

function historyFor(messages: ChatMessage[]): ChatMessageInput[] {
  return messages
    .filter((m) => m.content.trim() !== '' && (m.status === 'done' || m.role === 'user'))
    .slice(-MAX_HISTORY_MESSAGES)
    .map((m) => ({ role: m.role, content: m.content }));
}

async function streamAssistantReply(): Promise<void> {
  const history = historyFor(app.messages);
  app.messages.push({
    id: uid(),
    role: 'assistant',
    content: '',
    status: 'streaming',
    recalled: [],
    traceId: null,
    finishReason: null,
    error: null,
    offline: false,
    ping: null,
    tag: null,
    tagError: null
  });
  // Re-read through the reactive proxy so mutations below trigger updates.
  const msg = app.messages[app.messages.length - 1] as ChatMessage;
  chatAbort = new AbortController();
  app.streaming = true;
  try {
    await streamChat(
      { messages: history, session_id: app.sessionId },
      {
        onMeta: (meta) => {
          msg.recalled = meta.recalled ?? [];
          msg.traceId = meta.trace_id;
        },
        onDelta: (d) => {
          msg.content += d.content;
        },
        onDone: (d) => {
          msg.finishReason = d.finish_reason;
          if (d.trace_id) msg.traceId = d.trace_id;
          msg.status = 'done';
        },
        onError: (e) => {
          msg.error = e.error;
          msg.status = 'error';
        }
      },
      chatAbort.signal
    );
    if (msg.status === 'streaming') msg.status = msg.content ? 'done' : 'error';
    if (msg.status === 'error' && !msg.error) msg.error = 'The stream ended without a reply.';
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      msg.status = 'aborted';
    } else {
      msg.status = 'error';
      msg.error = errText(err);
      msg.offline = err instanceof ApiError && (err.status === 502 || err.status === 0);
    }
  } finally {
    chatAbort = null;
    app.streaming = false;
    void refreshPings();
  }
}

export async function sendChat(text: string): Promise<void> {
  const content = text.trim();
  if (!content || app.streaming) return;
  app.messages.push({
    id: uid(),
    role: 'user',
    content,
    status: 'done',
    recalled: [],
    traceId: null,
    finishReason: null,
    error: null,
    offline: false,
    ping: null,
    tag: null,
    tagError: null
  });
  await streamAssistantReply();
}

/** Drop a failed/aborted assistant message and ask again from the preceding history. */
export async function retryLast(): Promise<void> {
  if (app.streaming) return;
  const last = app.messages[app.messages.length - 1];
  if (last && last.role === 'assistant' && (last.status === 'error' || last.status === 'aborted')) {
    app.messages.pop();
  }
  await streamAssistantReply();
}

export function stopChat(): void {
  chatAbort?.abort();
}

export function clearChat(): void {
  stopChat();
  app.messages = [];
  app.sessionId = uid();
}

// --- Evolution tagging --------------------------------------------------------------------
/**
 * Trace reference for a live reply, or `null` when none is present yet. The proxy emits a
 * UUID (`x-rusty-ai-trace-id`), while manual/direct callers may have a numeric row id; both
 * are valid opaque references for the tagging endpoint, so no numeric-only gate is applied.
 */
export function traceRef(msg: ChatMessage): string | null {
  const ref = msg.traceId?.trim();
  return ref ? ref : null;
}

export async function tagMessage(msg: ChatMessage, tag: TraceTagKind, editedResponse?: string): Promise<boolean> {
  const ref = traceRef(msg);
  if (ref === null) {
    msg.tagError = 'This reply has no trace id yet, so it cannot be tagged.';
    return false;
  }
  msg.tagError = null;
  try {
    await tagTrace(ref, editedResponse ? { tag, edited_response: editedResponse } : { tag });
    msg.tag = tag;
    bumpData();
    return true;
  } catch (err) {
    msg.tagError = errText(err);
    return false;
  }
}