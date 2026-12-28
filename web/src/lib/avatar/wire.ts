// Rust<->browser wire client (spec §6, AC3): versioned SSE envelope handling with seq dedupe,
// replay/snapshot/gap reconciliation and ack POSTs, behind a swappable transport interface so a
// future desktop shell can replace EventSource/fetch without touching motion logic.
import type { ApplyAck, AckReason } from './arbiter';
import type { Emotion, Gesture, LookTarget, MoodPosture, Viseme } from './catalog';
import { finiteOr } from './math';

export const ENVELOPE_VERSION = 1;

export interface VisemeTimelineEntry {
  t_ms: number;
  viseme: Viseme;
  weight: number;
}

export interface MotionExpressPayload {
  kind: 'motion.express';
  effective_priority: number;
  emotion: Emotion;
  intensity: number;
  hold_ms: number;
  cooldown_ms: number;
  expires_at_ms: number;
}

export interface MotionGesturePayload {
  kind: 'motion.gesture';
  gesture: Gesture;
  priority: number;
  effective_priority: number;
  cooldown_ms: number;
  variant_count: number;
  expires_at_ms: number;
}

export interface MotionLookAtPayload {
  kind: 'motion.look_at';
  target: LookTarget;
  duration_ms: number;
  effective_priority: number;
  expires_at_ms: number;
}

export interface SpeechSpeakPayload {
  kind: 'speech.speak';
  utterance_id: string;
  text?: string;
  text_bytes?: number;
  interrupt: boolean;
  emotion_hint: Emotion | null;
  visemes?: VisemeTimelineEntry[];
  estimated_ms: number;
  effective_priority: number;
}

export interface SpeechCancelPayload {
  kind: 'speech.cancel';
  utterance_id: string;
  reason: string;
}

export interface MotionIdlePayload {
  kind: 'motion.idle';
  mood_posture: MoodPosture;
  effective_priority: number;
}

export type AvatarCommandPayload =
  | MotionExpressPayload
  | MotionGesturePayload
  | MotionLookAtPayload
  | SpeechSpeakPayload
  | SpeechCancelPayload
  | MotionIdlePayload;

export interface AvatarCommandEnvelope {
  v: 1;
  seq: number;
  ts_ms: number;
  type: 'avatar_command';
  call_id: string;
  payload: AvatarCommandPayload;
}

export interface AvatarErrorEnvelope {
  v: 1;
  seq: number;
  ts_ms: number;
  type: 'avatar_error';
  call_id: string | null;
  payload: { code?: string; message?: string; [key: string]: unknown };
}

export interface AvatarSnapshotDesired {
  idle: { mood_posture: MoodPosture };
  emotion: { emotion: Emotion; intensity: number; hold_sec: number };
  look_at: { target: LookTarget; duration_sec: number };
}

export interface AvatarSnapshotPayload {
  schema_version: number;
  catalog_version: string;
  last_seq: number;
  gap: boolean;
  subscribers: number;
  desired: AvatarSnapshotDesired;
  cooldowns: {
    emotions: Partial<Record<Emotion, number>>;
    gestures: Partial<Record<Gesture, number>>;
  };
}

export interface AvatarSnapshotEnvelope {
  v: 1;
  seq: null;
  ts_ms: number;
  type: 'avatar_snapshot';
  call_id: null;
  payload: AvatarSnapshotPayload;
}

export interface AvatarPingEnvelope {
  v: 1;
  seq: null;
  ts_ms: number;
  type: 'avatar_ping';
  call_id: null;
  payload: Record<string, unknown>;
}

export type AvatarAckStatus = 'applied' | 'suppressed' | 'rejected' | 'expired' | 'ignored';
export type AvatarAckAudio = 'locked' | 'muted_until_user_gesture' | 'playing' | 'unavailable';

export interface AvatarAck {
  v: 1;
  type: 'avatar_ack';
  seq: number;
  call_id: string;
  status: AvatarAckStatus;
  reason: AckReason | null;
  applied_at_ms: number;
  audio?: AvatarAckAudio;
  render?: { mode: 'vrm' | 'svg-2d'; fps: number };
}

export type WireStatus = 'connecting' | 'connected' | 'reconnecting' | 'offline';

export interface WireFrame {
  event: string;
  data: string;
  lastEventId?: string;
}

export interface AvatarTransportHandlers {
  onFrame: (frame: WireFrame) => void;
  onStatus: (status: WireStatus) => void;
}

/** Swappable transport boundary (browser EventSource/fetch by default; desktop shell can inject). */
export interface AvatarTransport {
  connect(handlers: AvatarTransportHandlers): void;
  close(): void;
  postAck(ack: AvatarAck): Promise<void>;
}

export interface AvatarWireCallbacks {
  onCommand: (event: AvatarCommandEnvelope) => ApplyAck;
  onSnapshot?: (payload: AvatarSnapshotPayload, envelope: AvatarSnapshotEnvelope) => void;
  onError?: (envelope: AvatarErrorEnvelope) => void;
  onAck?: (ack: AvatarAck) => void;
  onStatus?: (status: WireStatus) => void;
  onTransportError?: (message: string) => void;
  onWarning?: (message: string) => void;
  /** Optional audio-gate hook for speech.speak acks (before gesture -> muted; after -> playing/unavailable). */
  resolveAckAudio?: (event: AvatarCommandEnvelope, outcome: ApplyAck) => AvatarAckAudio | null;
}

export type WireAckOutcome = ApplyAck;

const SSE_EVENT_TYPES = [
  'avatar_snapshot',
  'avatar_command',
  'avatar_error',
  'avatar_ping'
] as const;

const ALLOWED_REASONS = new Set<string>([
  'lower_priority',
  'cooldown_active',
  'duplicate_seq',
  'unsupported_kind',
  'asset_unavailable',
  'webgl_unavailable'
]);

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

export class AvatarWireClient {
  private lastAppliedSeq = 0;
  private status: WireStatus = 'offline';
  private started = false;

  constructor(
    private readonly transport: AvatarTransport,
    private readonly callbacks: AvatarWireCallbacks,
    private readonly nowMs: () => number = () => Date.now()
  ) {}

  get cursor(): number {
    return this.lastAppliedSeq;
  }

  get currentStatus(): WireStatus {
    return this.status;
  }

  start(): void {
    if (this.started) return;
    this.started = true;
    this.setStatus('connecting');
    this.transport.connect({
      onFrame: (frame) => this.handleFrame(frame),
      onStatus: (status) => this.setStatus(status)
    });
  }

  stop(): void {
    if (!this.started) return;
    this.started = false;
    this.transport.close();
    this.setStatus('offline');
  }

  /** Feed a raw SSE frame; exposed for transport adapters and unit tests. */
  handleFrame(frame: WireFrame): void {
    if (!frame || typeof frame.data !== 'string') return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(frame.data);
    } catch {
      this.callbacks.onTransportError?.('malformed SSE JSON frame');
      return;
    }
    const env = asRecord(parsed);
    if (!env) return;
    if (env.v !== ENVELOPE_VERSION) {
      this.callbacks.onWarning?.(`unsupported envelope version ${String(env.v)}`);
      return;
    }
    const type = env.type;
    if (type === 'avatar_ping') return;
    if (type === 'avatar_snapshot') {
      this.handleSnapshot(env);
      return;
    }
    if (type === 'avatar_command') {
      this.handleCommand(env);
      return;
    }
    if (type === 'avatar_error') {
      this.handleError(env);
    }
  }

  private handleSnapshot(env: Record<string, unknown>): void {
    const payload = asRecord(env.payload);
    if (!payload) return;
    const lastSeqRaw = payload.last_seq;
    const lastSeq =
      typeof lastSeqRaw === 'number' && Number.isFinite(lastSeqRaw) && lastSeqRaw >= 0
        ? Math.floor(lastSeqRaw)
        : 0;
    const gap = payload.gap === true;
    // Spec §6.1: reconcile non-transient desired state; gap / restarted bus resets cursor.
    const snapshot = {
      schema_version: finiteOr(payload.schema_version, 1),
      catalog_version:
        typeof payload.catalog_version === 'string' ? payload.catalog_version : '',
      last_seq: lastSeq,
      gap,
      subscribers: finiteOr(payload.subscribers, 0),
      desired: (asRecord(payload.desired) ?? {}) as unknown as AvatarSnapshotDesired,
      cooldowns: (asRecord(payload.cooldowns) ?? {}) as unknown as AvatarSnapshotPayload['cooldowns']
    } satisfies AvatarSnapshotPayload;

    if (gap || lastSeq < this.lastAppliedSeq) {
      this.lastAppliedSeq = lastSeq;
    } else {
      this.lastAppliedSeq = Math.max(this.lastAppliedSeq, lastSeq);
    }
    this.callbacks.onSnapshot?.(snapshot, {
      v: 1,
      seq: null,
      ts_ms: finiteOr(env.ts_ms, 0),
      type: 'avatar_snapshot',
      call_id: null,
      payload: snapshot
    });
  }

  private handleCommand(env: Record<string, unknown>): void {
    const seq = env.seq;
    const callId = env.call_id;
    if (
      typeof seq !== 'number' ||
      !Number.isInteger(seq) ||
      seq < 1 ||
      typeof callId !== 'string' ||
      callId.length === 0
    ) {
      return;
    }
    if (seq <= this.lastAppliedSeq) return; // duplicate / already reflected by snapshot

    const payload = asRecord(env.payload);
    if (!payload) {
      this.lastAppliedSeq = seq;
      this.sendAck(seq, callId, { status: 'ignored', reason: 'unsupported_kind' }, null);
      return;
    }
    const event: AvatarCommandEnvelope = {
      v: 1,
      seq,
      ts_ms: finiteOr(env.ts_ms, this.nowMs()),
      type: 'avatar_command',
      call_id: callId,
      payload: payload as unknown as AvatarCommandPayload
    };
    let outcome: ApplyAck;
    try {
      outcome = this.callbacks.onCommand(event);
    } catch {
      outcome = { status: 'ignored', reason: 'unsupported_kind' };
    }
    this.lastAppliedSeq = seq;
    const kind = typeof payload.kind === 'string' ? payload.kind : '';
    let audio: AvatarAckAudio | null =
      kind === 'speech.speak' && outcome.status === 'applied'
        ? 'muted_until_user_gesture'
        : null;
    if (this.callbacks.resolveAckAudio) {
      try {
        audio = this.callbacks.resolveAckAudio(event, outcome) ?? null;
      } catch {
        /* keep default audio mode if the audio gate callback fails */
      }
    }
    this.sendAck(seq, callId, outcome, audio);
  }

  private handleError(env: Record<string, unknown>): void {
    const seq = env.seq;
    if (typeof seq !== 'number' || !Number.isInteger(seq) || seq < 1) return;
    if (seq <= this.lastAppliedSeq) return;
    const callId =
      typeof env.call_id === 'string' && env.call_id.length > 0 ? env.call_id : 'avatar-error';
    const payload = asRecord(env.payload) ?? {};
    this.lastAppliedSeq = seq;
    this.callbacks.onError?.({
      v: 1,
      seq,
      ts_ms: finiteOr(env.ts_ms, this.nowMs()),
      type: 'avatar_error',
      call_id: typeof env.call_id === 'string' ? env.call_id : null,
      payload
    });
    this.sendAck(seq, callId, { status: 'ignored', reason: 'unsupported_kind' }, null);
  }

  private sendAck(
    seq: number,
    callId: string,
    outcome: ApplyAck,
    audio: AvatarAckAudio | null
  ): void {
    const reason =
      typeof outcome.reason === 'string' && ALLOWED_REASONS.has(outcome.reason)
        ? (outcome.reason as AckReason)
        : null;
    const appliedAt = this.nowMs();
    const ack: AvatarAck = {
      v: 1,
      type: 'avatar_ack',
      seq,
      call_id: callId,
      status: outcome.status,
      reason,
      applied_at_ms: Math.max(0, Math.round(finiteOr(appliedAt, 0)))
    };
    if (audio) ack.audio = audio;
    this.callbacks.onAck?.(ack);
    void this.transport.postAck(ack).catch((err: unknown) => {
      const message = err instanceof Error ? err.message : String(err);
      this.callbacks.onTransportError?.(`ack failed: ${message}`);
    });
  }

  private setStatus(status: WireStatus): void {
    if (this.status === status) return;
    this.status = status;
    this.callbacks.onStatus?.(status);
  }
}

export interface BrowserTransportOptions {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  eventSourceImpl?: typeof EventSource;
}

/** Same-origin EventSource + fetch transport for the browser (no external network). */
export function createBrowserTransport(options: BrowserTransportOptions = {}): AvatarTransport {
  const base = (options.baseUrl ?? '').replace(/\/+$/, '');
  const fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  const EventSourceCtor =
    options.eventSourceImpl ??
    (typeof EventSource !== 'undefined' ? EventSource : undefined);
  let source: EventSource | null = null;

  return {
    connect(handlers) {
      if (!EventSourceCtor) {
        throw new Error('EventSource is unavailable in this environment');
      }
      source?.close();
      const es = new EventSourceCtor(`${base}/api/avatar/events`);
      source = es;
      for (const event of SSE_EVENT_TYPES) {
        es.addEventListener(event, (ev: Event) => {
          const msg = ev as unknown as MessageEvent<string>;
          handlers.onFrame({
            event,
            data: typeof msg.data === 'string' ? msg.data : '',
            lastEventId: msg.lastEventId || undefined
          });
        });
      }
      es.onopen = () => handlers.onStatus('connected');
      es.onerror = () => handlers.onStatus(es.readyState === 2 ? 'offline' : 'reconnecting');
    },
    close() {
      source?.close();
      source = null;
    },
    async postAck(ack) {
      const res = await fetchImpl(`${base}/api/avatar/ack`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(ack),
        cache: 'no-store'
      });
      if (!res.ok) {
        let code = `http_${res.status}`;
        try {
          const body = (await res.json()) as { code?: unknown };
          if (typeof body?.code === 'string') code = body.code;
        } catch {
          /* keep http status code */
        }
        throw new Error(code);
      }
    }
  };
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((v) => typeof v === 'string');
}

function hasNumbers(obj: Record<string, unknown> | null, keys: readonly string[]): boolean {
  if (!obj) return false;
  return keys.every((key) => typeof obj[key] === 'number' && Number.isFinite(obj[key]));
}

function hasCooldownMap(
  value: unknown,
  keys: readonly string[]
): boolean {
  const map = asRecord(value);
  if (!map) return false;
  return keys.every((key) => typeof map[key] === 'number' && Number.isFinite(map[key]));
}

/** Validate the `/api/avatar/capabilities` payload deeply enough for the inspector to render. */
export function isCapabilitiesShape(value: unknown): boolean {
  const obj = asRecord(value);
  if (!obj) return false;
  const expressions = asRecord(obj.expressions);
  const gestures = asRecord(obj.gestures);
  const lookAt = asRecord(obj.look_at);
  const speak = asRecord(obj.speak);
  const idle = asRecord(obj.idle);
  const limits = asRecord(obj.limits);
  const model = asRecord(obj.model);
  if (
    !expressions ||
    !gestures ||
    !lookAt ||
    !speak ||
    !idle ||
    !limits ||
    !model ||
    typeof obj.catalog_version !== 'string' ||
    !isStringArray(expressions.emotions) ||
    !isStringArray(gestures.clips) ||
    !isStringArray(lookAt.targets) ||
    !isStringArray(speak.visemes) ||
    !isStringArray(idle.mood_postures)
  ) {
    return false;
  }
  if (
    !hasCooldownMap(expressions.cooldown_ms, expressions.emotions) ||
    !hasCooldownMap(gestures.cooldown_ms, gestures.clips) ||
    typeof expressions.default_intensity !== 'number' ||
    typeof expressions.attack_k !== 'number' ||
    typeof expressions.release_k !== 'number' ||
    typeof gestures.default_priority !== 'number' ||
    typeof gestures.variants_per_clip !== 'number' ||
    !hasNumbers(limits, [
      'tool_calls_per_sec',
      'bus_ring_events',
      'max_ack_bytes',
      'max_static_model_bytes'
    ]) ||
    typeof model.allowed_asset_prefix !== 'string' ||
    typeof model.default_asset !== 'string' ||
    typeof speak.max_text_bytes !== 'number' ||
    typeof speak.priority !== 'number' ||
    typeof idle.breath_hz !== 'number'
  ) {
    return false;
  }
  const targetDegrees = asRecord(lookAt.target_degrees);
  if (!targetDegrees) return false;
  for (const target of lookAt.targets) {
    const deg = asRecord(targetDegrees[target]);
    if (!deg || typeof deg.yaw !== 'number' || typeof deg.pitch !== 'number') return false;
  }
  return true;
}

