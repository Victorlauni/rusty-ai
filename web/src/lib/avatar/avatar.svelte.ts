// Shared Svelte 5 rune store + runtime session for the avatar stage and inspector.
// The stage holds the imperative controller; this module owns the single SSE wire client,
// arbiter, capabilities fetch, call log and last-ack telemetry.
import { CAPABILITIES, type Capabilities } from './catalog';
import {
  MotionArbiter,
  type ApplyAck,
  type SnapshotCooldowns,
  type SnapshotDesired
} from './arbiter';
import { AvatarAudio, type AudioAdapter, type AudioGateStatus } from './audio';
import type { AvatarTelemetry } from './telemetry';
import {
  AvatarWireClient,
  createBrowserTransport,
  isCapabilitiesShape,
  type AvatarAck,
  type AvatarAckAudio,
  type AvatarCommandEnvelope,
  type AvatarWireCallbacks,
  type WireStatus
} from './wire';

export type CapabilitiesSource = 'api' | 'bundled';
export type AvatarLogStatus = 'ok' | 'warn' | 'error';
export type AvatarLogSource = 'bus' | 'dev';

export interface AvatarLogEntry {
  id: string;
  at: number;
  source: AvatarLogSource;
  label: string;
  status: AvatarLogStatus;
  detail: string;
  seq?: number | null;
  callId?: string | null;
  raw?: unknown;
}

export const avatar = $state({
  status: 'offline' as WireStatus,
  capabilities: CAPABILITIES as Capabilities,
  capabilitiesSource: 'bundled' as CapabilitiesSource,
  capabilitiesError: null as string | null,
  telemetry: null as AvatarTelemetry | null,
  log: [] as AvatarLogEntry[],
  lastAck: null as AvatarAck | null,
  lastError: null as string | null,
  audioStatus: 'locked' as AudioGateStatus
});

let arbiterInstance: MotionArbiter | null = null;
let wireInstance: AvatarWireClient | null = null;
let audioInstance: AvatarAudio | null = null;
let refCount = 0;
let logCounter = 0;
let rpcId = 0;
let capabilitiesRequest = 0;

export function isLoopbackHost(): boolean {
  if (typeof window === 'undefined') return false;
  const host = window.location.hostname;
  return host === '127.0.0.1' || host === 'localhost' || host === '::1' || host === '[::1]';
}

export function getAvatarArbiter(): MotionArbiter | null {
  return arbiterInstance;
}

/**
 * Enable audio from an explicit user gesture (click handler in stage/inspector). This is the
 * only code path that constructs/resumes an AudioContext; before it, audioStatus stays locked
 * and speech acks report `muted_until_user_gesture`.
 */
function createAudioGate(): AvatarAudio {
  return new AvatarAudio({
    onStatusChange: (status) => {
      avatar.audioStatus = status;
    }
  });
}

export function enableAvatarAudio(): AudioGateStatus {
  if (!audioInstance) {
    audioInstance = createAudioGate();
  }
  const status = audioInstance.unlockFromUserGesture();
  avatar.audioStatus = status;
  return status;
}

/** Local-TTS adapter slot for a future slice (S3 ships no TTS engine/network calls). */
export function setAvatarAudioAdapter(adapter: AudioAdapter | null): void {
  if (!audioInstance) audioInstance = createAudioGate();
  audioInstance.setAdapter(adapter);
}

export function updateAvatarTelemetry(telemetry: AvatarTelemetry): void {
  avatar.telemetry = telemetry;
}

export function clearAvatarLog(): void {
  avatar.log = [];
}

export function addAvatarLog(entry: Omit<AvatarLogEntry, 'id' | 'at'>): void {
  logCounter += 1;
  const full: AvatarLogEntry = { ...entry, id: `avatar-log-${logCounter}`, at: Date.now() };
  avatar.log = [full, ...avatar.log].slice(0, 80);
}

function compact(value: unknown): string {
  try {
    const text = JSON.stringify(value);
    if (!text) return '';
    return text.length > 140 ? `${text.slice(0, 137)}...` : text;
  } catch {
    return String(value);
  }
}

function describeCommandPayload(payload: Record<string, unknown>): string {
  switch (payload.kind) {
    case 'motion.express':
      return `emotion ${String(payload.emotion)} intensity ${String(payload.intensity)} hold ${String(payload.hold_ms)}ms`;
    case 'motion.gesture':
      return `${String(payload.gesture)} priority ${String(payload.priority)} (${String(payload.effective_priority)})`;
    case 'motion.look_at':
      return `target ${String(payload.target)} ${String(payload.duration_ms)}ms`;
    case 'speech.speak':
      return `utterance ${String(payload.utterance_id)}${payload.interrupt ? ' (interrupt)' : ''}`;
    case 'speech.cancel':
      return `cancel ${String(payload.utterance_id)} (${String(payload.reason)})`;
    case 'motion.idle':
      return `posture ${String(payload.mood_posture)}`;
    default:
      return compact(payload);
  }
}

function buildWireCallbacks(): AvatarWireCallbacks {
  return {
    onCommand: (event: AvatarCommandEnvelope): ApplyAck => {
      const arbiter = arbiterInstance;
      const payload = event.payload as unknown as Record<string, unknown>;
      const now = Date.now();
      if (payload.kind === 'speech.speak' && payload.interrupt === true) {
        audioInstance?.stopSpeech();
      }
      const ack: ApplyAck = arbiter
        ? arbiter.applyCommand(payload, now, event.ts_ms)
        : { status: 'ignored', reason: 'unsupported_kind' };
      if (payload.kind === 'speech.cancel' && ack.status === 'applied') {
        audioInstance?.stopSpeech();
      } else if (
        payload.kind === 'motion.idle' &&
        ack.status === 'applied' &&
        !(arbiter?.lipSync.isBusy(Date.now()) ?? false)
      ) {
        audioInstance?.stopSpeech();
      }
      const status: AvatarLogStatus =
        ack.status === 'applied' ? 'ok' : ack.status === 'rejected' ? 'error' : 'warn';
      const reasonSuffix = ack.reason ? ` (${ack.reason})` : '';
      addAvatarLog({
        source: 'bus',
        label: `MCP command: ${String(payload.kind ?? 'unknown')}`,
        status,
        detail: `${describeCommandPayload(payload)} -> ack ${ack.status}${reasonSuffix}`,
        seq: event.seq,
        callId: event.call_id,
        raw: { envelope: event, ack }
      });
      return ack;
    },
    onSnapshot: (payload) => {
      const now = Date.now();
      arbiterInstance?.reconcileSnapshot(
        payload.desired as unknown as SnapshotDesired,
        payload.cooldowns as unknown as SnapshotCooldowns,
        now
      );
      if (payload.gap) {
        addAvatarLog({
          source: 'bus',
          label: 'SSE snapshot (gap recovery)',
          status: 'warn',
          detail: `cursor reset to last_seq ${payload.last_seq}`,
          seq: payload.last_seq,
          callId: null
        });
      }
    },
    onError: (envelope) => {
      const message =
        typeof envelope.payload.message === 'string'
          ? envelope.payload.message
          : envelope.payload.code ?? 'avatar bus error';
      avatar.lastError = message;
      addAvatarLog({
        source: 'bus',
        label: 'avatar_error',
        status: 'error',
        detail: message,
        seq: envelope.seq,
        callId: envelope.call_id,
        raw: envelope
      });
    },
    onAck: (ack) => {
      avatar.lastAck = ack;
    },
    onStatus: (status) => {
      avatar.status = status;
      if (status === 'connected') avatar.lastError = null;
    },
    onTransportError: (message) => {
      avatar.lastError = message;
      addAvatarLog({
        source: 'bus',
        label: 'avatar transport error',
        status: 'error',
        detail: message
      });
    },
    onWarning: (message) => {
      addAvatarLog({
        source: 'bus',
        label: 'wire warning',
        status: 'warn',
        detail: message
      });
    },
    resolveAckAudio: (event, outcome): AvatarAckAudio | null => {
      if (event.payload.kind !== 'speech.speak') return null;
      if (outcome.status !== 'applied') return null;
      const payload = event.payload;
      if (!audioInstance) return 'unavailable';
      return audioInstance.playSpeech({
        utteranceId: payload.utterance_id,
        text: payload.text,
        estimatedMs: payload.estimated_ms,
        visemes: payload.visemes
      });
    }
  };
}

function ensureRuntime(): void {
  if (!arbiterInstance) {
    arbiterInstance = new MotionArbiter({ capabilities: CAPABILITIES });
  }
  if (!audioInstance) {
    // Constructing the gate does NOT touch AudioContext (created only on user gesture).
    audioInstance = createAudioGate();
  }
  if (!wireInstance) {
    try {
      const transport = createBrowserTransport();
      const client = new AvatarWireClient(transport, buildWireCallbacks(), () => Date.now());
      client.start();
      wireInstance = client;
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      avatar.status = 'offline';
      avatar.lastError = `avatar transport unavailable: ${message}`;
      addAvatarLog({
        source: 'bus',
        label: 'avatar transport error',
        status: 'error',
        detail: message
      });
    }
  }
}

export function acquireAvatar(): () => void {
  refCount += 1;
  ensureRuntime();
  if (refCount === 1) {
    void refreshAvatarCapabilities();
  }
  let released = false;
  return () => {
    if (released) return;
    released = true;
    refCount = Math.max(0, refCount - 1);
    if (refCount === 0) {
      wireInstance?.stop();
      wireInstance = null;
      arbiterInstance = null;
      audioInstance?.close();
      audioInstance = null;
      avatar.audioStatus = 'locked';
      avatar.status = 'offline';
    }
  };
}

export async function refreshAvatarCapabilities(): Promise<void> {
  const request = ++capabilitiesRequest;
  try {
    const res = await fetch('/api/avatar/capabilities', {
      cache: 'no-store',
      headers: { Accept: 'application/json' }
    });
    if (!res.ok) throw new Error(`capabilities HTTP ${res.status}`);
    const body: unknown = await res.json();
    if (!isCapabilitiesShape(body)) {
      throw new Error('capabilities response has unexpected shape');
    }
    if (request !== capabilitiesRequest) return;
    avatar.capabilities = body as unknown as Capabilities;
    avatar.capabilitiesSource = 'api';
    avatar.capabilitiesError = null;
  } catch (err) {
    if (request !== capabilitiesRequest) return;
    avatar.capabilities = CAPABILITIES;
    avatar.capabilitiesSource = 'bundled';
    avatar.capabilitiesError = err instanceof Error ? err.message : String(err);
  }
}

/** Loopback-only dev drawer: send a real `/mcp` tools/call and log the tool result. */
export async function sendDevToolCall(tool: string, args: Record<string, unknown>): Promise<boolean> {
  if (!isLoopbackHost()) {
    avatar.lastError = 'dev tool drawer is loopback-only';
    return false;
  }
  rpcId += 1;
  const requestBody = {
    jsonrpc: '2.0',
    id: rpcId,
    method: 'tools/call',
    params: { name: tool, arguments: args }
  };
  let response: Response;
  try {
    response = await fetch('/mcp', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json, text/event-stream',
        'MCP-Protocol-Version': '2025-03-26'
      },
      body: JSON.stringify(requestBody),
      cache: 'no-store'
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    avatar.lastError = `MCP request failed: ${message}`;
    addAvatarLog({
      source: 'dev',
      label: `MCP tool call: ${tool}`,
      status: 'error',
      detail: `network error: ${message}`,
      raw: { request: requestBody }
    });
    return false;
  }
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const message = `HTTP ${response.status}`;
    avatar.lastError = `MCP request failed: ${message}`;
    addAvatarLog({
      source: 'dev',
      label: `MCP tool call: ${tool}`,
      status: 'error',
      detail: message,
      raw: { request: requestBody, response: body }
    });
    return false;
  }
  const record = (body ?? {}) as {
    error?: { code?: number; message?: string };
    result?: { content?: Array<{ type?: string; text?: string }>; isError?: boolean };
  };
  if (record.error) {
    const message = `${record.error.code ?? 'error'}: ${record.error.message ?? 'MCP error'}`;
    avatar.lastError = message;
    addAvatarLog({
      source: 'dev',
      label: `MCP tool call: ${tool}`,
      status: 'error',
      detail: message,
      raw: { request: requestBody, response: body }
    });
    return false;
  }
  const result = record.result;
  const isError = result?.isError === true;
  let parsed: Record<string, unknown> | null = null;
  const text = result?.content?.[0]?.text;
  if (typeof text === 'string') {
    try {
      parsed = JSON.parse(text) as Record<string, unknown>;
    } catch {
      parsed = null;
    }
  }
  let status: AvatarLogStatus = isError ? 'error' : 'ok';
  let detail: string;
  if (isError) {
    const error = (parsed?.error ?? {}) as { code?: string; message?: string };
    detail = `isError: ${error.code ?? 'tool_error'}${error.message ? ` - ${error.message}` : ''}`;
    avatar.lastError = detail;
  } else if (parsed && parsed.accepted === false) {
    status = 'warn';
    detail = `accepted:false - ${String(parsed.reason ?? 'refused')}`;
  } else {
    const delivered = (parsed?.delivered ?? {}) as { bus_seq?: number };
    detail = `accepted${delivered.bus_seq !== undefined ? ` - bus seq ${delivered.bus_seq}` : ''}`;
  }
  if (status === 'ok') avatar.lastError = null;
  addAvatarLog({
    source: 'dev',
    label: `MCP tool call: ${tool} ${compact(args)}`,
    status,
    detail,
    callId: typeof parsed?.call_id === 'string' ? parsed.call_id : null,
    raw: { request: requestBody, response: body }
  });
  return status === 'ok';
}
