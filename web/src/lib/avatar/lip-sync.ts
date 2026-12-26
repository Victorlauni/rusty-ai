// Viseme timeline engine for `speak` (spec §5.2/§6/§7.2, AC6).
// S2's no-op seam is replaced by `LipSyncEngine`; `NULL_LIP_SYNC` remains as a tiny silent
// fallback driver for tests/compat but the stage/controller always uses the real engine.
import type { Viseme } from './catalog';
import { VISEMES } from './catalog';
import { clamp, finiteOr, sanitizeNow } from './math';

export type VisemeWeights = Record<Viseme, number>;

export const LIP_SYNC_GRACE_MS = 150;
export const LIP_SYNC_RELEASE_MS = 120;
export const MAX_LIP_SYNC_ENTRIES = 512;

export interface SpeechTimelineEntry {
  t_ms: number;
  viseme: Viseme;
  weight: number;
}

export interface LipSyncSample {
  weights: VisemeWeights;
  mouthOverrideActive: boolean;
  /** True while the nominal estimated_ms speech window is active. */
  active: boolean;
  /** True while the utterance still owns the busy window (estimated_ms + 150 ms grace). */
  busy: boolean;
  utteranceId: string | null;
  effectivePriority: number;
  remainingMs: number;
  progress: number;
  currentViseme: Viseme | null;
  releasing: boolean;
}

export interface LipSyncDriver {
  readonly active: boolean;
  sample(nowMs: number): LipSyncSample;
}

export function zeroVisemeWeights(): VisemeWeights {
  const weights = {} as VisemeWeights;
  for (const viseme of VISEMES) weights[viseme] = 0;
  return weights;
}

export interface SpeechStartRequest {
  utteranceId: string;
  visemes?: readonly unknown[];
  estimatedMs?: number;
  effectivePriority?: number;
  interrupt?: boolean;
}

export type SpeechStartReason = 'utterance_active' | 'invalid_utterance';

export interface SpeechStartResult {
  accepted: boolean;
  reason?: SpeechStartReason;
  activeUtteranceId?: string;
  retryAfterMs?: number;
  interrupted?: boolean;
}

interface ActiveSpeech {
  utteranceId: string;
  visemes: SpeechTimelineEntry[];
  estimatedMs: number;
  effectivePriority: number;
  interrupt: boolean;
  startedAtMs: number;
  releaseEndMs: number;
  windowEndMs: number;
}

function isViseme(value: unknown): value is Viseme {
  return typeof value === 'string' && (VISEMES as readonly string[]).includes(value);
}

function emptySample(): LipSyncSample {
  return {
    weights: zeroVisemeWeights(),
    mouthOverrideActive: false,
    active: false,
    busy: false,
    utteranceId: null,
    effectivePriority: 0,
    remainingMs: 0,
    progress: 0,
    currentViseme: null,
    releasing: false
  };
}

function sanitizeEstimatedMs(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
    ? clamp(Math.round(value), 1, 60000)
    : 1000;
}

/** Sanitize a server viseme timeline: ignore invalid/stale entries, sort, cap at 512. */
export function sanitizeSpeechTimeline(
  raw: unknown,
  estimatedMs: number
): SpeechTimelineEntry[] {
  if (!Array.isArray(raw)) return [];
  const entries: SpeechTimelineEntry[] = [];
  for (const item of raw) {
    if (entries.length >= MAX_LIP_SYNC_ENTRIES) break;
    if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
    const rec = item as Record<string, unknown>;
    const t = rec.t_ms;
    const viseme = rec.viseme;
    const weight = rec.weight;
    if (typeof t !== 'number' || !Number.isFinite(t) || t < 0) continue;
    if (!isViseme(viseme)) continue;
    if (typeof weight !== 'number' || !Number.isFinite(weight)) continue;
    const tClamped = Math.round(t);
    if (tClamped > estimatedMs) continue;
    entries.push({ t_ms: tClamped, viseme, weight: clamp(weight, 0, 1) });
  }
  entries.sort((a, b) => a.t_ms - b.t_ms);
  return entries.slice(0, MAX_LIP_SYNC_ENTRIES);
}

function weightsAt(entries: readonly SpeechTimelineEntry[], elapsedMs: number): VisemeWeights {
  const weights = zeroVisemeWeights();
  let found: SpeechTimelineEntry | null = null;
  for (const entry of entries) {
    if (entry.t_ms <= elapsedMs) found = entry;
    else break;
  }
  if (found) weights[found.viseme] = clamp(found.weight, 0, 1);
  return weights;
}

/**
 * Pure-ish speech timeline state machine:
 * - `aa/ih/ou/ee/oh` weights from the server timeline (no local TTS required).
 * - Busy/admission window = estimated_ms + 150 ms grace (non-interrupt -> utterance_active).
 * - `interrupt` cancels the previous utterance immediately and starts the new one.
 * - Mouth override is active only during the nominal window; on expiry weights release to
 *   zero over 120 ms and override flags are cleared deterministically.
 * - Stale/invalid frames/timelines are clamped/ignored and never throw or produce NaN.
 */
export class LipSyncEngine implements LipSyncDriver {
  private current: ActiveSpeech | null = null;
  private lastNowMs = 0;

  get active(): boolean {
    return this.current !== null && this.lastNowMs < this.current.startedAtMs + this.current.estimatedMs;
  }

  get utteranceId(): string | null {
    return this.current?.utteranceId ?? null;
  }

  get effectivePriority(): number {
    return this.current?.effectivePriority ?? 0;
  }

  get graceMs(): number {
    return LIP_SYNC_GRACE_MS;
  }

  private touchNow(nowMs: number): number {
    const safe = sanitizeNow(nowMs, this.lastNowMs);
    const now = Math.max(safe, this.lastNowMs);
    this.lastNowMs = now;
    return now;
  }

  /** True while the utterance still blocks non-interrupt speech (estimated_ms + grace). */
  isBusy(nowMs: number): boolean {
    const now = this.touchNow(nowMs);
    return this.current !== null && now < this.current.windowEndMs;
  }

  start(request: SpeechStartRequest, nowMs: number): SpeechStartResult {
    const now = this.touchNow(nowMs);
    if (!request || typeof request.utteranceId !== 'string' || request.utteranceId.length === 0) {
      return { accepted: false, reason: 'invalid_utterance' };
    }
    if (this.current && now < this.current.windowEndMs) {
      if (request.interrupt !== true) {
        return {
          accepted: false,
          reason: 'utterance_active',
          activeUtteranceId: this.current.utteranceId,
          retryAfterMs: Math.max(1, Math.ceil(this.current.windowEndMs - now))
        };
      }
    }
    const interrupted = Boolean(
      this.current && now < this.current.windowEndMs && request.interrupt === true
    );
    const estimatedMs = sanitizeEstimatedMs(request.estimatedMs);
    const visemes = sanitizeSpeechTimeline(request.visemes, estimatedMs);
    const effectivePriority = clamp(
      Math.round(finiteOr(request.effectivePriority, 40)),
      0,
      100
    );
    this.current = {
      utteranceId: request.utteranceId,
      visemes,
      estimatedMs,
      effectivePriority,
      interrupt: request.interrupt === true,
      startedAtMs: now,
      releaseEndMs: now + estimatedMs + LIP_SYNC_RELEASE_MS,
      windowEndMs: now + estimatedMs + LIP_SYNC_GRACE_MS
    };
    return { accepted: true, interrupted };
  }

  /** Explicit cancel / interrupt / idle: release mouth and override immediately. */
  cancel(_reason?: string | null, nowMs?: number): void {
    if (nowMs !== undefined) this.touchNow(nowMs);
    this.current = null;
  }

  /** Prune expired utterances; call from the frame/arbiter step. */
  step(nowMs: number): void {
    const now = this.touchNow(nowMs);
    if (this.current && now >= this.current.windowEndMs) {
      this.current = null;
    }
  }

  sample(nowMs: number): LipSyncSample {
    const now = this.touchNow(nowMs);
    const current = this.current;
    if (!current) return emptySample();
    if (now >= current.windowEndMs) {
      this.current = null;
      return emptySample();
    }

    const elapsed = Math.max(0, now - current.startedAtMs);
    const busy = now < current.windowEndMs;
    const nominalEnd = current.estimatedMs;
    let weights = zeroVisemeWeights();
    let active = false;
    let releasing = false;
    let mouthOverrideActive = false;
    let currentViseme: Viseme | null = null;

    if (elapsed < nominalEnd) {
      active = true;
      mouthOverrideActive = true;
      weights = weightsAt(current.visemes, elapsed);
      let found: SpeechTimelineEntry | null = null;
      for (const entry of current.visemes) {
        if (entry.t_ms <= elapsed) found = entry;
        else break;
      }
      currentViseme = found?.viseme ?? null;
    } else if (elapsed < nominalEnd + LIP_SYNC_RELEASE_MS) {
      releasing = true;
      mouthOverrideActive = false;
      const base = weightsAt(current.visemes, nominalEnd);
      const factor = 1 - clamp((elapsed - nominalEnd) / LIP_SYNC_RELEASE_MS, 0, 1);
      for (const viseme of VISEMES) {
        weights[viseme] = clamp((base[viseme] ?? 0) * factor, 0, 1);
      }
    } else {
      // Grace remainder (120 ms..150 ms after nominal end): silent, override released.
      mouthOverrideActive = false;
    }

    const remainingMs = Math.max(0, current.windowEndMs - now);
    return {
      weights,
      mouthOverrideActive,
      active,
      busy,
      utteranceId: current.utteranceId,
      effectivePriority: current.effectivePriority,
      remainingMs,
      progress: clamp(elapsed / current.estimatedMs, 0, 1),
      currentViseme,
      releasing
    };
  }

}

/** Tiny silent fallback driver retained for compatibility/tests. */
export const NULL_LIP_SYNC: LipSyncDriver = {
  active: false,
  sample(): LipSyncSample {
    return emptySample();
  }
};
