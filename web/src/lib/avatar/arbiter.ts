// Pure 60 FPS-oriented motion state machine (spec §7.1, AC4): frame-rate-independent damping,
// independent emotion/gesture/look-at/idle/speech channels, priority suppression and cooldowns.
import {
  CAPABILITIES,
  DEFAULT_DURATION_SEC,
  DEFAULT_GESTURE_PRIORITY,
  DEFAULT_HOLD_SEC,
  DEFAULT_INTENSITY,
  EMOTIONS,
  GESTURE_DURATION_MS,
  PRIORITY,
  getEmotionCooldownMs,
  getGestureCooldownMs,
  isEmotion,
  isGesture,
  isLookTarget,
  isMoodPosture,
  type Capabilities,
  type Emotion,
  type Gesture,
  type LookTarget,
  type MoodPosture,
  type Viseme
} from './catalog';
import {
  applyLookAt,
  clearLookAt,
  createLookAtState,
  stepLookAt,
  type LookAtState
} from './look-at';
import { LipSyncEngine } from './lip-sync';
import { clamp, finiteOr, sanitizeDt, sanitizeNow } from './math';

export type AckStatus = 'applied' | 'suppressed' | 'rejected' | 'expired' | 'ignored';
export type AckReason =
  | 'lower_priority'
  | 'cooldown_active'
  | 'duplicate_seq'
  | 'unsupported_kind'
  | 'asset_unavailable'
  | 'webgl_unavailable';

export interface ApplyAck {
  status: AckStatus;
  reason?: AckReason;
  retryAfterMs?: number;
}

export interface ActiveGesture {
  name: Gesture;
  priority: number;
  variant: number;
  startedAtMs: number;
  durationMs: number;
  endsAtMs: number;
}

export interface EmotionSnapshot {
  name: Emotion;
  targetIntensity: number;
  weight: number;
  priority: number;
  holdRemainingMs: number;
  releasing: boolean;
  weights: Record<Emotion, number>;
}

export interface GestureSnapshot {
  name: Gesture;
  priority: number;
  variant: number;
  progress: number;
  remainingMs: number;
  durationMs: number;
}

export interface LookAtSnapshot {
  target: LookTarget;
  eyeYaw: number;
  eyePitch: number;
  headYaw: number;
  headPitch: number;
  priority: number;
  untilMs: number;
}

export interface SpeechSnapshot {
  /** True during the nominal estimated_ms speech window. */
  active: boolean;
  /** True through the busy window (estimated_ms + 150 ms grace). */
  busy: boolean;
  utteranceId: string | null;
  effectivePriority: number;
  remainingMs: number;
  progress: number;
  currentViseme: Viseme | null;
  releasing: boolean;
  mouthOverrideActive: boolean;
}

export interface CooldownsSnapshot {
  emotions: Partial<Record<Emotion, number>>;
  gestures: Partial<Record<Gesture, number>>;
}

export interface ArbiterSnapshot {
  nowMs: number;
  emotion: EmotionSnapshot;
  gesture: GestureSnapshot | null;
  lookAt: LookAtSnapshot;
  idle: { posture: MoodPosture; priority: number };
  speech: SpeechSnapshot;
  cooldowns: CooldownsSnapshot;
}

export interface SnapshotDesired {
  idle?: { mood_posture?: unknown };
  emotion?: { emotion?: unknown; intensity?: unknown; hold_sec?: unknown };
  look_at?: { target?: unknown; duration_sec?: unknown };
  [key: string]: unknown;
}

export interface SnapshotCooldowns {
  emotions?: Record<string, unknown>;
  gestures?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface ArbiterOptions {
  capabilities?: Capabilities;
  defaultIntensity?: number;
}

export class MotionArbiter {
  readonly capabilities: Capabilities;
  private nowMs = 0;
  private readonly emotionWeights = {} as Record<Emotion, number>;
  private activeEmotion: Emotion = 'neutral';
  private emotionTargetIntensity = 0;
  private emotionHoldUntilMs = 0;
  /** Temporary `speak.emotion_hint` override at priority 35 while utterance is active (spec §5.2/§5.5). */
  private speechEmotionHint: { emotion: Emotion; intensity: number; endsAtMs: number; priority: number } | null = null;
  private readonly defaultIntensity: number;
  private gesture: ActiveGesture | null = null;
  private readonly lastGestureVariant: Partial<Record<Gesture, number>> = {};
  private readonly emotionCooldowns = new Map<Emotion, number>();
  private readonly gestureCooldowns = new Map<Gesture, number>();
  private readonly lookAt: LookAtState;
  private idlePosture: MoodPosture = 'neutral';
  /** Real viseme timeline engine shared with the stage controller (S3). */
  readonly lipSync = new LipSyncEngine();

  constructor(options: ArbiterOptions = {}) {
    this.capabilities = options.capabilities ?? CAPABILITIES;
    this.defaultIntensity = clamp(
      finiteOr(options.defaultIntensity, this.capabilities.expressions.default_intensity ?? DEFAULT_INTENSITY),
      0,
      1
    );
    for (const emotion of EMOTIONS) this.emotionWeights[emotion] = 0;
    this.lookAt = createLookAtState(this.capabilities);
  }

  /** Advance all channels by `dtSec` (clamped to [0, 0.1]) at wall-clock `nowMs`. */
  step(dtSec: number, nowMs: number): void {
    const dt = sanitizeDt(dtSec);
    const safeNow = sanitizeNow(nowMs, this.nowMs);
    const now = Math.max(safeNow, this.nowMs);
    this.nowMs = now;

    if (this.gesture && now >= this.gesture.endsAtMs) {
      this.gesture = null;
    }
    this.lipSync.step(now);
    if (
      this.speechEmotionHint &&
      (now >= this.speechEmotionHint.endsAtMs || !this.lipSync.sample(now).active)
    ) {
      this.speechEmotionHint = null;
    }

    const attackK = finiteOr(this.capabilities.expressions.attack_k, 8);
    const releaseK = finiteOr(this.capabilities.expressions.release_k, 5);
    const effective = this.effectiveEmotion(now);
    for (const emotion of EMOTIONS) {
      const target =
        emotion === effective.emotion && effective.holdActive
          ? clamp(effective.intensity, 0, 1)
          : 0;
      const current = finiteOr(this.emotionWeights[emotion], 0);
      const k = target > current ? attackK : releaseK;
      const alpha = 1 - Math.exp(-k * dt);
      this.emotionWeights[emotion] = clamp(current + (target - current) * alpha, 0, 1);
    }

    if (
      this.activeEmotion !== 'neutral' &&
      now >= this.emotionHoldUntilMs &&
      this.emotionWeights[this.activeEmotion] < 0.012
    ) {
      this.activeEmotion = 'neutral';
      this.emotionTargetIntensity = 0;
    }

    const stepNow = now;
    stepLookAt(this.lookAt, dt, stepNow);
  }

  applyCommand(
    payload: Record<string, unknown> | null | undefined,
    nowMs: number,
    tsMs?: number
  ): ApplyAck {
    if (!payload || typeof payload !== 'object') {
      return { status: 'ignored', reason: 'unsupported_kind' };
    }
    const now = this.touchNow(nowMs);
    const ts = sanitizeNow(tsMs, now);
    const kind = typeof payload.kind === 'string' ? payload.kind : '';
    const expiresAt = finiteOr(payload.expires_at_ms, Number.NaN);
    const hasExpiry = Number.isFinite(expiresAt);
    // Convert server expires_at_ms to a remaining window using receipt time and ts_ms delta
    // (spec §6.2): age = now - ts_ms, remaining = clamp((expires_at_ms - ts_ms) - age, 0, 30000).
    const ageMs = hasExpiry ? Math.max(0, now - ts) : 0;
    const totalMs = hasExpiry ? expiresAt - ts : Number.POSITIVE_INFINITY;
    const remainingMs = hasExpiry ? clamp(totalMs - ageMs, 0, 30000) : undefined;
    const isExpired = hasExpiry && (remainingMs === undefined || remainingMs <= 0);

    switch (kind) {
      case 'motion.express': {
        if (isExpired) return { status: 'expired' };
        let holdMs: number | undefined;
        if (typeof payload.hold_ms === 'number' && Number.isFinite(payload.hold_ms)) {
          holdMs =
            remainingMs !== undefined
              ? Math.min(Math.max(0, payload.hold_ms), remainingMs)
              : payload.hold_ms;
        } else if (remainingMs !== undefined) {
          holdMs = remainingMs;
        }
        return this.applyExpress(
          payload.emotion as Emotion,
          payload.intensity as number | undefined,
          holdMs,
          payload.cooldown_ms as number | undefined,
          now
        );
      }
      case 'motion.gesture': {
        if (isExpired) return { status: 'expired' };
        let durationMs: number | undefined;
        if (remainingMs !== undefined) {
          durationMs = Math.max(1, remainingMs);
        }
        return this.applyGesture(
          payload.gesture as Gesture,
          payload.priority as number | undefined,
          payload.cooldown_ms as number | undefined,
          durationMs,
          now
        );
      }
      case 'motion.look_at': {
        if (isExpired) return { status: 'expired' };
        let durationMs: number | undefined;
        if (typeof payload.duration_ms === 'number') {
          durationMs = payload.duration_ms;
        } else if (typeof payload.duration_sec === 'number') {
          durationMs = payload.duration_sec * 1000;
        }
        if (remainingMs !== undefined) {
          durationMs = Math.min(durationMs ?? remainingMs, remainingMs);
        }
        return this.applyGaze(payload.target as LookTarget, durationMs, now);
      }
      case 'speech.speak': {
        const interrupt = payload.interrupt === true;
        const priority = finiteOr(
          payload.effective_priority,
          interrupt ? PRIORITY.speakInterrupt : PRIORITY.speak
        );
        return this.applySpeech(
          payload.utterance_id,
          finiteOr(payload.estimated_ms, 1000),
          interrupt,
          priority,
          now,
          Array.isArray(payload.visemes) ? payload.visemes : undefined,
          payload.emotion_hint
        );
      }
      case 'speech.cancel': {
        const reason = typeof payload.reason === 'string' ? payload.reason : null;
        return this.cancelSpeech(reason, now);
      }
      case 'motion.idle':
        return this.applyIdle(payload.mood_posture as MoodPosture, now);
      default:
        return { status: 'ignored', reason: 'unsupported_kind' };
    }
  }

  applyExpress(
    emotion: Emotion,
    intensity: number | undefined,
    holdMs: number | undefined,
    cooldownMs: number | undefined,
    nowMs: number
  ): ApplyAck {
    const now = this.touchNow(nowMs);
    if (!isEmotion(emotion)) return { status: 'ignored', reason: 'unsupported_kind' };
    const until = this.emotionCooldowns.get(emotion) ?? 0;
    if (until > now) {
      return {
        status: 'suppressed',
        reason: 'cooldown_active',
        retryAfterMs: Math.max(1, Math.ceil(until - now))
      };
    }
    const clamped = clamp(finiteOr(intensity, this.defaultIntensity), 0, 1);
    const hold = Math.max(0, finiteOr(holdMs, DEFAULT_HOLD_SEC * 1000));
    const cooldown = Math.max(0, finiteOr(cooldownMs, getEmotionCooldownMs(emotion)));
    this.emotionCooldowns.set(emotion, now + cooldown);
    this.activeEmotion = emotion;
    this.emotionTargetIntensity = emotion === 'neutral' ? 0 : clamped;
    this.emotionHoldUntilMs = now + hold;
    return { status: 'applied' };
  }

  applyGesture(
    gesture: Gesture,
    priority: number | undefined,
    cooldownMs: number | undefined,
    durationMs: number | undefined,
    nowMs: number
  ): ApplyAck {
    const now = this.touchNow(nowMs);
    if (!isGesture(gesture)) return { status: 'ignored', reason: 'unsupported_kind' };
    if (this.gesture && now >= this.gesture.endsAtMs) this.gesture = null;

    const requested = Math.round(finiteOr(priority, DEFAULT_GESTURE_PRIORITY));
    const clampedPriority = clamp(requested, 1, 100);
    // Priority preemption/suppression is resolved before cooldown so a lower-priority gesture
    // acknowledges lower_priority even if its family is cooling down (spec §7.1).
    if (this.gesture && now < this.gesture.endsAtMs && clampedPriority < this.gesture.priority) {
      return { status: 'suppressed', reason: 'lower_priority' };
    }
    const until = this.gestureCooldowns.get(gesture) ?? 0;
    if (until > now) {
      return {
        status: 'suppressed',
        reason: 'cooldown_active',
        retryAfterMs: Math.max(1, Math.ceil(until - now))
      };
    }

    const duration = clamp(
      finiteOr(durationMs, GESTURE_DURATION_MS[gesture]),
      1,
      30000
    );
    const cooldown = Math.max(0, finiteOr(cooldownMs, getGestureCooldownMs(gesture)));
    this.gestureCooldowns.set(gesture, now + cooldown);
    const last = this.lastGestureVariant[gesture];
    const variant = last === undefined ? 0 : last === 0 ? 1 : 0;
    this.lastGestureVariant[gesture] = variant;
    this.gesture = {
      name: gesture,
      priority: clampedPriority,
      variant,
      startedAtMs: now,
      durationMs: duration,
      endsAtMs: now + duration
    };
    return { status: 'applied' };
  }

  applyGaze(target: LookTarget, durationMs: number | undefined, nowMs: number): ApplyAck {
    const now = this.touchNow(nowMs);
    if (!isLookTarget(target)) {
      applyLookAt(this.lookAt, 'camera', 0, now);
      return { status: 'ignored', reason: 'unsupported_kind' };
    }
    if (target === 'camera') {
      applyLookAt(this.lookAt, 'camera', 0, now);
    } else {
      applyLookAt(
        this.lookAt,
        target,
        finiteOr(durationMs, DEFAULT_DURATION_SEC * 1000),
        now
      );
    }
    return { status: 'applied' };
  }

  applyIdle(posture: MoodPosture, nowMs: number): ApplyAck {
    const now = this.touchNow(nowMs);
    if (!isMoodPosture(posture)) return { status: 'ignored', reason: 'unsupported_kind' };
    this.idlePosture = posture;
    this.gesture = null;
    this.activeEmotion = 'neutral';
    this.emotionTargetIntensity = 0;
    this.emotionHoldUntilMs = 0;
    clearLookAt(this.lookAt, now);
    if (this.lipSync.isBusy(now) && this.lipSync.effectivePriority < PRIORITY.speakInterrupt) {
      this.lipSync.cancel('idle', now);
      this.speechEmotionHint = null;
    }
    return { status: 'applied' };
  }

  applySpeech(
    utteranceId: unknown,
    estimatedMs: number,
    interrupt: boolean,
    effectivePriority: number,
    nowMs: number,
    visemes?: readonly unknown[],
    emotionHint?: unknown
  ): ApplyAck {
    const now = this.touchNow(nowMs);
    if (typeof utteranceId !== 'string' || utteranceId.length === 0) {
      return { status: 'ignored', reason: 'unsupported_kind' };
    }
    const priority = finiteOr(
      effectivePriority,
      interrupt ? PRIORITY.speakInterrupt : PRIORITY.speak
    );
    const result = this.lipSync.start(
      {
        utteranceId,
        visemes,
        estimatedMs,
        effectivePriority: priority,
        interrupt
      },
      now
    );
    if (!result.accepted) {
      // Server admission refuses non-interrupt speech while active; ack has no matching reason
      // enum, so ignore without a reason rather than sending an invalid ack.
      return { status: 'ignored' };
    }
    if (interrupt) this.cancelLowerPriorityGestures(PRIORITY.speakInterrupt);
    if (isEmotion(emotionHint)) {
      this.speechEmotionHint = {
        emotion: emotionHint,
        intensity: emotionHint === 'neutral' ? 0 : this.defaultIntensity,
        endsAtMs: now + Math.max(0, finiteOr(estimatedMs, 1000)),
        priority: 35
      };
    } else if (interrupt) {
      this.speechEmotionHint = null;
    }
    return { status: 'applied' };
  }

  cancelSpeech(reason: string | null | undefined, nowMs: number): ApplyAck {
    const now = this.touchNow(nowMs);
    if (reason === 'interrupt') this.cancelLowerPriorityGestures(PRIORITY.speakInterrupt);
    this.lipSync.cancel(reason, now);
    this.speechEmotionHint = null;
    return { status: 'applied' };
  }

  /** Reconcile non-transient desired state from an `avatar_snapshot`; never cancels transients. */
  reconcileSnapshot(
    desired: SnapshotDesired | null | undefined,
    cooldowns: SnapshotCooldowns | null | undefined,
    nowMs: number
  ): void {
    const now = this.touchNow(nowMs);
    if (desired && typeof desired === 'object') {
      const posture = desired.idle?.mood_posture;
      if (isMoodPosture(posture)) this.idlePosture = posture;

      const emotion = desired.emotion?.emotion;
      if (isEmotion(emotion)) {
        this.activeEmotion = emotion;
        const intensity = clamp(
          finiteOr(desired.emotion?.intensity, this.defaultIntensity),
          0,
          1
        );
        const holdMs = Math.max(0, finiteOr(desired.emotion?.hold_sec, DEFAULT_HOLD_SEC) * 1000);
        this.emotionTargetIntensity = emotion === 'neutral' ? 0 : intensity;
        this.emotionHoldUntilMs = now + holdMs;
      }

      const target = desired.look_at?.target;
      if (isLookTarget(target)) {
        if (target === 'camera') {
          applyLookAt(this.lookAt, 'camera', 0, now);
        } else {
          const durationSec = finiteOr(
            desired.look_at?.duration_sec,
            this.capabilities.look_at.default_duration_sec
          );
          applyLookAt(this.lookAt, target, durationSec * 1000, now);
        }
      }
    }
    if (cooldowns && typeof cooldowns === 'object') {
      if (cooldowns.emotions && typeof cooldowns.emotions === 'object') {
        for (const [name, until] of Object.entries(cooldowns.emotions)) {
          if (isEmotion(name) && typeof until === 'number' && Number.isFinite(until)) {
            this.emotionCooldowns.set(
              name,
              Math.max(this.emotionCooldowns.get(name) ?? 0, until)
            );
          }
        }
      }
      if (cooldowns.gestures && typeof cooldowns.gestures === 'object') {
        for (const [name, until] of Object.entries(cooldowns.gestures)) {
          if (isGesture(name) && typeof until === 'number' && Number.isFinite(until)) {
            this.gestureCooldowns.set(
              name,
              Math.max(this.gestureCooldowns.get(name) ?? 0, until)
            );
          }
        }
      }
    }
  }

  snapshot(nowMs?: number): ArbiterSnapshot {
    const rawNow = nowMs === undefined ? this.nowMs : sanitizeNow(nowMs, this.nowMs);
    const now = Math.max(rawNow, 0);
    const effective = this.effectiveEmotion(now);
    const active = effective.emotion;
    const weights = {} as Record<Emotion, number>;
    for (const emotion of EMOTIONS) {
      weights[emotion] = clamp(finiteOr(this.emotionWeights[emotion], 0), 0, 1);
    }
    const releasing = active !== 'neutral' && !effective.holdActive;
    const weight = active === 'neutral' ? 0 : weights[active] ?? 0;

    let gestureSnap: GestureSnapshot | null = null;
    if (this.gesture && now < this.gesture.endsAtMs) {
      const g = this.gesture;
      gestureSnap = {
        name: g.name,
        priority: g.priority,
        variant: g.variant,
        progress: clamp((now - g.startedAtMs) / Math.max(1, g.durationMs), 0, 1),
        remainingMs: Math.max(0, g.endsAtMs - now),
        durationMs: g.durationMs
      };
    }

    const lip = this.lipSync.sample(now);
    return {
      nowMs: now,
      emotion: {
        name: active,
        targetIntensity:
          active === 'neutral'
            ? 0
            : releasing
              ? 0
              : clamp(effective.intensity, 0, 1),
        weight,
        priority: effective.priority,
        holdRemainingMs: active !== 'neutral' && !releasing
          ? Math.max(0, effective.endsAtMs - now)
          : 0,
        releasing,
        weights
      },
      gesture: gestureSnap,
      lookAt: {
        target: this.lookAt.target,
        eyeYaw: this.lookAt.eyeYaw,
        eyePitch: this.lookAt.eyePitch,
        headYaw: this.lookAt.headYaw,
        headPitch: this.lookAt.headPitch,
        priority: PRIORITY.lookAt,
        untilMs: this.lookAt.untilMs
      },
      idle: { posture: this.idlePosture, priority: PRIORITY.idle },
      speech: {
        active: lip.active,
        busy: lip.busy,
        utteranceId: lip.utteranceId,
        effectivePriority: lip.effectivePriority,
        remainingMs: lip.remainingMs,
        progress: lip.progress,
        currentViseme: lip.currentViseme,
        releasing: lip.releasing,
        mouthOverrideActive: lip.mouthOverrideActive
      },
      cooldowns: {
        emotions: this.activeEmotionCooldowns(now),
        gestures: this.activeGestureCooldowns(now)
      }
    };
  }

  private touchNow(nowMs: number): number {
    const safe = sanitizeNow(nowMs, this.nowMs);
    const now = Math.max(safe, this.nowMs);
    this.nowMs = now;
    return now;
  }

  private effectiveEmotion(now: number): {
    emotion: Emotion;
    intensity: number;
    endsAtMs: number;
    priority: number;
    holdActive: boolean;
  } {
    if (
      this.speechEmotionHint &&
      now < this.speechEmotionHint.endsAtMs &&
      this.lipSync.sample(now).active
    ) {
      return {
        emotion: this.speechEmotionHint.emotion,
        intensity: this.speechEmotionHint.intensity,
        endsAtMs: this.speechEmotionHint.endsAtMs,
        priority: this.speechEmotionHint.priority,
        holdActive: this.speechEmotionHint.emotion !== 'neutral'
      };
    }
    return {
      emotion: this.activeEmotion,
      intensity: this.emotionTargetIntensity,
      endsAtMs: this.emotionHoldUntilMs,
      priority: PRIORITY.emotion,
      holdActive: this.activeEmotion !== 'neutral' && now < this.emotionHoldUntilMs
    };
  }

  private cancelLowerPriorityGestures(threshold: number): void {
    if (this.gesture && this.gesture.priority < threshold) {
      this.gesture = null;
    }
  }

  private activeEmotionCooldowns(now: number): Partial<Record<Emotion, number>> {
    const result: Partial<Record<Emotion, number>> = {};
    for (const [emotion, until] of this.emotionCooldowns) {
      if (until > now) result[emotion] = until;
    }
    return result;
  }

  private activeGestureCooldowns(now: number): Partial<Record<Gesture, number>> {
    const result: Partial<Record<Gesture, number>> = {};
    for (const [gesture, until] of this.gestureCooldowns) {
      if (until > now) result[gesture] = until;
    }
    return result;
  }
}
