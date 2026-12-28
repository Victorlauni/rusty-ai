// Eye-first saccades + a ~5x softer critically damped head spring (spec §7.2, AC5).
import {
  CAPABILITIES,
  getLookTargetDegrees,
  isLookTarget,
  type Capabilities,
  type LookTarget
} from './catalog';
import { clamp, finiteOr, sanitizeDt, sanitizeNow } from './math';

export const EYE_RATE = 18; // s^-1 (fast saccade-like exponential approach)
export const HEAD_OMEGA = 3.6; // s^-1 critically damped spring (5x softer than eyes)

export interface LookAtState {
  target: LookTarget;
  untilMs: number;
  eyeYaw: number;
  eyePitch: number;
  headYaw: number;
  headPitch: number;
  headVelYaw: number;
  headVelPitch: number;
  targetDegrees: Record<LookTarget, { yaw: number; pitch: number }>;
  limits: { yaw: number; pitch: number };
  eyeRate: number;
  headOmega: number;
  lastNowMs: number;
}

export function createLookAtState(capabilities: Capabilities = CAPABILITIES): LookAtState {
  const targetDegrees = {} as Record<LookTarget, { yaw: number; pitch: number }>;
  for (const target of capabilities.look_at.targets) {
    const deg = getLookTargetDegrees(target, capabilities);
    targetDegrees[target] = { yaw: deg.yaw, pitch: deg.pitch };
  }
  return {
    target: 'camera',
    untilMs: 0,
    eyeYaw: 0,
    eyePitch: 0,
    headYaw: 0,
    headPitch: 0,
    headVelYaw: 0,
    headVelPitch: 0,
    targetDegrees,
    limits: {
      yaw: capabilities.look_at.yaw_limit_deg,
      pitch: capabilities.look_at.pitch_limit_deg
    },
    eyeRate: EYE_RATE,
    headOmega: HEAD_OMEGA,
    lastNowMs: 0
  };
}

export interface ApplyLookAtResult {
  target: LookTarget;
  expired: boolean;
}

/** Set a look-at target; invalid targets fall back to camera with no spring snap. */
export function applyLookAt(
  state: LookAtState,
  target: unknown,
  durationMs: number,
  nowMs: number
): ApplyLookAtResult {
  const now = sanitizeNow(nowMs, state.lastNowMs);
  state.lastNowMs = now;
  const safeTarget: LookTarget = isLookTarget(target) ? target : 'camera';
  state.target = safeTarget;
  if (safeTarget === 'camera') {
    state.untilMs = 0;
    return { target: safeTarget, expired: false };
  }
  const rawDuration = finiteOr(durationMs, CAPABILITIES.look_at.default_duration_sec * 1000);
  const duration = clamp(rawDuration, 200, 30000);
  state.untilMs = now + duration;
  return { target: safeTarget, expired: false };
}

export function clearLookAt(state: LookAtState, nowMs: number): void {
  const now = sanitizeNow(nowMs, state.lastNowMs);
  state.lastNowMs = now;
  state.target = 'camera';
  state.untilMs = 0;
}

function criticalStep(
  x: number,
  velocity: number,
  target: number,
  omega: number,
  dt: number
): [number, number] {
  if (dt <= 0) return [x, velocity];
  const y = x - target;
  const decay = Math.exp(-omega * dt);
  const c2 = velocity + omega * y;
  const nextY = (y + c2 * dt) * decay;
  const nextVelocity = c2 * decay - omega * nextY;
  return [target + nextY, nextVelocity];
}

/** Advance look-at springs; handles duration expiry back to camera and clamps limits. */
export function stepLookAt(state: LookAtState, dtSec: number, nowMs: number): void {
  const dt = sanitizeDt(dtSec);
  const now = sanitizeNow(nowMs, state.lastNowMs);
  state.lastNowMs = now;

  // Defensive recovery if a caller injected non-finite state.
  for (const key of [
    'eyeYaw',
    'eyePitch',
    'headYaw',
    'headPitch',
    'headVelYaw',
    'headVelPitch'
  ] as const) {
    if (!Number.isFinite(state[key])) state[key] = 0;
  }

  if (state.target !== 'camera' && now >= state.untilMs) {
    state.target = 'camera';
    state.untilMs = 0;
  }

  const degrees =
    state.targetDegrees[state.target] ?? { yaw: 0, pitch: 0 };
  const targetYaw = clamp(degrees.yaw, -state.limits.yaw, state.limits.yaw);
  const targetPitch = clamp(degrees.pitch, -state.limits.pitch, state.limits.pitch);

  if (dt > 0) {
    const eyeAlpha = 1 - Math.exp(-state.eyeRate * dt);
    state.eyeYaw += (targetYaw - state.eyeYaw) * eyeAlpha;
    state.eyePitch += (targetPitch - state.eyePitch) * eyeAlpha;

    const [headYaw, headVelYaw] = criticalStep(
      state.headYaw,
      state.headVelYaw,
      targetYaw,
      state.headOmega,
      dt
    );
    const [headPitch, headVelPitch] = criticalStep(
      state.headPitch,
      state.headVelPitch,
      targetPitch,
      state.headOmega,
      dt
    );
    state.headYaw = headYaw;
    state.headPitch = headPitch;
    state.headVelYaw = headVelYaw;
    state.headVelPitch = headVelPitch;
  }

  state.eyeYaw = clamp(finiteOr(state.eyeYaw, 0), -state.limits.yaw, state.limits.yaw);
  state.eyePitch = clamp(finiteOr(state.eyePitch, 0), -state.limits.pitch, state.limits.pitch);
  state.headYaw = clamp(finiteOr(state.headYaw, 0), -state.limits.yaw, state.limits.yaw);
  state.headPitch = clamp(finiteOr(state.headPitch, 0), -state.limits.pitch, state.limits.pitch);
  state.headVelYaw = finiteOr(state.headVelYaw, 0);
  state.headVelPitch = finiteOr(state.headVelPitch, 0);
}
