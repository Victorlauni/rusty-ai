import { describe, expect, it } from 'vitest';
import {
  EYE_RATE,
  HEAD_OMEGA,
  applyLookAt,
  createLookAtState,
  stepLookAt
} from './look-at';

function assertFiniteState(s: ReturnType<typeof createLookAtState>): void {
  for (const key of [
    'eyeYaw',
    'eyePitch',
    'headYaw',
    'headPitch',
    'headVelYaw',
    'headVelPitch',
    'untilMs'
  ] as const) {
    expect(Number.isFinite(s[key]), `${key} finite`).toBe(true);
  }
  expect(Math.abs(s.eyeYaw)).toBeLessThanOrEqual(s.limits.yaw + 1e-9);
  expect(Math.abs(s.headYaw)).toBeLessThanOrEqual(s.limits.yaw + 1e-9);
  expect(Math.abs(s.eyePitch)).toBeLessThanOrEqual(s.limits.pitch + 1e-9);
  expect(Math.abs(s.headPitch)).toBeLessThanOrEqual(s.limits.pitch + 1e-9);
}

describe('look-at springs (AC5)', () => {
  it('ac5_eye_leads_head_with_softer_spring', () => {
    expect(EYE_RATE / HEAD_OMEGA).toBeCloseTo(5, 6);
    const state = createLookAtState();
    applyLookAt(state, 'left', 20000, 1000);
    stepLookAt(state, 0.05, 1050);

    // Eye moves first and much more; head lags with the ~5x softer spring.
    expect(state.eyeYaw).toBeLessThan(-5);
    expect(state.headYaw).toBeLessThan(0);
    expect(Math.abs(state.eyeYaw)).toBeGreaterThan(Math.abs(state.headYaw) * 2);

    // Give the head spring time to converge to the target with no overshoot.
    let now = 1050;
    for (let i = 0; i < 300; i += 1) {
      now += 1000 / 60;
      stepLookAt(state, 1 / 60, now);
    }
    expect(state.eyeYaw).toBeCloseTo(-28, 3);
    expect(state.headYaw).toBeCloseTo(-28, 2);
    expect(state.headYaw).toBeGreaterThanOrEqual(-28.001);
    expect(state.target).toBe('left');
    assertFiniteState(state);
  });

  it('ac5_look_at_expiry_and_bounds', () => {
    const state = createLookAtState();
    applyLookAt(state, 'right', 500, 1000);
    expect(state.target).toBe('right');
    expect(state.untilMs).toBe(1500);
    let now = 1000;
    for (let i = 0; i < 30; i += 1) {
      now += 1000 / 60;
      stepLookAt(state, 1 / 60, now);
    }
    expect(state.eyeYaw).toBeGreaterThan(0);
    expect(state.headYaw).toBeGreaterThan(0);
    assertFiniteState(state);

    // Expiry eases back toward camera once now >= untilMs.
    now = 1600;
    stepLookAt(state, 1 / 60, now);
    expect(state.target).toBe('camera');
    expect(state.untilMs).toBe(0);
    const eyeBefore = state.eyeYaw;
    for (let i = 0; i < 240; i += 1) {
      now += 1000 / 60;
      stepLookAt(state, 1 / 60, now);
    }
    expect(Math.abs(state.eyeYaw)).toBeLessThan(Math.abs(eyeBefore));
    expect(state.eyeYaw).toBeCloseTo(0, 2);

    // Pitch target and hard limits (even if a catalog value exceeds limits).
    applyLookAt(state, 'up', 2000, now);
    for (let i = 0; i < 120; i += 1) {
      now += 1000 / 60;
      stepLookAt(state, 1 / 60, now);
    }
    expect(state.eyePitch).toBeGreaterThan(0);
    expect(state.headPitch).toBeLessThanOrEqual(state.limits.pitch);
    state.targetDegrees.up = { yaw: 90, pitch: 900 };
    for (let i = 0; i < 120; i += 1) {
      now += 1000 / 60;
      stepLookAt(state, 1 / 60, now);
    }
    assertFiniteState(state);
    expect(state.headYaw).toBeLessThanOrEqual(35 + 1e-9);
    expect(state.headPitch).toBeLessThanOrEqual(20 + 1e-9);
  });

  it('ac5_spring_is_frame_partition_tolerant', () => {
    const a = createLookAtState();
    const b = createLookAtState();
    applyLookAt(a, 'left', 5000, 1000);
    applyLookAt(b, 'left', 5000, 1000);

    let nowA = 1000;
    let nowB = 1000;
    for (let i = 0; i < 60; i += 1) {
      nowA += 1000 / 60;
      stepLookAt(a, 1 / 60, nowA);
    }
    for (let i = 0; i < 30; i += 1) {
      nowB += 1000 / 30;
      stepLookAt(b, 1 / 30, nowB);
    }

    expect(a.eyeYaw).toBeCloseTo(b.eyeYaw, 8);
    expect(a.eyePitch).toBeCloseTo(b.eyePitch, 8);
    expect(a.headYaw).toBeCloseTo(b.headYaw, 8);
    expect(a.headPitch).toBeCloseTo(b.headPitch, 8);
    expect(a.headVelYaw).toBeCloseTo(b.headVelYaw, 8);
    expect(a.headVelPitch).toBeCloseTo(b.headVelPitch, 8);
    assertFiniteState(a);
    assertFiniteState(b);
  });

  it('ac5_bad_dt_and_bad_target_are_safe', () => {
    const state = createLookAtState();
    applyLookAt(state, 'left', 2000, 1000);
    stepLookAt(state, 0.02, 1020);
    const eyeSnapshot = state.eyeYaw;

    // Invalid targets fall back to camera with no spring snap.
    for (const bad of ['ceiling', '', null, undefined, 42, {}]) {
      const before = state.eyeYaw;
      const result = applyLookAt(state, bad, 2000, 1020);
      expect(result.target).toBe('camera');
      expect(state.target).toBe('camera');
      expect(state.eyeYaw).toBe(before);
      expect(before).toBe(eyeSnapshot);
    }

    // Bad durations are clamped to the safe range.
    applyLookAt(state, 'right', Number.NaN, 1100);
    expect(state.untilMs).toBeGreaterThan(1100);
    applyLookAt(state, 'right', -1000, 1100);
    expect(state.untilMs).toBeGreaterThan(1100);
    applyLookAt(state, 'right', 1e12, 1100);
    expect(state.untilMs).toBeLessThanOrEqual(1100 + 30000);

    // Invalid dt / now values never produce NaN or unbounded jumps.
    applyLookAt(state, 'left', 5000, 2000);
    const before = { ...state };
    stepLookAt(state, 0, 2000);
    expect(state.eyeYaw).toBe(before.eyeYaw);
    for (const dt of [-1, Number.NaN, Number.POSITIVE_INFINITY, 1, 100]) {
      stepLookAt(state, dt, 2100);
      assertFiniteState(state);
      expect(Math.abs(state.eyeYaw)).toBeLessThanOrEqual(35);
    }
    stepLookAt(state, 0.016, Number.NaN);
    assertFiniteState(state);

    // Corrupted state recovers to finite values.
    state.eyeYaw = Number.NaN;
    state.headVelPitch = Number.POSITIVE_INFINITY;
    stepLookAt(state, 0.016, 2200);
    assertFiniteState(state);
  });
});
