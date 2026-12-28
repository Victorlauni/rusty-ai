import { describe, expect, it } from 'vitest';
import { MotionArbiter, type ArbiterSnapshot } from './arbiter';

const T0 = 1_000_000;

function assertFiniteSnapshot(snap: ArbiterSnapshot): void {
  const values = [
    snap.emotion.weight,
    snap.emotion.targetIntensity,
    snap.lookAt.eyeYaw,
    snap.lookAt.eyePitch,
    snap.lookAt.headYaw,
    snap.lookAt.headPitch,
    snap.nowMs
  ];
  if (snap.gesture) values.push(snap.gesture.progress, snap.gesture.remainingMs);
  for (const value of values) expect(Number.isFinite(value)).toBe(true);
  for (const emotion of Object.keys(snap.emotion.weights)) {
    const weight = snap.emotion.weights[emotion as keyof typeof snap.emotion.weights];
    expect(weight).toBeGreaterThanOrEqual(0);
    expect(weight).toBeLessThanOrEqual(1);
  }
  expect(Math.abs(snap.lookAt.eyeYaw)).toBeLessThanOrEqual(35 + 1e-9);
  expect(Math.abs(snap.lookAt.headYaw)).toBeLessThanOrEqual(35 + 1e-9);
  expect(Math.abs(snap.lookAt.eyePitch)).toBeLessThanOrEqual(20 + 1e-9);
  expect(Math.abs(snap.lookAt.headPitch)).toBeLessThanOrEqual(20 + 1e-9);
}

describe('MotionArbiter (AC4)', () => {
  it('ac4_damping_is_frame_rate_independent', () => {
    const a = new MotionArbiter();
    const b = new MotionArbiter();
    a.applyExpress('happy', 0.7, 100_000, 0, T0);
    b.applyExpress('happy', 0.7, 100_000, 0, T0);

    // Attack phase: 30 x 1/60 vs 15 x 1/30 over 0.5 s.
    for (let i = 1; i <= 30; i += 1) a.step(1 / 60, T0 + (i * 1000) / 60);
    for (let i = 1; i <= 15; i += 1) b.step(1 / 30, T0 + (i * 1000) / 30);
    const attackA = a.snapshot(T0 + 500).emotion.weights.happy;
    const attackB = b.snapshot(T0 + 500).emotion.weights.happy;
    expect(attackA).toBeCloseTo(attackB, 9);
    expect(attackA).toBeCloseTo(0.7 * (1 - Math.exp(-8 * 0.5)), 8);

    // Release phase (attack k=8, release k=5), still partition independent.
    a.applyExpress('neutral', 0.7, 100_000, 0, T0 + 500);
    b.applyExpress('neutral', 0.7, 100_000, 0, T0 + 500);
    for (let i = 1; i <= 30; i += 1) a.step(1 / 60, T0 + 500 + (i * 1000) / 60);
    for (let i = 1; i <= 15; i += 1) b.step(1 / 30, T0 + 500 + (i * 1000) / 30);
    const releaseA = a.snapshot(T0 + 1000).emotion.weights.happy;
    const releaseB = b.snapshot(T0 + 1000).emotion.weights.happy;
    expect(releaseA).toBeCloseTo(releaseB, 9);
    expect(releaseA).toBeCloseTo(attackA * Math.exp(-5 * 0.5), 8);
  });

  it('ac4_priority_preemption_and_suppression', () => {
    const arbiter = new MotionArbiter();
    expect(arbiter.applyGesture('celebrate', 80, 4000, 1900, T0).status).toBe('applied');
    expect(arbiter.snapshot(T0).gesture).toMatchObject({
      name: 'celebrate',
      priority: 80
    });

    // Lower-priority gesture is suppressed while the active one is still running.
    const lower = arbiter.applyGesture('nod', 20, 2000, 1100, T0 + 100);
    expect(lower).toEqual({ status: 'suppressed', reason: 'lower_priority' });
    expect(arbiter.snapshot(T0 + 100).gesture?.name).toBe('celebrate');
    expect(arbiter.snapshot(T0 + 100).cooldowns.gestures.nod).toBeUndefined();

    // Higher priority preempts.
    expect(arbiter.applyGesture('nod', 90, 2000, 1100, T0 + 200).status).toBe('applied');
    expect(arbiter.snapshot(T0 + 200).gesture).toMatchObject({ name: 'nod', priority: 90 });

    // Independent channels: emotion and gaze apply without touching gesture priority.
    expect(arbiter.applyExpress('happy', 0.7, 3000, 800, T0 + 250).status).toBe('applied');
    expect(arbiter.applyGaze('left', 2000, T0 + 250).status).toBe('applied');
    expect(arbiter.applyGesture('shrug', 10, 2500, 1400, T0 + 260)).toEqual({
      status: 'suppressed',
      reason: 'lower_priority'
    });

    let now = T0 + 250;
    for (let i = 0; i < 12; i += 1) {
      now += 1000 / 60;
      arbiter.step(1 / 60, now);
    }
    const snap = arbiter.snapshot(now);
    expect(snap.emotion.name).toBe('happy');
    expect(snap.emotion.weights.happy).toBeGreaterThan(0.4);
    expect(snap.lookAt.target).toBe('left');
    expect(snap.lookAt.eyeYaw).toBeLessThan(0);
    expect(snap.gesture?.name).toBe('nod');
    expect(snap.gesture?.priority).toBe(90);

    // Emotion changes never mutate the gesture/look-at channels.
    const gestureBefore = snap.gesture;
    expect(arbiter.applyExpress('angry', 0.7, 3000, 800, now).status).toBe('applied');
    arbiter.step(1000 / 60, now + 1000 / 60);
    const next = arbiter.snapshot(now + 1000 / 60);
    expect(next.emotion.name).toBe('angry');
    expect(next.gesture?.name).toBe(gestureBefore?.name);
    expect(next.gesture?.priority).toBe(gestureBefore?.priority);
    expect(next.lookAt.target).toBe('left');

    // Equal priority preempts.
    expect(arbiter.applyGesture('wave', 90, 4000, 1700, now + 50).status).toBe('applied');
    expect(arbiter.snapshot(now + 50).gesture?.name).toBe('wave');
  });

  it('ac4_cooldown_and_default_intensity', () => {
    const arbiter = new MotionArbiter();
    // Default intensity is 0.7 when omitted.
    expect(arbiter.applyExpress('happy', undefined, 10_000, undefined, T0).status).toBe('applied');
    let now = T0;
    for (let i = 0; i < 120; i += 1) {
      now += 1000 / 60;
      arbiter.step(1 / 60, now);
    }
    const snap = arbiter.snapshot(now);
    expect(snap.emotion.name).toBe('happy');
    expect(snap.emotion.targetIntensity).toBe(0.7);
    expect(snap.emotion.weight).toBeCloseTo(0.7, 2);

    // Emotion cooldown (server admission values mirrored locally).
    const emotionHost = new MotionArbiter();
    expect(emotionHost.applyExpress('happy', 0.7, 3000, undefined, 1000).status).toBe('applied');
    expect(emotionHost.applyExpress('happy', 0.7, 3000, undefined, 1500)).toEqual({
      status: 'suppressed',
      reason: 'cooldown_active',
      retryAfterMs: 300
    });
    expect(emotionHost.applyExpress('happy', 0.7, 3000, undefined, 1801).status).toBe('applied');

    // Gesture cooldown + variant rotation + expiry never re-fires.
    const gestureHost = new MotionArbiter();
    expect(gestureHost.applyGesture('wave', 50, undefined, undefined, 1000).status).toBe('applied');
    expect(gestureHost.snapshot(1000).gesture).toMatchObject({ name: 'wave', variant: 0 });
    expect(gestureHost.snapshot(1000).cooldowns.gestures.wave).toBe(5000);
    expect(gestureHost.applyGesture('wave', 50, undefined, undefined, 2000)).toEqual({
      status: 'suppressed',
      reason: 'cooldown_active',
      retryAfterMs: 3000
    });
    // Expiry removes the gesture; it never re-fires on later steps.
    gestureHost.step(1 / 60, 1000 + 1700 + 1);
    expect(gestureHost.snapshot(1000 + 1700 + 1).gesture).toBeNull();
    gestureHost.step(1 / 60, 1000 + 1700 + 100);
    expect(gestureHost.snapshot(1000 + 1700 + 100).gesture).toBeNull();
    // After cooldown the next call preempts/picks the other variant.
    expect(gestureHost.applyGesture('wave', 50, undefined, undefined, 5001).status).toBe('applied');
    expect(gestureHost.snapshot(5001).gesture).toMatchObject({ name: 'wave', variant: 1 });

    // Explicit cooldown payload values are honored.
    const explicit = new MotionArbiter();
    expect(explicit.applyExpress('sad', 0.4, 1000, 1000, 1000).status).toBe('applied');
    expect(explicit.applyExpress('sad', 0.4, 1000, 1000, 1900).retryAfterMs).toBe(100);
    expect(explicit.snapshot(1000).emotion.targetIntensity).toBe(0.4);
  });

  it('ac4_invalid_dt_and_bounds_are_safe', () => {
    const arbiter = new MotionArbiter();
    // Out-of-range intensities clamp to [0, 1] instead of throwing/overflowing.
    expect(arbiter.applyExpress('happy', 1.5, 5000, 0, 1000).status).toBe('applied');
    arbiter.step(1 / 60, 1016);
    let snap = arbiter.snapshot(1016);
    expect(snap.emotion.targetIntensity).toBe(1);
    expect(snap.emotion.weight).toBeLessThanOrEqual(1);
    expect(arbiter.applyExpress('sad', -0.5, 5000, 0, 1016).status).toBe('applied');
    expect(arbiter.snapshot(1016).emotion.targetIntensity).toBe(0);

    // dt clamps: 0/negative/NaN/Infinity are no-ops; 1s becomes 0.1s.
    const clamped = new MotionArbiter();
    clamped.applyExpress('happy', 0.7, 5000, 0, 1000);
    for (const dt of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
      clamped.step(dt, 1000);
      expect(clamped.snapshot(1000).emotion.weights.happy).toBe(0);
    }
    clamped.step(1, 1000);
    const afterOne = clamped.snapshot(1000).emotion.weights.happy;
    expect(afterOne).toBeCloseTo(0.7 * (1 - Math.exp(-8 * 0.1)), 8);
    expect(afterOne).toBeLessThan(0.7 * (1 - Math.exp(-8)));
    assertFiniteSnapshot(clamped.snapshot(1000));

    // Invalid nowMs and malformed commands are ignored safely.
    clamped.step(0.016, Number.NaN);
    assertFiniteSnapshot(clamped.snapshot(1100));
    expect(clamped.applyCommand(null, 1100)).toEqual({
      status: 'ignored',
      reason: 'unsupported_kind'
    });
    expect(clamped.applyCommand({ kind: 'motion.bogus' }, 1100).status).toBe('ignored');
    expect(clamped.applyCommand({ kind: 'motion.express', emotion: 'nope' }, 1100).status).toBe(
      'ignored'
    );
    expect(clamped.applyCommand({ kind: 'motion.gesture', gesture: 'nope' }, 1100).status).toBe(
      'ignored'
    );
    expect(clamped.applyCommand({ kind: 'motion.idle', mood_posture: 'nope' }, 1100).status).toBe(
      'ignored'
    );
    expect(clamped.applyCommand({ kind: 'motion.gesture', gesture: 'wave', expires_at_ms: 500 }, 1100)).toEqual({
      status: 'expired'
    });
    assertFiniteSnapshot(clamped.snapshot(1100));

    // Bad numeric fields fall back to finite defaults.
    const bad = new MotionArbiter();
    expect(bad.applyExpress('happy', Number.NaN, Number.NaN, Number.NaN, 1000).status).toBe(
      'applied'
    );
    expect(bad.snapshot(1000).emotion.targetIntensity).toBe(0.7);
    expect(bad.applyGesture('wave', Number.NaN, Number.NaN, Number.NaN, 2000).status).toBe(
      'applied'
    );
    const g = bad.snapshot(2000).gesture;
    expect(g?.priority).toBe(50);
    expect(g?.durationMs).toBe(1700);
    bad.step(0.016, 3000);
    assertFiniteSnapshot(bad.snapshot(3000));
  });
});


describe('MotionArbiter replay, speech seam and snapshot reconciliation', () => {
  it('ac4_speech_interrupt_replay_window_and_snapshot_reconcile', () => {
    // Interrupt speech cancels gestures below priority 90 but preserves priority >= 90.
    const keep = new MotionArbiter();
    expect(keep.applyGesture('celebrate', 100, 4000, 1900, 1000).status).toBe('applied');
    expect(keep.applySpeech('utt-keep', 1000, true, 90, 1000).status).toBe('applied');
    expect(keep.snapshot(1000).gesture?.name).toBe('celebrate');
    expect(keep.snapshot(1000).speech.active).toBe(true);

    const cancelled = new MotionArbiter();
    expect(cancelled.applyGesture('wave', 50, 4000, 1700, 1000).status).toBe('applied');
    expect(cancelled.applySpeech('utt-cancel', 1000, true, 90, 1000).status).toBe('applied');
    expect(cancelled.snapshot(1000).gesture).toBeNull();
    cancelled.step(0.016, 2001);
    expect(cancelled.snapshot(2001).speech.active).toBe(false);

    // Replay uses ts_ms delta: expires_at=2000, ts=1000, received at 1600 => 400 ms remaining.
    const replay = new MotionArbiter();
    const gesturePayload = {
      kind: 'motion.gesture',
      gesture: 'wave',
      priority: 50,
      cooldown_ms: 4000,
      expires_at_ms: 2000
    };
    expect(replay.applyCommand(gesturePayload, 1600, 1000).status).toBe('applied');
    const replaySnap = replay.snapshot(1600);
    expect(replaySnap.gesture?.durationMs).toBeCloseTo(400, 6);
    expect(replaySnap.gesture?.remainingMs).toBeCloseTo(400, 6);
    replay.step(0.016, 2001);
    expect(replay.snapshot(2001).gesture).toBeNull();

    const expired = new MotionArbiter();
    expect(expired.applyCommand(gesturePayload, 2001, 1000)).toEqual({ status: 'expired' });
    expect(expired.snapshot(2001).gesture).toBeNull();

    const lookReplay = new MotionArbiter();
    const lookPayload = {
      kind: 'motion.look_at',
      target: 'left',
      duration_ms: 2000,
      effective_priority: 20,
      expires_at_ms: 3000
    };
    expect(lookReplay.applyCommand(lookPayload, 2500, 1000).status).toBe('applied');
    // Remaining window is 500 ms, so the local until timestamp is 2500 + 500 = 3000.
    expect(lookReplay.snapshot(2500).lookAt.untilMs).toBe(3000);
    lookReplay.step(0.016, 3001);
    expect(lookReplay.snapshot(3001).lookAt.target).toBe('camera');

    // Snapshot reconcile updates non-transient desired state + cooldowns, never transients.
    const reconciled = new MotionArbiter();
    reconciled.applyGesture('wave', 50, 4000, 1700, 1000);
    reconciled.reconcileSnapshot(
      {
        idle: { mood_posture: 'curious' },
        emotion: { emotion: 'sad', intensity: 0.5, hold_sec: 2 },
        look_at: { target: 'left', duration_sec: 3 }
      },
      { emotions: { happy: 5000 }, gestures: { wave: 9000 } },
      1000
    );
    const snap = reconciled.snapshot(1000);
    expect(snap.idle.posture).toBe('curious');
    expect(snap.emotion.name).toBe('sad');
    expect(snap.emotion.targetIntensity).toBe(0.5);
    expect(snap.lookAt.target).toBe('left');
    expect(snap.gesture?.name).toBe('wave');
    expect(snap.cooldowns.emotions.happy).toBe(5000);
    expect(snap.cooldowns.gestures.wave).toBe(9000);

    // Priority suppression is resolved before cooldown when both would suppress.
    const precedence = new MotionArbiter();
    expect(precedence.applyGesture('nod', 50, 2000, 1100, 1000).status).toBe('applied');
    precedence.step(0.016, 2200); // nod expired, but its cooldown lasts until 3000
    expect(precedence.applyGesture('wave', 90, 4000, 1700, 2200).status).toBe('applied');
    expect(precedence.applyGesture('nod', 20, 2000, 1100, 2300)).toEqual({
      status: 'suppressed',
      reason: 'lower_priority'
    });
  });

  it('applies speak.emotion_hint at priority 35 while speaking and releases back', () => {
    const arbiter = new MotionArbiter();
    expect(arbiter.applyExpress('sad', 0.6, 5000, 1000, 1000).status).toBe('applied');
    expect(
      arbiter.applyCommand(
        {
          kind: 'speech.speak',
          utterance_id: 'hint-1',
          text: 'hello',
          estimated_ms: 1200,
          interrupt: false,
          effective_priority: 40,
          emotion_hint: 'happy',
          visemes: [{ t_ms: 0, viseme: 'aa', weight: 0.8 }]
        },
        1100,
        1100
      ).status
    ).toBe('applied');
    let snap = arbiter.snapshot(1100);
    expect(snap.emotion.name).toBe('happy');
    expect(snap.emotion.priority).toBe(35);
    expect(snap.emotion.targetIntensity).toBeCloseTo(0.7, 5);

    // Step forward while speaking -> happy rises.
    for (let t = 1116; t <= 1600; t += 16) arbiter.step(0.016, t);
    expect(arbiter.snapshot(1600).emotion.weights.happy).toBeGreaterThan(0.5);

    // After estimated_ms expires -> falls back to still-held sad expression at priority 30.
    arbiter.step(0.016, 2350);
    snap = arbiter.snapshot(2350);
    expect(snap.emotion.name).toBe('sad');
    expect(snap.emotion.priority).toBe(30);

    // Cancel clears hint immediately too.
    expect(
      arbiter.applySpeech('hint-2', 2000, true, 90, 2400, undefined, 'surprised').status
    ).toBe('applied');
    expect(arbiter.snapshot(2400).emotion.name).toBe('surprised');
    expect(arbiter.snapshot(2400).emotion.priority).toBe(35);
    arbiter.cancelSpeech('interrupt', 2500);
    expect(arbiter.snapshot(2500).emotion.name).toBe('sad');
    expect(arbiter.snapshot(2500).emotion.priority).toBe(30);
  });
});
