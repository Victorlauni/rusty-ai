import { describe, expect, it } from 'vitest';
import { MotionArbiter } from './arbiter';
import { AvatarAudio, type AudioAdapter, type AudioContextLike, type SpeechAudioRequest } from './audio';
import { VISEMES, type Viseme } from './catalog';
import {
  LIP_SYNC_GRACE_MS,
  LIP_SYNC_RELEASE_MS,
  LipSyncEngine,
  NULL_LIP_SYNC,
  sanitizeSpeechTimeline,
  zeroVisemeWeights,
  type LipSyncSample,
  type SpeechTimelineEntry
} from './lip-sync';
import {
  AvatarWireClient,
  type AvatarAck,
  type AvatarTransport,
  type AvatarTransportHandlers
} from './wire';

const T0 = 1_000_000;

const SAMPLE_TIMELINE: SpeechTimelineEntry[] = [
  { t_ms: 0, viseme: 'aa', weight: 0.8 },
  { t_ms: 200, viseme: 'ih', weight: 0.9 },
  { t_ms: 400, viseme: 'ou', weight: 0.7 }
];

function assertFiniteSample(sample: LipSyncSample): void {
  for (const viseme of VISEMES) {
    const weight = sample.weights[viseme];
    expect(Number.isFinite(weight), `${viseme} finite`).toBe(true);
    expect(weight).toBeGreaterThanOrEqual(0);
    expect(weight).toBeLessThanOrEqual(1);
  }
  expect(Object.keys(sample.weights).sort()).toEqual([...VISEMES].sort());
  expect(Number.isFinite(sample.remainingMs)).toBe(true);
  expect(sample.remainingMs).toBeGreaterThanOrEqual(0);
  expect(Number.isFinite(sample.progress)).toBe(true);
  expect(sample.progress).toBeGreaterThanOrEqual(0);
  expect(sample.progress).toBeLessThanOrEqual(1);
  expect(typeof sample.mouthOverrideActive).toBe('boolean');
  expect(typeof sample.active).toBe('boolean');
  expect(typeof sample.busy).toBe('boolean');
}

function maxWeight(sample: LipSyncSample): { viseme: Viseme | null; weight: number } {
  let viseme: Viseme | null = null;
  let weight = 0;
  for (const v of VISEMES) {
    if (sample.weights[v] > weight) {
      viseme = v;
      weight = sample.weights[v];
    }
  }
  return { viseme, weight };
}

describe('lip-sync channel seam (S3)', () => {
  it('null driver reports inactive and zero viseme weights', () => {
    expect(NULL_LIP_SYNC.active).toBe(false);
    const sample = NULL_LIP_SYNC.sample(1234);
    expect(sample.mouthOverrideActive).toBe(false);
    expect(Object.keys(sample.weights).sort()).toEqual([...VISEMES].sort());
    for (const viseme of VISEMES) expect(sample.weights[viseme]).toBe(0);
    const zero = zeroVisemeWeights();
    expect(Object.keys(zero).sort()).toEqual([...VISEMES].sort());
    for (const viseme of VISEMES) expect(zero[viseme]).toBe(0);
  });

  it('ac6_viseme_timeline_and_interrupt', () => {
    const engine = new LipSyncEngine();
    const started = engine.start(
      {
        utteranceId: 'utt-1',
        visemes: SAMPLE_TIMELINE,
        estimatedMs: 600,
        effectivePriority: 40,
        interrupt: false
      },
      T0
    );
    expect(started).toEqual({ accepted: true, interrupted: false });

    const atStart = engine.sample(T0);
    assertFiniteSample(atStart);
    expect(atStart.active).toBe(true);
    expect(atStart.busy).toBe(true);
    expect(atStart.mouthOverrideActive).toBe(true);
    expect(atStart.utteranceId).toBe('utt-1');
    expect(atStart.currentViseme).toBe('aa');
    expect(atStart.weights.aa).toBeCloseTo(0.8, 5);
    expect(maxWeight(atStart).viseme).toBe('aa');

    const atIh = engine.sample(T0 + 250);
    expect(atIh.currentViseme).toBe('ih');
    expect(atIh.weights.ih).toBeCloseTo(0.9, 5);
    expect(atIh.weights.aa).toBe(0);
    const atOu = engine.sample(T0 + 450);
    expect(atOu.currentViseme).toBe('ou');
    expect(atOu.weights.ou).toBeCloseTo(0.7, 5);

    // Non-interrupt while active (within estimated_ms + 150 ms grace) -> utterance_active.
    const refused = engine.start(
      { utteranceId: 'utt-2', visemes: SAMPLE_TIMELINE, estimatedMs: 600, interrupt: false },
      T0 + 500
    );
    expect(refused).toEqual({
      accepted: false,
      reason: 'utterance_active',
      activeUtteranceId: 'utt-1',
      retryAfterMs: 250
    });
    expect(engine.sample(T0 + 500).utteranceId).toBe('utt-1');

    // Interrupt cancels the previous utterance immediately and starts the new timeline.
    const interrupted = engine.start(
      {
        utteranceId: 'utt-2',
        visemes: [{ t_ms: 0, viseme: 'ee', weight: 0.6 }],
        estimatedMs: 400,
        effectivePriority: 90,
        interrupt: true
      },
      T0 + 500
    );
    expect(interrupted).toEqual({ accepted: true, interrupted: true });
    const newSample = engine.sample(T0 + 500);
    expect(newSample.utteranceId).toBe('utt-2');
    expect(newSample.currentViseme).toBe('ee');
    expect(newSample.weights.ee).toBeCloseTo(0.6, 5);
    expect(newSample.weights.ou).toBe(0);
    expect(newSample.effectivePriority).toBe(90);

    // Explicit cancel releases mouth/override immediately.
    engine.cancel('cancel', T0 + 520);
    const cancelled = engine.sample(T0 + 520);
    expect(cancelled.active).toBe(false);
    expect(cancelled.busy).toBe(false);
    expect(cancelled.mouthOverrideActive).toBe(false);
    expect(maxWeight(cancelled).weight).toBe(0);

    // Grace window: busy until estimated_ms + 150 ms; a second non-interrupt is refused with
    // retry_after_ms inside the grace period and accepted once the grace window ends.
    const grace = new LipSyncEngine();
    expect(
      grace.start(
        { utteranceId: 'g1', visemes: [{ t_ms: 0, viseme: 'aa', weight: 1 }], estimatedMs: 400 },
        T0
      ).accepted
    ).toBe(true);
    const graceEnd = T0 + 400 + LIP_SYNC_GRACE_MS;
    // Release: override is cleared at estimated_ms, mouth weights decay to zero over 120 ms,
    // window remains busy until the 150 ms grace ends.
    const atNominalEnd = grace.sample(T0 + 400);
    expect(atNominalEnd.active).toBe(false);
    expect(atNominalEnd.releasing).toBe(true);
    expect(atNominalEnd.mouthOverrideActive).toBe(false);
    expect(atNominalEnd.busy).toBe(true);
    expect(atNominalEnd.weights.aa).toBeGreaterThan(0);
    const midRelease = grace.sample(T0 + 400 + LIP_SYNC_RELEASE_MS / 2);
    expect(midRelease.weights.aa).toBeCloseTo(0.5, 5);
    expect(midRelease.mouthOverrideActive).toBe(false);
    const afterRelease = grace.sample(T0 + 400 + LIP_SYNC_RELEASE_MS);
    expect(maxWeight(afterRelease).weight).toBe(0);
    expect(afterRelease.mouthOverrideActive).toBe(false);
    expect(afterRelease.busy).toBe(true); // still inside 150 ms grace
    expect(grace.isBusy(graceEnd - 1)).toBe(true);
    const graceRefused = grace.start(
      { utteranceId: 'g2', visemes: SAMPLE_TIMELINE, estimatedMs: 400 },
      graceEnd - 1
    );
    expect(graceRefused).toMatchObject({
      accepted: false,
      reason: 'utterance_active',
      activeUtteranceId: 'g1',
      retryAfterMs: 1
    });
    const acceptedAfterGrace = grace.start(
      { utteranceId: 'g2', visemes: SAMPLE_TIMELINE, estimatedMs: 400 },
      graceEnd
    );
    expect(acceptedAfterGrace).toEqual({ accepted: true, interrupted: false });
  });

  it('ac6_interrupt_cancels_lower_priority_gestures', () => {
    const arbiter = new MotionArbiter();
    expect(arbiter.applyGesture('wave', 50, 4000, 1700, T0).status).toBe('applied');
    expect(
      arbiter.applySpeech('utt-a', 1000, true, 90, T0, SAMPLE_TIMELINE).status
    ).toBe('applied');
    expect(arbiter.snapshot(T0).gesture).toBeNull();
    expect(arbiter.snapshot(T0).speech.active).toBe(true);
    expect(arbiter.snapshot(T0).speech.currentViseme).toBe('aa');

    // Gesture at priority >= 90 survives an interrupting utterance.
    const survivor = new MotionArbiter();
    expect(survivor.applyGesture('celebrate', 100, 4000, 1900, T0).status).toBe('applied');
    expect(
      survivor.applySpeech('utt-b', 1000, true, 90, T0, SAMPLE_TIMELINE).status
    ).toBe('applied');
    expect(survivor.snapshot(T0).gesture?.name).toBe('celebrate');

    // Non-interrupt while active is ignored by the arbiter (server admission already refuses).
    expect(
      survivor.applySpeech('utt-c', 1000, false, 40, T0, SAMPLE_TIMELINE).status
    ).toBe('ignored');
    expect(survivor.snapshot(T0).speech.utteranceId).toBe('utt-b');

    // Explicit speech.cancel with interrupt clears low-priority gestures and speech.
    const cancelled = new MotionArbiter();
    expect(cancelled.applyGesture('nod', 50, 2000, 1100, T0).status).toBe('applied');
    expect(cancelled.applySpeech('utt-d', 1000, false, 40, T0, SAMPLE_TIMELINE).status).toBe(
      'applied'
    );
    expect(cancelled.cancelSpeech('interrupt', T0 + 50).status).toBe('applied');
    const snap = cancelled.snapshot(T0 + 50);
    expect(snap.gesture).toBeNull();
    expect(snap.speech.busy).toBe(false);
    expect(snap.speech.active).toBe(false);
    expect(snap.speech.currentViseme).toBeNull();
    expect(snap.speech.mouthOverrideActive).toBe(false);

    // Idle cancels non-interrupt speech but preserves priority-90 interrupt speech.
    const idle = new MotionArbiter();
    idle.applySpeech('utt-e', 1000, false, 40, T0, SAMPLE_TIMELINE);
    idle.applyIdle('relaxed', T0 + 50);
    expect(idle.snapshot(T0 + 50).speech.busy).toBe(false);
    const keep = new MotionArbiter();
    keep.applySpeech('utt-f', 1000, true, 90, T0, SAMPLE_TIMELINE);
    keep.applyIdle('relaxed', T0 + 50);
    expect(keep.snapshot(T0 + 50).speech.busy).toBe(true);
  });

  it('ac6_audio_requires_user_gesture', async () => {
    // Gate: zero AudioContext activity before the explicit user gesture.
    let factoryCalls = 0;
    let resumeCalls = 0;
    let closeCalls = 0;
    const context: AudioContextLike = {
      state: 'suspended',
      resume: () => {
        resumeCalls += 1;
        return Promise.resolve();
      },
      close: () => {
        closeCalls += 1;
      }
    };
    const played: SpeechAudioRequest[] = [];
    let stops = 0;
    const adapter: AudioAdapter = {
      available: true,
      play(request, ctx) {
        expect(ctx).toBe(context);
        played.push(request);
      },
      stop() {
        stops += 1;
      }
    };
    const gate = new AvatarAudio({
      createContext: () => {
        factoryCalls += 1;
        return context;
      }
    });
    gate.setAdapter(adapter);

    const request: SpeechAudioRequest = {
      utteranceId: 'utt-1',
      text: 'hello',
      estimatedMs: 600,
      visemes: SAMPLE_TIMELINE
    };
    expect(gate.gateStatus).toBe('locked');
    expect(gate.isUnlocked).toBe(false);
    expect(gate.audioContext).toBeNull();
    expect(gate.playSpeech(request)).toBe('muted_until_user_gesture');
    expect(played).toHaveLength(0);
    expect(factoryCalls).toBe(0); // no AudioContext constructed before gesture
    expect(resumeCalls).toBe(0);

    // Only the explicit user-gesture call creates/resumes the context.
    expect(gate.unlockFromUserGesture()).toBe('ready');
    expect(factoryCalls).toBe(1);
    expect(resumeCalls).toBe(1);
    expect(gate.isUnlocked).toBe(true);
    expect(gate.audioContext).toBe(context);
    expect(gate.playSpeech(request)).toBe('playing');
    expect(played).toHaveLength(1);
    expect(played[0]?.utteranceId).toBe('utt-1');
    gate.stopSpeech();
    expect(stops).toBe(1);
    expect(gate.gateStatus).toBe('ready');

    // Closing resets the gate; no additional AudioContext activity before next gesture.
    gate.close();
    expect(closeCalls).toBe(1);
    expect(gate.gateStatus).toBe('locked');
    expect(gate.playSpeech(request)).toBe('muted_until_user_gesture');

    // Unavailable Web Audio: unlock reports unavailable and never plays.
    let unavailableFactoryCalls = 0;
    let unavailablePlays = 0;
    const unavailable = new AvatarAudio({
      createContext: () => {
        unavailableFactoryCalls += 1;
        return null;
      },
      adapter: {
        available: true,
        play() {
          unavailablePlays += 1;
        },
        stop() {}
      }
    });
    expect(unavailableFactoryCalls).toBe(0);
    expect(unavailable.playSpeech(request)).toBe('muted_until_user_gesture');
    expect(unavailableFactoryCalls).toBe(0);
    expect(unavailable.unlockFromUserGesture()).toBe('unavailable');
    expect(unavailableFactoryCalls).toBe(1);
    expect(unavailable.playSpeech(request)).toBe('unavailable');
    expect(unavailablePlays).toBe(0);

    // Unlocked but no adapter (or throwing/unavailable adapter) -> unavailable, never throws.
    let ctxCalls = 0;
    const noAdapter = new AvatarAudio({
      createContext: () => {
        ctxCalls += 1;
        return { resume: () => Promise.resolve() };
      }
    });
    expect(noAdapter.unlockFromUserGesture()).toBe('ready');
    expect(ctxCalls).toBe(1);
    expect(noAdapter.playSpeech(request)).toBe('unavailable');
    noAdapter.setAdapter({ available: false, play() {}, stop() {} });
    expect(noAdapter.playSpeech(request)).toBe('unavailable');
    noAdapter.setAdapter({
      available: true,
      play() {
        throw new Error('adapter failure');
      },
      stop() {}
    });
    expect(noAdapter.playSpeech(request)).toBe('unavailable');

    // Async resume rejection (autoplay blocked) flips status to unavailable, closes the
    // context, and notifies the status callback without unhandled rejections.
    const rejectionStatuses: string[] = [];
    let rejectedContextClosed = false;
    const rejecting = new AvatarAudio({
      createContext: () => ({
        resume: () => Promise.reject(new Error('blocked')),
        close: () => {
          rejectedContextClosed = true;
        }
      }),
      adapter: {
        available: true,
        play() {
          throw new Error('must not play while suspended');
        },
        stop() {}
      },
      onStatusChange: (status) => rejectionStatuses.push(status)
    });
    expect(rejecting.unlockFromUserGesture()).toBe('ready');
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(rejecting.gateStatus).toBe('unavailable');
    expect(rejecting.isUnlocked).toBe(false);
    expect(rejecting.playSpeech(request)).toBe('unavailable');
    expect(rejectedContextClosed).toBe(true);
    expect(rejectionStatuses).toContain('ready');
    expect(rejectionStatuses.at(-1)).toBe('unavailable');

    // Wire integration: speech.speak acks carry the gate mode and never play before gesture.
    const transport = new FakeAckTransport();
    const gateForWire = new AvatarAudio({
      createContext: () => ({ resume: () => Promise.resolve() })
    });
    const wire = new AvatarWireClient(
      transport,
      {
        onCommand: () => ({ status: 'applied' }),
        resolveAckAudio: (event, outcome) => {
          if (event.payload.kind !== 'speech.speak' || outcome.status !== 'applied') return null;
          return gateForWire.playSpeech({
            utteranceId: event.payload.utterance_id,
            text: event.payload.text,
            estimatedMs: event.payload.estimated_ms,
            visemes: event.payload.visemes
          });
        }
      },
      () => 5000
    );
    wire.start();
    transport.emit(speechFrame(1));
    expect(transport.acks[0]?.audio).toBe('muted_until_user_gesture');

    // Enable gate + attach an available adapter -> playing.
    const wirePlays: string[] = [];
    gateForWire.unlockFromUserGesture();
    gateForWire.setAdapter({
      available: true,
      play(req) {
        wirePlays.push(req.utteranceId);
      },
      stop() {}
    });
    transport.emit(speechFrame(2));
    expect(transport.acks[1]?.audio).toBe('playing');
    expect(wirePlays).toEqual(['utt-wire']);

    // Unlocked with no adapter -> unavailable.
    gateForWire.setAdapter(null);
    transport.emit(speechFrame(3));
    expect(transport.acks[2]?.audio).toBe('unavailable');
    wire.stop();
  });

  it('ac6_stale_and_invalid_timeline_are_safe', () => {
    const engine = new LipSyncEngine();
    const invalidTimeline = [
      null,
      {},
      { t_ms: -5, viseme: 'aa', weight: 1 },
      { t_ms: Number.NaN, viseme: 'ih', weight: 1 },
      { t_ms: 100, viseme: 'bogus', weight: 1 },
      { t_ms: 100, viseme: 'aa', weight: Number.NaN },
      { t_ms: 100, viseme: 'aa', weight: '0.5' },
      { t_ms: 200, viseme: 'oh', weight: 2 },
      { t_ms: 99999, viseme: 'aa', weight: 1 }
    ];
    const started = engine.start(
      {
        utteranceId: 'utt-invalid',
        visemes: invalidTimeline,
        estimatedMs: Number.NaN,
        effectivePriority: Number.NaN,
        interrupt: false
      },
      T0
    );
    expect(started.accepted).toBe(true);
    const before = engine.sample(T0 + 50);
    assertFiniteSample(before);
    expect(maxWeight(before).weight).toBe(0);
    const atOh = engine.sample(T0 + 200);
    assertFiniteSample(atOh);
    expect(atOh.weights.oh).toBe(1);
    expect(atOh.currentViseme).toBe('oh');

    // Non-array timelines produce zero weights but a valid active utterance.
    for (const bad of [undefined, null, 'aa', 42, { t_ms: 0 }]) {
      const e = new LipSyncEngine();
      expect(
        e.start(
          { utteranceId: 'bad', visemes: bad as unknown as unknown[], estimatedMs: 300 },
          T0
        ).accepted
      ).toBe(true);
      const s = e.sample(T0 + 10);
      assertFiniteSample(s);
      expect(s.mouthOverrideActive).toBe(true);
      expect(maxWeight(s).weight).toBe(0);
      expect(e.start({ utteranceId: '', estimatedMs: 100 }, T0 + 20)).toEqual({
        accepted: false,
        reason: 'invalid_utterance'
      });
    }

    // Invalid estimated_ms values fall back to a finite clamped window.
    for (const badEstimate of [0, -100, Number.NaN, Number.POSITIVE_INFINITY, 1e9]) {
      const e = new LipSyncEngine();
      expect(
        e.start(
          {
            utteranceId: 'est',
            visemes: [{ t_ms: 0, viseme: 'aa', weight: 1 }],
            estimatedMs: badEstimate
          },
          T0
        ).accepted
      ).toBe(true);
      const s = e.sample(T0 + 20);
      assertFiniteSample(s);
      expect(e.sample(T0 + 1e9).weights.aa).toBe(0);
    }

    // Stale/backwards/non-finite sample times cannot revive expired speech or throw.
    const stale = new LipSyncEngine();
    stale.start(
      {
        utteranceId: 'stale',
        visemes: [{ t_ms: 0, viseme: 'aa', weight: 1 }],
        estimatedMs: 200
      },
      1000
    );
    const expiredSample = stale.sample(1500);
    assertFiniteSample(expiredSample);
    expect(expiredSample.active).toBe(false);
    expect(expiredSample.busy).toBe(false);
    expect(maxWeight(expiredSample).weight).toBe(0);
    expect(expiredSample.mouthOverrideActive).toBe(false);
    // A stale frame arriving late with an older timestamp must not reopen the utterance.
    const lateStale = stale.sample(1100);
    assertFiniteSample(lateStale);
    expect(lateStale.active).toBe(false);
    expect(maxWeight(lateStale).weight).toBe(0);
    for (const badNow of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, -50]) {
      const s = stale.sample(badNow);
      assertFiniteSample(s);
      expect(maxWeight(s).weight).toBe(0);
    }

    // Sampling a fresh speech with non-finite/negative times stays finite.
    const fresh = new LipSyncEngine();
    fresh.start(
      {
        utteranceId: 'fresh',
        visemes: SAMPLE_TIMELINE,
        estimatedMs: 600,
        interrupt: false
      },
      5000
    );
    for (const badNow of [Number.NaN, Number.POSITIVE_INFINITY, -10, 0]) {
      const s = fresh.sample(badNow);
      assertFiniteSample(s);
    }
    // After natural expiry the engine prunes the utterance; a later start is accepted.
    expect(fresh.sample(5000 + 600 + 200).busy).toBe(false);
    expect(
      fresh.start({ utteranceId: 'next', visemes: SAMPLE_TIMELINE, estimatedMs: 600 }, 6000)
        .accepted
    ).toBe(true);

    // Live stale frame (backwards timestamp while speech is still active) must not move the
    // viseme timeline backwards (monotonic sample clock guard).
    const liveStale = new LipSyncEngine();
    liveStale.start(
      {
        utteranceId: 'live-stale',
        visemes: [
          { t_ms: 0, viseme: 'aa', weight: 1 },
          { t_ms: 200, viseme: 'ih', weight: 0.8 }
        ],
        estimatedMs: 600
      },
      1000
    );
    const later = liveStale.sample(1300);
    expect(later.currentViseme).toBe('ih');
    expect(later.weights.ih).toBeCloseTo(0.8, 5);
    const staleBackwards = liveStale.sample(1100);
    assertFiniteSample(staleBackwards);
    expect(staleBackwards.currentViseme).toBe('ih');
    expect(staleBackwards.weights.ih).toBeCloseTo(0.8, 5);
    expect(staleBackwards.weights.aa).toBe(0);

    // Timeline sanitization sorts out-of-order entries and caps at 512 entries.
    const many: Array<{ t_ms: number; viseme: string; weight: number }> = [];
    for (let i = 599; i >= 0; i -= 1) many.push({ t_ms: i, viseme: 'aa', weight: 1 });
    const sanitized = sanitizeSpeechTimeline(many, 8000);
    expect(sanitized).toHaveLength(512);
    // First 512 raw entries were 599..88; sorting yields 88..599.
    expect(sanitized[0]?.t_ms).toBe(88);
    expect(sanitized[sanitized.length - 1]?.t_ms).toBe(599);
    for (let i = 1; i < sanitized.length; i += 1) {
      expect(sanitized[i]!.t_ms).toBeGreaterThanOrEqual(sanitized[i - 1]!.t_ms);
    }
    // Entries beyond the estimated window are dropped.
    expect(
      sanitizeSpeechTimeline([{ t_ms: 2000, viseme: 'oh', weight: 1 }], 500)
    ).toHaveLength(0);
  });
});

class FakeAckTransport implements AvatarTransport {
  handlers: AvatarTransportHandlers | null = null;
  acks: AvatarAck[] = [];
  connect(handlers: AvatarTransportHandlers): void {
    this.handlers = handlers;
    handlers.onStatus('connected');
  }
  close(): void {}
  async postAck(ack: AvatarAck): Promise<void> {
    this.acks.push(ack);
  }
  emit(data: unknown): void {
    this.handlers?.onFrame({ event: 'avatar_command', data: JSON.stringify(data) });
  }
}

function speechFrame(seq: number): Record<string, unknown> {
  return {
    v: 1,
    seq,
    ts_ms: 4000,
    type: 'avatar_command',
    call_id: `call-${seq}`,
    payload: {
      kind: 'speech.speak',
      utterance_id: 'utt-wire',
      text: 'hello',
      interrupt: false,
      estimated_ms: 600,
      effective_priority: 40,
      visemes: SAMPLE_TIMELINE
    }
  };
}
