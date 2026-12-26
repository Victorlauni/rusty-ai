import { describe, expect, it } from 'vitest';
import type { ApplyAck } from './arbiter';
import { CAPABILITIES } from './catalog';
import {
  AvatarWireClient,
  isCapabilitiesShape,
  type AvatarAck,
  type AvatarCommandEnvelope,
  type AvatarSnapshotPayload,
  type AvatarTransport,
  type AvatarTransportHandlers,
  type WireFrame,
  type WireStatus
} from './wire';

class FakeTransport implements AvatarTransport {
  handlers: AvatarTransportHandlers | null = null;
  acks: AvatarAck[] = [];
  closed = false;
  failAck: string | null = null;

  connect(handlers: AvatarTransportHandlers): void {
    this.handlers = handlers;
    handlers.onStatus('connected');
  }

  close(): void {
    this.closed = true;
  }

  async postAck(ack: AvatarAck): Promise<void> {
    if (this.failAck) throw new Error(this.failAck);
    this.acks.push(ack);
  }

  emit(data: unknown, event = 'message'): void {
    const frame: WireFrame = {
      event,
      data: typeof data === 'string' ? data : JSON.stringify(data)
    };
    this.handlers?.onFrame(frame);
  }
}

function snapshotFrame(lastSeq: number, gap = false): Record<string, unknown> {
  return {
    v: 1,
    seq: null,
    ts_ms: 4000,
    type: 'avatar_snapshot',
    call_id: null,
    payload: {
      schema_version: 1,
      catalog_version: '2026-12-26.1',
      last_seq: lastSeq,
      gap,
      subscribers: 1,
      desired: {
        idle: { mood_posture: 'neutral' },
        emotion: { emotion: 'neutral', intensity: 0, hold_sec: 0 },
        look_at: { target: 'camera', duration_sec: 2 }
      },
      cooldowns: { emotions: {}, gestures: {} }
    }
  };
}

function commandFrame(
  seq: number,
  callId: string,
  payload: Record<string, unknown>
): Record<string, unknown> {
  return {
    v: 1,
    seq,
    ts_ms: 4100,
    type: 'avatar_command',
    call_id: callId,
    payload
  };
}

function setup(commandAck: (event: AvatarCommandEnvelope) => ApplyAck = () => ({ status: 'applied' })) {
  const transport = new FakeTransport();
  const commands: AvatarCommandEnvelope[] = [];
  const snapshots: AvatarSnapshotPayload[] = [];
  const acks: AvatarAck[] = [];
  const errors: string[] = [];
  const warnings: string[] = [];
  const statuses: WireStatus[] = [];
  const wire = new AvatarWireClient(
    transport,
    {
      onCommand: (event) => {
        commands.push(event);
        return commandAck(event);
      },
      onSnapshot: (payload) => snapshots.push(payload),
      onAck: (ack) => acks.push(ack),
      onStatus: (status) => statuses.push(status),
      onTransportError: (message) => errors.push(message),
      onWarning: (message) => warnings.push(message)
    },
    () => 5000
  );
  wire.start();
  return { wire, transport, commands, snapshots, acks, errors, warnings, statuses };
}

describe('AvatarWireClient', () => {
  it('reconciles snapshots, dedupes seqs and posts acks', () => {
    const env = setup((event) => {
      if (event.payload.kind === 'speech.speak') return { status: 'applied' };
      if (event.payload.kind === 'motion.gesture') {
        return { status: 'suppressed', reason: 'lower_priority' };
      }
      return { status: 'applied' };
    });
    expect(env.transport.handlers).not.toBeNull();
    expect(env.statuses).toEqual(['connecting', 'connected']);

    env.transport.emit(snapshotFrame(3), 'avatar_snapshot');
    expect(env.wire.cursor).toBe(3);
    expect(env.snapshots).toHaveLength(1);
    expect(env.snapshots[0]?.last_seq).toBe(3);
    expect(env.snapshots[0]?.gap).toBe(false);

    // seq 4 applied -> ack posted.
    env.transport.emit(
      commandFrame(4, 'call-4', { kind: 'motion.idle', mood_posture: 'curious' }),
      'avatar_command'
    );
    expect(env.commands).toHaveLength(1);
    expect(env.wire.cursor).toBe(4);
    expect(env.transport.acks).toHaveLength(1);
    expect(env.transport.acks[0]).toMatchObject({
      v: 1,
      type: 'avatar_ack',
      seq: 4,
      call_id: 'call-4',
      status: 'applied',
      reason: null,
      applied_at_ms: 5000
    });

    // Duplicate seq and older seqs are ignored without acking again.
    env.transport.emit(
      commandFrame(4, 'call-4', { kind: 'motion.idle', mood_posture: 'curious' }),
      'avatar_command'
    );
    env.transport.emit(
      commandFrame(3, 'call-3', { kind: 'motion.idle', mood_posture: 'neutral' }),
      'avatar_command'
    );
    expect(env.commands).toHaveLength(1);
    expect(env.transport.acks).toHaveLength(1);

    // speech.speak ack carries the seam audio mode.
    env.transport.emit(
      commandFrame(5, 'call-5', {
        kind: 'speech.speak',
        utterance_id: 'u1',
        interrupt: false,
        estimated_ms: 1000,
        effective_priority: 40
      }),
      'avatar_command'
    );
    expect(env.transport.acks).toHaveLength(2);
    expect(env.transport.acks[1]).toMatchObject({
      seq: 5,
      call_id: 'call-5',
      status: 'applied',
      audio: 'muted_until_user_gesture'
    });

    // Suppressed gesture ack preserves the arbiter reason.
    env.transport.emit(
      commandFrame(6, 'call-6', {
        kind: 'motion.gesture',
        gesture: 'nod',
        priority: 20,
        cooldown_ms: 2000,
        expires_at_ms: 6000
      }),
      'avatar_command'
    );
    expect(env.transport.acks).toHaveLength(3);
    expect(env.transport.acks[2]).toMatchObject({
      seq: 6,
      call_id: 'call-6',
      status: 'suppressed',
      reason: 'lower_priority'
    });
    expect(env.wire.cursor).toBe(6);

    // Ping is ignored; malformed JSON reports a transport error; unknown version ignored.
    const before = env.transport.acks.length;
    env.transport.emit({ v: 1, seq: null, ts_ms: 1, type: 'avatar_ping', call_id: null, payload: {} });
    env.transport.emit('{not json');
    env.transport.emit({ ...snapshotFrame(9), v: 2 });
    expect(env.commands).toHaveLength(3);
    expect(env.transport.acks).toHaveLength(before);
    expect(env.errors.length).toBe(1);
    expect(env.warnings.some((w) => w.includes('envelope version'))).toBe(true);

    env.wire.stop();
    expect(env.transport.closed).toBe(true);
    expect(env.wire.currentStatus).toBe('offline');
  });

  it('resets the cursor on gap snapshots after a server restart and handles replay', () => {
    const env = setup();
    env.transport.emit(snapshotFrame(10), 'avatar_snapshot');
    expect(env.wire.cursor).toBe(10);
    env.transport.emit(
      commandFrame(11, 'call-11', { kind: 'motion.idle', mood_posture: 'relaxed' }),
      'avatar_command'
    );
    expect(env.wire.cursor).toBe(11);

    // Server restarted with a fresh bus: snapshot gap:true last_seq 0 resets cursor.
    env.transport.emit(snapshotFrame(0, true), 'avatar_snapshot');
    expect(env.snapshots.at(-1)?.gap).toBe(true);
    expect(env.wire.cursor).toBe(0);
    env.transport.emit(
      commandFrame(1, 'post-restart-1', { kind: 'motion.idle', mood_posture: 'neutral' }),
      'avatar_command'
    );
    expect(env.commands).toHaveLength(2);
    expect(env.wire.cursor).toBe(1);

    // Replay frames arrive before the snapshot: snapshot raises cursor, replay is idempotent.
    env.transport.emit(
      commandFrame(2, 'replay-2', { kind: 'motion.look_at', target: 'left', duration_ms: 2000, effective_priority: 20 }),
      'avatar_command'
    );
    env.transport.emit(
      commandFrame(3, 'replay-3', { kind: 'motion.idle', mood_posture: 'neutral' }),
      'avatar_command'
    );
    env.transport.emit(snapshotFrame(5), 'avatar_snapshot');
    expect(env.wire.cursor).toBe(5);
    const count = env.commands.length;
    env.transport.emit(
      commandFrame(4, 'replay-4', { kind: 'motion.idle', mood_posture: 'neutral' }),
      'avatar_command'
    );
    expect(env.commands).toHaveLength(count);
    env.transport.emit(
      commandFrame(6, 'live-6', { kind: 'motion.idle', mood_posture: 'curious' }),
      'avatar_command'
    );
    expect(env.commands).toHaveLength(count + 1);
    expect(env.wire.cursor).toBe(6);
  });

  it('reports ack transport failures and handles avatar_error events', async () => {
    const env = setup();
    env.transport.emit(snapshotFrame(0), 'avatar_snapshot');
    env.transport.failAck = 'http_500';
    env.transport.emit(
      commandFrame(1, 'call-1', { kind: 'motion.idle', mood_posture: 'neutral' }),
      'avatar_command'
    );
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(env.errors.some((e) => e.includes('ack failed'))).toBe(true);

    env.transport.failAck = null;
    env.transport.emit(
      {
        v: 1,
        seq: 2,
        ts_ms: 4200,
        type: 'avatar_error',
        call_id: 'call-err',
        payload: { code: 'bus_overflow', message: 'overflow' }
      },
      'avatar_error'
    );
    expect(env.wire.cursor).toBe(2);
    expect(env.transport.acks.at(-1)).toMatchObject({
      seq: 2,
      call_id: 'call-err',
      status: 'ignored',
      reason: 'unsupported_kind'
    });
  });
});


describe('capabilities shape validation', () => {
  it('accepts the golden capabilities and rejects incomplete payloads', () => {
    expect(isCapabilitiesShape(CAPABILITIES)).toBe(true);
    expect(isCapabilitiesShape(null)).toBe(false);
    expect(isCapabilitiesShape({ ...CAPABILITIES, limits: {} })).toBe(false);
    expect(
      isCapabilitiesShape({
        ...CAPABILITIES,
        expressions: { ...CAPABILITIES.expressions, cooldown_ms: {} }
      })
    ).toBe(false);
    expect(
      isCapabilitiesShape({
        ...CAPABILITIES,
        look_at: { ...CAPABILITIES.look_at, target_degrees: {} }
      })
    ).toBe(false);
    expect(isCapabilitiesShape({ ...CAPABILITIES, gestures: { ...CAPABILITIES.gestures, clips: 7 } })).toBe(false);
  });
});
