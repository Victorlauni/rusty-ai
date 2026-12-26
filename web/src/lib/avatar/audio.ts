// Audio gate for avatar speech (spec §5.2/§8.3, AC6).
// Guarantees zero AudioContext activity until an explicit user gesture unlocks it, and exposes
// a local-TTS adapter slot for later (no TTS engines/network calls are implemented here).
import type { AvatarAckAudio } from './wire';
import type { SpeechTimelineEntry } from './lip-sync';

export type AudioGateStatus = 'locked' | 'ready' | 'unavailable';

/** Minimal subset of AudioContext needed by the gate/adapter slot (testable in Node). */
export interface AudioContextLike {
  readonly state?: string;
  resume?: () => Promise<void> | void;
  close?: () => Promise<void> | void;
}

export interface SpeechAudioRequest {
  utteranceId: string;
  text?: string;
  estimatedMs: number;
  visemes?: readonly SpeechTimelineEntry[];
}

/** Future local-TTS adapter slot (S3 intentionally ships no TTS engine). */
export interface AudioAdapter {
  readonly available: boolean;
  play(request: SpeechAudioRequest, context: AudioContextLike): void;
  stop(): void;
}

export interface AvatarAudioOptions {
  /** Called ONLY from `unlockFromUserGesture()` (never at construction/speak time). */
  createContext?: () => AudioContextLike | null;
  adapter?: AudioAdapter | null;
  /** Optional status callback (e.g. async resume rejection flips ready -> unavailable). */
  onStatusChange?: (status: AudioGateStatus) => void;
}

function defaultCreateContext(): AudioContextLike | null {
  if (typeof window === 'undefined') return null;
  const Ctor =
    window.AudioContext ??
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!Ctor) return null;
  return new Ctor();
}

export class AvatarAudio {
  private readonly createContext: () => AudioContextLike | null;
  private readonly onStatusChange?: (status: AudioGateStatus) => void;
  private adapter: AudioAdapter | null;
  private context: AudioContextLike | null = null;
  private status: AudioGateStatus = 'locked';
  private unlocked = false;
  private gestureAttempted = false;

  constructor(options: AvatarAudioOptions = {}) {
    this.createContext = options.createContext ?? defaultCreateContext;
    this.onStatusChange = options.onStatusChange;
    this.adapter = options.adapter ?? null;
  }

  private setStatus(status: AudioGateStatus): AudioGateStatus {
    if (this.status !== status) {
      this.status = status;
      this.onStatusChange?.(status);
    }
    return this.status;
  }

  private closeContextSafely(ctx: AudioContextLike | null): void {
    if (!ctx) return;
    try {
      const result = ctx.close?.();
      if (result && typeof (result as Promise<void>).catch === 'function') {
        (result as Promise<void>).catch(() => {
          /* ignore async close rejection */
        });
      }
    } catch {
      /* ignore close errors */
    }
  }

  get gateStatus(): AudioGateStatus {
    return this.status;
  }

  get isUnlocked(): boolean {
    return this.unlocked;
  }

  get audioContext(): AudioContextLike | null {
    return this.context;
  }

  setAdapter(adapter: AudioAdapter | null): void {
    if (this.adapter && this.adapter !== adapter) {
      try {
        this.adapter.stop();
      } catch {
        /* ignore adapter stop errors */
      }
    }
    this.adapter = adapter;
  }

  /**
   * Must be called synchronously from a user gesture handler (click/keydown). Creates and
   * resumes the AudioContext at most once; never touches Web Audio before this call.
   */
  unlockFromUserGesture(): AudioGateStatus {
    this.gestureAttempted = true;
    if (this.unlocked) return this.status;
    let ctx: AudioContextLike | null = null;
    try {
      ctx = this.createContext();
    } catch {
      ctx = null;
    }
    if (!ctx) {
      this.context = null;
      this.unlocked = false;
      this.setStatus('unavailable');
      return this.status;
    }
    try {
      const resumed = ctx.resume?.();
      if (resumed && typeof (resumed as Promise<void>).then === 'function') {
        (resumed as Promise<void>).catch(() => {
          if (this.context === ctx) {
            this.context = null;
            this.unlocked = false;
            this.closeContextSafely(ctx);
            this.setStatus('unavailable');
          }
        });
      }
    } catch {
      this.closeContextSafely(ctx);
      this.context = null;
      this.unlocked = false;
      this.setStatus('unavailable');
      return this.status;
    }
    this.context = ctx;
    this.unlocked = true;
    this.setStatus('ready');
    return this.status;
  }

  /**
   * Play a speech utterance through the optional local-TTS adapter and report the ack audio
   * mode: muted before gesture, `unavailable` when no adapter/context exists, else `playing`.
   */
  playSpeech(request: SpeechAudioRequest): AvatarAckAudio {
    if (!this.gestureAttempted) return 'muted_until_user_gesture';
    if (!this.unlocked) return 'unavailable';
    if (!this.context || !this.adapter || !this.adapter.available) return 'unavailable';
    try {
      this.adapter.play(request, this.context);
      return 'playing';
    } catch {
      return 'unavailable';
    }
  }

  stopSpeech(): void {
    if (!this.adapter) return;
    try {
      this.adapter.stop();
    } catch {
      /* adapter stop is best effort */
    }
  }

  close(): void {
    this.stopSpeech();
    this.closeContextSafely(this.context);
    this.context = null;
    this.unlocked = false;
    this.gestureAttempted = false;
    this.setStatus('locked');
  }
}

