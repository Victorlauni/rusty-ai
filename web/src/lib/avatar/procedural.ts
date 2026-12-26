// Seeded stochastic procedural life: blinks with a bounded 8-20/min rolling budget, breathing
// and asymmetric micro-sway (spec §7.2, AC5).
import { CAPABILITIES, type Capabilities } from './catalog';
import { clamp, finiteOr, sanitizeDt, sanitizeNow } from './math';

const BLINK_WINDOW_MS = 60_000;
const BLINK_MIN_INTERVAL_MS = 3200;
const BLINK_MAX_INTERVAL_MS = 7200;
const NUMERATOR_EPSILON = 1e-9;

/** Small deterministic PRNG (mulberry32). */
export function createSeededRng(seed: number): () => number {
  let state = (seed >>> 0) || 0x9e3779b9;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface ProceduralOptions {
  seed?: number;
  capabilities?: Capabilities;
}

export interface ProceduralPose {
  blinkOpen: number;
  blinkActive: boolean;
  blinkCount: number;
  breath: number;
  swayYawDeg: number;
  swayRollDeg: number;
}

export interface ProceduralStepOptions {
  blinkBlocked?: boolean;
}

export class ProceduralLife {
  readonly seed: number;
  private readonly caps: Capabilities;
  private readonly rng: () => number;
  private readonly phaseA: number;
  private readonly phaseB: number;
  private simTimeSec = 0;
  private lastNowMs = 0;
  private initialized = false;
  private nextBlinkAtMs = 0;
  private blinkActive = false;
  private blinkStartMs = 0;
  private blinkDurationMs = 140;
  private blinkPendingDouble = false;
  private blinkCount = 0;
  private readonly starts: number[] = [];

  constructor(options: ProceduralOptions = {}) {
    this.seed = options.seed ?? 0xa11ce;
    this.caps = options.capabilities ?? CAPABILITIES;
    this.rng = createSeededRng(this.seed);
    this.phaseA = this.rng() * Math.PI * 2;
    this.phaseB = this.rng() * Math.PI * 2;
  }

  /** All recorded blink start timestamps (ms); used by tests to verify rolling budgets. */
  get blinkStarts(): readonly number[] {
    return this.starts;
  }

  step(dtSec: number, nowMs: number, options: ProceduralStepOptions = {}): ProceduralPose {
    const dt = sanitizeDt(dtSec);
    this.simTimeSec += dt;
    let now = sanitizeNow(nowMs, this.lastNowMs);
    if (now < this.lastNowMs) now = this.lastNowMs;
    this.lastNowMs = now;

    if (!this.initialized) {
      this.initialized = true;
      this.nextBlinkAtMs = now + 1800 + this.rng() * 2200; // <= 4s, keeps first window >= 8/min
    }

    // Keep memory bounded without ever discarding starts that matter for the 60s budget.
    if (this.starts.length > 512) {
      const cutoff = now - BLINK_WINDOW_MS * 2;
      while (this.starts.length > 32 && this.starts[0]! < cutoff) this.starts.shift();
    }

    let blinkOpen = 1;
    if (this.blinkActive) {
      const p = clamp((now - this.blinkStartMs) / this.blinkDurationMs, 0, 1);
      blinkOpen = 1 - Math.pow(Math.sin(Math.PI * p), 0.65);
      if (p >= 1) {
        this.blinkActive = false;
        blinkOpen = 1;
        if (this.blinkPendingDouble) {
          this.blinkPendingDouble = false;
          if (this.canStartBlink(now)) {
            this.startBlink(now, true);
          }
        }
      }
    } else if (!options.blinkBlocked && now >= this.nextBlinkAtMs) {
      if (this.canStartBlink(now)) {
        this.startBlink(now, false);
        const p = 0; // freshly opened blink: open progress starts from 1
        blinkOpen = 1 - Math.pow(Math.sin(Math.PI * p), 0.65);
      } else {
        const recent = this.recentStarts(now);
        if (recent.length >= 20) {
          this.nextBlinkAtMs = Math.max(this.nextBlinkAtMs, recent[0]! + BLINK_WINDOW_MS + 1);
        }
      }
    }

    const breath = Math.sin(2 * Math.PI * this.caps.idle.breath_hz * this.simTimeSec);
    const swayYawDeg =
      Math.sin(2 * Math.PI * 0.083 * this.simTimeSec + this.phaseA) * 0.9 +
      Math.sin(2 * Math.PI * 0.117 * this.simTimeSec + this.phaseB) * 0.45;
    const swayRollDeg =
      Math.sin(2 * Math.PI * 0.071 * this.simTimeSec + this.phaseB) * 0.55 +
      Math.sin(2 * Math.PI * 0.101 * this.simTimeSec + this.phaseA) * 0.25;

    return {
      blinkOpen: finiteOr(blinkOpen, 1),
      blinkActive: this.blinkActive,
      blinkCount: this.blinkCount,
      breath: finiteOr(breath, 0),
      swayYawDeg: finiteOr(swayYawDeg, 0),
      swayRollDeg: finiteOr(swayRollDeg, 0)
    };
  }

  private recentStarts(now: number): number[] {
    return this.starts.filter((t) => now - t < BLINK_WINDOW_MS - NUMERATOR_EPSILON);
  }

  private canStartBlink(now: number): boolean {
    return this.recentStarts(now).length < 20;
  }

  private startBlink(now: number, isDouble: boolean): void {
    this.blinkActive = true;
    this.blinkStartMs = now;
    this.blinkDurationMs = isDouble ? 120 : 120 + this.rng() * 40;
    this.blinkPendingDouble = isDouble ? false : this.rng() < 0.08;
    this.blinkCount += 1;
    this.starts.push(now);
    if (!isDouble) {
      const span = BLINK_MAX_INTERVAL_MS - BLINK_MIN_INTERVAL_MS;
      this.nextBlinkAtMs = now + BLINK_MIN_INTERVAL_MS + this.rng() * span;
    }
  }
}
