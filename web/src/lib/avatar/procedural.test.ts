import { describe, expect, it } from 'vitest';
import { ProceduralLife } from './procedural';

function simulate(seed: number, durationMs: number, dtMs = 20): {
  life: ProceduralLife;
  poses: Array<{ nowMs: number; blinkOpen: number; breath: number; swayYawDeg: number }>;
} {
  const life = new ProceduralLife({ seed });
  const poses = [];
  const dt = dtMs / 1000;
  for (let now = 0; now <= durationMs; now += dtMs) {
    const pose = life.step(dt, now);
    poses.push({
      nowMs: now,
      blinkOpen: pose.blinkOpen,
      breath: pose.breath,
      swayYawDeg: pose.swayYawDeg
    });
  }
  return { life, poses };
}

describe('procedural life (AC5)', () => {
  it('ac5_seeded_blinks_and_breathing', () => {
    const durationMs = 600_000;
    const a = simulate(424242, durationMs);
    const b = simulate(424242, durationMs);
    const c = simulate(999, durationMs);

    // Deterministic for the same seed, different for another seed.
    expect(a.life.blinkStarts).toEqual(b.life.blinkStarts);
    expect(a.poses[1000]).toEqual(b.poses[1000]);
    expect(a.life.blinkStarts.length).toBeGreaterThan(0);
    expect(c.life.blinkStarts).not.toEqual(a.life.blinkStarts);

    // Rolling 60 s budget: every window has 8..20 blink starts.
    const starts = a.life.blinkStarts;
    let minCount = Number.POSITIVE_INFINITY;
    let maxCount = 0;
    for (let windowStart = 0; windowStart + 60_000 <= durationMs; windowStart += 500) {
      const count = starts.filter((t) => t >= windowStart && t < windowStart + 60_000).length;
      minCount = Math.min(minCount, count);
      maxCount = Math.max(maxCount, count);
      expect(count, `window @${windowStart}ms`).toBeGreaterThanOrEqual(8);
      expect(count, `window @${windowStart}ms`).toBeLessThanOrEqual(20);
    }
    expect(minCount).toBeGreaterThanOrEqual(8);
    expect(maxCount).toBeLessThanOrEqual(20);

    // Blinks close and reopen smoothly; breathing/sway are bounded and non-constant.
    const blinkOpens = a.poses.map((p) => p.blinkOpen);
    expect(Math.min(...blinkOpens)).toBeLessThan(0.25);
    expect(Math.max(...blinkOpens)).toBeCloseTo(1, 5);
    const breaths = a.poses.map((p) => p.breath);
    expect(Math.min(...breaths)).toBeLessThan(-0.9);
    expect(Math.max(...breaths)).toBeGreaterThan(0.9);
    const sway = a.poses.map((p) => p.swayYawDeg);
    // Asymmetric two-frequency sway: non-zero range and bounded amplitude.
    expect(Math.max(...sway) - Math.min(...sway)).toBeGreaterThan(0.5);
    expect(Math.max(...sway.map(Math.abs))).toBeLessThan(2.5);

    for (const pose of a.poses.slice(0, 200)) {
      expect(Number.isFinite(pose.blinkOpen)).toBe(true);
      expect(Number.isFinite(pose.breath)).toBe(true);
      expect(Number.isFinite(pose.swayYawDeg)).toBe(true);
      expect(pose.blinkOpen).toBeGreaterThanOrEqual(0);
      expect(pose.blinkOpen).toBeLessThanOrEqual(1);
    }

    // Bad dt/now values are safe.
    const bad = new ProceduralLife({ seed: 7 });
    for (const dt of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, 5]) {
      const pose = bad.step(dt, 1000);
      expect(Number.isFinite(pose.blinkOpen)).toBe(true);
      expect(Number.isFinite(pose.breath)).toBe(true);
      expect(Number.isFinite(pose.swayYawDeg)).toBe(true);
      expect(Number.isFinite(pose.swayRollDeg)).toBe(true);
    }
    const poseNaN = bad.step(0.02, Number.NaN);
    expect(Number.isFinite(poseNaN.breath)).toBe(true);

    // Blink blocking (e.g. surprised overrideBlink) suppresses new blinks.
    const blocked = new ProceduralLife({ seed: 11 });
    let blockedStarts = 0;
    for (let now = 0; now < 30_000; now += 20) {
      const before = blocked.blinkStarts.length;
      blocked.step(0.02, now, { blinkBlocked: true });
      blockedStarts += blocked.blinkStarts.length - before;
    }
    expect(blockedStarts).toBe(0);
  });
});
