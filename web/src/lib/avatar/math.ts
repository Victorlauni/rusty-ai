// Small shared numeric helpers for the pure avatar motion domain.

export const DEG = Math.PI / 180;
export const MAX_FRAME_DT = 0.1;

export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function finiteOr(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

/** Clamp frame delta to [0, 0.1] seconds; invalid/negative deltas become 0. */
export function sanitizeDt(dtSec: unknown): number {
  if (typeof dtSec !== 'number' || !Number.isFinite(dtSec) || dtSec <= 0) return 0;
  return Math.min(dtSec, MAX_FRAME_DT);
}

export function sanitizeNow(nowMs: unknown, fallback: number): number {
  const n = finiteOr(nowMs, fallback);
  return Number.isFinite(n) && n >= 0 ? n : fallback;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  if (edge1 <= edge0) return x >= edge1 ? 1 : 0;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}
