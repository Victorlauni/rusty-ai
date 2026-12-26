/** Small, dependency-free formatting helpers. */

export function fmtTime(ms: number | null | undefined): string {
  if (!ms) return '-';
  const d = new Date(ms);
  return d.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit'
  });
}

export function fmtAgo(ms: number | null | undefined, now: number = Date.now()): string {
  if (!ms) return 'never';
  const diff = Math.max(0, now - ms);
  const s = Math.floor(diff / 1000);
  if (s < 45) return 'just now';
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h}h ago`;
  return `${Math.floor(h / 24)}d ago`;
}

export function fmtMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return '-';
  if (ms < 1000) return `${ms} ms`;
  return `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`;
}

export function fmtNum(n: number | null | undefined): string {
  return n === null || n === undefined ? '-' : n.toLocaleString();
}

export function fmtScore(score: number): string {
  return score.toFixed(3).replace(/\.?0+$/, '');
}

/** Map the free-text `energy` field of mind-state.json onto a 0-100 level for the energy bar. */
export function energyLevel(energy: string | null | undefined): number {
  const e = (energy ?? '').toLowerCase();
  if (!e) return 50;
  const num = /(\d{1,3})\s*%?/.exec(e);
  if (num && Number(num[1]) <= 100 && /^\s*\d/.test(e)) return Number(num[1]);
  if (/(exhaust|drain|deplet|sleep)/.test(e)) return 8;
  if (/(low|tired|sleepy|sluggish|weary|fatigue)/.test(e)) return 25;
  if (/(calm|mellow|relax|quiet|gentle|cozy)/.test(e)) return 42;
  if (/(steady|balanced|normal|even|okay|ok|neutral)/.test(e)) return 58;
  if (/(warm|focus|engaged|bright|lively|good)/.test(e)) return 72;
  if (/(high|energ|excit|buzz|wired|hyper|electric|manic|peak)/.test(e)) return 92;
  return 55;
}

export function titleCase(s: string): string {
  return s
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}