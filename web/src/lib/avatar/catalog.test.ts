import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { CAPABILITIES, EMOTIONS, GESTURES, LOOK_TARGETS, MOOD_POSTURES, VISEMES } from './catalog';

describe('capabilities catalog parity', () => {
  it('golden fixture matches the Rust avatar crate fixture byte-for-byte', () => {
    const webGolden = readFileSync(
      fileURLToPath(new URL('./catalog.golden.json', import.meta.url))
    );
    const rustFixture = readFileSync(
      fileURLToPath(new URL('../../../../crates/rusty-ai-avatar/tests/fixtures/capabilities.json', import.meta.url))
    );
    expect(webGolden.equals(rustFixture)).toBe(true);
  });

  it('typed capabilities mirror the golden payload', () => {
    const parsed = JSON.parse(
      readFileSync(fileURLToPath(new URL('./catalog.golden.json', import.meta.url)), 'utf8')
    ) as unknown;
    expect(CAPABILITIES).toEqual(parsed);
    expect(CAPABILITIES.catalog_version).toBe('2026-12-26.1');
    expect(EMOTIONS).toEqual(CAPABILITIES.expressions.emotions);
    expect(GESTURES).toEqual(CAPABILITIES.gestures.clips);
    expect(LOOK_TARGETS).toEqual(CAPABILITIES.look_at.targets);
    expect(MOOD_POSTURES).toEqual(CAPABILITIES.idle.mood_postures);
    expect(VISEMES).toEqual(CAPABILITIES.speak.visemes);
    expect(CAPABILITIES.expressions.default_intensity).toBe(0.7);
  });
});
