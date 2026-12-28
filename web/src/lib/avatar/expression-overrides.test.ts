import { describe, expect, it } from 'vitest';
import { CAPABILITIES } from './catalog';
import { overrideBlinkForFlag } from './expression-overrides';

describe('VRM expression override flag mapping', () => {
  it('maps catalog block_blink and block_* flags to block', () => {
    expect(overrideBlinkForFlag('none')).toBe('none');
    expect(overrideBlinkForFlag('block')).toBe('block');
    expect(overrideBlinkForFlag('block_blink')).toBe('block');
    expect(overrideBlinkForFlag('block_mouth')).toBe('block');
    expect(overrideBlinkForFlag('blend')).toBe('blend');
    expect(overrideBlinkForFlag(' BLOCK_BLINK ')).toBe('block');
    expect(overrideBlinkForFlag('')).toBe('none');
    expect(overrideBlinkForFlag(null)).toBe('none');
    expect(overrideBlinkForFlag(42)).toBe('none');
  });

  it('maps the golden catalog override flags as expected', () => {
    expect(overrideBlinkForFlag(CAPABILITIES.expressions.override_flags.surprised)).toBe('block');
    expect(overrideBlinkForFlag(CAPABILITIES.expressions.override_flags.happy)).toBe('none');
    expect(overrideBlinkForFlag(CAPABILITIES.expressions.override_flags.angry)).toBe('none');
    expect(overrideBlinkForFlag(CAPABILITIES.expressions.override_flags.sad)).toBe('none');
    expect(overrideBlinkForFlag(CAPABILITIES.expressions.override_flags.relaxed)).toBe('none');
  });
});
