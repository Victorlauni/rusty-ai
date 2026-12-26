import { describe, expect, it } from 'vitest';
import { VISEMES } from './catalog';
import { NULL_LIP_SYNC, zeroVisemeWeights } from './lip-sync';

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
});
