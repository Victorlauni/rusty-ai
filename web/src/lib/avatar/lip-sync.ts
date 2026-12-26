// Channel seam for S3 lipsync/audio. S2 intentionally ships no TTS/audio or viseme timeline:
// the controller samples this driver every frame and feeds weights into the expression manager.
import type { Viseme } from './catalog';
import { VISEMES } from './catalog';

export type VisemeWeights = Record<Viseme, number>;

export interface LipSyncSample {
  weights: VisemeWeights;
  mouthOverrideActive: boolean;
}

export interface LipSyncDriver {
  readonly active: boolean;
  sample(nowMs: number): LipSyncSample;
}

export function zeroVisemeWeights(): VisemeWeights {
  const weights = {} as VisemeWeights;
  for (const viseme of VISEMES) weights[viseme] = 0;
  return weights;
}

/** S2 no-op driver; S3 swaps in a timeline/audio implementation behind the same interface. */
export const NULL_LIP_SYNC: LipSyncDriver = {
  active: false,
  sample(): LipSyncSample {
    return { weights: zeroVisemeWeights(), mouthOverrideActive: false };
  }
};
