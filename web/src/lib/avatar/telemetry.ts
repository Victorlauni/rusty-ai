import type { ArbiterSnapshot } from './arbiter';
import type { FallbackPose } from './fallback-pose';

export type StageMode = 'initializing' | 'vrm' | 'svg-2d';

export interface AvatarTelemetry {
  mode: StageMode;
  /** Non-blocking status banner when the 3D stage falls back or degrades. */
  banner: string | null;
  fps: number;
  arbiter: ArbiterSnapshot;
  pose: FallbackPose;
}
