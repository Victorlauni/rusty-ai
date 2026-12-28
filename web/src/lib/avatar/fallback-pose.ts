// Pure pose derivation for the 2D SVG fallback stage from arbiter + procedural state.
import type { ArbiterSnapshot } from './arbiter';
import type { Emotion, MoodPosture, Viseme } from './catalog';
import type { LipSyncSample } from './lip-sync';
import { clamp, smoothstep } from './math';
import type { ProceduralPose } from './procedural';

interface EmotionFeatures {
  smile: number;
  browTilt: number;
  browUp: number;
  eyeScale: number;
  mouthOpen: number;
  blush: number;
  gazeDown: number;
}

const EMOTION_FEATURES: Record<Emotion, EmotionFeatures> = {
  neutral: { smile: 0, browTilt: 0, browUp: 0, eyeScale: 1, mouthOpen: 0, blush: 0, gazeDown: 0 },
  happy: { smile: 0.85, browTilt: -0.08, browUp: 0.18, eyeScale: 0.9, mouthOpen: 0.1, blush: 0.65, gazeDown: 0 },
  angry: { smile: -0.65, browTilt: 0.9, browUp: -0.15, eyeScale: 0.84, mouthOpen: 0.1, blush: 0, gazeDown: 0 },
  sad: { smile: -0.55, browTilt: -0.7, browUp: 0.1, eyeScale: 0.78, mouthOpen: 0.04, blush: 0, gazeDown: 0.6 },
  relaxed: { smile: 0.25, browTilt: -0.05, browUp: 0.05, eyeScale: 0.55, mouthOpen: 0.02, blush: 0.15, gazeDown: 0 },
  surprised: { smile: 0, browTilt: 0, browUp: 0.95, eyeScale: 1.18, mouthOpen: 0.55, blush: 0, gazeDown: 0 }
};

interface PostureFeatures {
  headTiltDeg: number;
  headDY: number;
  eyeBias: number;
  smile: number;
  browUp: number;
}

const POSTURE_FEATURES: Record<MoodPosture, PostureFeatures> = {
  neutral: { headTiltDeg: 0, headDY: 0, eyeBias: 0, smile: 0, browUp: 0 },
  relaxed: { headTiltDeg: 2, headDY: 2, eyeBias: -0.12, smile: 0.12, browUp: 0 },
  attentive: { headTiltDeg: 0, headDY: -1, eyeBias: 0.05, smile: 0, browUp: 0.04 },
  curious: { headTiltDeg: -6, headDY: -1, eyeBias: 0.06, smile: 0.04, browUp: 0.1 },
  tired: { headTiltDeg: 4, headDY: 4, eyeBias: -0.28, smile: -0.05, browUp: -0.04 },
  playful: { headTiltDeg: 5, headDY: -1, eyeBias: 0.03, smile: 0.15, browUp: 0.08 }
};

const VISEME_MOUTH_SHAPE: Record<Viseme, { open: number; width: number }> = {
  aa: { open: 0.85, width: 1.0 },
  ih: { open: 0.32, width: 1.22 },
  ou: { open: 0.55, width: 0.62 },
  ee: { open: 0.28, width: 1.35 },
  oh: { open: 0.68, width: 0.72 }
};

export interface FallbackPose {
  headX: number;
  headY: number;
  headTiltDeg: number;
  eyeX: number;
  eyeY: number;
  eyeOpen: number;
  browTilt: number;
  browUp: number;
  smile: number;
  mouthOpen: number;
  mouthWidthFactor: number;
  blush: number;
  torsoY: number;
  armLeftRaise: number;
  armRightRaise: number;
  gestureEnv: number;
}

export const INITIAL_FALLBACK_POSE: FallbackPose = {
  headX: 0,
  headY: 0,
  headTiltDeg: 0,
  eyeX: 0,
  eyeY: 0,
  eyeOpen: 1,
  browTilt: 0,
  browUp: 0,
  smile: 0,
  mouthOpen: 0,
  mouthWidthFactor: 1,
  blush: 0,
  torsoY: 0,
  armLeftRaise: 0,
  armRightRaise: 0,
  gestureEnv: 0
};

export function computeFallbackPose(
  snapshot: ArbiterSnapshot,
  procedural: ProceduralPose,
  lip?: LipSyncSample
): FallbackPose {
  const weights = snapshot.emotion.weights;
  let smile = 0;
  let browTilt = 0;
  let browUp = 0;
  let eyeScale = 1;
  let mouthOpen = 0;
  let blush = 0;
  let gazeDown = 0;

  for (const emotion of Object.keys(weights) as Emotion[]) {
    const weight = weights[emotion] ?? 0;
    if (emotion === 'neutral' || weight <= 0.0005) continue;
    const f = EMOTION_FEATURES[emotion];
    smile += f.smile * weight;
    browTilt += f.browTilt * weight;
    browUp += f.browUp * weight;
    eyeScale += (f.eyeScale - 1) * weight;
    mouthOpen += f.mouthOpen * weight;
    blush += f.blush * weight;
    gazeDown += f.gazeDown * weight;
  }

  const posture = POSTURE_FEATURES[snapshot.idle.posture] ?? POSTURE_FEATURES.neutral;
  smile = clamp(smile + posture.smile, -1.1, 1.1);
  browUp = clamp(browUp + posture.browUp, -0.4, 1.2);
  browTilt = clamp(browTilt, -1.1, 1.1);
  eyeScale = clamp(eyeScale + posture.eyeBias, 0.12, 1.25);
  mouthOpen = clamp(mouthOpen, 0, 1);
  blush = clamp(blush, 0, 1);

  let headNod = 0;
  let headShake = 0;
  let headTiltAdd = 0;
  let headYAdd = 0;
  let armLeftRaise = 0;
  let armRightRaise = 0;
  let torsoYAdd = 0;
  let gestureEnv = 0;

  const gesture = snapshot.gesture;
  if (gesture) {
    const p = clamp(gesture.progress, 0, 1);
    const env = smoothstep(0, 0.16, p) * (1 - smoothstep(0.84, 1, p));
    gestureEnv = env;
    const variantSign = gesture.variant % 2 === 0 ? 1 : -1;
    switch (gesture.name) {
      case 'nod':
        headNod = Math.sin(p * Math.PI * 4) * 7 * env;
        break;
      case 'shake_head':
        headShake = Math.sin(p * Math.PI * 4) * 11 * env;
        break;
      case 'wave':
        armRightRaise = (120 + Math.sin(p * Math.PI * 6) * 14) * env;
        headTiltAdd = 3 * env * variantSign;
        smile += 0.08 * env;
        break;
      case 'shrug':
        armLeftRaise = 36 * env;
        armRightRaise = 36 * env;
        torsoYAdd = -4 * env;
        browUp += 0.2 * env;
        break;
      case 'think':
        armRightRaise = 52 * env;
        headTiltAdd = 7 * env;
        headYAdd = 1.5 * env;
        browUp += 0.05 * env;
        break;
      case 'present':
        armRightRaise = 82 * env;
        headTiltAdd = -2 * env;
        headShake = 4 * env;
        break;
      case 'thumbs_up':
        armRightRaise = 95 * env;
        smile += 0.1 * env;
        browUp += 0.06 * env;
        break;
      case 'celebrate':
        armLeftRaise = 135 * env;
        armRightRaise = 135 * env;
        torsoYAdd = -6 * Math.abs(Math.sin(p * Math.PI * 3)) * env;
        headYAdd = -2 * env;
        smile += 0.12 * env;
        browUp += 0.15 * env;
        break;
    }
  }

  let mouthWidthFactor = 1;
  if (lip) {
    let bestViseme: Viseme | null = null;
    let bestWeight = 0;
    for (const viseme of Object.keys(lip.weights) as Viseme[]) {
      const raw = lip.weights[viseme] ?? 0;
      const weight = clamp(Number.isFinite(raw) ? raw : 0, 0, 1);
      if (weight > bestWeight) {
        bestWeight = weight;
        bestViseme = viseme;
      }
    }
    if (bestViseme && bestWeight > 0.001) {
      const shape = VISEME_MOUTH_SHAPE[bestViseme];
      mouthOpen = Math.max(mouthOpen, shape.open * bestWeight);
      const blend = clamp(bestWeight / 0.6, 0, 1);
      mouthWidthFactor = 1 + (shape.width - 1) * blend;
    }
  }

  const look = snapshot.lookAt;
  const eyeX = clamp(look.eyeYaw / 28, -1, 1) * 4.5;
  const eyeY = -(clamp(look.eyePitch, -20, 20) / 18) * 3.6 + gazeDown * 3;
  const headX = clamp(look.headYaw, -35, 35) * 0.12 + headShake;
  const headY =
    -clamp(look.headPitch, -20, 20) * 0.1 +
    posture.headDY +
    procedural.breath * 1.2 +
    headNod +
    headYAdd;
  const headTiltDeg =
    posture.headTiltDeg + procedural.swayRollDeg * 0.7 + headTiltAdd;
  const eyeOpen = clamp(eyeScale * procedural.blinkOpen, 0.06, 1.25);

  return {
    headX: finitePose(headX),
    headY: finitePose(headY),
    headTiltDeg: finitePose(headTiltDeg),
    eyeX: finitePose(eyeX),
    eyeY: finitePose(eyeY),
    eyeOpen: finitePose(eyeOpen),
    browTilt: finitePose(clamp(browTilt, -1.1, 1.1)),
    browUp: finitePose(clamp(browUp, -0.4, 1.2)),
    smile: finitePose(clamp(smile, -1.1, 1.1)),
    mouthOpen: finitePose(clamp(mouthOpen, 0, 1)),
    mouthWidthFactor: finitePose(clamp(mouthWidthFactor, 0.6, 1.4)),
    blush: finitePose(clamp(blush, 0, 1)),
    torsoY: finitePose(procedural.breath * 1.0 + torsoYAdd),
    armLeftRaise: finitePose(clamp(armLeftRaise, 0, 140)),
    armRightRaise: finitePose(clamp(armRightRaise, 0, 140)),
    gestureEnv: finitePose(clamp(gestureEnv, 0, 1))
  };
}

function finitePose(n: number): number {
  return Number.isFinite(n) ? Math.round(n * 1000) / 1000 : 0;
}
