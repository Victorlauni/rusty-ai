// Mapping from capabilities override flags to VRM 1.0 expression override types.
export type VrmOverrideType = 'none' | 'block' | 'blend';

/**
 * `override_blink` catalog values include `"block_blink"` (and may use `block_*`), which must
 * map to VRM `block`; plain `"block"`/`"blend"`/`"none"` are accepted too.
 */
export function overrideBlinkForFlag(flag: unknown): VrmOverrideType {
  if (typeof flag !== 'string') return 'none';
  const normalized = flag.trim().toLowerCase();
  if (normalized === 'blend') return 'blend';
  if (normalized === 'block' || normalized.startsWith('block_')) return 'block';
  return 'none';
}
