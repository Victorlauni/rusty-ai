// Local-only /avatar/ asset policy (spec §8.2, AC7): rejects remote URLs, traversal,
// data:/blob:/file: schemes, query/fragment/control characters and non-VRM extensions.
export const ALLOWED_ASSET_PREFIX = '/avatar/';
export const MAX_ASSET_PATH_BYTES = 512;

export type AvatarAssetKind = 'vrm' | 'vrma';

export type AssetPolicyResult =
  | { ok: true; path: string; kind: AvatarAssetKind }
  | { ok: false; code: string; message: string };

const SEGMENT_PATTERN = /^[A-Za-z0-9._-]+$/;

function fail(code: string, message: string): AssetPolicyResult {
  return { ok: false, code, message };
}

export function validateAvatarAsset(path: unknown, expected?: AvatarAssetKind): AssetPolicyResult {
  if (typeof path !== 'string') return fail('invalid_type', 'asset path must be a string');
  if (path.length === 0 || path.length > MAX_ASSET_PATH_BYTES) {
    return fail('invalid_length', 'asset path is empty or too long');
  }
  if (path !== path.trim()) return fail('invalid_characters', 'asset path must not have whitespace');
  if (/[\u0000-\u001f\u007f]/.test(path)) {
    return fail('invalid_characters', 'asset path must not contain control characters');
  }
  if (path.includes('\\')) return fail('invalid_characters', 'asset path must not contain backslashes');
  if (/[?#%]/.test(path)) {
    return fail('invalid_characters', 'asset path must not contain query, fragment or escapes');
  }
  if (path.includes('//')) return fail('invalid_characters', 'asset path must not contain empty segments');
  if (!path.startsWith(ALLOWED_ASSET_PREFIX)) {
    return fail('not_local_avatar', 'asset path must start with /avatar/');
  }
  const rest = path.slice(ALLOWED_ASSET_PREFIX.length);
  if (!rest) return fail('invalid_path', 'asset path is missing a filename');
  const segments = rest.split('/');
  for (const segment of segments) {
    if (!segment || segment === '.' || segment.includes('..')) {
      return fail('traversal', 'asset path must not contain traversal segments');
    }
    if (!SEGMENT_PATTERN.test(segment)) {
      return fail('invalid_characters', 'asset path contains unsupported characters');
    }
  }
  const filename = segments[segments.length - 1]!;
  const lower = filename.toLowerCase();
  let kind: AvatarAssetKind | null = null;
  if (lower.endsWith('.vrma')) kind = 'vrma';
  else if (lower.endsWith('.vrm')) kind = 'vrm';
  if (!kind) return fail('unsupported_extension', 'asset must be a .vrm or .vrma file');
  if (expected && kind !== expected) {
    return fail('kind_mismatch', `asset must be a .${expected} file`);
  }
  return { ok: true, path, kind };
}

export function isAllowedAvatarAsset(path: unknown, expected?: AvatarAssetKind): boolean {
  return validateAvatarAsset(path, expected).ok;
}

/** Only returns a path when it passes the local-only policy; otherwise null. */
export function resolveAvatarAssetUrl(path: unknown, expected?: AvatarAssetKind): string | null {
  const result = validateAvatarAsset(path, expected);
  return result.ok ? result.path : null;
}
