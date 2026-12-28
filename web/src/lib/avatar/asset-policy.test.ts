import { describe, expect, it } from 'vitest';
import { isAllowedAvatarAsset, resolveAvatarAssetUrl, validateAvatarAsset } from './asset-policy';

describe('avatar asset policy (AC7)', () => {
  it('ac7_only_local_avatar_assets_allowed', () => {
    expect(isAllowedAvatarAsset('/avatar/placeholder.vrm')).toBe(true);
    expect(isAllowedAvatarAsset('/avatar/placeholder.vrm', 'vrm')).toBe(true);
    expect(isAllowedAvatarAsset('/avatar/clips/wave_01.vrma')).toBe(true);
    expect(isAllowedAvatarAsset('/avatar/clips/wave_01.vrma', 'vrma')).toBe(true);
    expect(validateAvatarAsset('/avatar/A-B_c.01.vrm')).toMatchObject({
      ok: true,
      kind: 'vrm',
      path: '/avatar/A-B_c.01.vrm'
    });
    expect(resolveAvatarAssetUrl('/avatar/placeholder.vrm')).toBe('/avatar/placeholder.vrm');
    expect(resolveAvatarAssetUrl('/avatar/clips/wave.vrma', 'vrm')).toBeNull();
    expect(isAllowedAvatarAsset('/avatar/placeholder.vrm', 'vrma')).toBe(false);
  });

  it('ac7_remote_and_traversal_urls_rejected', () => {
    const rejected = [
      '',
      '   ',
      '/avatar/',
      'avatar/placeholder.vrm',
      'placeholder.vrm',
      '/assets/placeholder.vrm',
      '/etc/passwd.vrm',
      'https://example.com/x.vrm',
      'http://127.0.0.1:8082/avatar/x.vrm',
      '//example.com/x.vrm',
      'data:model/gltf-binary;base64,AAAA',
      'blob:http://127.0.0.1:8082/abc',
      'file:///etc/passwd',
      '/avatar/../secret.vrm',
      '/avatar/clips/../../secret.vrm',
      '/avatar/./placeholder.vrm',
      '/avatar/%2e%2e/secret.vrm',
      '/avatar/..%2fsecret.vrm',
      '/avatar//placeholder.vrm',
      '/avatar/placeholder.vrm?x=1',
      '/avatar/placeholder.vrm#frag',
      '/avatar/evil.txt',
      '/avatar/evil.vrm.js',
      '/avatar/placeholder.vrm ',
      '/avatar/place holder.vrm',
      '/avatar/placeholder\\x.vrm',
      '/avatar/place\u0000holder.vrm',
      42,
      null
    ];
    for (const path of rejected) {
      expect(isAllowedAvatarAsset(path as unknown), String(path)).toBe(false);
      expect(resolveAvatarAssetUrl(path as unknown), String(path)).toBeNull();
      const result = validateAvatarAsset(path as unknown);
      expect(result.ok, String(path)).toBe(false);
      if (!result.ok) expect(result.code.length).toBeGreaterThan(0);
    }
  });
});
