# Avatar Assets & Provenance

This directory holds local-only avatar assets served by `rusty-ai web` under the confined
`GET /avatar/*path` route (`.vrm` / `.vrma` only, 16 MiB cap, `model/gltf-binary`, no external
network fetches).

## `placeholder.vrm`

- **Path:** `web/public/avatar/placeholder.vrm` (copied to `web/dist/avatar/placeholder.vrm` by Vite)
- **Format:** glTF 2.0 / VRM 1.0 (`VRMC_vrm` `specVersion: "1.0"`, `VRMC_springBone`)
- **Size:** `2,959,312` bytes (`2.82 MiB`, under the `16 MiB` route cap)
- **SHA-256:** `00b92aab50afb9c7a4f776b24f39843763b173c612e9f2ee6cf61e053738b3f5`
- **Rig:** 54 standard VRM 1.0 humanoid bones (including `leftEye`, `rightEye`, `hips`, `spine`, `chest`, `upperChest`, `neck`, `head`, arms, legs, fingers)
- **Expressions (13 presets):** `neutral` (implied rest), `happy`, `angry`, `sad`, `relaxed`, `surprised`, `blink`, `blinkLeft`, `blinkRight`, `aa`, `ih`, `ou`, `ee`, `oh` — matching `crates/rusty-ai-avatar/src/catalog.rs`
- **Source generator:** [VRM Avatar Maker](https://avatars.somanyrooms.com/) by Flemming Funch (MIT-licensed browser generator; local checkout inspected under `/tmp/ff-vrm`, `office_woman` preset)
- **Embedded VRM 1.0 license metadata:**
  - `meta.licenseUrl`: `https://vrm.dev/licenses/1.0/` (required literal value by VRM 1.0 schema and `@pixiv/three-vrm`'s `VRMMetaLoaderPlugin`)
  - `meta.otherLicenseUrl`: `https://creativecommons.org/publicdomain/zero/1.0/`
  - `meta.avatarPermission`: `everyone`
  - `meta.commercialUsage`: `corporation`
  - `meta.creditNotation`: `unnecessary`
  - `meta.allowRedistribution`: `true`
  - `meta.modification`: `allowModificationRedistribution`
  - `meta.copyrightInformation`: `CC0 1.0 Universal (public domain). Assembled from CC0 MakeHuman community assets via VRM Avatar Maker (MIT).`
  - Note: the four VRM 1.0 usage-flag booleans (`allowExcessivelyViolentUsage`, `allowExcessivelySexualUsage`, `allowPoliticalOrReligiousUsage`, `allowAntisocialOrHateUsage`) remain `false` as emitted by the upstream VRM Avatar Maker defaults; the underlying assets themselves are CC0 1.0 Universal.
- **Post-processing:** Embedded textures were downscaled offline via headless Chromium `OffscreenCanvas` (body 1024 px JPEG q=0.82, hair/outfit/boots 512 px, eyes/teeth/tongue/brows 256 px, eyelashes kept 512 px PNG) to keep repository and load size under 3 MiB, and `VRMC_vrm.meta` was updated with the CC0 `otherLicenseUrl` and `copyrightInformation` above. No geometry, rig, morph targets, or spring bones were modified.

### Included Component Provenance (All CC0)

Every source item in the `office_woman` preset is a CC0 (public domain) MakeHuman community
asset verified by the upstream generator's `ASSETS.md` and `pipeline/make_credits.py`:

| Slot / ID | Author | License |
| --- | --- | --- |
| `low-poly` (base body + eyes) | MakeHuman team | CC0 |
| `eyelashes01` | MakeHuman team | CC0 |
| `teeth_front` | MakeHuman team | CC0 |
| `tongue01` | MakeHuman team | CC0 |
| `eyebrow006` | MakeHuman team | CC0 |
| `female_elegantsuit01` (blouse & skirt) | MakeHuman team | CC0 |
| `toigo_blunt_bob` (hair) | MRT | CC0 |
| `toigo_ankle_boots_female` (boots) | MRT | CC0 |
| Skin (`young_asian_female`) & eye (`brown`) | MakeHuman team | CC0 |

### License Text (CC0 1.0 Universal)

> Creative Commons Legal Code — CC0 1.0 Universal
>
> To the extent possible under law, the authors of these assets have waived all copyright and
> related or neighboring rights to the works under the CC0 1.0 Universal Public Domain Dedication
> (<https://creativecommons.org/publicdomain/zero/1.0/>). You can copy, modify, distribute, and
> perform the work, even for commercial purposes, all without asking permission.
>
> The VRM Avatar Maker generator code itself is licensed under the MIT License
> (Copyright (c) 2026 Flemming Funch).

## Gesture Clips (`.vrma`)

No `.vrma` binary files are committed in this slice. All 8 gesture families (`nod`,
`shake_head`, `wave`, `shrug`, `think`, `present`, `thumbs_up`, `celebrate`) with 2 variants
each matching `crates/rusty-ai-avatar/src/catalog.rs` are currently driven procedurally on
the VRM 1.0 normalized humanoid rig in `web/src/lib/avatar/three/avatar-controller.ts`.
`VRMAnimationLoaderPlugin` is already registered so CC0/original `.vrma` clips can be layered
through the `AnimationMixer` in a follow-up without changing the MCP contract or catalog.

## Excluded Candidates

Third-party VRM 0.x files encountered outside the repository during evaluation (e.g.
`skinnie1_5.vrm`, `skinnie4.vrm` under `/tmp/vrm-candidates`) were explicitly **rejected**
because they use VRM 0.x and declare `Redistribution_Prohibited`.
