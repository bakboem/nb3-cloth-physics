# nb3-cloth-physics

[English](./README.md) · [简体中文](./README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/Solver%20Code-MIT-blue.svg)](./LICENSE)
[![Demo Assets](https://img.shields.io/badge/Demo%20Assets-%C2%A9%20senk--io%20All%20Rights%20Reserved-orange.svg)](./ASSETS_LICENSE.md)
[![Three.js](https://img.shields.io/badge/Three.js-0.175+-black.svg)](https://threejs.org/)
[![Docker Ready](https://img.shields.io/badge/Local%20Demo-Docker%20Compose-2496ED.svg)](./docker-compose.yml)

**Lightweight 3D world-space Verlet cloth physics solver for Three.js** featuring **flush `BackSurfaceField` back-contour conforming**, **free-inertia spin-whip cloth dynamics**, **back-slung weapon mounting**, and a **3-layer NB3 character rig** (Verlet cloak + twin shoulder ribbons + 360° rotating back-halo).

---

## Demo Video

[![Animated cloth physics preview: character cape and back-slung weapon](./docs/media/cloth-physics-preview.gif)](./docs/media/cloth-physics-demo.mp4)

The animated preview plays directly in this README. [Watch or download the full 48-second video (MP4, 12 MB)](./docs/media/cloth-physics-demo.mp4).

## Core Highlights

- **Free-Inertia World-Space Verlet Physics (`VerletClothSheet`)**:
  - Structural, shear, and bending springs with progressive per-row `invMass` weighting so the collar stays locked while the lower cloak whips and billows freely with pure rotational inertia when spinning or turning.
  - Real-time wind field, wind angle, gravity, cloth stiffness, wind-gust impulse (`Space`), and spin-whip testing.
  - Combat LOD toggle (`8×10` lightweight grid vs `14×18` showcase grid).
- **Flush 3D Back-Contour Conforming (`BackSurfaceField`)**:
  - Samples the posed `SkinnedMesh` (or static `Mesh`) back contour directly into a `24×36` heightfield (`drapeZ`, `colliderZ`, `spineZ`, `rowHalfW`).
  - Preserves exact sampled back-surface depth on hit cells (avoiding inflated air gaps behind the shoulder blades) and dilates only empty boundary cells for gap-free silhouette collision.
  - Automatically conforms both the main cloak and twin shoulder ribbons to the hero's real shoulder blades and spine S-curve.
- **Back-Slung Hero Weapon Mounting**:
  - Mounts real hero weapons on `mixamorigSpine2` (Warrior thin-handle battleaxe `leg_axe_1.glb`; Elf longbow `leg_ranger_1.glb` with procedural rest bowstring) with a live **Back Weapon** toggle.
  - Excludes mounted weapon subtrees from `BackSurfaceField` sampling (`excludeNodes`) so the cloak always hugs the character's back underneath the weapon.
- **Universal FBX / GLB / GLTF Loading & Automatic Body-Proportion Fitting (`body-proportions.ts`)**:
  - Drop or import any `.fbx` (binary or ASCII, with embedded or companion external textures) or `.glb` / `.gltf` character — centimeter/millimeter/meter scales are auto-normalized, embedded walk/idle clips play in-place, and backwards (`-Z`) models auto-orient (plus a 1-click **Flip 180°** button).
  - Automatically measures body proportions across **Mixamo, UE4/UE5, Unity Humanoid, 3ds Max Biped, Blender Rigify, VRM, and unrigged static meshes** (immune to T-pose outstretched arms) to scale cloak width, cloak length, collar height, ribbon spread, back-halo size, and `BackSurfaceField` bounds to match realistic, stylized, chibi, or bulky body types.
- **Zero-CDN Offline Local Demo (Docker & Vite)**:
  - Bundles offline `public/draco/` and `public/basis/` WASM decoders for KTX2/Meshopt/Draco `.glb` and `FBXLoader` `.fbx` loading without external CDNs.

---

## Quick Start (Local Docker Demo — Recommended)

Launch the interactive 3D showcase locally in one command:

```bash
git clone https://github.com/bakboem/nb3-cloth-physics.git
cd nb3-cloth-physics
docker compose up --build
```

Open **http://localhost:8080/** in your browser.

Custom port or background mode:

```bash
PORT=8081 docker compose up --build -d
docker compose down
```

### Local Node.js Development (Without Docker)

Requires **Node.js 22+**:

```bash
npm install
npm run dev      # http://localhost:5173/
npm run check    # tsc --noEmit + unit tests + vite production build
```

---

## Architecture & Module Map

```text
nb3-cloth-physics/
├── src/
│   ├── lib/
│   │   ├── back-surface-field.ts  # 24×36 posed SkinnedMesh back-surface sampler & O(1) collider
│   │   ├── body-proportions.ts    # Universal FBX/GLB skeleton & silhouette proportion fitting
│   │   ├── verlet-cloth.ts        # World-space Verlet solver (structural/shear/bend + back conforming)
│   │   ├── nb3-hero-rig.ts        # Drop-in 3-layer Three.js rig (cloak + ribbons + 360° halo)
│   │   └── index.ts               # Public TypeScript exports
│   └── demo.ts                    # Interactive 3D playground, weapon mounting & FBX/GLB drop-in
├── tests/
│   └── verlet-cloth.test.ts       # Node built-in unit tests (Verlet, BackSurfaceField, proportions, FBX)
├── tools/
│   └── compile_nb3_layers.py      # Offline WebP layer compiler & manifest generator
├── public/
│   ├── assets/                    # Warrior & Elf GLBs, weapons, 5 WebP layer packs, manifest.json
│   ├── basis/                     # Offline KTX2 / Basis Universal WASM transcoder
│   └── draco/                     # Offline Draco WASM decoder
├── Dockerfile                     # Multi-stage Node 22 build → Nginx 1.27 Alpine runtime
├── docker-compose.yml             # One-command local demo on http://localhost:8080
└── docker/nginx.conf              # Static MIME types (wasm/glb/webp) + no-cache /assets/
```

---

## Integration API Example

```ts
import { createNB3HeroRig } from './src/lib';

const rig = await createNB3HeroRig({
  id: 'warrior_abyss_horn',
  accent: '#F26422',
  cloakScale: [1.08, 1.18],
  cloakOffset: [0, 0.32, -0.215],
  haloScale: 0.96,
  haloOffset: [0, 0.46, -0.3],
  haloSpeed: 0.22,
  clothWeight: 0.54,
  ribbonSpreadX: 0.24,
  textures: {
    cloak: './assets/nb3_layers/abyss_horn/cloak.webp',
    halo: './assets/nb3_layers/abyss_horn/halo.webp',
    ribbon: './assets/nb3_layers/abyss_horn/ribbon.webp',
  },
});

heroPivot.add(rig.root);

// Exclude mounted back-slung weapons so the cloak conforms flush to the character's back
rig.bindToHero(heroMesh, {
  heroHeightMeters: 1.82,
  excludeNodes: attachedWeapons,
});

// Per-frame update
rig.update(dt, {
  windStrength: 0.18,
  windAngleDeg: 14,
  gravity: 0.65,
  stiffness: 0.62,
  explodeZ: 0,
  wireframe: false,
  showCloak: true,
  showHalo: true,
  showRibbons: true,
  showCollider: false,
});

// Trigger wind-gust impulse on attacks, dodges, or skill casts
rig.triggerGust(1.0);
```

---

## License & Asset Attribution

This repository uses a **dual-license** structure:

1. **Solver Source Code & Tooling (`src/`, `tests/`, `tools/`, `Dockerfile`, `docker/`)**: Open-source under the **[MIT License](./LICENSE)**. Free to use, modify, and integrate in commercial or non-commercial Three.js projects.
2. **Demo 3D Models, Weapons & NB3 Layer Textures (`public/assets/`)**: **© senk-io — All Rights Reserved** (see [`ASSETS_LICENSE.md`](./ASSETS_LICENSE.md)). Provided strictly for demonstrating and testing this solver; commercial redistribution or reuse in external games is prohibited without written permission.
