# nb3-cloth-physics

[English](./README.md) · [简体中文](./README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/Solver%20Code-MIT-blue.svg)](./LICENSE)
[![Demo Assets](https://img.shields.io/badge/Demo%20Assets-%C2%A9%20senk--io%20All%20Rights%20Reserved-orange.svg)](./ASSETS_LICENSE.md)
[![Three.js](https://img.shields.io/badge/Three.js-0.175+-black.svg)](https://threejs.org/)
[![Docker Ready](https://img.shields.io/badge/Local%20Demo-Docker%20Compose-2496ED.svg)](./docker-compose.yml)

面向 **Three.js** 的轻量级 **3D 世界空间 Verlet 布料物理求解器**，包含 **紧贴背部曲面采样（`BackSurfaceField`）**、**自由惯性甩尾起飞动力学**、**真实角色武器背负挂载**，以及开箱即用的 **NB3 三层角色物理套件**（Verlet 披风 + 双肩飘带 + 360° 旋转背环）。

---

## 演示视频

[![布料物理动态预览：角色披风与背负武器](./docs/media/cloth-physics-preview.gif)](./docs/media/cloth-physics-demo.mp4)

上方动图可直接在 README 中播放。[观看或下载完整 48 秒视频（MP4，12 MB）](./docs/media/cloth-physics-demo.mp4)。

## 核心特性

- **世界空间自由惯性 Verlet 求解器（`VerletClothSheet`）**：
  - 完整构建结构弹簧（Structural）、剪切弹簧（Shear）与弯曲弹簧（Bending），配合逐行递增的 `invMass` 质量分布：领口稳固锚定，角色左右转身或急停时披风下摆与飘带随真实惯性自然甩出、起飞并回落。
  - 支持实时调节风场强度、风向角度、重力下垂、布料刚度、阵风冲击（`Space`）与转身甩尾测试。
  - 内置战斗轻量网格 LOD 切换（`8×10` vs `14×18`）。
- **紧贴背部 3D 轮廓采样（`BackSurfaceField`）**：
  - 直接从当前姿态的 `SkinnedMesh`（或静态 `Mesh`）采样背部轮廓为 `24×36` 深度场（`drapeZ`、`colliderZ`、`spineZ`、`rowHalfW`）。
  - 命中区域保留真实背部表面深度（消除肩胛处虚浮缝隙），仅对外轮廓空单元做 1 格膨胀保护，实现无穿模且紧贴肩背 S 曲线的披风与飘带贴合。
- **真实武器背负挂载**：
  - 支持在 `mixamorigSpine2` 骨骼挂载真实武器资产（战士细柄战斧 `leg_axe_1.glb`、精灵长弓 `leg_ranger_1.glb` 及程序化弓弦），并提供右侧面板 **武器背负** 实时开关。
  - 采样背部曲面时自动排除已挂载武器子树（`excludeNodes`），确保披风始终紧贴角色背部且位于武器内侧。
- **任意 FBX / GLB 模型直接导入与按身材比例自动接入披风（`body-proportions.ts`）**：
  - 支持直接拖入或选择任意 `.fbx`（二进制/ASCII，支持内嵌贴图或同批拖入外部贴图）及 `.glb` / `.gltf` 角色模型；自动统一厘米/毫米/米单位缩放、原地播放内置动画、自动识别朝向（并提供一键 **翻转朝向 180°**）。
  - 自动兼容 **Mixamo、UE4/UE5、Unity Humanoid、3ds Max Biped、Blender Rigify、VRM 及无骨骼静态网格**，即使 T-Pose 张臂也能准确测量肩宽、领口高度与胸背厚度，按写实/标准/Q版/宽肩体型自动缩放披风宽高、飘带间距、背环尺寸与背部碰撞采样范围。
- **零外网依赖的本地容器化演示（Docker & Vite）**：
  - 内置离线 `public/draco/` 与 `public/basis/` WASM 解码器，完整支持 KTX2 / Meshopt / Draco `.glb` 与 `FBXLoader` `.fbx` 模型加载。

---

## 快速开始（本地 Docker 一键演示，推荐）

```bash
git clone https://github.com/bakboem/nb3-cloth-physics.git
cd nb3-cloth-physics
docker compose up --build
```

启动后在浏览器访问 **http://localhost:8080/**。

自定义端口或后台运行：

```bash
PORT=8081 docker compose up --build -d
docker compose down
```

### 本地 Node.js 开发启动（不依赖 Docker）

需要 **Node.js 22+**：

```bash
npm install
npm run dev      # http://localhost:5173/
npm run check    # tsc --noEmit + 单元测试 + Vite 生产构建
```

---

## 仓库目录与架构

```text
nb3-cloth-physics/
├── src/
│   ├── lib/
│   │   ├── back-surface-field.ts  # 24×36 背部 3D 轮廓采样与 O(1) 碰撞场
│   │   ├── body-proportions.ts    # 通用 FBX/GLB 骨骼与网格轮廓身材比例测量及披风自适应
│   │   ├── verlet-cloth.ts        # 世界空间 Verlet 布料求解器（三类弹簧 + 贴背塑形）
│   │   ├── nb3-hero-rig.ts        # 开箱即用 Three.js 三层物理套件（披风 + 飘带 + 背环）
│   │   └── index.ts               # TypeScript 公共导出入口
│   └── demo.ts                    # 交互式 3D 展台、武器背负挂载与 FBX/GLB 拖入试穿
├── tests/
│   └── verlet-cloth.test.ts       # Node 原生单元测试（布料、BackSurfaceField、身材比例与 FBX）
├── tools/
│   └── compile_nb3_layers.py      # 离线 WebP 分层资产编译与 manifest 生成脚本
├── public/
│   ├── assets/                    # 战士/精灵 GLB、武器 GLB、5 套 WebP 披风皮肤、manifest.json
│   ├── basis/                     # 离线 KTX2 / Basis Universal WASM 解码器
│   └── draco/                     # 离线 Draco WASM 解码器
├── Dockerfile                     # 多阶段构建（Node 22 → Nginx 1.27 Alpine）
├── docker-compose.yml             # 一键本地容器启动（默认 http://localhost:8080）
└── docker/nginx.conf              # 静态 MIME 配置（wasm/glb/webp）与 /assets/ no-cache
```

---

## 代码集成示例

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

// 排除已背负的武器节点，让披风紧贴角色背部表面
rig.bindToHero(heroMesh, {
  heroHeightMeters: 1.82,
  excludeNodes: attachedWeapons,
});

// 每帧驱动物理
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

// 攻击、闪避或释放技能时触发阵风冲击
rig.triggerGust(1.0);
```

---

## 开源协议与资产版权声明

本仓库采用**代码与演示资产分离的双重授权**：

1. **布料求解器源码与工具（`src/`、`tests/`、`tools/`、`Dockerfile`、`docker/`）**：采用 **[MIT License](./LICENSE)** 完全开源，可自由用于商业与非商业 Three.js 项目。
2. **演示 3D 角色、武器模型及 NB3 贴图资产（`public/assets/`）**：版权归 **© senk-io** 所有（保留所有权利，详见 [`ASSETS_LICENSE.md`](./ASSETS_LICENSE.md)），仅限本开源项目效果演示与学习测试，未经书面许可禁止用于外部商业项目或二次分发。
