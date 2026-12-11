import {
  AmbientLight,
  AnimationClip,
  AnimationMixer,
  Box3,
  CapsuleGeometry,
  CircleGeometry,
  Color,
  CylinderGeometry,
  DirectionalLight,
  DoubleSide,
  Group,
  HemisphereLight,
  LoadingManager,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  Object3D,
  PerspectiveCamera,
  Quaternion,
  RingGeometry,
  Scene,
  SkinnedMesh,
  SphereGeometry,
  SRGBColorSpace,
  Vector3,
  WebGLRenderer,
} from 'three';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { FBXLoader } from 'three/examples/jsm/loaders/FBXLoader.js';
import { GLTFLoader, type GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/examples/jsm/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import {
  autoOrientCharacter,
  computeProportionalRigLayout,
  createNB3HeroRig,
  loadNB3Texture,
  measureBodyProportions,
  measurePosedBounds,
  normalizeHeroModel,
  type BodyProportions,
  type ClothPhysicsSettings,
  type NB3HeroRig,
} from './lib';

interface DemoWeaponSpec {
  model: string;
  bone: string;
  position: [number, number, number];
  quaternion: [number, number, number, number];
  scale: number;
  addBowstring?: boolean;
}

interface DemoHeroSpec {
  id: string;
  name: string;
  enName: string;
  role: string;
  model: string | null;
  clipName: string | null;
  defaultPack: string;
  cloakScale: [number, number];
  cloakOffset: [number, number, number];
  haloScale: number;
  haloOffset: [number, number, number];
  ribbonSpreadX: number;
  weapon?: DemoWeaponSpec;
}

interface DemoPackSpec {
  id: string;
  name: string;
  enName: string;
  accent: string;
  haloSpeed: number;
  clothStiff: number;
  clothWeight: number;
  textures: { cloak: string; halo: string; ribbon: string };
}

interface DemoManifest {
  version: string;
  heroes: DemoHeroSpec[];
  packs: DemoPackSpec[];
}

/** Build a clean zero-external-asset procedural mannequin for open-source testing without proprietary GLBs. */
function buildProceduralMannequin(): Object3D {
  const g = new Group();
  g.name = 'procedural_mannequin';

  const bodyMat = new MeshStandardMaterial({ color: 0x3b4458, roughness: 0.65, metalness: 0.2 });
  const trimMat = new MeshStandardMaterial({ color: 0xd9ae5c, roughness: 0.45, metalness: 0.35 });
  const skinMat = new MeshStandardMaterial({ color: 0x62708a, roughness: 0.7, metalness: 0.1 });

  // Legs
  for (const s of [-1, 1]) {
    const leg = new Mesh(new CapsuleGeometry(0.11, 0.42, 6, 12), bodyMat);
    leg.position.set(s * 0.15, 0.33, 0);
    g.add(leg);
  }
  // Torso + spine anchor bone
  const torso = new Mesh(new CylinderGeometry(0.24, 0.19, 0.62, 24, 14), bodyMat);
  torso.position.set(0, 0.94, 0);
  g.add(torso);

  const spineBone = new Group();
  spineBone.name = 'mixamorig:Spine2';
  spineBone.position.set(0, 1.05, 0);
  g.add(spineBone);

  // Stylized pauldrons & arms
  for (const s of [-1, 1]) {
    const pauldron = new Mesh(new SphereGeometry(0.18, 14, 12), trimMat);
    pauldron.scale.set(1.15, 0.72, 0.92);
    pauldron.position.set(s * 0.34, 1.18, 0.0);
    g.add(pauldron);

    const arm = new Mesh(new CapsuleGeometry(0.085, 0.36, 6, 10), bodyMat);
    arm.position.set(s * 0.35, 0.88, 0);
    g.add(arm);
  }
  // Head
  const head = new Mesh(new SphereGeometry(0.26, 18, 16), skinMat);
  head.position.set(0, 1.54, 0);
  g.add(head);

  return g;
}

class NB3ClothPlayground {
  #manifest!: DemoManifest;
  #activeHeroIdx = 0;
  #activePackId = 'abyss_horn';
  #combatLod = false;
  #autoSpin = true;
  #whipBoost = 0;

  #settings: ClothPhysicsSettings = {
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
  };

  #renderer!: WebGLRenderer;
  #scene = new Scene();
  #cam = new PerspectiveCamera(33, 1, 0.1, 40);
  #pivot = new Group();
  #loader!: GLTFLoader;
  #ktx2!: KTX2Loader;
  #draco!: DRACOLoader;
  #gltfCache = new Map<string, Promise<GLTF>>();
  #idleGlb: GLTF | null = null;
  #customHero: Object3D | null = null;
  #customHeroName = '';
  #customHeroFormat: 'FBX' | 'GLB' = 'GLB';
  #customAnimations: AnimationClip[] = [];
  #customBlobUrls: string[] = [];
  #rebuildSeq = 0;

  #curHero: Object3D | null = null;
  #curRig: NB3HeroRig | null = null;
  #attachedWeapons: Object3D[] = [];
  #showWeapons = true;
  #mixer: AnimationMixer | null = null;
  #ringMat = new MeshBasicMaterial({ color: 0xf26422, transparent: true, opacity: 0.45 });

  #yaw = 0.25;
  #pitch = 0.04;
  #camDist = 4.05;
  #dragId = -1;
  #dragX = 0;
  #dragY = 0;
  #velYaw = 0;

  #lastT = performance.now();
  #fpsFrames = 0;
  #fpsAt = performance.now();

  async boot(): Promise<void> {
    const resp = await fetch('./assets/nb3_layers/manifest.json');
    this.#manifest = (await resp.json()) as DemoManifest;

    const stage = document.getElementById('stage')!;
    this.#renderer = new WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    this.#renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.#renderer.outputColorSpace = SRGBColorSpace;
    this.#renderer.setSize(stage.clientWidth, stage.clientHeight);
    stage.appendChild(this.#renderer.domElement);

    this.#ktx2 = new KTX2Loader().setTranscoderPath('./basis/');
    this.#ktx2.detectSupport(this.#renderer);
    this.#draco = new DRACOLoader().setDecoderPath('./draco/');
    this.#loader = new GLTFLoader()
      .setKTX2Loader(this.#ktx2)
      .setDRACOLoader(this.#draco)
      .setMeshoptDecoder(MeshoptDecoder);

    this.#buildEnvironment();
    this.#renderTabs();
    this.#bindPointer(this.#renderer.domElement);
    this.#bindDropUpload(stage);
    this.#bindUI();

    window.addEventListener('resize', () => this.#resize());
    this.#resize();

    const [idleGlb] = await Promise.all([
      this.#loadGltf('./assets/animations/char_carry.glb').catch(() => null),
      ...this.#manifest.heroes
        .filter((h): h is DemoHeroSpec & { model: string } => Boolean(h.model))
        .map((h) => this.#loadGltf(h.model).catch(() => null)),
      ...this.#manifest.heroes
        .filter((h): h is DemoHeroSpec & { weapon: DemoWeaponSpec } => Boolean(h.weapon))
        .map((h) => this.#loadGltf(h.weapon.model).catch(() => null)),
      ...this.#manifest.packs.flatMap((p) => [
        loadNB3Texture(p.textures.cloak),
        loadNB3Texture(p.textures.halo),
        loadNB3Texture(p.textures.ribbon),
      ]),
    ]);
    this.#idleGlb = idleGlb;
    await this.selectHero(0);

    document.getElementById('loading-mask')!.classList.add('hidden');
    requestAnimationFrame((t) => this.#loop(t));
  }

  #buildEnvironment(): void {
    this.#scene.add(new HemisphereLight(0xfff4e0, 0x243044, 1.3));
    this.#scene.add(new AmbientLight(0xffffff, 0.55));
    const key = new DirectionalLight(0xfff1dc, 1.45);
    key.position.set(2.4, 4.0, 3.2);
    this.#scene.add(key);

    const rim = new DirectionalLight(0xdbeafe, 0.85);
    rim.position.set(-2.2, 2.8, -3.4);
    this.#scene.add(rim);

    const floor = new Mesh(
      new CircleGeometry(1.45, 48),
      new MeshBasicMaterial({ color: 0x151923, side: DoubleSide }),
    );
    floor.rotation.x = -Math.PI / 2;
    this.#scene.add(floor);

    const outerRing = new Mesh(new RingGeometry(1.16, 1.2, 64), this.#ringMat);
    outerRing.rotation.x = -Math.PI / 2;
    outerRing.position.y = 0.004;
    this.#scene.add(outerRing);

    const innerRing = new Mesh(
      new RingGeometry(0.68, 0.7, 64),
      new MeshBasicMaterial({ color: 0xd9ae5c, transparent: true, opacity: 0.25 }),
    );
    innerRing.rotation.x = -Math.PI / 2;
    innerRing.position.y = 0.004;
    this.#scene.add(innerRing);

    this.#scene.add(this.#pivot);
    this.#updateCamera();
  }

  #resize(): void {
    const stage = document.getElementById('stage')!;
    const w = Math.max(1, stage.clientWidth);
    const h = Math.max(1, stage.clientHeight);
    this.#cam.aspect = w / h;
    this.#cam.updateProjectionMatrix();
    this.#renderer.setSize(w, h);
  }

  #updateCamera(): void {
    const targetY = 0.94;
    this.#cam.position.set(
      0,
      targetY + Math.sin(this.#pitch) * this.#camDist + 0.14,
      Math.cos(this.#pitch) * this.#camDist,
    );
    this.#cam.lookAt(0, targetY, 0);
  }

  #loadGltf(url: string): Promise<GLTF> {
    let p = this.#gltfCache.get(url);
    if (!p) {
      p = new Promise<GLTF>((res, rej) => this.#loader.load(url, res, undefined, rej));
      this.#gltfCache.set(url, p);
    }
    return p;
  }

  #normalizeModelHeight(model: Object3D, targetHeight = 1.82): void {
    model.position.set(0, 0, 0);
    model.scale.setScalar(1);
    const measureY = (): { min: number; max: number } => {
      model.updateMatrixWorld(true);
      const v = new Vector3();
      let min = Infinity,
        max = -Infinity;
      model.traverse((n) => {
        const m = n as SkinnedMesh;
        if (!m.isSkinnedMesh || !m.visible) return;
        m.skeleton.update();
        const p = m.geometry.attributes.position;
        if (!p) return;
        for (let i = 0; i < p.count; i++) {
          m.getVertexPosition(i, v);
          v.applyMatrix4(m.matrixWorld);
          if (v.y < min) min = v.y;
          if (v.y > max) max = v.y;
        }
      });
      if (!Number.isFinite(min)) {
        const b = new Box3().setFromObject(model);
        return { min: b.min.y, max: b.max.y };
      }
      return { min, max };
    };
    const b0 = measureY();
    const scale = targetHeight / Math.max(0.2, b0.max - b0.min);
    model.scale.setScalar(scale);
    const b1 = measureY();
    if (Number.isFinite(b1.min)) model.position.y += 0.012 - b1.min;
  }

  async selectHero(idx: number, keepPack = false): Promise<void> {
    this.#activeHeroIdx = idx;
    this.#customHero = null;
    this.#customAnimations = [];
    const heroSpec = this.#manifest.heroes[idx]!;
    if (!keepPack) this.#activePackId = heroSpec.defaultPack;
    await this.#rebuildStage();
  }

  async selectPack(packId: string): Promise<void> {
    this.#activePackId = packId;
    await this.#rebuildStage();
  }

  #addRestBowstring(bow: Object3D): void {
    bow.updateMatrixWorld(true);
    const inv = bow.matrixWorld.clone().invert();
    const v = new Vector3();
    const top = new Vector3(0, -Infinity, 0);
    const bot = new Vector3(0, Infinity, 0);
    let ok = false;
    bow.traverse((o) => {
      const m = o as Mesh;
      if (!m.isMesh || m.name === 'bowstring_mesh') return;
      const p = m.geometry?.attributes?.position;
      if (!p) return;
      for (let i = 0; i < p.count; i++) {
        v.fromBufferAttribute(p, i).applyMatrix4(m.matrixWorld).applyMatrix4(inv);
        if (v.y > top.y) { top.copy(v); ok = true; }
        if (v.y < bot.y) { bot.copy(v); ok = true; }
      }
    });
    if (!ok || top.y - bot.y < 0.2) return;
    top.y -= (top.y - bot.y) * 0.025;
    bot.y += (top.y - bot.y) * 0.025;
    const len = top.distanceTo(bot);
    const mid = top.clone().add(bot).multiplyScalar(0.5);
    const dir = top.clone().sub(bot).normalize();
    const str = new Mesh(
      new CylinderGeometry(0.008, 0.008, len, 6),
      new MeshBasicMaterial({ color: 0xefe3c8 }),
    );
    str.name = 'bowstring_mesh';
    str.position.copy(mid);
    str.quaternion.copy(new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), dir));
    bow.add(str);
  }

  #stabilizeClipInPlace(raw: AnimationClip, rawHeight: number): AnimationClip {
    const clip = raw.clone();
    const threshold = Math.max(0.35, rawHeight * 0.25);
    for (const track of clip.tracks) {
      if (!track.name.endsWith('.position') || track.values.length < 6) continue;
      const v = track.values;
      const x0 = v[0]!;
      const z0 = v[2]!;
      let maxDrift = 0;
      for (let i = 0; i < v.length; i += 3) {
        const d = Math.hypot(v[i]! - x0, v[i + 2]! - z0);
        if (d > maxDrift) maxDrift = d;
      }
      // Keep vertical breathing/bounce (Y), pin horizontal root-motion walk/run drift in place
      if (maxDrift > threshold) {
        for (let i = 0; i < v.length; i += 3) {
          v[i] = x0;
          v[i + 2] = z0;
        }
      }
    }
    return clip;
  }

  async #rebuildStage(): Promise<void> {
    const seq = ++this.#rebuildSeq;
    const heroSpec = this.#manifest.heroes[this.#activeHeroIdx]!;
    const packSpec = this.#manifest.packs.find((p) => p.id === this.#activePackId) ?? this.#manifest.packs[0]!;

    document.documentElement.style.setProperty('--accent', packSpec.accent);
    this.#ringMat.color.set(packSpec.accent);

    document.querySelectorAll('.hero-tab').forEach((b, i) => b.classList.toggle('active', !this.#customHero && i === this.#activeHeroIdx));
    document.querySelectorAll('.pack-btn').forEach((b) => b.classList.toggle('active', (b as HTMLElement).dataset.pack === packSpec.id));

    for (const w of this.#attachedWeapons) w.removeFromParent();
    this.#attachedWeapons = [];
    if (this.#curHero) this.#pivot.remove(this.#curHero);
    if (this.#curRig) {
      this.#pivot.remove(this.#curRig.root);
      this.#curRig.dispose();
    }
    this.#mixer?.stopAllAction();
    this.#mixer = null;

    let heroObj: Object3D;
    let customProps: BodyProportions | null = null;
    if (this.#customHero) {
      heroObj = this.#customHero;
      this.#pivot.add(heroObj);
      if (this.#customAnimations.length > 0) {
        const raw = this.#customAnimations.find((a) => a.tracks.length > 0) ?? this.#customAnimations[0]!;
        const rawBounds = measurePosedBounds(heroObj);
        const rawLocalHeight = Math.max(0.5, (rawBounds.maxY - rawBounds.minY) / Math.max(1e-4, heroObj.scale.y));
        const clip = this.#stabilizeClipInPlace(raw, rawLocalHeight);
        this.#mixer = new AnimationMixer(heroObj);
        this.#mixer.clipAction(clip).play();
        this.#mixer.setTime(0);
      }
      normalizeHeroModel(heroObj, 1.82, true, 0.012);
      this.#pivot.updateMatrixWorld(true);
      customProps = measureBodyProportions(heroObj, this.#pivot.matrixWorld);
    } else if (heroSpec.model) {
      const gltf = await this.#loadGltf(heroSpec.model);
      if (seq !== this.#rebuildSeq) return;
      heroObj = gltf.scene;
      this.#pivot.add(heroObj);
      if (heroSpec.clipName && this.#idleGlb) {
        const raw = this.#idleGlb.animations.find((a) => a.name === heroSpec.clipName);
        if (raw) {
          const clip: AnimationClip = raw.clone();
          clip.tracks = clip.tracks.filter((t) => t.name !== 'Root.position');
          this.#mixer = new AnimationMixer(heroObj);
          this.#mixer.clipAction(clip).play();
          this.#mixer.setTime(0);
        }
      }
      this.#normalizeModelHeight(heroObj, 1.82);
    } else {
      heroObj = buildProceduralMannequin();
      this.#pivot.add(heroObj);
      this.#normalizeModelHeight(heroObj, 1.82);
    }
    this.#curHero = heroObj;

    // Mount real hero back-slung weapon (Warrior thin-handle battleaxe / Elf longbow + bowstring)
    if (this.#showWeapons && !this.#customHero && heroSpec.weapon) {
      const wSpec = heroSpec.weapon;
      const wGltf = await this.#loadGltf(wSpec.model).catch(() => null);
      if (seq !== this.#rebuildSeq) return;
      const bone =
        heroObj.getObjectByName(wSpec.bone) ??
        heroObj.getObjectByName(wSpec.bone.replace(/^mixamorig/, 'mixamorig:'));
      if (wGltf && bone) {
        const wObj = wGltf.scene.clone(true);
        wObj.position.fromArray(wSpec.position);
        wObj.quaternion.fromArray(wSpec.quaternion);
        wObj.scale.setScalar(wSpec.scale);
        if (wSpec.addBowstring) this.#addRestBowstring(wObj);
        bone.add(wObj);
        this.#attachedWeapons.push(wObj);
      }
    }

    const segments: [number, number] = this.#combatLod ? [8, 10] : [14, 18];
    const layout = customProps ? computeProportionalRigLayout(customProps) : null;
    const rig = await createNB3HeroRig({
      id: `${this.#customHero ? 'custom' : heroSpec.id}_${packSpec.id}`,
      accent: packSpec.accent,
      cloakScale: layout ? layout.cloakScale : heroSpec.cloakScale,
      cloakOffset: layout ? layout.cloakOffset : heroSpec.cloakOffset,
      haloScale: layout ? layout.haloScale : heroSpec.haloScale,
      haloOffset: layout ? layout.haloOffset : heroSpec.haloOffset,
      haloSpeed: packSpec.haloSpeed,
      clothWeight: packSpec.clothWeight,
      ...(layout ? { ribbonScale: layout.ribbonScale } : {}),
      ribbonSpreadX: layout ? layout.ribbonSpreadX : heroSpec.ribbonSpreadX,
      cloakSegments: segments,
      textures: packSpec.textures,
    });
    if (seq !== this.#rebuildSeq) {
      rig.dispose();
      return;
    }
    this.#pivot.add(rig.root);
    if (layout) {
      rig.bindToHero(heroObj, {
        heroHeightMeters: layout.heroHeightMeters,
        collarY: layout.collarY,
        headCutoffY: layout.headCutoffY,
        torsoHalfWidth: layout.torsoHalfWidth,
        bodyRadius: layout.bodyRadius,
        ...(layout.spineBoneName ? { spineBoneName: layout.spineBoneName } : {}),
      });
    } else {
      rig.bindToHero(heroObj, { heroHeightMeters: 1.82, excludeNodes: this.#attachedWeapons });
    }
    if (this.#settings.windStrength > 0.02) rig.triggerGust(0.32);
    this.#curRig = rig;

    const tel = rig.getTelemetry();
    const customCtrl = document.getElementById('custom-controls');
    const customBadge = document.getElementById('custom-props-badge');
    if (this.#customHero && customProps && layout) {
      const archLabel: Record<BodyProportions['archetype'], string> = {
        realistic: '写实高挑比例',
        stylized: '标准游戏比例',
        chibi: 'Q版/大头比例',
        bulky: '宽肩厚甲比例',
      };
      const boneNote = customProps.spineBoneName ? `骨骼 ${customProps.spineBoneName}` : '静态网格轮廓适配';
      document.getElementById('hud-title')!.textContent = `${this.#customHeroName} (${this.#customHeroFormat}) × 「${packSpec.name}」`;
      document.getElementById('hud-sub')!.textContent =
        `自动适配${archLabel[customProps.archetype]} · 肩宽 ${customProps.shoulderWidth.toFixed(2)}m · 领口 ${Math.round(customProps.collarRatio * 100)}% · 披风 ${layout.cloakScale[0].toFixed(2)}×${layout.cloakScale[1].toFixed(2)}m · ${boneNote}`;
      if (customCtrl) customCtrl.style.display = 'flex';
      if (customBadge) {
        customBadge.textContent =
          `已识别：${archLabel[customProps.archetype]}（${customProps.source === 'skeleton' ? '骨骼驱动' : '网格轮廓'}）· 肩宽 ${customProps.shoulderWidth.toFixed(2)}m · 领口 ${Math.round(customProps.collarRatio * 100)}% · 披风 ${layout.cloakScale[0].toFixed(2)}×${layout.cloakScale[1].toFixed(2)}m`;
      }
    } else {
      document.getElementById('hud-title')!.textContent = `${heroSpec.name} × 「${packSpec.name}」`;
      document.getElementById('hud-sub')!.textContent = `${heroSpec.role} · 皮肤：${packSpec.enName}`;
      if (customCtrl) customCtrl.style.display = 'none';
    }
    document.getElementById('stat-tris')!.textContent = tel.triangles.toLocaleString();
    document.getElementById('stat-springs')!.textContent = tel.springs.toLocaleString();
    document.getElementById('stat-lod')!.textContent = `${segments[0]}×${segments[1]}`;
  }

  #renderTabs(): void {
    const nav = document.getElementById('hero-tabs')!;
    nav.innerHTML = '';
    this.#manifest.heroes.forEach((h, i) => {
      const pack = this.#manifest.packs.find((p) => p.id === h.defaultPack);
      const btn = document.createElement('button');
      btn.className = `hero-tab${i === 0 ? ' active' : ''}`;
      btn.id = `tab-${h.id}`;
      btn.innerHTML = `<span class="tab-dot" style="background:${pack?.accent ?? '#d9ae5c'}"></span><span>${h.name}</span>`;
      btn.addEventListener('click', () => void this.selectHero(i));
      nav.appendChild(btn);
    });

    const pGrid = document.getElementById('pack-grid')!;
    pGrid.innerHTML = '';
    this.#manifest.packs.forEach((p) => {
      const btn = document.createElement('button');
      btn.className = `pack-btn${p.id === this.#activePackId ? ' active' : ''}`;
      btn.dataset.pack = p.id;
      btn.innerHTML = `<span class="tab-dot" style="background:${p.accent}"></span><span>${p.name}</span>`;
      btn.addEventListener('click', () => void this.selectPack(p.id));
      pGrid.appendChild(btn);
    });
  }

  #cleanupFBXMaterials(root: Object3D, missingUrls: Set<string>): void {
    const texSlots = [
      'map',
      'normalMap',
      'bumpMap',
      'specularMap',
      'roughnessMap',
      'metalnessMap',
      'emissiveMap',
      'alphaMap',
      'aoMap',
    ] as const;

    const cleanOne = (mat: unknown) => {
      if (!mat || typeof mat !== 'object') return;
      const m = mat as Record<string, unknown>;
      let strippedDiffuse = false;
      for (const slot of texSlots) {
        const tex = m[slot] as { image?: { src?: string }; source?: { data?: { src?: string } }; dispose?: () => void } | null | undefined;
        if (!tex) continue;
        const src = tex.image?.src ?? tex.source?.data?.src ?? '';
        if (src && (missingUrls.has(src) || src.includes('data:image/gif;base64,R0lGODlhAQAB'))) {
          tex.dispose?.();
          m[slot] = null;
          if (slot === 'map') strippedDiffuse = true;
          m['needsUpdate'] = true;
        }
      }
      // Avoid pitch-black fallback when an un-embedded FBX diffuse texture was stripped
      if (strippedDiffuse && m['color'] instanceof Color && (m['color'] as Color).getHex() === 0x000000) {
        (m['color'] as Color).setHex(0xb8c0cc);
      }
    };

    root.traverse((node) => {
      const mesh = node as Mesh;
      if (!mesh.isMesh) return;
      if ((mesh as SkinnedMesh).isSkinnedMesh) mesh.frustumCulled = false;
      if (Array.isArray(mesh.material)) mesh.material.forEach(cleanOne);
      else cleanOne(mesh.material);
    });
  }

  #bindDropUpload(stage: HTMLElement): void {
    const TINY_GIF = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==';

    const loadFiles = async (fileList: FileList | File[]) => {
      const files = Array.from(fileList);
      const modelFile = files.find((f) => /\.(fbx|glb|gltf)$/i.test(f.name));
      if (!modelFile) return;

      const lbl = document.getElementById('lbl-upload');
      if (lbl) lbl.textContent = `正在解析 ${modelFile.name} ...`;

      for (const oldUrl of this.#customBlobUrls) URL.revokeObjectURL(oldUrl);
      this.#customBlobUrls = [];

      // Map companion dropped textures / .bin files by lowercase basename
      const companionUrls = new Map<string, string>();
      for (const f of files) {
        if (f === modelFile) continue;
        const u = URL.createObjectURL(f);
        this.#customBlobUrls.push(u);
        companionUrls.set(f.name.toLowerCase(), u);
      }

      try {
        const isFbx = /\.fbx$/i.test(modelFile.name);
        let obj: Object3D;
        let animations: AnimationClip[] = [];

        if (isFbx) {
          const missingUrls = new Set<string>();
          const manager = new LoadingManager();
          manager.setURLModifier((url) => {
            if (url.startsWith('blob:') || url.startsWith('data:')) return url;
            const base = decodeURIComponent(url.split(/[\\/]/).pop() ?? '').toLowerCase();
            const matched = companionUrls.get(base);
            if (matched) return matched;
            missingUrls.add(url);
            return TINY_GIF;
          });
          const fbxLoader = new FBXLoader(manager);
          const buffer = await modelFile.arrayBuffer();
          const fbx = fbxLoader.parse(buffer, '');

          // Strip embedded Blender/Maya lights & cameras so stage lighting stays clean
          const toRemove: Object3D[] = [];
          fbx.traverse((n) => {
            const anyNode = n as { isLight?: boolean; isCamera?: boolean };
            if (anyNode.isLight || anyNode.isCamera) toRemove.push(n);
          });
          for (const n of toRemove) n.removeFromParent();

          this.#cleanupFBXMaterials(fbx, missingUrls);
          obj = fbx;
          animations = fbx.animations ?? [];
        } else {
          const url = URL.createObjectURL(modelFile);
          this.#customBlobUrls.push(url);
          const gltf = await new Promise<GLTF>((res, rej) => this.#loader.load(url, res, undefined, rej));
          gltf.scene.traverse((n) => {
            if ((n as SkinnedMesh).isSkinnedMesh) n.frustumCulled = false;
          });
          obj = gltf.scene;
          animations = gltf.animations ?? [];
        }

        // Auto-orient facing (+Z front, -Z back) using skeleton toe/shoulder landmarks when available
        autoOrientCharacter(obj);
        normalizeHeroModel(obj, 1.82, true, 0.012);

        this.#customHero = obj;
        this.#customHeroName = modelFile.name.replace(/\.(fbx|glb|gltf)$/i, '');
        this.#customHeroFormat = isFbx ? 'FBX' : 'GLB';
        this.#customAnimations = animations;
        await this.#rebuildStage();
      } catch (err) {
        console.error('[nb3-cloth-physics] Failed to load custom model:', err);
        document.getElementById('hud-sub')!.textContent = `模型解析失败：${err instanceof Error ? err.message : String(err)}`;
      } finally {
        if (lbl) lbl.textContent = '+ 导入或拖入任意 .fbx / .glb 角色（自动适配身材比例）';
      }
    };

    const input = document.getElementById('glb-upload') as HTMLInputElement;
    input.addEventListener('change', () => {
      if (input.files && input.files.length > 0) void loadFiles(input.files);
      input.value = '';
    });

    document.getElementById('btn-flip-custom')?.addEventListener('click', () => {
      if (!this.#customHero) return;
      this.#customHero.rotation.y += Math.PI;
      this.#customHero.updateMatrixWorld(true);
      void this.#rebuildStage();
    });

    stage.addEventListener('dragover', (e) => {
      e.preventDefault();
      stage.classList.add('drop-active');
    });
    stage.addEventListener('dragleave', () => stage.classList.remove('drop-active'));
    stage.addEventListener('drop', (e) => {
      e.preventDefault();
      stage.classList.remove('drop-active');
      if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
        void loadFiles(e.dataTransfer.files);
      }
    });
  }

  #bindPointer(el: HTMLCanvasElement): void {
    el.addEventListener('pointerdown', (e) => {
      this.#dragId = e.pointerId;
      this.#dragX = e.clientX;
      this.#dragY = e.clientY;
      this.#velYaw = 0;
      try {
        el.setPointerCapture(e.pointerId);
      } catch {}
    });
    el.addEventListener('pointermove', (e) => {
      if (e.pointerId !== this.#dragId) return;
      const dx = e.clientX - this.#dragX;
      const dy = e.clientY - this.#dragY;
      this.#dragX = e.clientX;
      this.#dragY = e.clientY;
      this.#yaw += dx * 0.011;
      this.#velYaw = dx * 0.011;
      this.#pitch = Math.max(-0.22, Math.min(0.45, this.#pitch + dy * 0.004));
      this.#updateCamera();
    });
    const end = (e: PointerEvent) => {
      if (e.pointerId === this.#dragId) this.#dragId = -1;
    };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
    el.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.#camDist = Math.max(2.5, Math.min(6.2, this.#camDist + e.deltaY * 0.002));
      this.#updateCamera();
    }, { passive: false });
  }

  #bindUI(): void {
    const bindSlider = (id: string, valId: string, fn: (v: number) => void, fmt: (v: number) => string) => {
      const el = document.getElementById(id) as HTMLInputElement;
      const val = document.getElementById(valId)!;
      el.addEventListener('input', () => {
        const v = Number(el.value);
        fn(v);
        val.textContent = fmt(v);
      });
    };

    bindSlider('sl-wind', 'val-wind', (v) => { this.#settings.windStrength = v / 100; }, (v) => `${v}%`);
    bindSlider('sl-dir', 'val-dir', (v) => { this.#settings.windAngleDeg = v; }, (v) => `${v}°`);
    bindSlider('sl-grav', 'val-grav', (v) => { this.#settings.gravity = v / 100; }, (v) => (v / 100).toFixed(2));
    bindSlider('sl-stiff', 'val-stiff', (v) => { this.#settings.stiffness = v / 100; }, (v) => `${v}%`);
    bindSlider('sl-explode', 'val-explode', (v) => { this.#settings.explodeZ = v / 100; }, (v) => `${v}%`);

    const bindToggle = (id: string, get: () => boolean, set: (b: boolean) => void) => {
      const btn = document.getElementById(id)!;
      btn.addEventListener('click', () => {
        const next = !get();
        set(next);
        btn.classList.toggle('active', next);
      });
    };

    bindToggle('tg-cloak', () => this.#settings.showCloak, (b) => { this.#settings.showCloak = b; });
    document.getElementById('tg-weapon')!.addEventListener('click', (e) => {
      this.#showWeapons = !this.#showWeapons;
      (e.currentTarget as HTMLElement).classList.toggle('active', this.#showWeapons);
      void this.#rebuildStage();
    });
    bindToggle('tg-halo', () => this.#settings.showHalo, (b) => { this.#settings.showHalo = b; });
    bindToggle('tg-ribbons', () => this.#settings.showRibbons, (b) => { this.#settings.showRibbons = b; });
    bindToggle('tg-wire', () => this.#settings.wireframe, (b) => { this.#settings.wireframe = b; });
    bindToggle('tg-collider', () => Boolean(this.#settings.showCollider), (b) => { this.#settings.showCollider = b; });
    bindToggle('tg-spin', () => this.#autoSpin, (b) => { this.#autoSpin = b; });

    document.getElementById('tg-lod')!.addEventListener('click', (e) => {
      this.#combatLod = !this.#combatLod;
      (e.currentTarget as HTMLElement).classList.toggle('active', this.#combatLod);
      void this.#rebuildStage();
    });

    const stopSpin = () => {
      this.#autoSpin = false;
      document.getElementById('tg-spin')?.classList.remove('active');
    };
    const jumpView = (yaw: number, pitch = 0.05) => {
      stopSpin();
      this.#yaw = yaw;
      this.#pitch = pitch;
      this.#velYaw = 0;
      this.#pivot.rotation.y = this.#yaw;
      this.#updateCamera();
      this.#curRig?.snapToAnchors(this.#settings.explodeZ);
    };

    document.getElementById('btn-view-front')!.addEventListener('click', () => jumpView(0.24, 0.04));
    document.getElementById('btn-view-side')!.addEventListener('click', () => jumpView(Math.PI * 0.5, 0.04));
    document.getElementById('btn-view-back')!.addEventListener('click', () => jumpView(Math.PI - 0.32, 0.06));
    document.getElementById('btn-view-explode')!.addEventListener('click', () => {
      stopSpin();
      const next = this.#settings.explodeZ < 0.3 ? 0.72 : 0;
      this.#settings.explodeZ = next;
      const sl = document.getElementById('sl-explode') as HTMLInputElement;
      sl.value = String(Math.round(next * 100));
      document.getElementById('val-explode')!.textContent = `${Math.round(next * 100)}%`;
      this.#yaw = next > 0 ? 0.92 : 0.24;
      this.#velYaw = 0;
      this.#updateCamera();
    });

    document.getElementById('btn-gust')!.addEventListener('click', () => this.#curRig?.triggerGust(1.35));
    document.getElementById('btn-whip')!.addEventListener('click', () => {
      this.#whipBoost = 9.5;
      this.#curRig?.triggerGust(0.95);
    });

    window.addEventListener('keydown', (e) => {
      if (e.key === ' ') {
        e.preventDefault();
        this.#curRig?.triggerGust(1.35);
      }
      if (e.key >= '1' && e.key <= '3') void this.selectHero(Number(e.key) - 1);
    });
  }

  #loop(now: number): void {
    requestAnimationFrame((t) => this.#loop(t));
    const dt = Math.min(0.05, Math.max(0.001, (now - this.#lastT) / 1000));
    this.#lastT = now;

    this.#fpsFrames++;
    if (now - this.#fpsAt >= 500) {
      const fps = Math.round((this.#fpsFrames * 1000) / (now - this.#fpsAt));
      document.getElementById('stat-fps')!.textContent = `${fps} fps`;
      this.#fpsFrames = 0;
      this.#fpsAt = now;
    }

    if (this.#whipBoost > 0.02) {
      this.#yaw += this.#whipBoost * dt;
      this.#whipBoost *= Math.pow(0.06, dt);
    } else if (this.#dragId < 0) {
      if (this.#autoSpin) {
        this.#yaw += dt * 0.52;
      } else {
        this.#yaw += this.#velYaw;
        this.#velYaw *= 0.91;
        if (Math.abs(this.#velYaw) < 1e-4) this.#velYaw = 0;
      }
    }

    this.#pivot.rotation.y = this.#yaw;
    this.#mixer?.update(dt);
    this.#curRig?.update(dt, this.#settings);
    this.#renderer.render(this.#scene, this.#cam);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  void new NB3ClothPlayground().boot();
});
