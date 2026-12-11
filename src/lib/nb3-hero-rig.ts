import {
  BufferAttribute,
  BufferGeometry,
  Color,
  DoubleSide,
  Group,
  LineBasicMaterial,
  LineSegments,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  Object3D,
  PlaneGeometry,
  SRGBColorSpace,
  Texture,
  TextureLoader,
  Vector3,
} from 'three';
import { BackSurfaceField } from './back-surface-field.ts';
import { findBestSpineBone } from './body-proportions.ts';
import { VerletClothSheet, type ClothPhysicsSettings } from './verlet-cloth.ts';

/** Visual & physical specification for a 3-layer NB3 character rig. */
export interface NB3RigSpec {
  id: string;
  accent: string;
  /** `[width, height]` of the cloak cloth sheet in meters. */
  cloakScale: [number, number];
  /** `[x, y, z]` offset relative to the base collar height (`z` is auto-calibrated by BackSurfaceField when bound). */
  cloakOffset: [number, number, number];
  /** Diameter of the 360° back-halo ring in meters. */
  haloScale: number;
  /** `[x, y, z]` offset of the back-halo center relative to the base collar height. */
  haloOffset: [number, number, number];
  /** Gyro back-halo base angular velocity in rad/s (negative reverses direction). */
  haloSpeed: number;
  /** Relative cloth weight (`0.2..0.8`; higher = heavier leather/armor drape). */
  clothWeight: number;
  /** Optional `[width, height]` of each shoulder streamer ribbon in meters (default `[0.15, 0.84]`). */
  ribbonScale?: [number, number];
  /** Horizontal distance from spine center to left/right shoulder ribbons in meters. */
  ribbonSpreadX?: number;
  /** Optional grid resolution override for combat LOD (default `[14, 18]`). */
  cloakSegments?: [number, number];
  textures: {
    cloak: string;
    halo: string;
    ribbon: string;
  };
}

/** Options when binding {@link NB3HeroRig} to a Three.js character hierarchy. */
export interface NB3BindOptions {
  /** Normalized character visual height in meters (default `1.82`). */
  heroHeightMeters?: number;
  /** Preferred spine/upper-back bone name to follow (auto-detects Mixamo, UE, Unity, Biped, Rigify, VRM). */
  spineBoneName?: string;
  /** Optional attached weapon/prop subtrees to exclude from back-surface sampling so the cloak hugs the body underneath them. */
  excludeNodes?: Object3D[];
  /** Optional explicit anatomical collar height in root-local meters (from `computeProportionalRigLayout`). */
  collarY?: number;
  /** Optional explicit head cutoff height in root-local meters for `BackSurfaceField`. */
  headCutoffY?: number;
  /** Optional anatomical upper-torso half-width in meters to exclude T-pose arms in `BackSurfaceField`. */
  torsoHalfWidth?: number;
  /** Optional body fallback cylinder radius in meters (from `computeProportionalRigLayout`). */
  bodyRadius?: number;
}

/**
 * Drop-in 3-layer Nano Banana 3 character physics rig for Three.js:
 * - Layer 1: 3D BackSurfaceField-conformed Verlet cloak anchored at the shoulder blades.
 * - Layer 2: 360° rotating sculpted back-halo ring.
 * - Layer 3: Twin shoulder streamer ribbons with independent Verlet physics.
 */
export class NB3HeroRig {
  readonly root = new Group();
  readonly spec: NB3RigSpec;

  readonly #cloakAnchor = new Group();
  readonly #ribbonLeftAnchor = new Group();
  readonly #ribbonRightAnchor = new Group();
  readonly #haloGroup = new Group();
  readonly #haloMesh: Mesh;
  readonly #haloWire: LineSegments;
  #colliderDebug: Mesh | null = null;

  readonly #cloak: VerletClothSheet;
  readonly #ribbonL: VerletClothSheet;
  readonly #ribbonR: VerletClothSheet;

  #gust = 0;
  #haloAngle = 0;
  #simTime = 0;
  #baseCollarY = 1.05;
  #resolvedCollarY = 1.35;
  #resolvedSpreadX = 0.22;
  #bodyRadius = 0.2;
  #anchorBaseZ = -0.12;
  #spineBone: Object3D | null = null;
  #backField: BackSurfaceField | null = null;
  #hasBindSpine = false;
  readonly #bindSpineLocal = new Vector3();
  readonly #spineWorld = new Vector3();
  readonly #rootInv = new Matrix4();
  readonly #bodyCenter = new Vector3();
  readonly #anchorMat = new Matrix4();

  constructor(spec: NB3RigSpec, textures: { cloak: Texture | null; halo: Texture | null; ribbon: Texture | null }) {
    this.spec = spec;
    this.root.name = `nb3_rig_${spec.id}`;

    const [cloakCols, cloakRows] = spec.cloakSegments ?? [14, 18];
    const [ribW, ribH] = spec.ribbonScale ?? [0.15, 0.84];

    // Layer 1: 3D Verlet Cloak
    this.#cloak = new VerletClothSheet({
      texture: textures.cloak,
      width: spec.cloakScale[0],
      height: spec.cloakScale[1],
      cols: cloakCols,
      rows: cloakRows,
      curveDepth: 0.032,
      wireColor: spec.accent,
      pinRows: 2,
      taperTop: 0.78,
    });
    this.root.add(this.#cloak.mesh, this.#cloak.wire, this.#cloakAnchor);

    // Layer 3: Twin Shoulder Streamer Ribbons (pinRows: 2 gives natural downward shoulder tangent so ribbons never flip over the head)
    this.#ribbonL = new VerletClothSheet({
      texture: textures.ribbon,
      width: ribW,
      height: ribH,
      cols: 4,
      rows: 12,
      curveDepth: 0.012,
      wireColor: '#f5d485',
      pinRows: 2,
      taperTop: 0.72,
    });
    this.#ribbonR = new VerletClothSheet({
      texture: textures.ribbon,
      width: ribW,
      height: ribH,
      cols: 4,
      rows: 12,
      curveDepth: 0.012,
      wireColor: '#f5d485',
      pinRows: 2,
      taperTop: 0.72,
    });
    this.root.add(
      this.#ribbonL.mesh,
      this.#ribbonL.wire,
      this.#ribbonR.mesh,
      this.#ribbonR.wire,
      this.#ribbonLeftAnchor,
      this.#ribbonRightAnchor,
    );

    // Layer 2: 360° Gyro Back-Halo Ring
    const haloGeo = new PlaneGeometry(spec.haloScale, spec.haloScale, 10, 10);
    const haloMat = new MeshBasicMaterial({
      ...(textures.halo ? { map: textures.halo } : { color: new Color(spec.accent) }),
      transparent: true,
      alphaTest: 0.03,
      side: DoubleSide,
      depthWrite: false,
    });
    this.#haloMesh = new Mesh(haloGeo, haloMat);

    const wirePos: number[] = [];
    const pos = haloGeo.getAttribute('position');
    const idx = haloGeo.getIndex()!;
    for (let i = 0; i < idx.count; i += 3) {
      const a = idx.getX(i),
        b = idx.getX(i + 1),
        c = idx.getX(i + 2);
      wirePos.push(
        pos.getX(a), pos.getY(a), pos.getZ(a) + 0.002, pos.getX(b), pos.getY(b), pos.getZ(b) + 0.002,
        pos.getX(b), pos.getY(b), pos.getZ(b) + 0.002, pos.getX(c), pos.getY(c), pos.getZ(c) + 0.002,
        pos.getX(c), pos.getY(c), pos.getZ(c) + 0.002, pos.getX(a), pos.getY(a), pos.getZ(a) + 0.002,
      );
    }
    const hWireGeo = new BufferGeometry();
    hWireGeo.setAttribute('position', new BufferAttribute(new Float32Array(wirePos), 3));
    this.#haloWire = new LineSegments(
      hWireGeo,
      new LineBasicMaterial({ color: new Color(spec.accent), transparent: true, opacity: 0.55 }),
    );
    this.#haloWire.visible = false;

    this.#haloGroup.add(this.#haloMesh, this.#haloWire);
    this.root.add(this.#haloGroup);
  }

  /** Access the latest sampled `BackSurfaceField` after `bindToHero()`. */
  get backField(): BackSurfaceField | null {
    return this.#backField;
  }

  /**
   * Bind this rig to an existing scaled Three.js hero model:
   * 1. Records baseline spine coordinates so breathing/sway applies purely as delta (zero drift);
   * 2. Samples the hero's real 3D back contour into a {@link BackSurfaceField};
   * 3. Sculpts the cloak rest surface directly onto the sampled shoulder blades & back S-curve.
   */
  bindToHero(heroModel: Object3D, options: NB3BindOptions = {}): void {
    const heroHeightMeters = options.heroHeightMeters ?? 1.82;
    this.root.updateMatrixWorld(true);
    heroModel.updateMatrixWorld(true);

    this.#spineBone = findBestSpineBone(heroModel, options.spineBoneName);

    this.#hasBindSpine = false;
    if (this.#spineBone) {
      this.#spineBone.getWorldPosition(this.#bindSpineLocal);
      this.#rootInv.copy(this.root.matrixWorld).invert();
      this.#bindSpineLocal.applyMatrix4(this.#rootInv);
      this.#hasBindSpine = true;
    }

    this.#baseCollarY = heroHeightMeters * 0.575;
    this.#bodyRadius =
      options.bodyRadius ??
      Math.max(0.095, Math.min(Math.abs(this.spec.cloakOffset[2]) - 0.01, heroHeightMeters * 0.132));

    const [cx, cy] = this.spec.cloakOffset;
    const collarY = options.collarY ?? this.#baseCollarY + cy;
    this.#resolvedCollarY = collarY;

    this.#backField = BackSurfaceField.fromHero(heroModel, this.root.matrixWorld, {
      heroHeight: heroHeightMeters,
      excludeNodes: options.excludeNodes ?? [],
      ...(options.headCutoffY !== undefined ? { headCutoffY: options.headCutoffY } : {}),
      ...(options.torsoHalfWidth !== undefined ? { torsoHalfWidth: options.torsoHalfWidth } : {}),
      ...(options.collarY !== undefined ? { collarY: options.collarY } : {}),
    });

    this.#anchorBaseZ = this.#backField.sampleSpineZ(collarY) - 0.005;

    this.#cloak.conformToBackSurface(this.#backField, cx, collarY, this.#anchorBaseZ, 0.068, 0.012);
    const spreadX =
      options.torsoHalfWidth !== undefined
        ? Math.max(0.11, Math.min(0.32, this.spec.ribbonSpreadX ?? options.torsoHalfWidth * 0.82))
        : Math.min(this.spec.ribbonSpreadX ?? 0.22, 0.22);
    this.#resolvedSpreadX = spreadX;
    const ribY = collarY - heroHeightMeters * 0.027;
    const ribZ = this.#anchorBaseZ - 0.014;
    this.#ribbonL.conformToBackSurface(this.#backField, cx - spreadX, ribY, ribZ, 0.02, 0.004);
    this.#ribbonR.conformToBackSurface(this.#backField, cx + spreadX, ribY, ribZ, 0.02, 0.004);

    // Rebuild live debug mesh showing the exact sampled 3D BackSurfaceField collider
    if (this.#colliderDebug) {
      this.root.remove(this.#colliderDebug);
      this.#colliderDebug.geometry.dispose();
      (this.#colliderDebug.material as MeshBasicMaterial).dispose();
    }
    this.#colliderDebug = new Mesh(
      this.#backField.buildDebugGeometry(),
      new MeshBasicMaterial({
        color: 0x38bdf8,
        wireframe: true,
        transparent: true,
        opacity: 0.48,
      }),
    );
    this.#colliderDebug.visible = false;
    this.root.add(this.#colliderDebug);

    this.snapToAnchors();
  }

  /** Reset cloth particles cleanly to current anchor positions (call after teleports or instant camera snaps). */
  snapToAnchors(explodeZ = 0): void {
    this.root.updateMatrixWorld(true);
    this.#syncAnchors(explodeZ);
    this.root.updateMatrixWorld(true);
    this.#cloak.reset(this.#cloakAnchor.matrixWorld);
    this.#ribbonL.reset(this.#ribbonLeftAnchor.matrixWorld);
    this.#ribbonR.reset(this.#ribbonRightAnchor.matrixWorld);
  }

  /** Fire a decaying wind gust & halo acceleration impulse (ideal on attacks, dodges, or skill casts). */
  triggerGust(strength = 1.0): void {
    this.#gust = Math.max(this.#gust, strength);
  }

  /** Return live vertex, triangle, and spring counts for HUD telemetry. */
  getTelemetry(): { vertices: number; triangles: number; springs: number } {
    const verts = this.#cloak.count + this.#ribbonL.count + this.#ribbonR.count + 121;
    const tris =
      this.#cloak.geo.getIndex()!.count / 3 +
      this.#ribbonL.geo.getIndex()!.count / 3 +
      this.#ribbonR.geo.getIndex()!.count / 3 +
      200;
    const springs = this.#cloak.springs.length + this.#ribbonL.springs.length + this.#ribbonR.springs.length;
    return { vertices: verts, triangles: Math.round(tris), springs };
  }

  #syncAnchors(explodeZ: number): void {
    let deltaX = 0;
    let deltaY = 0;
    let deltaZ = 0;

    if (this.#spineBone && this.#hasBindSpine) {
      this.#spineBone.getWorldPosition(this.#spineWorld);
      this.#rootInv.copy(this.root.matrixWorld).invert();
      this.#spineWorld.applyMatrix4(this.#rootInv);
      deltaX = this.#spineWorld.x - this.#bindSpineLocal.x;
      deltaY = this.#spineWorld.y - this.#bindSpineLocal.y;
      deltaZ = this.#spineWorld.z - this.#bindSpineLocal.z;
    }

    const [cx] = this.spec.cloakOffset;
    const [hx, hy] = this.spec.haloOffset;
    const spreadX = this.#resolvedSpreadX;
    const collarY = this.#resolvedCollarY + deltaY;
    const baseZ = this.#anchorBaseZ;

    const cloakExplode = -explodeZ * 0.55;
    const ribbonExplode = -explodeZ * 0.92;
    const haloExplode = -explodeZ * 1.45;

    this.#cloakAnchor.position.set(cx + deltaX, collarY, baseZ + deltaZ + cloakExplode);
    const ribZ = baseZ - 0.014;
    const ribDropY = (this.#baseCollarY / 0.575) * 0.027;
    this.#ribbonLeftAnchor.position.set(cx - spreadX + deltaX, collarY - ribDropY, ribZ + deltaZ + ribbonExplode);
    this.#ribbonRightAnchor.position.set(cx + spreadX + deltaX, collarY - ribDropY, ribZ + deltaZ + ribbonExplode);
    this.#haloGroup.position.set(hx + deltaX, this.#baseCollarY + hy + deltaY, baseZ - 0.095 + deltaZ + haloExplode);
  }

  /** Step cloth physics and halo rotation once per animation frame. */
  update(dt: number, settings: ClothPhysicsSettings): void {
    this.#simTime += dt;
    if (this.#gust > 0.002) {
      this.#gust *= Math.pow(0.24, dt);
      if (this.#gust < 0.005) this.#gust = 0;
    }

    this.root.updateMatrixWorld(true);
    this.#syncAnchors(settings.explodeZ);
    this.root.updateMatrixWorld(true);

    this.#cloak.mesh.visible = settings.showCloak;
    this.#cloak.wire.visible = settings.showCloak && settings.wireframe;
    this.#ribbonL.mesh.visible = settings.showRibbons;
    this.#ribbonL.wire.visible = settings.showRibbons && settings.wireframe;
    this.#ribbonR.mesh.visible = settings.showRibbons;
    this.#ribbonR.wire.visible = settings.showRibbons && settings.wireframe;
    this.#haloGroup.visible = settings.showHalo;
    this.#haloWire.visible = settings.showHalo && settings.wireframe;
    if (this.#colliderDebug) this.#colliderDebug.visible = Boolean(settings.showCollider);

    this.#bodyCenter.set(0, this.#baseCollarY * 0.65, 0.0).applyMatrix4(this.root.matrixWorld);
    const activeRadius = settings.explodeZ > 0.08 ? this.#bodyRadius * 0.35 : this.#bodyRadius;

    if (settings.showCloak) {
      this.#anchorMat.copy(this.#cloakAnchor.matrixWorld);
      this.#cloak.step(
        dt,
        this.#simTime,
        this.#anchorMat,
        this.root.matrixWorld,
        this.#bodyCenter,
        activeRadius,
        settings,
        this.#gust,
        this.spec.clothWeight,
        0,
        this.#backField,
      );
    }

    if (settings.showRibbons) {
      this.#anchorMat.copy(this.#ribbonLeftAnchor.matrixWorld);
      this.#ribbonL.step(
        dt,
        this.#simTime,
        this.#anchorMat,
        this.root.matrixWorld,
        this.#bodyCenter,
        activeRadius * 0.9,
        settings,
        this.#gust * 1.25,
        this.spec.clothWeight * 0.55,
        1.1,
        this.#backField,
      );
      this.#anchorMat.copy(this.#ribbonRightAnchor.matrixWorld);
      this.#ribbonR.step(
        dt,
        this.#simTime,
        this.#anchorMat,
        this.root.matrixWorld,
        this.#bodyCenter,
        activeRadius * 0.9,
        settings,
        this.#gust * 1.25,
        this.spec.clothWeight * 0.55,
        2.9,
        this.#backField,
      );
    }

    if (settings.showHalo) {
      const spin = this.spec.haloSpeed * (1 + settings.windStrength * 0.35 + this.#gust * 2.4);
      this.#haloAngle += spin * dt;
      this.#haloMesh.rotation.z = this.#haloAngle;
      this.#haloWire.rotation.z = this.#haloAngle;
      this.#haloGroup.rotation.x = Math.sin(this.#simTime * 1.2) * 0.05;
      this.#haloGroup.rotation.y = Math.cos(this.#simTime * 0.9) * 0.07;
      this.#haloGroup.position.y += Math.sin(this.#simTime * 1.8) * 0.015;
    }
  }

  dispose(): void {
    this.#cloak.dispose();
    this.#ribbonL.dispose();
    this.#ribbonR.dispose();
    this.#haloMesh.geometry.dispose();
    (this.#haloMesh.material as MeshBasicMaterial).dispose();
    this.#haloWire.geometry.dispose();
    (this.#haloWire.material as LineBasicMaterial).dispose();
    if (this.#colliderDebug) {
      this.#colliderDebug.geometry.dispose();
      (this.#colliderDebug.material as MeshBasicMaterial).dispose();
    }
  }
}

const texLoader = new TextureLoader();
const texCache = new Map<string, Promise<Texture>>();

/** Cached sRGB texture loader for NB3 RGBA WebP/PNG layer textures. */
export function loadNB3Texture(url: string): Promise<Texture> {
  let p = texCache.get(url);
  if (!p) {
    p = new Promise<Texture>((resolve, reject) => {
      texLoader.load(
        url,
        (t) => {
          t.colorSpace = SRGBColorSpace;
          t.needsUpdate = true;
          resolve(t);
        },
        undefined,
        reject,
      );
    });
    texCache.set(url, p);
  }
  return p;
}

/** Load all 3 layer textures concurrently and instantiate an {@link NB3HeroRig}. */
export async function createNB3HeroRig(spec: NB3RigSpec): Promise<NB3HeroRig> {
  const [cloak, halo, ribbon] = await Promise.all([
    loadNB3Texture(spec.textures.cloak),
    loadNB3Texture(spec.textures.halo),
    loadNB3Texture(spec.textures.ribbon),
  ]);
  return new NB3HeroRig(spec, { cloak, halo, ribbon });
}
