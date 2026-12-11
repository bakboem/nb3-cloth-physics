import {
  BufferAttribute,
  BufferGeometry,
  Color,
  DoubleSide,
  LineBasicMaterial,
  LineSegments,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  Texture,
  Vector3,
} from 'three';
import type { BackSurfaceField } from './back-surface-field';

/** Distance constraint connecting two cloth particles. */
export interface ClothSpring {
  readonly a: number;
  readonly b: number;
  rest: number;
}

/** Real-time simulation parameters for {@link VerletClothSheet}. */
export interface ClothPhysicsSettings {
  /** Base wind strength (`0..1.6`, default ~`0.18` for calm back-hugging drape). */
  windStrength: number;
  /** Wind azimuth in degrees (`-180..180`; `0` blows straight backward along `-Z`). */
  windAngleDeg: number;
  /** Gravity intensity multiplier (`0..1.4`, default ~`0.65`). */
  gravity: number;
  /** Spring stiffness & rest-shape guidance (`0.15..1.0`, default ~`0.62`). */
  stiffness: number;
  /** Z-axis layer explosion factor (`0..1`, `0` = normal worn fit). */
  explodeZ: number;
  /** Show live 3D triangulation wireframe overlay. */
  wireframe: boolean;
  /** Toggle cloak layer visibility. */
  showCloak: boolean;
  /** Toggle 360° gyro back-halo visibility. */
  showHalo: boolean;
  /** Toggle twin shoulder ribbons visibility. */
  showRibbons: boolean;
  /** Show debug visualization of the sampled 3D BackSurfaceField collider mesh. */
  showCollider?: boolean;
}

/** Construction options for a single {@link VerletClothSheet}. */
export interface VerletClothOptions {
  /** Cloth diffuse/alpha RGBA texture (null allowed for headless/unit-test usage). */
  texture: Texture | null;
  /** Full bottom width in meters. */
  width: number;
  /** Total height from top pinned collar to bottom hem in meters. */
  height: number;
  /** Horizontal subdivisions (e.g. `14` for showcase, `8` for mobile combat LOD). */
  cols: number;
  /** Vertical subdivisions (e.g. `18` for showcase, `10` for mobile combat LOD). */
  rows: number;
  /** Subtle backward shoulder-blade clearance curve along edges in meters. */
  curveDepth?: number;
  /** Hex color for the live 3D wireframe overlay. */
  wireColor?: string;
  /** Number of top rows rigidly pinned to the character anchor (`>= 1`). */
  pinRows?: number;
  /** Top width ratio relative to full bottom width (`0.3..1.0`). */
  taperTop?: number;
  /** Number of Gauss-Seidel distance constraint iterations per frame. */
  constraintIterations?: number;
  /** Minimum world-space Y floor height so hems never clip underground. */
  minGroundY?: number;
}

/**
 * Lightweight 3D world-space Verlet cloth solver for Three.js.
 *
 * Key properties:
 * - Zero per-frame heap allocations inside {@link step}.
 * - Structural, shear, and 2-hop bending distance springs prevent cloth collapse.
 * - {@link conformToBackSurface} sculpts the rest sheet onto a hero's real 3D back contour with volumetric side-wrap & pleats.
 * - Per-vertex {@link BackSurfaceField} anti-clipping collision (with tapered-capsule fallback) prevents body penetration at any angle.
 */
export class VerletClothSheet {
  readonly cols: number;
  readonly rows: number;
  readonly width: number;
  readonly height: number;
  readonly taperTop: number;
  readonly count: number;
  readonly localRest: Float32Array;
  readonly cur: Float32Array;
  readonly prev: Float32Array;
  readonly invMass: Float32Array;
  readonly springs: ClothSpring[] = [];
  readonly wireIndices: Uint16Array;

  readonly geo: BufferGeometry;
  readonly mesh: Mesh;
  readonly wireGeo: BufferGeometry;
  readonly wire: LineSegments;

  readonly #iterations: number;
  readonly #minGroundY: number;
  readonly #tmpA = new Vector3();
  readonly #tmpB = new Vector3();
  readonly #tmpAnchor = new Vector3();
  readonly #invRoot = new Matrix4();
  #initialized = false;

  constructor(opts: VerletClothOptions) {
    const {
      texture,
      width,
      height,
      cols,
      rows,
      curveDepth = 0.032,
      wireColor = '#f26422',
      pinRows = 2,
      taperTop = 0.78,
      constraintIterations = 5,
      minGroundY = 0.035,
    } = opts;

    this.cols = cols;
    this.rows = rows;
    this.width = width;
    this.height = height;
    this.taperTop = taperTop;
    this.count = (cols + 1) * (rows + 1);
    this.#iterations = Math.max(1, constraintIterations);
    this.#minGroundY = minGroundY;

    this.localRest = new Float32Array(this.count * 3);
    this.cur = new Float32Array(this.count * 3);
    this.prev = new Float32Array(this.count * 3);
    this.invMass = new Float32Array(this.count);

    const uvs = new Float32Array(this.count * 2);
    const triIndices: number[] = [];
    const edgeSet = new Set<number>();
    const wirePairs: number[] = [];

    const addSpring = (a: number, b: number, addWire: boolean) => {
      const i = Math.min(a, b);
      const j = Math.max(a, b);
      const key = i * 65536 + j;
      if (!edgeSet.has(key)) {
        edgeSet.add(key);
        const dx = this.localRest[j * 3]! - this.localRest[i * 3]!;
        const dy = this.localRest[j * 3 + 1]! - this.localRest[i * 3 + 1]!;
        const dz = this.localRest[j * 3 + 2]! - this.localRest[i * 3 + 2]!;
        this.springs.push({ a: i, b: j, rest: Math.hypot(dx, dy, dz) });
        if (addWire) wirePairs.push(i, j);
      }
    };

    for (let r = 0; r <= rows; r++) {
      const v = r / rows;
      const rowScale = taperTop + (1.0 - taperTop) * Math.pow(v, 0.82);
      for (let c = 0; c <= cols; c++) {
        const u = c / cols;
        const idx = r * (cols + 1) + c;
        const nx = (u - 0.5) * 2.0;
        const lx = nx * (width * 0.5) * rowScale;
        const ly = -v * height;
        const shoulderClear = -(1 - v * 0.7) * curveDepth * (nx * nx);
        const drapeBack = -v * 0.008;
        const lz = drapeBack + shoulderClear;

        this.localRest[idx * 3] = lx;
        this.localRest[idx * 3 + 1] = ly;
        this.localRest[idx * 3 + 2] = lz;

        uvs[idx * 2] = u;
        uvs[idx * 2 + 1] = 1.0 - v;

        if (r < pinRows) {
          this.invMass[idx] = 0;
        } else {
          const flex = Math.pow((r - pinRows + 1) / (rows - pinRows + 1), 1.35);
          this.invMass[idx] = Math.min(1, 0.1 + flex * 0.9);
        }
      }
    }

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i00 = r * (cols + 1) + c;
        const i10 = i00 + 1;
        const i01 = i00 + (cols + 1);
        const i11 = i01 + 1;
        triIndices.push(i00, i01, i11, i00, i11, i10);

        addSpring(i00, i10, true);
        addSpring(i00, i01, true);
        addSpring(i10, i11, true);
        addSpring(i01, i11, true);
        addSpring(i00, i11, true);
        addSpring(i10, i01, false);
      }
    }

    for (let r = 0; r <= rows; r++) {
      for (let c = 0; c <= cols; c++) {
        const i = r * (cols + 1) + c;
        if (c + 2 <= cols) addSpring(i, i + 2, false);
        if (r + 2 <= rows) addSpring(i, i + 2 * (cols + 1), false);
      }
    }

    this.geo = new BufferGeometry();
    this.geo.setAttribute('position', new BufferAttribute(new Float32Array(this.localRest), 3));
    this.geo.setAttribute('uv', new BufferAttribute(uvs, 2));
    this.geo.setIndex(triIndices);

    const mat = new MeshBasicMaterial({
      ...(texture ? { map: texture } : {}),
      color: texture ? 0xffffff : new Color(wireColor),
      transparent: true,
      alphaTest: 0.03,
      side: DoubleSide,
      depthWrite: true,
    });
    this.mesh = new Mesh(this.geo, mat);
    this.mesh.frustumCulled = false;

    this.wireIndices = new Uint16Array(wirePairs);
    this.wireGeo = new BufferGeometry();
    this.wireGeo.setAttribute('position', this.geo.getAttribute('position'));
    this.wireGeo.setIndex(new BufferAttribute(this.wireIndices, 1));
    const wireMat = new LineBasicMaterial({
      color: new Color(accentHexOrDefault(wireColor)),
      transparent: true,
      opacity: 0.78,
      depthTest: true,
    });
    this.wire = new LineSegments(this.wireGeo, wireMat);
    this.wire.visible = false;
    this.wire.frustumCulled = false;
  }

  /**
   * Sculpt the cloth rest surface directly onto a sampled {@link BackSurfaceField}:
   * - Collar rows hug the upper shoulder blades (~8–10mm clearance, zero floating gap);
   * - Mid/lower sections follow the spine-to-hip S-curve smoothly;
   * - Side flanks wrap gently forward (`+Z`) with vertical pleats so 90° side views show true 3D volume.
   */
  conformToBackSurface(
    field: BackSurfaceField,
    anchorLocalX: number,
    anchorLocalY: number,
    anchorLocalZ: number,
    sideWrapForward = 0.072,
    pleatDepth = 0.015,
  ): void {
    const topSpineZ = field.sampleSpineZ(anchorLocalY);
    let hipPeakZ = topSpineZ;
    for (let y = anchorLocalY - 0.12; y >= Math.max(0.45, anchorLocalY - 0.72); y -= 0.06) {
      const sz = field.sampleSpineZ(y);
      if (sz < hipPeakZ) hipPeakZ = sz;
    }

    for (let r = 0; r <= this.rows; r++) {
      const v = r / this.rows;
      const rowScale = this.taperTop + (1.0 - this.taperTop) * Math.pow(v, 0.82);
      const worldY = anchorLocalY - v * this.height;

      for (let c = 0; c <= this.cols; c++) {
        const u = c / this.cols;
        const idx = r * (this.cols + 1) + c;
        const nx = (u - 0.5) * 2.0;
        const absNx = Math.abs(nx);
        const lx = nx * (this.width * 0.5) * rowScale;
        const ly = -v * this.height;
        const worldX = anchorLocalX + lx;

        const surfZ = field.sampleDrapeZ(worldX, worldY) - (0.006 + v * 0.003);
        const tangentZ = topSpineZ + (hipPeakZ - topSpineZ) * Math.min(1, v * 1.65) - 0.008;
        const surfaceFollow = Math.max(0.55, 1.0 - Math.pow(v, 1.35) * 0.42);
        let worldZ = surfZ * surfaceFollow + tangentZ * (1.0 - surfaceFollow);

        // Volumetric forward flank wrap + sculpted vertical folds
        const wrapWeight = Math.pow(absNx, 1.75) * (0.45 + 0.55 * Math.sin(v * Math.PI * 0.85));
        worldZ += sideWrapForward * wrapWeight;

        const pleat = -pleatDepth * Math.cos(nx * Math.PI * 2.5) * Math.pow(v, 0.75) * (1.0 - absNx * 0.25);
        worldZ += pleat;

        const colZ = field.sampleColliderZ(worldX, worldY);
        if (colZ !== null) {
          const safeMaxZ = colZ - (r < 2 ? 0.007 : 0.008);
          if (worldZ > safeMaxZ) worldZ = safeMaxZ;
        }

        this.localRest[idx * 3] = lx;
        this.localRest[idx * 3 + 1] = ly;
        this.localRest[idx * 3 + 2] = worldZ - anchorLocalZ;
      }
    }

    for (let s = 0; s < this.springs.length; s++) {
      const sp = this.springs[s]!;
      const oa = sp.a * 3;
      const ob = sp.b * 3;
      const dx = this.localRest[ob]! - this.localRest[oa]!;
      const dy = this.localRest[ob + 1]! - this.localRest[oa + 1]!;
      const dz = this.localRest[ob + 2]! - this.localRest[oa + 2]!;
      sp.rest = Math.hypot(dx, dy, dz);
    }
  }

  /** Immediately snap all particles and velocities to the rest surface at `anchorWorldMatrix`. */
  reset(anchorWorldMatrix: Matrix4): void {
    for (let i = 0; i < this.count; i++) {
      const o = i * 3;
      this.#tmpA.set(this.localRest[o]!, this.localRest[o + 1]!, this.localRest[o + 2]!);
      this.#tmpA.applyMatrix4(anchorWorldMatrix);
      this.cur[o] = this.#tmpA.x;
      this.cur[o + 1] = this.#tmpA.y;
      this.cur[o + 2] = this.#tmpA.z;
      this.prev[o] = this.#tmpA.x;
      this.prev[o + 1] = this.#tmpA.y;
      this.prev[o + 2] = this.#tmpA.z;
    }
    this.#initialized = true;
  }

  /**
   * Advance the Verlet simulation by `dt` seconds and write root-local positions
   * back to `this.geo.attributes.position`.
   */
  step(
    dt: number,
    time: number,
    anchorWorldMatrix: Matrix4,
    rootWorldMatrix: Matrix4,
    bodyCenterWorld: Vector3,
    bodyRadius: number,
    settings: ClothPhysicsSettings,
    gustStrength: number,
    weightScale: number,
    phaseOffset = 0,
    backField: BackSurfaceField | null = null,
  ): void {
    if (!this.#initialized) this.reset(anchorWorldMatrix);

    const safeDt = Math.min(Math.max(dt, 0.001), 0.033);
    const dt2 = safeDt * safeDt;
    const damping = 0.915;

    const windRad = (settings.windAngleDeg * Math.PI) / 180;
    const wxBase = Math.sin(windRad);
    const wzBase = -Math.cos(windRad);
    const windMag = (0.04 + settings.windStrength * 1.15 + gustStrength * 11.5) * (1.2 - weightScale * 0.4);
    const gravY = -(4.4 + settings.gravity * 5.6) * (0.72 + weightScale * 0.58);

    // 1) World-space Verlet integration
    for (let i = 0; i < this.count; i++) {
      const m = this.invMass[i]!;
      const o = i * 3;
      this.#tmpAnchor.set(this.localRest[o]!, this.localRest[o + 1]!, this.localRest[o + 2]!);
      this.#tmpAnchor.applyMatrix4(anchorWorldMatrix);

      if (m <= 0) {
        this.cur[o] = this.#tmpAnchor.x;
        this.cur[o + 1] = this.#tmpAnchor.y;
        this.cur[o + 2] = this.#tmpAnchor.z;
        this.prev[o] = this.#tmpAnchor.x;
        this.prev[o + 1] = this.#tmpAnchor.y;
        this.prev[o + 2] = this.#tmpAnchor.z;
        continue;
      }

      const cx = this.cur[o]!;
      const cy = this.cur[o + 1]!;
      const cz = this.cur[o + 2]!;
      let vx = (cx - this.prev[o]!) * damping;
      let vy = (cy - this.prev[o + 1]!) * damping;
      let vz = (cz - this.prev[o + 2]!) * damping;
      // Soft speed cap prevents supersonic folding on violent mouse flicks while preserving full heroic spin-whip inertia
      const vLen = Math.hypot(vx, vy, vz);
      const maxStep = 3.2 * safeDt;
      if (vLen > maxStep) {
        const s = maxStep / vLen;
        vx *= s;
        vy *= s;
        vz *= s;
      }
      this.prev[o] = cx;
      this.prev[o + 1] = cy;
      this.prev[o + 2] = cz;

      const rowFrac = Math.floor(i / (this.cols + 1)) / this.rows;
      const colFrac = (i % (this.cols + 1)) / this.cols;

      const wave1 = Math.sin(time * 3.4 - rowFrac * 6.5 + colFrac * 3.4 + phaseOffset);
      const wave2 = Math.cos(time * 5.8 - rowFrac * 9.8 - colFrac * 4.2 + phaseOffset * 1.7);
      const flutter = 0.58 * wave1 + 0.42 * wave2;
      const hemWindMask = Math.pow(rowFrac, 1.55);

      const guideK = (5.8 + settings.stiffness * 9.2) * Math.pow(1.0 - rowFrac * 0.52, 1.05);
      const ax =
        (wxBase * windMag * hemWindMask * (0.55 + 0.45 * flutter) +
          flutter * hemWindMask * (0.28 + settings.windStrength * 1.05)) *
          m +
        (this.#tmpAnchor.x - cx) * guideK;
      const ay =
        (gravY + wave2 * 0.25 * settings.windStrength * hemWindMask + gustStrength * 2.2 * rowFrac) * m +
        (this.#tmpAnchor.y - cy) * guideK * 0.8;
      const az =
        (wzBase * windMag * hemWindMask * (0.62 + 0.38 * wave1) +
          Math.abs(flutter) * 0.2 * settings.windStrength * hemWindMask) *
          m +
        (this.#tmpAnchor.z - cz) * guideK;

      this.cur[o] = cx + vx + ax * dt2;
      this.cur[o + 1] = cy + vy + ay * dt2;
      this.cur[o + 2] = cz + vz + az * dt2;
    }

    // 2) Iterative distance constraints + zero-interference anti-inversion + exact 3D BackSurfaceField anti-clipping
    this.#invRoot.copy(rootWorldMatrix).invert();
    const stiffFactor = 0.48 + settings.stiffness * 0.42;
    const useExactField = backField !== null && settings.explodeZ <= 0.08;
    const wCols = this.cols + 1;
    const re = rootWorldMatrix.elements;
    const rxX = re[0]!, rxY = re[1]!, rxZ = re[2]!;
    const rxLen = Math.hypot(rxX, rxY, rxZ) || 1;
    const rux = rxX / rxLen, ruy = rxY / rxLen, ruz = rxZ / rxLen;

    for (let it = 0; it < this.#iterations; it++) {
      for (let s = 0; s < this.springs.length; s++) {
        const sp = this.springs[s]!;
        const ma = this.invMass[sp.a]!;
        const mb = this.invMass[sp.b]!;
        const mSum = ma + mb;
        if (mSum <= 0) continue;

        const oa = sp.a * 3;
        const ob = sp.b * 3;
        const dx = this.cur[ob]! - this.cur[oa]!;
        const dy = this.cur[ob + 1]! - this.cur[oa + 1]!;
        const dz = this.cur[ob + 2]! - this.cur[oa + 2]!;
        const dist = Math.hypot(dx, dy, dz);
        if (dist < 1e-6) continue;

        const diff = ((dist - sp.rest) / dist) * stiffFactor;
        const fa = ma / mSum;
        const fb = mb / mSum;

        this.cur[oa] = this.cur[oa]! + dx * diff * fa;
        this.cur[oa + 1] = this.cur[oa + 1]! + dy * diff * fa;
        this.cur[oa + 2] = this.cur[oa + 2]! + dz * diff * fa;
        this.cur[ob] = this.cur[ob]! - dx * diff * fb;
        this.cur[ob + 1] = this.cur[ob + 1]! - dy * diff * fb;
        this.cur[ob + 2] = this.cur[ob + 2]! - dz * diff * fb;
      }

      // Zero-interference anti-inversion guard:
      // Allows 0°..88° free heroic fly-up & spin-whip, but prevents rows from inverting upside-down into a wad or flipping over the head.
      for (let r = 0; r < this.rows; r++) {
        for (let c = 0; c <= this.cols; c++) {
          const ia = r * wCols + c;
          const ib = ia + wCols;
          if (this.invMass[ib]! <= 0) continue;
          const maxY = this.cur[ia * 3 + 1]! - 0.002;
          if (this.cur[ib * 3 + 1]! > maxY) {
            this.cur[ib * 3 + 1] = maxY;
          }
        }
      }

      // Zero-interference column-uncross guard: only triggers if adjacent columns literally twist/cross inside-out into a knot.
      for (let r = 1; r <= this.rows; r++) {
        for (let c = 0; c < this.cols; c++) {
          const ia = r * wCols + c;
          const ib = ia + 1;
          const ma = this.invMass[ia]!;
          const mb = this.invMass[ib]!;
          if (ma <= 0 && mb <= 0) continue;
          const oa = ia * 3;
          const ob = ib * 3;
          const sideDot =
            (this.cur[ob]! - this.cur[oa]!) * rux +
            (this.cur[ob + 1]! - this.cur[oa + 1]!) * ruy +
            (this.cur[ob + 2]! - this.cur[oa + 2]!) * ruz;
          if (sideDot < 0.003) {
            const push = 0.003 - sideDot;
            const fa = ma / (ma + mb);
            const fb = mb / (ma + mb);
            this.cur[oa] = this.cur[oa]! - rux * push * fa;
            this.cur[oa + 1] = this.cur[oa + 1]! - ruy * push * fa;
            this.cur[oa + 2] = this.cur[oa + 2]! - ruz * push * fa;
            this.cur[ob] = this.cur[ob]! + rux * push * fb;
            this.cur[ob + 1] = this.cur[ob + 1]! + ruy * push * fb;
            this.cur[ob + 2] = this.cur[ob + 2]! + ruz * push * fb;
          }
        }
      }

      for (let i = 0; i < this.count; i++) {
        if (this.invMass[i]! <= 0) continue;
        const o = i * 3;
        if (this.cur[o + 1]! < this.#minGroundY) this.cur[o + 1] = this.#minGroundY;

        if (useExactField) {
          this.#tmpA.set(this.cur[o]!, this.cur[o + 1]!, this.cur[o + 2]!).applyMatrix4(this.#invRoot);
          const surfZ = backField.sampleColliderZ(this.#tmpA.x, this.#tmpA.y);
          if (surfZ !== null && this.#tmpA.z > surfZ - 0.007) {
            this.#tmpA.z = surfZ - 0.007;
            this.#tmpA.applyMatrix4(rootWorldMatrix);
            this.cur[o] = this.#tmpA.x;
            this.cur[o + 1] = this.#tmpA.y;
            this.cur[o + 2] = this.#tmpA.z;
          }
        } else {
          const yNorm = Math.max(0, Math.min(1, (this.cur[o + 1]! - 0.35) / 0.85));
          const localRadius = Math.max(0.088, bodyRadius * (0.56 + 0.44 * yNorm));
          const rx = this.cur[o]! - bodyCenterWorld.x;
          const rz = this.cur[o + 2]! - bodyCenterWorld.z;
          const rDist = Math.hypot(rx, rz);
          if (rDist < localRadius && rDist > 1e-5) {
            const push = localRadius / rDist;
            this.cur[o] = bodyCenterWorld.x + rx * push;
            this.cur[o + 2] = bodyCenterWorld.z + rz * push;
          }
        }
      }
    }

    // 3) Transform solved world positions back into root-local BufferAttribute
    const posAttr = this.geo.getAttribute('position') as BufferAttribute;
    const arr = posAttr.array as Float32Array;
    for (let i = 0; i < this.count; i++) {
      const o = i * 3;
      this.#tmpB.set(this.cur[o]!, this.cur[o + 1]!, this.cur[o + 2]!).applyMatrix4(this.#invRoot);
      arr[o] = this.#tmpB.x;
      arr[o + 1] = this.#tmpB.y;
      arr[o + 2] = this.#tmpB.z;
    }
    posAttr.needsUpdate = true;
  }

  dispose(): void {
    this.geo.dispose();
    this.wireGeo.dispose();
    (this.mesh.material as MeshBasicMaterial).dispose();
    (this.wire.material as LineBasicMaterial).dispose();
  }
}

function accentHexOrDefault(hex: string): string {
  return hex || '#f26422';
}
