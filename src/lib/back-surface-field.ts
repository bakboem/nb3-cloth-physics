import {
  BufferAttribute,
  BufferGeometry,
  Matrix4,
  Mesh,
  Object3D,
  SkinnedMesh,
  Vector3,
} from 'three';

/** Optional proportion-aware sampling bounds for {@link BackSurfaceField.fromHero}. */
export interface BackSurfaceOptions {
  heroHeight?: number;
  excludeNodes?: Object3D[];
  /** Explicit head/hair cutoff Y in root-local meters (overrides default `heroHeight * 0.745`). */
  headCutoffY?: number;
  /** Anatomical upper-torso half-width in meters; filters out outstretched T-pose arms. */
  torsoHalfWidth?: number;
  /** Anatomical collar height in meters; locates the arm exclusion band accurately. */
  collarY?: number;
}

/**
 * 2.5D/3D back-surface heightfield sampled directly from a posed Three.js
 * `SkinnedMesh` (or static `Mesh`) in character-root local space.
 *
 * Used by {@link VerletClothSheet} to:
 * 1. Conform the cloth rest surface tightly onto the character's real shoulder blades,
 *    spine, lower-back curve, and hips without manual per-model Z tuning.
 * 2. Perform O(1) per-vertex back-surface anti-clipping collision instead of a coarse cylinder.
 */
export class BackSurfaceField {
  readonly nx = 24;
  readonly ny = 36;
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;

  /** Smoothed 3D back-drape depth grid (wraps forward outside body silhouette). */
  readonly drapeZ: Float32Array;
  /** Conservative collision depth grid (valid only inside body silhouette; `+10` sentinel outside). */
  readonly colliderZ: Float32Array;
  /** Rear-most spine Z per height row. */
  readonly spineZ: Float32Array;
  /** Detected body half-width per height row. */
  readonly rowHalfW: Float32Array;

  private constructor(
    drapeZ: Float32Array,
    colliderZ: Float32Array,
    spineZ: Float32Array,
    rowHalfW: Float32Array,
    bounds: { minX: number; maxX: number; minY: number; maxY: number },
  ) {
    this.drapeZ = drapeZ;
    this.colliderZ = colliderZ;
    this.spineZ = spineZ;
    this.rowHalfW = rowHalfW;
    this.minX = bounds.minX;
    this.maxX = bounds.maxX;
    this.minY = bounds.minY;
    this.maxY = bounds.maxY;
  }

  /** Sample the posed 3D back surface of `heroModel` relative to `rootWorldMatrix`. */
  static fromHero(
    heroModel: Object3D,
    rootWorldMatrix: Matrix4,
    heroHeightOrOptions: number | BackSurfaceOptions = 1.82,
    excludeNodesArg: Object3D[] = [],
  ): BackSurfaceField {
    const opts: BackSurfaceOptions =
      typeof heroHeightOrOptions === 'number'
        ? { heroHeight: heroHeightOrOptions, excludeNodes: excludeNodesArg }
        : heroHeightOrOptions;
    const heroHeight = opts.heroHeight ?? 1.82;
    const excludeNodes = opts.excludeNodes ?? excludeNodesArg;
    const headCutoffY = opts.headCutoffY ?? heroHeight * 0.745;
    const halfX = opts.torsoHalfWidth !== undefined ? Math.max(0.46, Math.min(0.95, opts.torsoHalfWidth * 1.55)) : 0.46;
    const nx = 24;
    const ny = 36;
    const minX = -halfX;
    const maxX = halfX;
    const minY = Math.max(0.02, Math.min(0.04, heroHeight * 0.022));
    const maxY = Math.max(1.48, headCutoffY + heroHeight * 0.06);
    const total = nx * ny;
    const INF = 10.0;

    const rawZ = new Float32Array(total).fill(INF);
    const hasHit = new Uint8Array(total);

    const invRoot = new Matrix4().copy(rootWorldMatrix).invert();
    const v = new Vector3();

    const armCutoffY = opts.collarY !== undefined ? opts.collarY - heroHeight * 0.06 : heroHeight * 0.6;
    const lowerArmXLimit = opts.torsoHalfWidth !== undefined ? Math.max(0.24, opts.torsoHalfWidth * 1.12) : 0.31;
    const tPoseArmXLimit = opts.torsoHalfWidth !== undefined ? Math.max(0.28, opts.torsoHalfWidth * 1.28) : Infinity;

    const isExcluded = (node: Object3D): boolean => {
      if (excludeNodes.length === 0) return false;
      for (let p: Object3D | null = node; p; p = p.parent) {
        if (excludeNodes.includes(p)) return true;
      }
      return false;
    };

    heroModel.updateMatrixWorld(true);
    heroModel.traverse((node) => {
      const sk = node as SkinnedMesh;
      const m = node as Mesh;
      if (!m.isMesh || !m.visible || isExcluded(node)) return;
      const pos = m.geometry?.attributes?.position;
      if (!pos) return;
      if (sk.isSkinnedMesh) sk.skeleton.update();

      for (let i = 0; i < pos.count; i++) {
        if (sk.isSkinnedMesh) {
          sk.getVertexPosition(i, v);
        } else {
          v.fromBufferAttribute(pos, i);
        }
        v.applyMatrix4(m.matrixWorld).applyMatrix4(invRoot);

        if (v.y < minY || v.y > headCutoffY || v.x < minX || v.x > maxX) continue;
        if (v.z > 0.06) continue;
        // Ignore outstretched T-pose arms & outer hanging forearms/hands
        if (Math.abs(v.x) > tPoseArmXLimit) continue;
        if (v.y < armCutoffY && Math.abs(v.x) > lowerArmXLimit) continue;

        const ix = Math.max(0, Math.min(nx - 1, Math.floor(((v.x - minX) / (maxX - minX)) * nx)));
        const iy = Math.max(0, Math.min(ny - 1, Math.floor(((v.y - minY) / (maxY - minY)) * ny)));
        const idx = iy * nx + ix;
        if (v.z < rawZ[idx]!) rawZ[idx] = v.z;
        hasHit[idx] = 1;
      }
    });

    // 1) Center-spine Z and half-width per row
    const spineZ = new Float32Array(ny).fill(INF);
    const rowHalfW = new Float32Array(ny).fill(0.14);
    const maxRowHalfCap = Math.max(0.32, halfX * 0.78);
    for (let iy = 0; iy < ny; iy++) {
      let bestZ = INF;
      let maxAbsX = 0;
      for (let ix = 0; ix < nx; ix++) {
        const idx = iy * nx + ix;
        if (!hasHit[idx]) continue;
        const cx = minX + ((ix + 0.5) / nx) * (maxX - minX);
        if (Math.abs(cx) > maxAbsX) maxAbsX = Math.abs(cx);
        if (Math.abs(cx) <= 0.14 && rawZ[idx]! < bestZ) bestZ = rawZ[idx]!;
      }
      spineZ[iy] = bestZ;
      if (maxAbsX > 0.06) rowHalfW[iy] = Math.min(maxRowHalfCap, maxAbsX);
    }

    let lastValid = -0.11;
    for (let iy = 0; iy < ny; iy++) {
      if (spineZ[iy]! < 1.0) lastValid = spineZ[iy]!;
      else spineZ[iy] = lastValid;
    }
    for (let iy = ny - 1; iy >= 0; iy--) {
      if (spineZ[iy]! < 1.0) lastValid = spineZ[iy]!;
      else spineZ[iy] = lastValid;
    }

    // 1.5) Vertically bridge sparse columns (ensures low-poly meshes with tall torso triangles never have hollow collider bands)
    for (let ix = 0; ix < nx; ix++) {
      let prevIy = -1;
      for (let iy = 0; iy < ny; iy++) {
        const k = iy * nx + ix;
        if (!hasHit[k]) continue;
        if (prevIy >= 0 && iy - prevIy > 1 && iy - prevIy <= 18) {
          const zA = rawZ[prevIy * nx + ix]!;
          const zB = rawZ[k]!;
          for (let my = prevIy + 1; my < iy; my++) {
            const t = (my - prevIy) / (iy - prevIy);
            const mk = my * nx + ix;
            rawZ[mk] = zA + (zB - zA) * t;
            hasHit[mk] = 1;
          }
        }
        prevIy = iy;
      }
    }

    // 2) Flush collision surface: preserve exact sampled rawZ on hit cells (prevents inflated air-gap behind the back)
    //    and dilate by 1 cell only into adjacent empty silhouette cells.
    const colliderZ = new Float32Array(total).fill(INF);
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const idx = iy * nx + ix;
        if (hasHit[idx]) {
          colliderZ[idx] = rawZ[idx]!;
          continue;
        }
        let minV = INF;
        let hitNear = false;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = iy + dy;
          if (yy < 0 || yy >= ny) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = ix + dx;
            if (xx < 0 || xx >= nx) continue;
            const k = yy * nx + xx;
            if (hasHit[k]) {
              hitNear = true;
              if (rawZ[k]! < minV) minV = rawZ[k]!;
            }
          }
        }
        if (hitNear) colliderZ[idx] = minV;
      }
    }

    // 3) Smooth 3D drape field curving gently forward outside body flanks
    const drapeZ = new Float32Array(total);
    for (let iy = 0; iy < ny; iy++) {
      const sz = spineZ[iy]!;
      const hw = rowHalfW[iy]!;
      for (let ix = 0; ix < nx; ix++) {
        const idx = iy * nx + ix;
        const cx = minX + ((ix + 0.5) / nx) * (maxX - minX);
        if (colliderZ[idx]! < 1.0) {
          drapeZ[idx] = colliderZ[idx]!;
        } else {
          const beyond = Math.max(0, Math.abs(cx) - hw * 0.82);
          drapeZ[idx] = sz + Math.min(0.11, beyond * 0.42);
        }
      }
    }

    const tmp = new Float32Array(total);
    for (let pass = 0; pass < 2; pass++) {
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          let sum = 0;
          let wsum = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const yy = Math.max(0, Math.min(ny - 1, iy + dy));
            for (let dx = -1; dx <= 1; dx++) {
              const xx = Math.max(0, Math.min(nx - 1, ix + dx));
              const w = dx === 0 && dy === 0 ? 4 : dx === 0 || dy === 0 ? 2 : 1;
              sum += drapeZ[yy * nx + xx]! * w;
              wsum += w;
            }
          }
          tmp[iy * nx + ix] = sum / wsum;
        }
      }
      drapeZ.set(tmp);
    }

    for (let i = 0; i < total; i++) {
      if (colliderZ[i]! < 1.0 && drapeZ[i]! > colliderZ[i]!) {
        drapeZ[i] = colliderZ[i]!;
      }
    }

    return new BackSurfaceField(drapeZ, colliderZ, spineZ, rowHalfW, { minX, maxX, minY, maxY });
  }

  sampleDrapeZ(lx: number, ly: number): number {
    const fx = Math.max(0, Math.min(this.nx - 1.001, ((lx - this.minX) / (this.maxX - this.minX)) * this.nx - 0.5));
    const fy = Math.max(0, Math.min(this.ny - 1.001, ((ly - this.minY) / (this.maxY - this.minY)) * this.ny - 0.5));
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = Math.min(this.nx - 1, x0 + 1);
    const y1 = Math.min(this.ny - 1, y0 + 1);
    const tx = fx - x0;
    const ty = fy - y0;

    const z00 = this.drapeZ[y0 * this.nx + x0]!;
    const z10 = this.drapeZ[y0 * this.nx + x1]!;
    const z01 = this.drapeZ[y1 * this.nx + x0]!;
    const z11 = this.drapeZ[y1 * this.nx + x1]!;
    const z0 = z00 + (z10 - z00) * tx;
    const z1 = z01 + (z11 - z01) * tx;
    return z0 + (z1 - z0) * ty;
  }

  sampleSpineZ(ly: number): number {
    const fy = Math.max(0, Math.min(this.ny - 1.001, ((ly - this.minY) / (this.maxY - this.minY)) * this.ny - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(this.ny - 1, y0 + 1);
    const ty = fy - y0;
    return this.spineZ[y0]! + (this.spineZ[y1]! - this.spineZ[y0]!) * ty;
  }

  sampleColliderZ(lx: number, ly: number): number | null {
    if (lx < this.minX || lx > this.maxX || ly < this.minY || ly > this.maxY) return null;
    const ix = Math.max(0, Math.min(this.nx - 1, Math.floor(((lx - this.minX) / (this.maxX - this.minX)) * this.nx)));
    const iy = Math.max(0, Math.min(this.ny - 1, Math.floor(((ly - this.minY) / (this.maxY - this.minY)) * this.ny)));
    const z = this.colliderZ[iy * this.nx + ix]!;
    return z < 1.0 ? z : null;
  }

  /** Build a wireframe `BufferGeometry` visualizing the active sampled back-surface collider cells. */
  buildDebugGeometry(): BufferGeometry {
    const positions: number[] = [];
    const indices: number[] = [];
    const vertIdx = new Int32Array(this.nx * this.ny).fill(-1);

    let count = 0;
    for (let iy = 0; iy < this.ny; iy++) {
      const cy = this.minY + ((iy + 0.5) / this.ny) * (this.maxY - this.minY);
      for (let ix = 0; ix < this.nx; ix++) {
        const k = iy * this.nx + ix;
        const cz = this.colliderZ[k]!;
        if (cz >= 1.0) continue;
        const cx = this.minX + ((ix + 0.5) / this.nx) * (this.maxX - this.minX);
        positions.push(cx, cy, cz - 0.008);
        vertIdx[k] = count++;
      }
    }

    for (let iy = 0; iy < this.ny - 1; iy++) {
      for (let ix = 0; ix < this.nx - 1; ix++) {
        const a = vertIdx[iy * this.nx + ix]!;
        const b = vertIdx[iy * this.nx + ix + 1]!;
        const c = vertIdx[(iy + 1) * this.nx + ix]!;
        const d = vertIdx[(iy + 1) * this.nx + ix + 1]!;
        if (a >= 0 && b >= 0 && d >= 0) indices.push(a, b, d);
        if (a >= 0 && d >= 0 && c >= 0) indices.push(a, d, c);
      }
    }

    const geo = new BufferGeometry();
    geo.setAttribute('position', new BufferAttribute(new Float32Array(positions), 3));
    geo.setIndex(indices);
    return geo;
  }
}
