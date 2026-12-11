import {
  Box3,
  Matrix4,
  Mesh,
  Object3D,
  SkinnedMesh,
  Vector3,
} from 'three';

/** Detected anatomical dimensions & rig metadata for any arbitrary FBX / GLB / static 3D character. */
export interface BodyProportions {
  /** Total visual height of the posed character in root-local meters. */
  height: number;
  /** Lowest vertex Y in root-local meters. */
  minY: number;
  /** Highest vertex Y in root-local meters. */
  maxY: number;
  /** Anatomical upper-back / collar attachment height in root-local meters. */
  collarY: number;
  /** Ratio `collarY / height` (~0.70 chibi, ~0.75 stylized, ~0.81 realistic). */
  collarRatio: number;
  /** Height above which head/hair/helmet vertices should be excluded from back-surface sampling. */
  headCutoffY: number;
  /** Outer shoulder span in meters (immune to T-pose outstretched arms). */
  shoulderWidth: number;
  /** Ribcage / torso width below the armpits in meters. */
  torsoWidth: number;
  /** Front-to-back torso thickness at chest height in meters. */
  torsoDepth: number;
  /** Rear-most upper-back surface Z coordinate near collar height in root-local meters. */
  backZ: number;
  /** Pelvis / hip height in root-local meters. */
  hipsY: number;
  /** Auto-detected upper-spine bone name for breathing/sway tracking, or `null` for static meshes. */
  spineBoneName: string | null;
  /** Whether measurements used skeletal joints or pure mesh silhouette analysis. */
  source: 'skeleton' | 'silhouette';
  /** High-level body-type classification inferred from head-to-body and shoulder-to-height ratios. */
  archetype: 'realistic' | 'stylized' | 'chibi' | 'bulky';
}

/** Proportional cloak, ribbon, halo, and back-field layout derived from {@link BodyProportions}. */
export interface ProportionalRigLayout {
  heroHeightMeters: number;
  collarY: number;
  headCutoffY: number;
  torsoHalfWidth: number;
  bodyRadius: number;
  spineBoneName?: string;
  /** `[width, height]` of the Verlet cloak sheet in meters. */
  cloakScale: [number, number];
  /** `[x, y, z]` collar offset relative to `heroHeightMeters * 0.575`. */
  cloakOffset: [number, number, number];
  /** `[width, height]` of each shoulder streamer ribbon in meters. */
  ribbonScale: [number, number];
  /** Horizontal half-spread from spine center to left/right shoulder ribbons. */
  ribbonSpreadX: number;
  /** Diameter of the 360° back-halo ring in meters. */
  haloScale: number;
  /** `[x, y, z]` halo center offset relative to `heroHeightMeters * 0.575`. */
  haloOffset: [number, number, number];
}

export interface HumanoidBoneSet {
  spine: Object3D | null;
  neck: Object3D | null;
  head: Object3D | null;
  hips: Object3D | null;
  leftArm: Object3D | null;
  rightArm: Object3D | null;
  leftShoulder: Object3D | null;
  rightShoulder: Object3D | null;
  leftFoot: Object3D | null;
  rightFoot: Object3D | null;
  leftToe: Object3D | null;
  rightToe: Object3D | null;
}

const EXCLUDE_LOWER_ARM = /forearm|lower[_\s.-]?arm|elbow|hand|wrist|finger|thumb|twist|helper|ik/i;
const EXCLUDE_HEAD_END = /top[_\s.-]?end|end$|eye|jaw|tongue|ear|hair|brow|lip|cheek|nose|teeth/i;

function isLeftSide(name: string): boolean {
  return /(?:^|[\s:._-])(left|l)(?:$|[\s:._-]|[A-Z0-9])/i.test(name) || /left/i.test(name);
}

function isRightSide(name: string): boolean {
  return /(?:^|[\s:._-])(right|r)(?:$|[\s:._-]|[A-Z0-9])/i.test(name) || /right/i.test(name);
}

function collectRigNodes(heroModel: Object3D): Object3D[] {
  const seen = new Set<Object3D>();
  const bones: Object3D[] = [];
  const allNodes: Object3D[] = [];
  heroModel.traverse((node) => {
    const sk = node as SkinnedMesh;
    if (sk.isSkinnedMesh && sk.skeleton) {
      for (const b of sk.skeleton.bones) {
        if (!seen.has(b)) {
          seen.add(b);
          bones.push(b);
        }
      }
    }
    if ((node as { isBone?: boolean }).isBone && !seen.has(node)) {
      seen.add(node);
      bones.push(node);
    }
    allNodes.push(node);
  });
  return bones.length > 0 ? bones : allNodes;
}

function pickBest(nodes: Object3D[], score: (name: string) => number): Object3D | null {
  let best: Object3D | null = null;
  let bestScore = 0;
  for (const n of nodes) {
    if (!n.name) continue;
    const s = score(n.name);
    if (s > bestScore || (s === bestScore && s > 0 && best && n.name.length < best.name.length)) {
      bestScore = s;
      best = n;
    }
  }
  return best;
}

/**
 * Locate common humanoid bones across Mixamo, Unreal Engine (UE4/UE5), Unity Humanoid,
 * 3ds Max Biped, Blender Rigify, VRM, and Character Creator naming conventions.
 */
export function findHumanoidBones(heroModel: Object3D): HumanoidBoneSet {
  const nodes = collectRigNodes(heroModel);

  const spine = pickBest(nodes, (name) => {
    if (/ik|ctrl|target|twist|end/i.test(name)) return 0;
    if (/upper[_\s.-]?chest/i.test(name)) return 100;
    if (/spine[_\s.-]?0?3\b|spine\.003\b/i.test(name)) return 96;
    if (/spine[_\s.-]?0?2\b|spine\.002\b/i.test(name)) return 94;
    if (/\bchest\b|chest\d?$/i.test(name)) return 90;
    if (/spine[_\s.-]?0?1\b|spine\.001\b/i.test(name)) return 80;
    if (/spine|torso/i.test(name)) return 70;
    return 0;
  });

  const neck = pickBest(nodes, (name) => {
    if (/ik|ctrl|end|twist/i.test(name)) return 0;
    if (/neck[_\s.-]?0?1\b/i.test(name)) return 95;
    if (/neck/i.test(name)) return 90;
    return 0;
  });

  const head = pickBest(nodes, (name) => {
    if (EXCLUDE_HEAD_END.test(name) || /ik|ctrl/i.test(name)) return 0;
    if (/(?:^|[:._-])head(?:$|[._-]?0?1?$)/i.test(name)) return 100;
    if (/head/i.test(name)) return 70;
    return 0;
  });

  const hips = pickBest(nodes, (name) => {
    if (/ik|ctrl|twist/i.test(name)) return 0;
    if (/hips|pelvis/i.test(name)) return 100;
    if (/(?:^|[:._-])hip$/i.test(name)) return 85;
    return 0;
  });

  const armScore = (name: string, side: 'L' | 'R'): number => {
    if (EXCLUDE_LOWER_ARM.test(name)) return 0;
    const matchSide = side === 'L' ? isLeftSide(name) && !isRightSide(name) : isRightSide(name) && !isLeftSide(name);
    if (!matchSide) return 0;
    if (/upper[_\s.-]?arm|humerus/i.test(name)) return 100;
    if (/(?:left|right|l|r)[_\s.-]?arm\b|\barm[._-]?[lr]\b|shldr/i.test(name)) return 92;
    return 0;
  };

  const shoulderScore = (name: string, side: 'L' | 'R'): number => {
    if (EXCLUDE_LOWER_ARM.test(name)) return 0;
    const matchSide = side === 'L' ? isLeftSide(name) && !isRightSide(name) : isRightSide(name) && !isLeftSide(name);
    if (!matchSide) return 0;
    if (/clavicle|collar/i.test(name)) return 100;
    if (/shoulder/i.test(name)) return 92;
    return 0;
  };

  const footScore = (name: string, side: 'L' | 'R'): number => {
    if (/ik|ctrl|toe|ball|end|twist/i.test(name)) return 0;
    const matchSide = side === 'L' ? isLeftSide(name) && !isRightSide(name) : isRightSide(name) && !isLeftSide(name);
    if (!matchSide) return 0;
    if (/foot|ankle/i.test(name)) return 95;
    return 0;
  };

  const toeScore = (name: string, side: 'L' | 'R'): number => {
    if (/ik|ctrl|twist/i.test(name)) return 0;
    const matchSide = side === 'L' ? isLeftSide(name) && !isRightSide(name) : isRightSide(name) && !isLeftSide(name);
    if (!matchSide) return 0;
    if (/toe[_\s.-]?base|ball|toe0?\b/i.test(name)) return 100;
    if (/toe/i.test(name)) return 85;
    return 0;
  };

  return {
    spine,
    neck,
    head,
    hips,
    leftArm: pickBest(nodes, (n) => armScore(n, 'L')),
    rightArm: pickBest(nodes, (n) => armScore(n, 'R')),
    leftShoulder: pickBest(nodes, (n) => shoulderScore(n, 'L')),
    rightShoulder: pickBest(nodes, (n) => shoulderScore(n, 'R')),
    leftFoot: pickBest(nodes, (n) => footScore(n, 'L')),
    rightFoot: pickBest(nodes, (n) => footScore(n, 'R')),
    leftToe: pickBest(nodes, (n) => toeScore(n, 'L')),
    rightToe: pickBest(nodes, (n) => toeScore(n, 'R')),
  };
}

/** Find the best upper-spine/chest bone across Mixamo, UE, Unity, Biped, Rigify, and VRM rigs. */
export function findBestSpineBone(heroModel: Object3D, preferredName?: string): Object3D | null {
  if (preferredName) {
    const exact = heroModel.getObjectByName(preferredName);
    if (exact) return exact;
  }
  const bones = findHumanoidBones(heroModel);
  return bones.spine ?? bones.neck ?? bones.hips ?? null;
}

/**
 * Inspect posed skeleton joints (toes vs feet, then left vs right shoulder/arm X) to determine
 * whether the character was exported facing `-Z` instead of `+Z`. If clearly backwards, rotates
 * `heroModel` by 180° around Y so the cloak attaches to the character's back instead of chest.
 *
 * @returns `true` if `heroModel` was flipped by 180° around Y.
 */
export function autoOrientCharacter(heroModel: Object3D): boolean {
  heroModel.updateMatrixWorld(true);
  const invParent = heroModel.parent ? new Matrix4().copy(heroModel.parent.matrixWorld).invert() : null;
  const bones = findHumanoidBones(heroModel);
  const stagePos = (obj: Object3D): Vector3 => {
    const p = new Vector3().setFromMatrixPosition(obj.matrixWorld);
    return invParent ? p.applyMatrix4(invParent) : p;
  };

  let shouldFlip = false;
  if ((bones.leftFoot && bones.leftToe) || (bones.rightFoot && bones.rightToe)) {
    let dz = 0;
    let count = 0;
    if (bones.leftFoot && bones.leftToe) {
      dz += stagePos(bones.leftToe).z - stagePos(bones.leftFoot).z;
      count++;
    }
    if (bones.rightFoot && bones.rightToe) {
      dz += stagePos(bones.rightToe).z - stagePos(bones.rightFoot).z;
      count++;
    }
    const avgDz = dz / Math.max(1, count);
    if (avgDz < -0.005) shouldFlip = true;
  } else if (bones.leftArm && bones.rightArm) {
    // Facing +Z with +Y up places anatomical Left on +X and anatomical Right on -X
    const lx = stagePos(bones.leftArm).x;
    const rx = stagePos(bones.rightArm).x;
    if (lx < rx - 0.02) shouldFlip = true;
  } else if (bones.leftShoulder && bones.rightShoulder) {
    const lx = stagePos(bones.leftShoulder).x;
    const rx = stagePos(bones.rightShoulder).x;
    if (lx < rx - 0.015) shouldFlip = true;
  }

  if (shouldFlip) {
    heroModel.rotation.y += Math.PI;
    heroModel.updateMatrixWorld(true);
  }
  return shouldFlip;
}

function isNodeExcluded(node: Object3D, excludeNodes: Object3D[]): boolean {
  if (excludeNodes.length === 0) return false;
  for (let p: Object3D | null = node; p; p = p.parent) {
    if (excludeNodes.includes(p)) return true;
  }
  return false;
}

/**
 * Measure exact posed world-space AABB across both `SkinnedMesh` and static `Mesh` children.
 * Handles centimeter/millimeter/meter FBX & GLB scales reliably.
 */
export function measurePosedBounds(
  model: Object3D,
  excludeNodes: Object3D[] = [],
  referenceWorldMatrix?: Matrix4,
): { minX: number; maxX: number; minY: number; maxY: number; minZ: number; maxZ: number } {
  model.updateMatrixWorld(true);
  const invRef = referenceWorldMatrix ? new Matrix4().copy(referenceWorldMatrix).invert() : null;
  const v = new Vector3();
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;

  model.traverse((node) => {
    const sk = node as SkinnedMesh;
    const m = node as Mesh;
    if (!m.isMesh || !m.visible || isNodeExcluded(node, excludeNodes)) return;
    const pos = m.geometry?.attributes?.position;
    if (!pos) return;
    if (sk.isSkinnedMesh) sk.skeleton.update();
    for (let i = 0; i < pos.count; i++) {
      if (sk.isSkinnedMesh) sk.getVertexPosition(i, v);
      else v.fromBufferAttribute(pos, i);
      v.applyMatrix4(m.matrixWorld);
      if (invRef) v.applyMatrix4(invRef);
      if (v.x < minX) minX = v.x;
      if (v.x > maxX) maxX = v.x;
      if (v.y < minY) minY = v.y;
      if (v.y > maxY) maxY = v.y;
      if (v.z < minZ) minZ = v.z;
      if (v.z > maxZ) maxZ = v.z;
    }
  });

  if (!Number.isFinite(minY)) {
    const box = new Box3().setFromObject(model);
    if (invRef) box.applyMatrix4(invRef);
    return {
      minX: box.min.x, maxX: box.max.x,
      minY: box.min.y, maxY: box.max.y,
      minZ: box.min.z, maxZ: box.max.z,
    };
  }
  return { minX, maxX, minY, maxY, minZ, maxZ };
}

/**
 * Normalize an arbitrary FBX/GLB character's height to `targetHeight` meters, plant its feet at
 * `groundY`, and optionally center X/Z on the parent pivot origin.
 */
export function normalizeHeroModel(
  model: Object3D,
  targetHeight = 1.82,
  centerXZ = true,
  groundY = 0.012,
): number {
  model.position.set(0, 0, 0);
  model.scale.setScalar(1);
  const parentMat = model.parent ? model.parent.matrixWorld : undefined;
  const b0 = measurePosedBounds(model, [], parentMat);
  const rawH = Math.max(1e-4, b0.maxY - b0.minY);
  const scale = targetHeight / rawH;
  model.scale.setScalar(scale);

  const b1 = measurePosedBounds(model, [], parentMat);
  if (Number.isFinite(b1.minY)) {
    model.position.y += groundY - b1.minY;
    if (centerXZ && Number.isFinite(b1.minX) && Number.isFinite(b1.maxX)) {
      model.position.x -= (b1.minX + b1.maxX) * 0.5;
      model.position.z -= (b1.minZ + b1.maxZ) * 0.5;
    }
  }
  model.updateMatrixWorld(true);
  return scale;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * Measure body proportions of any posed Three.js character (FBX, GLB, Mixamo, UE5, Unity, VRM,
 * or static sculpted mesh) relative to `rootWorldMatrix`. Automatically separates torso/shoulder
 * proportions from T-pose outstretched arms so the cloak & ribbons match the hero's exact physique.
 */
export function measureBodyProportions(
  heroModel: Object3D,
  rootWorldMatrix: Matrix4,
  excludeNodes: Object3D[] = [],
): BodyProportions {
  heroModel.updateMatrixWorld(true);
  const invRoot = new Matrix4().copy(rootWorldMatrix).invert();

  // Pass 1: Collect posed vertices in root-local coordinates
  const vertsX: number[] = [];
  const vertsY: number[] = [];
  const vertsZ: number[] = [];
  const v = new Vector3();

  let minY = Infinity;
  let maxY = -Infinity;

  heroModel.traverse((node) => {
    const sk = node as SkinnedMesh;
    const m = node as Mesh;
    if (!m.isMesh || !m.visible || isNodeExcluded(node, excludeNodes)) return;
    const pos = m.geometry?.attributes?.position;
    if (!pos) return;
    if (sk.isSkinnedMesh) sk.skeleton.update();
    // Subsample only ultra-dense >40k-vert sculpts for instant measurement while keeping accuracy
    const stride = pos.count > 40000 ? Math.ceil(pos.count / 25000) : 1;
    for (let i = 0; i < pos.count; i += stride) {
      if (sk.isSkinnedMesh) sk.getVertexPosition(i, v);
      else v.fromBufferAttribute(pos, i);
      v.applyMatrix4(m.matrixWorld).applyMatrix4(invRoot);
      vertsX.push(v.x);
      vertsY.push(v.y);
      vertsZ.push(v.z);
      if (v.y < minY) minY = v.y;
      if (v.y > maxY) maxY = v.y;
    }
  });

  if (!Number.isFinite(minY) || maxY - minY < 1e-4) {
    minY = 0;
    maxY = 1.82;
  }
  const height = maxY - minY;

  // Build 40-slice horizontal profile for silhouette analysis (neck pinch, ribcage, back depth)
  const slices = 40;
  const sliceMinX = new Float32Array(slices).fill(Infinity);
  const sliceMaxX = new Float32Array(slices).fill(-Infinity);
  const sliceCoreMinX = new Float32Array(slices).fill(Infinity);
  const sliceCoreMaxX = new Float32Array(slices).fill(-Infinity);
  const sliceMinZ = new Float32Array(slices).fill(Infinity);
  const sliceMaxZ = new Float32Array(slices).fill(-Infinity);

  const coreBandHalf = height * 0.24;
  for (let i = 0; i < vertsY.length; i++) {
    const vx = vertsX[i]!;
    const vy = vertsY[i]!;
    const vz = vertsZ[i]!;
    const s = Math.max(0, Math.min(slices - 1, Math.floor(((vy - minY) / height) * slices)));
    if (vx < sliceMinX[s]!) sliceMinX[s] = vx;
    if (vx > sliceMaxX[s]!) sliceMaxX[s] = vx;
    if (Math.abs(vx) <= coreBandHalf) {
      if (vx < sliceCoreMinX[s]!) sliceCoreMinX[s] = vx;
      if (vx > sliceCoreMaxX[s]!) sliceCoreMaxX[s] = vx;
      if (vz < sliceMinZ[s]!) sliceMinZ[s] = vz;
      if (vz > sliceMaxZ[s]!) sliceMaxZ[s] = vz;
    }
  }

  // Pass 2: Inspect skeleton joints (if rigged)
  const bones = findHumanoidBones(heroModel);
  const boneLocal = (obj: Object3D | null): Vector3 | null =>
    obj ? new Vector3().setFromMatrixPosition(obj.matrixWorld).applyMatrix4(invRoot) : null;

  const neckP = boneLocal(bones.neck);
  const headP = boneLocal(bones.head);
  const hipsP = boneLocal(bones.hips);
  const lArmP = boneLocal(bones.leftArm);
  const rArmP = boneLocal(bones.rightArm);
  const lShP = boneLocal(bones.leftShoulder);
  const rShP = boneLocal(bones.rightShoulder);
  const spineP = boneLocal(bones.spine);

  const hasRigLandmarks = Boolean(neckP || (lArmP && rArmP) || (lShP && rShP) || headP);
  const source: 'skeleton' | 'silhouette' = hasRigLandmarks ? 'skeleton' : 'silhouette';

  // Determine collarY & headCutoffY
  let collarY: number;
  let headCutoffY: number;
  if (neckP && lArmP && rArmP) {
    const armY = (lArmP.y + rArmP.y) * 0.5;
    collarY = clamp(neckP.y * 0.52 + armY * 0.48, minY + height * 0.58, minY + height * 0.87);
    headCutoffY = Math.max(collarY + height * 0.02, neckP.y + height * 0.012);
  } else if (neckP) {
    collarY = clamp(neckP.y - height * 0.016, minY + height * 0.58, minY + height * 0.87);
    headCutoffY = neckP.y + height * 0.012;
  } else if (lArmP && rArmP) {
    const armY = (lArmP.y + rArmP.y) * 0.5;
    collarY = clamp(armY + height * 0.022, minY + height * 0.58, minY + height * 0.87);
    headCutoffY = collarY + height * 0.028;
  } else if (headP) {
    collarY = clamp(headP.y - height * 0.065, minY + height * 0.58, minY + height * 0.85);
    headCutoffY = headP.y - height * 0.025;
  } else {
    // Silhouette neck-pinch detector: search [0.64H .. 0.90H] for narrowest neck band above wider shoulders
    const sLo = Math.floor(0.64 * slices);
    const sHi = Math.min(slices - 2, Math.floor(0.90 * slices));
    let bestNeckSlice = Math.floor(0.79 * slices);
    let bestNeckW = Infinity;
    for (let s = sLo; s <= sHi; s++) {
      if (!Number.isFinite(sliceMinX[s]!)) continue;
      const w = sliceMaxX[s]! - sliceMinX[s]!;
      // Check that shoulders exist right below this candidate neck slice
      const belowS = Math.max(0, s - 3);
      const belowW = Number.isFinite(sliceMinX[belowS]!) ? sliceMaxX[belowS]! - sliceMinX[belowS]! : w;
      if (belowW > w * 1.18 && w < bestNeckW) {
        bestNeckW = w;
        bestNeckSlice = s;
      }
    }
    const neckY = minY + ((bestNeckSlice + 0.5) / slices) * height;
    collarY = clamp(neckY - height * 0.022, minY + height * 0.62, minY + height * 0.85);
    headCutoffY = neckY + height * 0.008;
  }

  // Determine torsoWidth (ribcage below armpits) & shoulderWidth (immune to T-pose arms!)
  const ribLoY = collarY - height * 0.24;
  const ribHiY = collarY - height * 0.11;
  let ribSum = 0;
  let ribCount = 0;
  for (let s = 0; s < slices; s++) {
    const sy = minY + ((s + 0.5) / slices) * height;
    if (sy < ribLoY || sy > ribHiY) continue;
    const fullW = Number.isFinite(sliceMinX[s]!) ? sliceMaxX[s]! - sliceMinX[s]! : 0;
    const coreW = Number.isFinite(sliceCoreMinX[s]!) ? sliceCoreMaxX[s]! - sliceCoreMinX[s]! : 0;
    // Ignore arms hanging next to ribcage if full width exceeds torso bounds
    const w = fullW > 0 && fullW <= height * 0.36 ? fullW : coreW;
    if (w > height * 0.08) {
      ribSum += w;
      ribCount++;
    }
  }
  const torsoWidth = ribCount > 0 ? clamp(ribSum / ribCount, height * 0.12, height * 0.38) : height * 0.21;

  let shoulderWidth: number;
  if (lArmP && rArmP) {
    const jointSpan = Math.abs(lArmP.x - rArmP.x);
    // Measure upper-chest/pauldron mesh vertices strictly inside jointSpan * 0.78 half-width (blocks T-pose arms)
    let shMinX = Infinity;
    let shMaxX = -Infinity;
    const xCap = Math.max(jointSpan * 0.72, height * 0.15);
    for (let i = 0; i < vertsY.length; i++) {
      const vy = vertsY[i]!;
      const vx = vertsX[i]!;
      if (vy >= collarY - height * 0.11 && vy <= collarY + height * 0.035 && Math.abs(vx) <= xCap) {
        if (vx < shMinX) shMinX = vx;
        if (vx > shMaxX) shMaxX = vx;
      }
    }
    const meshShW = Number.isFinite(shMinX) ? shMaxX - shMinX : jointSpan * 1.18;
    shoulderWidth = clamp(Math.max(jointSpan * 1.18, meshShW * 0.96), height * 0.17, height * 0.44);
  } else if (lShP && rShP) {
    const clavSpan = Math.abs(lShP.x - rShP.x);
    shoulderWidth = clamp(Math.max(clavSpan * 2.15, torsoWidth * 1.28), height * 0.17, height * 0.44);
  } else {
    // Silhouette shoulder measurement with T-pose arm guard
    const shLoY = collarY - height * 0.09;
    const shHiY = collarY + height * 0.01;
    let maxReasonableW = 0;
    let sawTPose = false;
    for (let s = 0; s < slices; s++) {
      const sy = minY + ((s + 0.5) / slices) * height;
      if (sy < shLoY || sy > shHiY || !Number.isFinite(sliceMinX[s]!)) continue;
      const fullW = sliceMaxX[s]! - sliceMinX[s]!;
      if (fullW > height * 0.42) {
        sawTPose = true;
      } else if (fullW > maxReasonableW) {
        maxReasonableW = fullW;
      }
    }
    if (sawTPose || maxReasonableW < height * 0.12) {
      shoulderWidth = clamp(torsoWidth * 1.32, height * 0.18, height * 0.42);
    } else {
      shoulderWidth = clamp(maxReasonableW * 0.92, height * 0.17, height * 0.44);
    }
  }

  // Measure torso depth & back Z at upper/mid back
  let backZ = Infinity;
  let frontZ = -Infinity;
  const xDepthCap = Math.min(shoulderWidth * 0.36, height * 0.16);
  for (let i = 0; i < vertsY.length; i++) {
    const vy = vertsY[i]!;
    const vx = vertsX[i]!;
    if (vy < collarY - height * 0.25 || vy > collarY + height * 0.01 || Math.abs(vx) > xDepthCap) continue;
    const vz = vertsZ[i]!;
    if (vz < backZ) backZ = vz;
    if (vz > frontZ) frontZ = vz;
  }
  if (!Number.isFinite(backZ)) backZ = -height * 0.075;
  if (!Number.isFinite(frontZ)) frontZ = height * 0.075;
  const torsoDepth = clamp(frontZ - backZ, height * 0.08, height * 0.32);

  const hipsY = hipsP ? clamp(hipsP.y, minY + height * 0.32, collarY - height * 0.18) : minY + height * 0.52;
  const collarRatio = (collarY - minY) / height;
  const shoulderRatio = shoulderWidth / height;

  let archetype: BodyProportions['archetype'];
  if (collarRatio < 0.725) {
    archetype = 'chibi';
  } else if (shoulderRatio > 0.295) {
    archetype = 'bulky';
  } else if (collarRatio >= 0.785) {
    archetype = 'realistic';
  } else {
    archetype = 'stylized';
  }

  return {
    height,
    minY,
    maxY,
    collarY,
    collarRatio,
    headCutoffY,
    shoulderWidth,
    torsoWidth,
    torsoDepth,
    backZ,
    hipsY,
    spineBoneName: bones.spine?.name ?? bones.neck?.name ?? null,
    source,
    archetype,
  };
}

/**
 * Derive proportional cloak, shoulder ribbon, back-halo, and BackSurfaceField parameters
 * from {@link BodyProportions} so any imported FBX/GLB character gets a tailored fit immediately.
 */
export function computeProportionalRigLayout(props: BodyProportions): ProportionalRigLayout {
  const H = props.height;
  const baseCollarY = H * 0.575;

  // Cloak width proportional to anatomical shoulder span (taperTop=0.78 covers shoulder blades & flares gracefully)
  const cloakW = clamp(props.shoulderWidth * 2.08, H * 0.44, H * 0.74);
  // Cloak length drapes from exact collarY down to lower calf / ankle (~11% above feet)
  const targetHemY = props.minY + H * 0.11;
  const cloakH = clamp(props.collarY - targetHemY, H * 0.48, H * 0.76);

  const cloakOffsetY = props.collarY - baseCollarY;
  const cloakOffsetZ = Math.min(-0.08, props.backZ - 0.01);

  const ribbonSpreadX = clamp(props.shoulderWidth * 0.43, H * 0.075, H * 0.155);
  const ribbonW = clamp(cloakW * 0.145, H * 0.055, H * 0.105);
  const ribbonH = clamp(cloakH * 0.72, H * 0.34, H * 0.56);

  const haloScale = clamp(props.shoulderWidth * 1.95, H * 0.42, H * 0.62);
  const haloOffsetY = props.collarY + H * 0.08 - baseCollarY;
  const haloOffsetZ = props.backZ - H * 0.055;

  const torsoHalfWidth = clamp(props.shoulderWidth * 0.52, H * 0.1, H * 0.34);
  const bodyRadius = clamp(Math.max(props.torsoDepth * 0.52, Math.abs(props.backZ) - 0.008), H * 0.055, H * 0.15);

  return {
    heroHeightMeters: H,
    collarY: props.collarY,
    headCutoffY: props.headCutoffY,
    torsoHalfWidth,
    bodyRadius,
    ...(props.spineBoneName ? { spineBoneName: props.spineBoneName } : {}),
    cloakScale: [Number(cloakW.toFixed(3)), Number(cloakH.toFixed(3))],
    cloakOffset: [0, Number(cloakOffsetY.toFixed(3)), Number(cloakOffsetZ.toFixed(3))],
    ribbonScale: [Number(ribbonW.toFixed(3)), Number(ribbonH.toFixed(3))],
    ribbonSpreadX: Number(ribbonSpreadX.toFixed(3)),
    haloScale: Number(haloScale.toFixed(3)),
    haloOffset: [0, Number(haloOffsetY.toFixed(3)), Number(haloOffsetZ.toFixed(3))],
  };
}
