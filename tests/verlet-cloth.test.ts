import assert from 'node:assert/strict';
import test from 'node:test';
import { Bone, BoxGeometry, Group, Matrix4, Mesh, MeshBasicMaterial, Vector3 } from 'three';
import { FBXLoader } from 'three/examples/jsm/loaders/FBXLoader.js';
import { BackSurfaceField } from '../src/lib/back-surface-field.ts';
import {
  autoOrientCharacter,
  computeProportionalRigLayout,
  measureBodyProportions,
  normalizeHeroModel,
} from '../src/lib/body-proportions.ts';
import { NB3HeroRig } from '../src/lib/nb3-hero-rig.ts';
import { VerletClothSheet, type ClothPhysicsSettings } from '../src/lib/verlet-cloth.ts';

const DEFAULT_SETTINGS: ClothPhysicsSettings = {
  windStrength: 0.18,
  windAngleDeg: 14,
  gravity: 0.65,
  stiffness: 0.62,
  explodeZ: 0,
  wireframe: false,
  showCloak: true,
  showHalo: true,
  showRibbons: true,
};

test('builds expected vertex, triangle, and spring topology', () => {
  const sheet = new VerletClothSheet({
    texture: null,
    width: 1.0,
    height: 1.2,
    cols: 8,
    rows: 10,
    pinRows: 2,
  });

  assert.equal(sheet.count, 9 * 11);
  assert.equal(sheet.geo.getIndex()!.count / 3, 8 * 10 * 2);
  assert.ok(sheet.springs.length > 8 * 10 * 4, 'includes structural, shear, and bending springs');
  for (let i = 0; i < 2 * 9; i++) assert.equal(sheet.invMass[i], 0);
  for (let i = 2 * 9; i < sheet.count; i++) assert.ok(sheet.invMass[i]! > 0);
  sheet.dispose();
});

test('keeps pinned top rows locked to anchor while free vertices respond to physics', () => {
  const sheet = new VerletClothSheet({
    texture: null,
    width: 1.0,
    height: 1.2,
    cols: 6,
    rows: 8,
    pinRows: 2,
  });

  const anchor = new Matrix4().makeTranslation(0, 1.35, -0.2);
  const root = new Matrix4();
  const bodyCenter = new Vector3(0, 0.7, 0);
  sheet.reset(anchor);

  const pinnedX0 = sheet.cur[0]!;
  const pinnedY0 = sheet.cur[1]!;
  const pinnedZ0 = sheet.cur[2]!;

  for (let f = 0; f < 25; f++) {
    sheet.step(1 / 60, f / 60, anchor, root, bodyCenter, 0.15, DEFAULT_SETTINGS, 1.2, 0.4, 0);
  }

  assert.ok(Math.abs(sheet.cur[0]! - pinnedX0) < 1e-6);
  assert.ok(Math.abs(sheet.cur[1]! - pinnedY0) < 1e-6);
  assert.ok(Math.abs(sheet.cur[2]! - pinnedZ0) < 1e-6);

  const hemIdx = (sheet.count - 1) * 3;
  assert.ok(sheet.cur[hemIdx + 2]! < -0.25, 'hem deflects under gust impulse');
  sheet.dispose();
});

test('enforces ground floor guard and tapered torso anti-clipping capsule fallback', () => {
  const sheet = new VerletClothSheet({
    texture: null,
    width: 0.8,
    height: 1.4,
    cols: 6,
    rows: 8,
    pinRows: 1,
    minGroundY: 0.05,
  });

  const anchor = new Matrix4().makeTranslation(0, 0.9, -0.02);
  const root = new Matrix4();
  const bodyCenter = new Vector3(0, 0.6, 0);
  sheet.reset(anchor);

  for (let f = 0; f < 30; f++) {
    sheet.step(1 / 60, f / 60, anchor, root, bodyCenter, 0.22, { ...DEFAULT_SETTINGS, windStrength: 0 }, 0, 0.6, 0);
  }

  for (let i = 7; i < sheet.count; i++) {
    const o = i * 3;
    assert.ok(sheet.cur[o + 1]! >= 0.05 - 1e-5, `particle ${i} respects minGroundY`);
    const yNorm = Math.max(0, Math.min(1, (sheet.cur[o + 1]! - 0.35) / 0.85));
    const expectedR = Math.max(0.088, 0.22 * (0.56 + 0.44 * yNorm));
    const dist = Math.hypot(sheet.cur[o]!, sheet.cur[o + 2]!);
    assert.ok(dist >= expectedR - 1e-4, `particle ${i} stays outside tapered torso capsule`);
  }
  sheet.dispose();
});

test('BackSurfaceField samples 3D mesh contour and keeps conformed cloth flush without clipping', () => {
  // Synthetic torso block extending from z = -0.18 (back) to z = +0.18 (front), y = 0.4..1.3
  const torso = new Mesh(new BoxGeometry(0.42, 0.9, 0.36, 12, 18, 6), new MeshBasicMaterial());
  torso.position.set(0, 0.85, 0);
  torso.updateMatrixWorld(true);

  const root = new Matrix4();
  const field = BackSurfaceField.fromHero(torso, root, 1.82);

  const spineZ = field.sampleSpineZ(1.1);
  assert.ok(Math.abs(spineZ - -0.18) < 0.02, `sampled back surface near -0.18, got ${spineZ}`);
  assert.equal(field.sampleColliderZ(0.42, 0.85), null, 'outside torso flank returns null collider');

  const sheet = new VerletClothSheet({
    texture: null,
    width: 0.9,
    height: 1.0,
    cols: 8,
    rows: 10,
    pinRows: 2,
  });

  const anchorZ = spineZ - 0.012;
  sheet.conformToBackSurface(field, 0, 1.25, anchorZ, 0.07, 0.015);
  const anchor = new Matrix4().makeTranslation(0, 1.25, anchorZ);
  sheet.reset(anchor);

  for (let f = 0; f < 20; f++) {
    sheet.step(
      1 / 60,
      f / 60,
      anchor,
      root,
      new Vector3(0, 0.7, 0),
      0.18,
      { ...DEFAULT_SETTINGS, windStrength: 0 },
      0,
      0.5,
      0,
      field,
    );
  }

  // Every particle directly behind the torso block must stay cleanly behind z = -0.18
  for (let i = 0; i < sheet.count; i++) {
    const o = i * 3;
    const x = sheet.cur[o]!;
    const y = sheet.cur[o + 1]!;
    const z = sheet.cur[o + 2]!;
    if (Math.abs(x) < 0.16 && y >= 0.45 && y <= 1.25) {
      assert.ok(z <= -0.18 - 0.006, `particle ${i} (${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(3)}) stays outside torso back`);
    }
  }

  const debugGeo = field.buildDebugGeometry();
  assert.ok(debugGeo.getAttribute('position').count > 0, 'debug collider geometry contains sampled surface vertices');
  debugGeo.dispose();
  sheet.dispose();
  torso.geometry.dispose();
  (torso.material as MeshBasicMaterial).dispose();
});

test('violent spin-whip flies out freely with inertia without inverting upside-down or wadding up', () => {
  const sheet = new VerletClothSheet({
    texture: null,
    width: 1.0,
    height: 1.15,
    cols: 8,
    rows: 12,
    pinRows: 2,
  });

  const root = new Matrix4();
  const anchor = new Matrix4();
  const bodyCenter = new Vector3(0, 0.85, 0);
  const wCols = sheet.cols + 1;

  // Phase 1: violent back-and-forth spin + strong gust
  let maxHemDisp = 0;
  for (let f = 0; f < 90; f++) {
    const yaw = Math.sin(f * 0.25) * 3.8; // violent rapid left/right spin
    root.makeRotationY(yaw);
    anchor.copy(root).multiply(new Matrix4().makeTranslation(0, 1.35, -0.15));
    sheet.step(1 / 60, f / 60, anchor, root, bodyCenter, 0.18, { ...DEFAULT_SETTINGS, windStrength: 0.4 }, 1.2, 0.45, 0);

    // Measure hem fly-out distance from rest anchor
    const hemIdx = (sheet.rows * wCols + Math.floor(sheet.cols / 2)) * 3;
    const restHem = new Vector3(
      sheet.localRest[hemIdx]!,
      sheet.localRest[hemIdx + 1]!,
      sheet.localRest[hemIdx + 2]!,
    ).applyMatrix4(anchor);
    const disp = Math.hypot(
      sheet.cur[hemIdx]! - restHem.x,
      sheet.cur[hemIdx + 1]! - restHem.y,
      sheet.cur[hemIdx + 2]! - restHem.z,
    );
    if (disp > maxHemDisp) maxHemDisp = disp;

    // Assert zero upside-down inversion (lower row never flips above upper row)
    for (let r = 0; r < sheet.rows; r++) {
      for (let c = 0; c <= sheet.cols; c++) {
        const oa = (r * wCols + c) * 3;
        const ob = ((r + 1) * wCols + c) * 3;
        assert.ok(
          sheet.cur[ob + 1]! <= sheet.cur[oa + 1]! + 1e-4,
          `inverted fold at frame ${f}, r=${r}, c=${c}: ${sheet.cur[ob + 1]} > ${sheet.cur[oa + 1]}`,
        );
      }
    }
  }
  assert.ok(maxHemDisp > 0.25, `cloth flies out freely during spin-whip (maxHemDisp=${maxHemDisp.toFixed(3)}m)`);

  // Phase 2: stop spinning and settle — cloth must drape smoothly back down
  root.identity();
  anchor.makeTranslation(0, 1.35, -0.15);
  for (let f = 90; f < 210; f++) {
    sheet.step(1 / 60, f / 60, anchor, root, bodyCenter, 0.18, { ...DEFAULT_SETTINGS, windStrength: 0.0 }, 0, 0.45, 0);
  }
  const topY = sheet.cur[1]!;
  const hemY = sheet.cur[sheet.rows * wCols * 3 + 1]!;
  assert.ok(topY - hemY > 0.85, `cloth drapes smoothly back down after settling (drop=${(topY - hemY).toFixed(3)}m)`);
  sheet.dispose();
});

function buildSyntheticRiggedHero(opts: {
  unitScale: number;
  collarRatio: number;
  shoulderWidth: number;
  tPoseArms: boolean;
  facingMinusZ?: boolean;
  ueNaming?: boolean;
}): Group {
  const s = opts.unitScale; // e.g., 100 for centimeter FBX exports
  const H = 1.82 * s;
  const collarY = H * opts.collarRatio;
  const sw = opts.shoulderWidth * s;
  const group = new Group();
  const mat = new MeshBasicMaterial();

  // Legs + Torso + Head
  const legs = new Mesh(new BoxGeometry(sw * 0.65, collarY * 0.56, 0.22 * s), mat);
  legs.position.set(0, collarY * 0.28, 0);
  const torso = new Mesh(new BoxGeometry(sw * 0.86, collarY * 0.44, 0.24 * s), mat);
  torso.position.set(0, collarY * 0.78, 0);
  const headH = H - collarY - 0.04 * s;
  const head = new Mesh(new BoxGeometry(headH * 0.72, headH, headH * 0.78), mat);
  head.position.set(0, collarY + 0.04 * s + headH * 0.5, 0);
  group.add(legs, torso, head);

  if (opts.tPoseArms) {
    const arms = new Mesh(new BoxGeometry(H * 0.96, 0.1 * s, 0.1 * s), mat);
    arms.position.set(0, collarY - 0.04 * s, 0);
    group.add(arms);
  }

  // Humanoid skeleton bones (Mixamo or UE5 naming)
  const hips = new Bone();
  hips.name = opts.ueNaming ? 'pelvis' : 'mixamorigHips';
  hips.position.set(0, collarY * 0.62, 0);

  const spine = new Bone();
  spine.name = opts.ueNaming ? 'spine_03' : 'mixamorigSpine2';
  spine.position.set(0, collarY * 0.26, 0);
  hips.add(spine);

  const neck = new Bone();
  neck.name = opts.ueNaming ? 'neck_01' : 'mixamorigNeck';
  neck.position.set(0, collarY * 0.15, 0);
  spine.add(neck);

  const headBone = new Bone();
  headBone.name = opts.ueNaming ? 'head' : 'mixamorigHead';
  headBone.position.set(0, 0.08 * s, 0);
  neck.add(headBone);

  const lArm = new Bone();
  lArm.name = opts.ueNaming ? 'upperarm_l' : 'mixamorigLeftArm';
  lArm.position.set(sw * 0.42, collarY * 0.1, 0);
  const rArm = new Bone();
  rArm.name = opts.ueNaming ? 'upperarm_r' : 'mixamorigRightArm';
  rArm.position.set(-sw * 0.42, collarY * 0.1, 0);
  spine.add(lArm, rArm);

  const lFoot = new Bone();
  lFoot.name = opts.ueNaming ? 'foot_l' : 'mixamorigLeftFoot';
  lFoot.position.set(0.1 * s, -collarY * 0.58, 0);
  const lToe = new Bone();
  lToe.name = opts.ueNaming ? 'ball_l' : 'mixamorigLeftToeBase';
  lToe.position.set(0, -0.02 * s, 0.12 * s);
  lFoot.add(lToe);
  hips.add(lFoot);

  group.add(hips);
  if (opts.facingMinusZ) group.rotation.y = Math.PI;
  group.updateMatrixWorld(true);
  return group;
}

test('normalizes centimeter T-pose UE5/FBX skeleton and fits cloak proportionally without T-pose arm inflation', () => {
  const pivot = new Group();
  const hero = buildSyntheticRiggedHero({
    unitScale: 100, // 182 cm FBX export
    collarRatio: 0.815,
    shoulderWidth: 0.43,
    tPoseArms: true,
    ueNaming: true,
  });
  pivot.add(hero);

  normalizeHeroModel(hero, 1.82, true, 0.012);
  pivot.updateMatrixWorld(true);
  const props = measureBodyProportions(hero, pivot.matrixWorld);
  const layout = computeProportionalRigLayout(props);

  assert.equal(props.source, 'skeleton');
  assert.equal(props.archetype, 'realistic');
  assert.equal(props.spineBoneName, 'spine_03');
  assert.ok(Math.abs(props.height - 1.82) < 0.02, `height normalized to 1.82m (got ${props.height.toFixed(3)}m)`);
  assert.ok(props.collarRatio > 0.78 && props.collarRatio < 0.85, `realistic collarRatio (${props.collarRatio.toFixed(3)})`);
  assert.ok(props.shoulderWidth > 0.36 && props.shoulderWidth < 0.52, `T-pose arms ignored (shoulderWidth=${props.shoulderWidth.toFixed(3)}m)`);
  assert.ok(layout.cloakScale[0] < 1.05 && layout.cloakScale[1] > 1.2, `cloak fits tall human (${layout.cloakScale.join('x')})`);

  const rig = new NB3HeroRig(
    {
      id: 'ue5_fbx_test',
      accent: '#f26422',
      cloakScale: layout.cloakScale,
      cloakOffset: layout.cloakOffset,
      haloScale: layout.haloScale,
      haloOffset: layout.haloOffset,
      haloSpeed: 0.2,
      clothWeight: 0.5,
      ribbonScale: layout.ribbonScale,
      ribbonSpreadX: layout.ribbonSpreadX,
      textures: { cloak: '', halo: '', ribbon: '' },
    },
    { cloak: null, halo: null, ribbon: null },
  );
  pivot.add(rig.root);
  rig.bindToHero(hero, {
    heroHeightMeters: layout.heroHeightMeters,
    collarY: layout.collarY,
    headCutoffY: layout.headCutoffY,
    torsoHalfWidth: layout.torsoHalfWidth,
    bodyRadius: layout.bodyRadius,
    spineBoneName: layout.spineBoneName,
  });

  assert.ok(rig.backField !== null && rig.backField.maxY > 1.52, `BackSurfaceField expanded maxY=${rig.backField?.maxY.toFixed(2)}m for tall realistic hero`);
  rig.triggerGust(1.0);
  for (let i = 0; i < 15; i++) rig.update(1 / 60, DEFAULT_SETTINGS);
  rig.dispose();
});

test('adapts cloak width, length, collar height, and ribbon spread across chibi vs bulky body archetypes', () => {
  const pivotA = new Group();
  const chibi = buildSyntheticRiggedHero({ unitScale: 1, collarRatio: 0.69, shoulderWidth: 0.36, tPoseArms: false });
  pivotA.add(chibi);
  normalizeHeroModel(chibi, 1.82, true, 0.012);
  pivotA.updateMatrixWorld(true);
  const chibiProps = measureBodyProportions(chibi, pivotA.matrixWorld);
  const chibiLayout = computeProportionalRigLayout(chibiProps);

  const pivotB = new Group();
  const bulky = buildSyntheticRiggedHero({ unitScale: 1, collarRatio: 0.76, shoulderWidth: 0.62, tPoseArms: false });
  pivotB.add(bulky);
  normalizeHeroModel(bulky, 1.82, true, 0.012);
  pivotB.updateMatrixWorld(true);
  const bulkyProps = measureBodyProportions(bulky, pivotB.matrixWorld);
  const bulkyLayout = computeProportionalRigLayout(bulkyProps);

  assert.equal(chibiProps.archetype, 'chibi');
  assert.equal(bulkyProps.archetype, 'bulky');
  assert.ok(bulkyLayout.cloakScale[0] > chibiLayout.cloakScale[0] + 0.2, 'bulky character receives significantly wider cloak');
  assert.ok(bulkyLayout.ribbonSpreadX > chibiLayout.ribbonSpreadX + 0.05, 'bulky character receives wider ribbon spread');
  assert.ok(bulkyLayout.collarY > chibiLayout.collarY + 0.08, 'chibi character receives lower collar placement');
  assert.ok(bulkyLayout.cloakScale[1] > chibiLayout.cloakScale[1] + 0.08, 'chibi character receives shorter cloak length so hem stays off floor');
});

test('autoOrientCharacter flips backwards (-Z) models to face +Z and leaves forward (+Z) models untouched', () => {
  const backHero = buildSyntheticRiggedHero({ unitScale: 1, collarRatio: 0.8, shoulderWidth: 0.44, tPoseArms: false, facingMinusZ: true });
  assert.equal(autoOrientCharacter(backHero), true, 'backwards model detected and flipped 180deg');
  assert.equal(autoOrientCharacter(backHero), false, 'second call sees model already facing +Z');

  const fwdHero = buildSyntheticRiggedHero({ unitScale: 1, collarRatio: 0.8, shoulderWidth: 0.44, tPoseArms: false, facingMinusZ: false });
  assert.equal(autoOrientCharacter(fwdHero), false, 'forward-facing model left untouched');
});

test('FBXLoader parses an ASCII FBX character mesh, measures silhouette proportions, and binds NB3HeroRig cleanly', () => {
  // Minimal valid Autodesk ASCII FBX 7.4 containing a centimeter-scale torso prism (40x180x24 cm)
  const asciiFbx =
    '; FBX 7.4.0 project file\n' +
    '; ----------------------------------------------------\n'.repeat(5) +
    'FBXHeaderExtension:  {\n\tFBXHeaderVersion: 1003\n\tFBXVersion: 7400\n}\n' +
    'GlobalSettings:  {\n\tVersion: 1000\n\tProperties70:  {\n' +
    '\t\tP: "UpAxis", "int", "Integer", "",1\n' +
    '\t\tP: "UnitScaleFactor", "double", "Number", "",1\n\t}\n}\n' +
    'Objects:  {\n' +
    '\tGeometry: 1000, "Geometry::Body", "Mesh" {\n' +
    '\t\tVertices: *24 {\n\t\t\ta: -20,0,-12,20,0,-12,20,180,-12,-20,180,-12,-20,0,12,20,0,12,20,180,12,-20,180,12\n\t\t}\n' +
    '\t\tPolygonVertexIndex: *24 {\n\t\t\ta: 0,1,2,-4,4,5,6,-8,0,1,5,-5,2,3,7,-7,0,3,7,-5,1,2,6,-6\n\t\t}\n' +
    '\t\tGeometryVersion: 124\n\t}\n' +
    '\tModel: 2000, "Model::HeroMesh", "Mesh" {\n\t\tVersion: 232\n\t\tProperties70:  {\n' +
    '\t\t\tP: "Lcl Translation", "Lcl Translation", "", "A",0,0,0\n\t\t}\n\t}\n}\n' +
    'Connections:  {\n\tC: "OO",1000,2000\n\tC: "OO",2000,0\n}\n';
  const loader = new FBXLoader();
  const fbxBuffer = new TextEncoder().encode(asciiFbx).buffer;
  const fbxGroup = loader.parse(fbxBuffer, '');
  const pivot = new Group();
  pivot.add(fbxGroup);

  normalizeHeroModel(fbxGroup, 1.82, true, 0.012);
  pivot.updateMatrixWorld(true);
  const props = measureBodyProportions(fbxGroup, pivot.matrixWorld);
  const layout = computeProportionalRigLayout(props);

  assert.equal(props.source, 'silhouette');
  assert.ok(Math.abs(props.height - 1.82) < 0.02, `FBX height normalized to 1.82m (got ${props.height.toFixed(3)}m)`);
  assert.ok(props.shoulderWidth > 0.3 && props.shoulderWidth < 0.6, `FBX shoulderWidth measured (${props.shoulderWidth.toFixed(3)}m)`);

  const rig = new NB3HeroRig(
    {
      id: 'ascii_fbx_test',
      accent: '#f26422',
      cloakScale: layout.cloakScale,
      cloakOffset: layout.cloakOffset,
      haloScale: layout.haloScale,
      haloOffset: layout.haloOffset,
      haloSpeed: 0.2,
      clothWeight: 0.5,
      ribbonScale: layout.ribbonScale,
      ribbonSpreadX: layout.ribbonSpreadX,
      textures: { cloak: '', halo: '', ribbon: '' },
    },
    { cloak: null, halo: null, ribbon: null },
  );
  pivot.add(rig.root);
  rig.bindToHero(fbxGroup, {
    heroHeightMeters: layout.heroHeightMeters,
    collarY: layout.collarY,
    headCutoffY: layout.headCutoffY,
    torsoHalfWidth: layout.torsoHalfWidth,
    bodyRadius: layout.bodyRadius,
  });
  for (let i = 0; i < 10; i++) rig.update(1 / 60, DEFAULT_SETTINGS);
  rig.dispose();
});


