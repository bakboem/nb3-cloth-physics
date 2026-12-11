import assert from 'node:assert/strict';
import test from 'node:test';
import { BoxGeometry, Matrix4, Mesh, MeshBasicMaterial, Vector3 } from 'three';
import { BackSurfaceField } from '../src/lib/back-surface-field.ts';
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

