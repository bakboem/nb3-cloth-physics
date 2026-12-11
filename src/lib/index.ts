export { BackSurfaceField, type BackSurfaceOptions } from './back-surface-field.ts';
export {
  autoOrientCharacter,
  computeProportionalRigLayout,
  findBestSpineBone,
  findHumanoidBones,
  measureBodyProportions,
  measurePosedBounds,
  normalizeHeroModel,
  type BodyProportions,
  type HumanoidBoneSet,
  type ProportionalRigLayout,
} from './body-proportions.ts';
export {
  VerletClothSheet,
  type ClothPhysicsSettings,
  type ClothSpring,
  type VerletClothOptions,
} from './verlet-cloth.ts';
export {
  NB3HeroRig,
  createNB3HeroRig,
  loadNB3Texture,
  type NB3BindOptions,
  type NB3RigSpec,
} from './nb3-hero-rig.ts';
