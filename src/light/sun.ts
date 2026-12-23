export const SUN_ANGULAR_RADIUS = (0.2665 * Math.PI) / 180;
// Squared distance between the sun direction and the rim of its disk: the solid angle is pi times this.
export const SUN_CHORD2 = 4 * Math.sin(SUN_ANGULAR_RADIUS / 2) ** 2;
