/**
 * Pure 2D linear-combination math for Chapter 1 (no DOM).
 */

function cleanZero(v) {
  return v === 0 ? 0 : v;
}

/**
 * Compute y = alpha1 * x1 + alpha2 * x2 for 2-vectors x1, x2.
 */
export function combine(alpha1, alpha2, x1, x2) {
  return [
    cleanZero(alpha1 * x1[0] + alpha2 * x2[0]),
    cleanZero(alpha1 * x1[1] + alpha2 * x2[1]),
  ];
}

/**
 * Solve alpha1 * x1 + alpha2 * x2 = y for [alpha1, alpha2],
 * returning null when x1 and x2 are parallel (singular 2x2 system).
 */
export function solve2(x1, x2, y) {
  const det = x1[0] * x2[1] - x1[1] * x2[0];
  if (!Number.isFinite(det) || Math.abs(det) <= 1e-12) {
    return null;
  }
  const alpha1 = (y[0] * x2[1] - y[1] * x2[0]) / det;
  const alpha2 = (x1[0] * y[1] - x1[1] * y[0]) / det;
  return [cleanZero(alpha1), cleanZero(alpha2)];
}
