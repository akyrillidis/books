/**
 * Pure 2 x 2 Hessian landscape math and Example 6.12 preset data for Chapter 6 (no DOM).
 * Models f(x) = (1/2) x^T H x with H = R(theta) diag(l1, l2) R(theta)^T.
 */

function cleanZero(v) {
  return v === 0 || Math.abs(v) < 1e-15 ? 0 : v;
}

/**
 * Classify a stationary point from its two Hessian eigenvalues (Theorem 6.2):
 * returns "strict min", "strict max", "saddle", or "inconclusive".
 */
export function classify(l1, l2) {
  if (l1 > 0 && l2 > 0) return 'strict min';
  if (l1 < 0 && l2 < 0) return 'strict max';
  if ((l1 > 0 && l2 < 0) || (l1 < 0 && l2 > 0)) return 'saddle';
  return 'inconclusive';
}

/**
 * Return R(theta) diag(l1, l2) R(theta)^T for thetaDeg in degrees.
 */
export function hessianFrom(l1, l2, thetaDeg) {
  const rem = ((thetaDeg % 360) + 360) % 360;
  let c;
  let s;
  if (rem === 0) {
    c = 1;
    s = 0;
  } else if (rem === 90) {
    c = 0;
    s = 1;
  } else if (rem === 180) {
    c = -1;
    s = 0;
  } else if (rem === 270) {
    c = 0;
    s = -1;
  } else {
    const rad = (thetaDeg * Math.PI) / 180;
    c = Math.cos(rad);
    s = Math.sin(rad);
  }
  const h11 = cleanZero(l1 * c * c + l2 * s * s);
  const h12 = cleanZero((l1 - l2) * c * s);
  const h22 = cleanZero(l1 * s * s + l2 * c * c);
  return [
    [h11, h12],
    [h12, h22],
  ];
}

/**
 * Orthonormal eigenvectors [q1, q2] = columns of R(thetaDeg).
 */
export function eigenFrame(thetaDeg) {
  const rem = ((thetaDeg % 360) + 360) % 360;
  let c;
  let s;
  if (rem === 0) {
    c = 1;
    s = 0;
  } else if (rem === 90) {
    c = 0;
    s = 1;
  } else if (rem === 180) {
    c = -1;
    s = 0;
  } else if (rem === 270) {
    c = 0;
    s = -1;
  } else {
    const rad = (thetaDeg * Math.PI) / 180;
    c = Math.cos(rad);
    s = Math.sin(rad);
  }
  return [
    [cleanZero(c), cleanZero(s)],
    [cleanZero(-s), cleanZero(c)],
  ];
}

export const HESSIAN_PRESETS = Object.freeze([
  Object.freeze({ id: 'bowl', label: 'The Bowl', l1: 2, l2: 2, theta: 0 }),
  Object.freeze({ id: 'dome', label: 'The Dome', l1: -2, l2: -2, theta: 0 }),
  Object.freeze({ id: 'valley', label: 'The Valley', l1: 2, l2: 0, theta: 0 }),
  Object.freeze({ id: 'saddle', label: 'The Saddle', l1: 2, l2: -2, theta: 0 }),
]);
