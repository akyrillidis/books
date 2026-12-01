/**
 * Pure vector norms and 2D unit-ball boundary parameterization for Chapter 1 (no DOM).
 */

function cleanZero(v) {
  return v === 0 ? 0 : v;
}

/**
 * Compute the l1 (Manhattan) norm of vector x of any length.
 */
export function norm1(x) {
  let sum = 0;
  for (let i = 0; i < x.length; i += 1) {
    sum += Math.abs(x[i]);
  }
  return cleanZero(sum);
}

/**
 * Compute the l2 (Euclidean) norm of vector x of any length.
 */
export function norm2(x) {
  let sumSq = 0;
  for (let i = 0; i < x.length; i += 1) {
    sumSq += x[i] * x[i];
  }
  return cleanZero(Math.sqrt(sumSq));
}

/**
 * Compute the l-infinity (max) norm of vector x of any length.
 */
export function normInf(x) {
  let maxVal = 0;
  for (let i = 0; i < x.length; i += 1) {
    const a = Math.abs(x[i]);
    if (a > maxVal) maxVal = a;
  }
  return cleanZero(maxVal);
}

/**
 * Return a 2D point on the unit-ball boundary of kind ("l1", "l2", "linf")
 * for parameter t in [0, 1).
 */
export function unitBallPoint(kind, t) {
  const u = ((t % 1) + 1) % 1;
  if (kind === 'l2') {
    const theta = 2 * Math.PI * u;
    return [cleanZero(Math.cos(theta)), cleanZero(Math.sin(theta))];
  }
  if (kind === 'l1') {
    const s = 4 * u;
    const seg = Math.min(3, Math.floor(s));
    const f = s - seg;
    if (seg === 0) return [cleanZero(1 - f), cleanZero(f)];
    if (seg === 1) return [cleanZero(-f), cleanZero(1 - f)];
    if (seg === 2) return [cleanZero(-(1 - f)), cleanZero(-f)];
    return [cleanZero(f), cleanZero(-(1 - f))];
  }
  if (kind === 'linf') {
    const s = 4 * u;
    const seg = Math.min(3, Math.floor(s));
    const f = s - seg;
    if (seg === 0) return [1, cleanZero(-1 + 2 * f)];
    if (seg === 1) return [cleanZero(1 - 2 * f), 1];
    if (seg === 2) return [-1, cleanZero(1 - 2 * f)];
    return [cleanZero(-1 + 2 * f), -1];
  }
  throw new RangeError(`Unknown norm ball kind: ${kind}`);
}
