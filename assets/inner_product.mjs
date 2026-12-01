/**
 * Pure inner-product math module shared across all COMP 282 design prototypes.
 * No DOM or browser globals.
 */

function assertMatchingVectors(x, y) {
  if (!Array.isArray(x) || !Array.isArray(y)) {
    throw new Error('Expected two arrays.');
  }
  if (x.length !== y.length) {
    throw new Error(`Vector lengths differ: ${x.length} vs ${y.length}.`);
  }
}

export function dot(x, y) {
  assertMatchingVectors(x, y);
  let sum = 0;
  for (let i = 0; i < x.length; i += 1) {
    sum += x[i] * y[i];
  }
  return sum === 0 ? 0 : sum;
}

export function norm(x) {
  if (!Array.isArray(x)) {
    throw new Error('Expected an array.');
  }
  return Math.sqrt(dot(x, x));
}

export function angleDegrees(x, y) {
  const xy = dot(x, y);
  const nx = norm(x);
  const ny = norm(y);
  if (nx === 0 || ny === 0) {
    return null;
  }
  const rawCos = xy / (nx * ny);
  const clampedCos = Math.min(1, Math.max(-1, rawCos));
  const deg = (Math.acos(clampedCos) * 180) / Math.PI;
  return deg === 0 ? 0 : deg;
}

export function projection(x, y) {
  const xy = dot(x, y);
  const yy = dot(y, y);
  if (yy === 0) {
    return null;
  }
  const factor = xy / yy;
  return y.map((yi) => {
    const v = factor * yi;
    return v === 0 ? 0 : v;
  });
}

export function partialSums(x, y) {
  assertMatchingVectors(x, y);
  const out = [];
  let running = 0;
  for (let i = 0; i < x.length; i += 1) {
    running += x[i] * y[i];
    out.push(running === 0 ? 0 : running);
  }
  return out;
}

export function flops(p) {
  if (!Number.isInteger(p) || p < 0) {
    throw new Error('Expected a non-negative integer dimension p.');
  }
  return p === 0 ? 0 : 2 * p - 1;
}
