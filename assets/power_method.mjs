/**
 * Pure power-method math for Chapter 5 (no DOM).
 */

function cleanZero(v) {
  return v === 0 ? 0 : v;
}

function normalizeVec(v) {
  const n = Math.hypot(...v);
  if (n === 0) return v.map(() => 0);
  return v.map((c) => cleanZero(c / n));
}

function matVec(A, x) {
  return A.map((row) => {
    let sum = 0;
    for (let j = 0; j < x.length; j += 1) {
      sum += row[j] * x[j];
    }
    return cleanZero(sum);
  });
}

/**
 * Return the T + 1 unit iterates [x0 / ||x0||_2, x1, ..., x_T] of the power method on A.
 */
export function powerIterates(A, x0, T) {
  let cur = normalizeVec(x0);
  const iterates = [cur];
  for (let t = 0; t < T; t += 1) {
    cur = normalizeVec(matVec(A, cur));
    iterates.push(cur);
  }
  return iterates;
}

/**
 * Angle in degrees (0 to 90) between x and the line through unit vector q,
 * computed via atan2 of the part of x off the line and the part along it.
 */
export function angleToLine(x, q) {
  const qNorm = Math.hypot(...q);
  if (qNorm === 0) return 0;
  const uq = q.map((c) => c / qNorm);

  let d1 = 0;
  for (let i = 0; i < x.length; i += 1) {
    d1 += x[i] * uq[i];
  }
  const r1 = x.map((xi, i) => xi - d1 * uq[i]);

  let d2 = 0;
  for (let i = 0; i < r1.length; i += 1) {
    d2 += r1[i] * uq[i];
  }
  const r2 = r1.map((ri, i) => ri - d2 * uq[i]);

  const side = Math.hypot(...r2);
  const along = Math.abs(d1 + d2);
  if (side === 0 && along === 0) return 0;
  return cleanZero((Math.atan2(side, along) * 180) / Math.PI);
}

/**
 * Rayleigh quotient x^T A x / x^T x for a nonzero vector x.
 */
export function rayleigh(A, x) {
  let denom = 0;
  let numer = 0;
  for (let i = 0; i < x.length; i += 1) {
    const xi = x[i];
    denom += xi * xi;
    let axi = 0;
    const row = A[i];
    for (let j = 0; j < x.length; j += 1) {
      axi += row[j] * x[j];
    }
    numer += xi * axi;
  }
  if (denom === 0) return NaN;
  return cleanZero(numer / denom);
}
