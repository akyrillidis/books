/**
 * Pure 2 x 2 symmetric eigendecomposition and eigen-direction math for Chapter 4 (no DOM).
 */

function cleanZero(v) {
  return v === 0 ? 0 : v;
}

function orientUnit(vx, vy) {
  const len = Math.hypot(vx, vy);
  if (len === 0) return [1, 0];
  let ux = vx / len;
  let uy = vy / len;
  if (Math.abs(ux) < 1e-15) ux = 0;
  if (Math.abs(uy) < 1e-15) uy = 0;
  if (ux < 0 || (ux === 0 && uy < 0)) {
    ux = -ux;
    uy = -uy;
  }
  return [cleanZero(ux), cleanZero(uy)];
}

/**
 * Symmetric 2 x 2 eigendecomposition: eigenvalues in descending order and
 * orthonormal unit eigenvectors whose first nonzero component is positive.
 */
export function symEig2(A) {
  const a = Number(A[0][0]);
  const b = 0.5 * (Number(A[0][1]) + Number(A[1][0]));
  const d = Number(A[1][1]);

  const mid = 0.5 * (a + d);
  const halfDiff = 0.5 * (a - d);
  const r = Math.hypot(halfDiff, b);
  const lam1 = cleanZero(mid + r);
  const lam2 = cleanZero(mid - r);

  let v1;
  if (Math.abs(b) <= 1e-15 * (Math.abs(a) + Math.abs(d) + 1)) {
    v1 = a >= d ? [1, 0] : [0, 1];
  } else if (halfDiff >= 0) {
    v1 = orientUnit(halfDiff + r, b);
  } else {
    v1 = orientUnit(b, r - halfDiff);
  }
  const v2 = orientUnit(-v1[1], v1[0]);

  return {
    values: [lam1, lam2],
    vectors: [v1, v2],
  };
}

/**
 * Angle between 2D vectors u and v in degrees, from 0 to 180.
 */
export function angleBetween(u, v) {
  const cross = Math.abs(u[0] * v[1] - u[1] * v[0]);
  const dotProd = u[0] * v[0] + u[1] * v[1];
  if (cross === 0 && dotProd === 0) return 0;
  return cleanZero((Math.atan2(cross, dotProd) * 180) / Math.PI);
}

/**
 * True when A x is within tolDeg degrees of x or of -x, or when A x = 0 (for nonzero x).
 */
export function isEigenDirection(A, x, tolDeg = 1) {
  const xNorm = Math.hypot(x[0], x[1]);
  if (xNorm === 0) return false;
  const ax = [
    A[0][0] * x[0] + A[0][1] * x[1],
    A[1][0] * x[0] + A[1][1] * x[1],
  ];
  const axNorm = Math.hypot(ax[0], ax[1]);
  if (axNorm <= 1e-12 * xNorm) return true;
  const ang = angleBetween(x, ax);
  return Math.min(ang, 180 - ang) <= tolDeg;
}

/**
 * Quotient x^T A x / x^T x for a nonzero 2D vector x.
 */
export function rayleigh(A, x) {
  const denom = x[0] * x[0] + x[1] * x[1];
  if (denom === 0) return NaN;
  const ax0 = A[0][0] * x[0] + A[0][1] * x[1];
  const ax1 = A[1][0] * x[0] + A[1][1] * x[1];
  return cleanZero((x[0] * ax0 + x[1] * ax1) / denom);
}
