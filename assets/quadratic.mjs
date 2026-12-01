/**
 * Pure 2D quadratic-function math for Chapter 1 (no DOM).
 * Models f(x) = (1/2) x^T H x - b^T x for symmetric 2x2 matrix H and 2-vector b.
 */

function cleanZero(v) {
  return v === 0 ? 0 : v;
}

/**
 * Evaluate f(x) = (1/2) x^T H x - b^T x.
 */
export function quadValue(x, H, b) {
  const hx0 = H[0][0] * x[0] + H[0][1] * x[1];
  const hx1 = H[1][0] * x[0] + H[1][1] * x[1];
  const xHx = x[0] * hx0 + x[1] * hx1;
  const bx = b[0] * x[0] + b[1] * x[1];
  return cleanZero(0.5 * xHx - bx);
}

/**
 * Evaluate the gradient H x - b.
 */
export function quadGradient(x, H, b) {
  return [
    cleanZero(H[0][0] * x[0] + H[0][1] * x[1] - b[0]),
    cleanZero(H[1][0] * x[0] + H[1][1] * x[1] - b[1]),
  ];
}

/**
 * Return the unique minimizer H^-1 b when symmetric 2x2 H is positive definite,
 * or null otherwise.
 */
export function quadMinimizer(H, b) {
  const h11 = H[0][0];
  const h12 = H[0][1];
  const h21 = H[1][0];
  const h22 = H[1][1];
  if (Math.abs(h12 - h21) > 1e-9) {
    return null;
  }
  const det = h11 * h22 - h12 * h21;
  if (!(h11 > 1e-12 && det > 1e-12)) {
    return null;
  }
  const x1 = (h22 * b[0] - h12 * b[1]) / det;
  const x2 = (-h21 * b[0] + h11 * b[1]) / det;
  return [cleanZero(x1), cleanZero(x2)];
}
