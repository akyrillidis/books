/**
 * Pure rank-k SVD image reconstruction and error math for Chapter 5 (no DOM).
 */

function cleanZero(v) {
  return v === 0 ? 0 : v;
}

/**
 * Rebuild the rank-k approximation sum_{i=0}^{k-1} s[i] * U[:, i] * Vt[i, :].
 */
export function reconstruct(U, s, Vt, k) {
  const m = U.length;
  const n = Vt.length > 0 ? Vt[0].length : m;
  const rank = Math.max(0, Math.min(Math.trunc(k), s.length));
  const out = Array.from({ length: m }, () => new Array(n).fill(0));

  for (let r = 0; r < rank; r += 1) {
    const sr = s[r];
    if (sr === 0) continue;
    const vtRow = Vt[r];
    for (let i = 0; i < m; i += 1) {
      const scaled = sr * U[i][r];
      if (scaled === 0) continue;
      const outRow = out[i];
      for (let j = 0; j < n; j += 1) {
        outRow[j] += scaled * vtRow[j];
      }
    }
  }

  for (let i = 0; i < m; i += 1) {
    for (let j = 0; j < n; j += 1) {
      out[i][j] = cleanZero(out[i][j]);
    }
  }
  return out;
}

/**
 * Count floating-point numbers stored for a rank-k n x n approximation: k(2n + 1).
 */
export function storedNumbers(n, k) {
  return cleanZero(k * (2 * n + 1));
}

/**
 * Relative squared Frobenius error (sum_{i >= k} s_i^2) / (sum_i s_i^2), indices from 0.
 */
export function relativeError(s, k) {
  let total = 0;
  let tail = 0;
  const start = Math.max(0, Math.trunc(k));
  for (let i = 0; i < s.length; i += 1) {
    const sq = s[i] * s[i];
    total += sq;
    if (i >= start) {
      tail += sq;
    }
  }
  if (total === 0) return 0;
  return cleanZero(tail / total);
}
