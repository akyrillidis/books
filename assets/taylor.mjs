/**
 * Pure Taylor polynomial math for Chapter 2, Example 2.7 (no DOM).
 */

function cleanZero(v) {
  return v === 0 ? 0 : v;
}

/**
 * Evaluate the order-k Taylor polynomial of ln(1 + x) centered at 0:
 * sum_{j=1..k} (-1)^(j-1) * x^j / j.
 */
export function lnTaylor(x, k) {
  if (k <= 0 || x === 0) return 0;
  let sum = 0;
  let power = x;
  for (let j = 1; j <= k; j += 1) {
    sum += power / j;
    power *= -x;
  }
  return cleanZero(sum);
}
