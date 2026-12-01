/**
 * Pure execution trace for the `inner-product-loop` snippet (no DOM).
 *
 * Shown Python lines (snippets.json, "inner-product-loop"):
 *   1 def inner_product_loop(x, y):
 *   2     result = x[0] * y[0]
 *   3     for i in range(1, len(x)):
 *   4         result += x[i] * y[i]
 *   5     return result
 *   6
 *   7 print(inner_product_loop(x, y))
 */

function cleanZero(v) {
  return v === 0 ? 0 : v;
}

export function loopTrace(x, y) {
  if (!Array.isArray(x) || !Array.isArray(y)) {
    throw new Error('Expected two arrays.');
  }
  if (x.length !== y.length) {
    throw new Error(`Vector lengths differ: ${x.length} vs ${y.length}.`);
  }
  if (x.length === 0) {
    throw new Error('Expected non-empty vectors.');
  }

  const steps = [];
  steps.push({ line: 1, i: null, result: null, flops: 0 });

  let result = cleanZero(x[0] * y[0]);
  let flops = 1;
  steps.push({ line: 2, i: null, result, flops });

  if (x.length === 1) {
    steps.push({ line: 3, i: null, result, flops });
    steps.push({ line: 5, i: null, result, flops });
    steps.push({ line: 7, i: null, result, flops });
    return steps;
  }

  for (let i = 1; i < x.length; i += 1) {
    steps.push({ line: 3, i, result, flops });
    result = cleanZero(result + x[i] * y[i]);
    flops += 2;
    steps.push({ line: 4, i, result, flops });
  }

  steps.push({ line: 5, i: x.length - 1, result, flops });
  steps.push({ line: 7, i: null, result, flops });
  return steps;
}
