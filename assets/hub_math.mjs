// Pure math for the Books page cover: Example 6.28 elliptical bowl f(x) = 5*x1^2 + 0.5*x2^2.

export const DEFAULT_START = [1, 10];
export const STEP_SIZE = 0.18;
export const ITERATE_COUNT = 40;
export const X2_SPAN = 11;

export function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function bowlIterates(x0, eta = STEP_SIZE, count = ITERATE_COUNT) {
  const pts = [];
  let x1 = x0[0];
  let x2 = x0[1];
  for (let t = 0; t < count; t++) {
    pts.push([x1, x2]);
    x1 = x1 - eta * (10 * x1);
    x2 = x2 - eta * x2;
  }
  return pts;
}

export function bowlContours(x1Max, x2Max = X2_SPAN, stepSqrt = 1.6) {
  const maxSqrt = Math.sqrt(5 * x1Max * x1Max + 0.5 * x2Max * x2Max);
  const out = [];
  for (let c = stepSqrt; c <= maxSqrt + 1e-9; c += stepSqrt) {
    out.push({
      c,
      rx: c / Math.sqrt(5),
      ry: c * Math.sqrt(2),
    });
  }
  return out;
}

export function wrapTitleLines(title, maxChars = 24) {
  const words = title.trim().split(/\s+/);
  const lines = [];
  let cur = "";
  for (const w of words) {
    const next = cur ? `${cur} ${w}` : w;
    if (cur && next.length > maxChars) {
      lines.push(cur);
      cur = w;
    } else {
      cur = next;
    }
  }
  if (cur) lines.push(cur);
  return lines;
}
