/**
 * Pure 2D quadratic gradient-descent path math and preset sets for Chapter 2 and Chapter 6 (no DOM).
 * Models gradient descent on f(x) = (1/2) x^T H x - b^T x.
 */
import { quadGradient } from './quadratic.mjs';

function cleanZero(v) {
  return v === 0 ? 0 : v;
}

/**
 * Return the steps + 1 points [x_0, x_1, ..., x_steps] of gradient descent
 * x_{t+1} = x_t - eta * (H x_t - b).
 */
export function gdPath(H, b, x0, eta, steps) {
  let cur = [cleanZero(x0[0]), cleanZero(x0[1])];
  const pts = [cur];
  for (let t = 0; t < steps; t += 1) {
    const g = quadGradient(cur, H, b);
    cur = [cleanZero(cur[0] - eta * g[0]), cleanZero(cur[1] - eta * g[1])];
    pts.push(cur);
  }
  return pts;
}

export const GD_2D_SETS = Object.freeze({
  quadratic: Object.freeze({
    H: Object.freeze([Object.freeze([4, 0]), Object.freeze([0, 1])]),
    b: Object.freeze([4, 1]),
    x0: Object.freeze([-2, 3]),
    etaMin: 0.05,
    etaMax: 0.60,
    etaDefault: 0.3,
    presets: Object.freeze([
      Object.freeze({ label: 'Small step', eta: 0.05 }),
      Object.freeze({ label: 'Good step', eta: 0.3 }),
      Object.freeze({ label: 'Too large', eta: 0.55 }),
    ]),
  }),
  ellipticalBowl: Object.freeze({
    H: Object.freeze([Object.freeze([10, 0]), Object.freeze([0, 1])]),
    b: Object.freeze([0, 0]),
    x0: Object.freeze([1, 10]),
    etaMin: 0.01,
    etaMax: 0.25,
    etaDefault: 0.1,
    presets: Object.freeze([
      Object.freeze({ label: 'η = 0.1 = 1/λmax', eta: 0.1 }),
      Object.freeze({ label: 'η = 0.2 = 2/λmax', eta: 0.2 }),
      Object.freeze({ label: 'η = 0.21', eta: 0.21 }),
    ]),
  }),
});
