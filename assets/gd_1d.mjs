/**
 * Pure 1D gradient-descent math for Chapter 2, Example 2.1 (no DOM).
 */

function cleanZero(v) {
  return v === 0 ? 0 : v;
}

/**
 * Run `steps` iterations of 1D gradient descent x_{t+1} = x_t - eta * f'(x_t)
 * from x0, returning [x0, x1, ..., x_steps].
 */
export function gd1d(fprime, x0, eta, steps) {
  const xs = [cleanZero(x0)];
  let x = x0;
  for (let t = 0; t < steps; t += 1) {
    x = cleanZero(x - eta * fprime(x));
    xs.push(x);
  }
  return xs;
}

export function ex21Value(x) {
  return cleanZero(3 * x * x + 4 * x - 2);
}

export function ex21Prime(x) {
  return cleanZero(6 * x + 4);
}
