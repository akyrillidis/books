/**
 * Pure 2 x 2 linear-map math and preset data for Chapter 3+ (no DOM).
 */

function cleanZero(v) {
  return v === 0 ? 0 : v;
}

/**
 * Construct a 2 x 2 matrix [[a1[0], a2[0]], [a1[1], a2[1]]] from its two columns a1 and a2.
 */
export function fromColumns(a1, a2) {
  return [
    [cleanZero(a1[0]), cleanZero(a2[0])],
    [cleanZero(a1[1]), cleanZero(a2[1])],
  ];
}

/**
 * Row view of A x: each entry of A x is the inner product of a row of A with x.
 */
export function applyMatrix(A, x) {
  return [
    cleanZero(A[0][0] * x[0] + A[0][1] * x[1]),
    cleanZero(A[1][0] * x[0] + A[1][1] * x[1]),
  ];
}

/**
 * Column view of A x: the linear combination x1 * a1 + x2 * a2 of the columns.
 */
export function combineColumns(a1, a2, x) {
  return [
    cleanZero(x[0] * a1[0] + x[1] * a2[0]),
    cleanZero(x[0] * a1[1] + x[1] * a2[1]),
  ];
}

/**
 * Default preset sets kept as plain data so later chapters (e.g. Chapter 4) can supply
 * or select their own preset list without changing widget code.
 */
const COS_30 = Math.cos(Math.PI / 6);
const SIN_30 = Math.sin(Math.PI / 6);

export const LINEAR_MAP_PRESET_SETS = Object.freeze({
  default: Object.freeze([
    Object.freeze({
      id: 'default',
      label: 'Default',
      a1: Object.freeze([2, 1]),
      a2: Object.freeze([-1, 3]),
      x: Object.freeze([3, 1]),
      note: '',
    }),
    Object.freeze({
      id: 'identity',
      label: 'Identity',
      a1: Object.freeze([1, 0]),
      a2: Object.freeze([0, 1]),
      note: '',
    }),
    Object.freeze({
      id: 'stretch',
      label: 'Stretch',
      a1: Object.freeze([2, 0]),
      a2: Object.freeze([0, 1]),
      note: '',
    }),
    Object.freeze({
      id: 'collinear',
      label: 'Columns on one line',
      a1: Object.freeze([1, 2]),
      a2: Object.freeze([2, 4]),
      note: 'Note: every A x lands on that line.',
    }),
  ]),
  orthogonal: Object.freeze([
    Object.freeze({
      id: 'rotation-30',
      label: 'Rotation by 30° (Example 4.11)',
      a1: Object.freeze([COS_30, SIN_30]),
      a2: Object.freeze([-SIN_30, COS_30]),
      x: Object.freeze([2, 0]),
      note: '',
    }),
    Object.freeze({
      id: 'reflection',
      label: 'Reflection',
      a1: Object.freeze([1, 0]),
      a2: Object.freeze([0, -1]),
      x: Object.freeze([1, 1]),
      note: '',
    }),
    Object.freeze({
      id: 'example-4-12',
      label: 'Orthogonal, not orthonormal (Example 4.12)',
      a1: Object.freeze([3, 0]),
      a2: Object.freeze([0, -2]),
      x: Object.freeze([1, 1]),
      note: '',
    }),
  ]),
});
