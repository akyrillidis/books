/**
 * Pure reverse-mode message-passing math for Example 2.19 (no DOM):
 * y = (x1 * x2 + 1) * (x1 - x2).
 */

function cleanZero(v) {
  return v === 0 ? 0 : v;
}

/**
 * Compute forward values, local edge derivatives, reverse messages (in the
 * order of Example 2.19), and accumulated box derivatives at (x1, x2).
 */
export function diamond(x1, x2) {
  const c1 = cleanZero(x1);
  const c2 = cleanZero(x2);
  const v1 = cleanZero(c1 * c2);
  const v3 = cleanZero(c1 - c2);
  const v2 = cleanZero(v1 + 1);
  const y = cleanZero(v2 * v3);

  const values = { x1: c1, x2: c2, v1, v3, v2, y };

  const edges = {
    'x1->v1': c2,
    'x2->v1': c1,
    'x1->v3': 1,
    'x2->v3': -1,
    'v1->v2': 1,
    'v2->y': v3,
    'v3->y': v2,
  };

  const boxY = 1;
  const msgV2Y = cleanZero(boxY * edges['v2->y']);
  const boxV2 = msgV2Y;
  const msgV3Y = cleanZero(boxY * edges['v3->y']);
  const boxV3 = msgV3Y;
  const msgV1V2 = cleanZero(boxV2 * edges['v1->v2']);
  const boxV1 = msgV1V2;
  const msgX1V1 = cleanZero(boxV1 * edges['x1->v1']);
  const msgX2V1 = cleanZero(boxV1 * edges['x2->v1']);
  const msgX1V3 = cleanZero(boxV3 * edges['x1->v3']);
  const msgX2V3 = cleanZero(boxV3 * edges['x2->v3']);
  const boxX1 = cleanZero(msgX1V1 + msgX1V3);
  const boxX2 = cleanZero(msgX2V1 + msgX2V3);

  const messages = [
    { from: 'v2', to: 'y', key: 'v2->y', headBox: boxY, edge: edges['v2->y'], value: msgV2Y },
    { from: 'v3', to: 'y', key: 'v3->y', headBox: boxY, edge: edges['v3->y'], value: msgV3Y },
    { from: 'v1', to: 'v2', key: 'v1->v2', headBox: boxV2, edge: edges['v1->v2'], value: msgV1V2 },
    { from: 'x1', to: 'v1', key: 'x1->v1', headBox: boxV1, edge: edges['x1->v1'], value: msgX1V1 },
    { from: 'x2', to: 'v1', key: 'x2->v1', headBox: boxV1, edge: edges['x2->v1'], value: msgX2V1 },
    { from: 'x1', to: 'v3', key: 'x1->v3', headBox: boxV3, edge: edges['x1->v3'], value: msgX1V3 },
    { from: 'x2', to: 'v3', key: 'x2->v3', headBox: boxV3, edge: edges['x2->v3'], value: msgX2V3 },
  ];

  const boxes = {
    y: boxY,
    v2: boxV2,
    v3: boxV3,
    v1: boxV1,
    x1: boxX1,
    x2: boxX2,
  };

  return { values, edges, messages, boxes };
}
