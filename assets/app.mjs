/**
 * Interactive modules for the publishable site:
 *  - [data-widget="inner-product"]       : supports data-mode="sum" and data-mode="plane" (default & angles presets)
 *  - [data-widget="linear-combination"]  : head-to-tail scaling and addition in ℝ²
 *  - [data-widget="quadratic-contours"]  : 2D quadratic level sets, gradient arrow, and minimizer
 *  - [data-widget="norm-balls"]          : l1, l2, and l-infinity unit balls and live vector norms
 *  - [data-codebox]                      : inner-product-loop stepper driven by ./loop_trace.mjs and static boxes
 *  - [data-code-session]                 : redraws session charts from recorded JSON files
 *  - [data-station]                      : tracks sticky pinning and lights up left-gutter anchor marks
 *  - [data-errata-link]                  : updates the prefilled GitHub errata URL for the section in view
 *  - [data-search]                       : Cmd-K / Ctrl-K / "/" search across sections, examples, figures, workbench, sessions
 *  - [data-hero-stage]                   : live 2D vector preview on hub and landing pages
 */
import {
  dot,
  norm,
  angleDegrees,
  projection,
  partialSums,
  flops,
} from './inner_product.mjs';
import { loopTrace } from './loop_trace.mjs';
import { combine, solve2 } from './linear_combination.mjs';
import { quadValue, quadGradient, quadMinimizer } from './quadratic.mjs';
import { norm1, norm2, normInf, unitBallPoint } from './norms.mjs';
import { gd1d, ex21Value, ex21Prime } from './gd_1d.mjs';
import { lnTaylor } from './taylor.mjs';
import { gdPath, GD_2D_SETS } from './gd_2d.mjs';
import {
  classify as classifyHessian,
  hessianFrom,
  eigenFrame,
  HESSIAN_PRESETS,
} from './hessian_landscape.mjs';
import { diamond } from './autodiff_diamond.mjs';
import {
  fromColumns,
  applyMatrix,
  combineColumns,
  LINEAR_MAP_PRESET_SETS,
} from './linear_map.mjs';
import {
  symEig2,
  angleBetween,
  isEigenDirection,
  rayleigh,
} from './eigen_directions.mjs';
import {
  powerIterates,
  angleToLine,
  rayleigh as powerRayleigh,
} from './power_method.mjs';
import {
  reconstruct,
  storedNumbers,
  relativeError,
} from './svd_image.mjs';

const SVG_NS = 'http://www.w3.org/2000/svg';
const ERRATA_BASE = 'https://github.com/akyrillidis/books/issues/new?template=errata.yml';
const katexRefreshCallbacks = [];

function prefersReducedMotion() {
  return (
    typeof window !== 'undefined' &&
    window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

function fmt(n, digits = 2) {
  if (n === null || n === undefined || Number.isNaN(n)) return 'undefined';
  const rounded = Math.round(n * 1000) / 1000;
  if (Number.isInteger(rounded)) return String(rounded);
  return Number(n.toFixed(digits)).toString();
}

function renderTex(el, tex, displayMode = false, fallback = tex) {
  if (!el) return;
  if (typeof window !== 'undefined' && window.katex) {
    window.katex.render(tex, el, { throwOnError: false, displayMode });
  } else {
    el.textContent = fallback;
  }
}

const DEFAULT_KATEX_MACROS = {
  '\\abs': '\\lvert#1\\rvert',
  '\\norm': '\\lVert#1\\rVert',
  '\\inprod': '\\langle#1\\rangle',
  '\\argmin': '\\mathop{\\mathrm{argmin}}',
  '\\tr': '\\operatorname{tr}',
  '\\vertbar': '\\rule[-1ex]{0.5pt}{2.5ex}',
  '\\horzbar': '\\rule[.5ex]{2.5ex}{0.5pt}',
};

function getPageKatexMacros() {
  const macros = { ...DEFAULT_KATEX_MACROS };
  const article = document.querySelector('[data-katex-macros]');
  if (article && article.dataset.katexMacros) {
    try {
      Object.assign(macros, JSON.parse(article.dataset.katexMacros));
    } catch {
      // Fallback to DEFAULT_KATEX_MACROS
    }
  }
  return macros;
}

let mathFitRaf = 0;

function fitWideMathNowrap() {
  if (typeof document === 'undefined' || typeof window === 'undefined') return;
  const spans = Array.from(document.querySelectorAll('.math-nowrap'));
  if (spans.length === 0) return;

  // 1. Let every wrapper break first so no unbreakable formula stretches its block or mobile viewport.
  for (const span of spans) {
    span.style.whiteSpace = 'normal';
  }

  // 2. Measure the true available line width of each wrapper's containing block.
  const blockWidths = new Map();
  const lineWidths = spans.map((span) => {
    let anc = span.parentElement;
    while (anc && anc !== document.body) {
      const disp = window.getComputedStyle(anc).display;
      if (disp !== 'inline' && disp !== 'contents') break;
      anc = anc.parentElement;
    }
    if (!anc) return 0;
    let w = blockWidths.get(anc);
    if (w === undefined) {
      const cs = window.getComputedStyle(anc);
      const padX = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0);
      w = anc.clientWidth - padX;
      blockWidths.set(anc, w);
    }
    return w;
  });

  // 3. Restore nowrap and read each unbroken inline formula + punctuation width in one layout pass.
  for (const span of spans) {
    span.style.whiteSpace = '';
  }

  const spanWidths = spans.map((span, i) => {
    if (lineWidths[i] <= 0) return 0;
    return Math.max(span.getBoundingClientRect().width, span.offsetWidth || 0);
  });

  // 4. Give wrappers wider than their line white-space: normal; leave nowrap on the ones that fit.
  for (let i = 0; i < spans.length; i += 1) {
    if (lineWidths[i] > 0 && spanWidths[i] > lineWidths[i] - 1.5) {
      spans[i].style.whiteSpace = 'normal';
    } else {
      spans[i].style.whiteSpace = '';
    }
  }

  const docW = document.documentElement.clientWidth;
  if (mathFitRaf) window.cancelAnimationFrame(mathFitRaf);
  mathFitRaf = window.requestAnimationFrame(() => {
    mathFitRaf = 0;
    if (document.documentElement.clientWidth !== docW) {
      fitWideMathNowrap();
    }
  });
}

function renderProseMath() {
  if (typeof window === 'undefined' || typeof document === 'undefined') return;
  if (window.renderMathInElement) {
    const baseMacros = getPageKatexMacros();
    document.querySelectorAll('.book-text, .math-scope').forEach((root) => {
      window.renderMathInElement(root, {
        delimiters: [
          { left: '\\[', right: '\\]', display: true },
          { left: '\\(', right: '\\)', display: false },
        ],
        macros: { ...baseMacros },
        ignoredClasses: ['cb-pre', 'cs-stdout', 'cb-setup-code'],
        throwOnError: false,
      });
    });
  }
  fitWideMathNowrap();
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function placePlotLabel(el, px, py, text, opts = {}) {
  const {
    minX = 26,
    maxX = 334,
    minY = 26,
    maxY = 334,
    preferLeft = false,
    preferAbove = true,
    centerX = false,
    dx = 9,
    dyAbove = -10,
    dyBelow = 16,
  } = opts;

  el.textContent = text;
  el.style.display = '';

  let estW = text.length * 6.6 + 2;
  const asc = 9.5;
  const desc = 3;
  if (typeof el.getBBox === 'function') {
    try {
      const b0 = el.getBBox();
      if (b0 && b0.width > 0) {
        estW = b0.width + 1.5;
      }
    } catch {
      // Fallback to character estimate when SVG is not yet laid out
    }
  }

  let anchor = 'start';
  let x = px;
  if (centerX) {
    anchor = 'middle';
    const half = Math.min(estW / 2, (maxX - minX) / 2);
    x = Math.max(minX + half, Math.min(maxX - half, px));
  } else {
    anchor = preferLeft ? 'end' : 'start';
    if (anchor === 'start' && px + dx + estW > maxX) {
      if (px - dx - estW >= minX || px - minX > maxX - px) {
        anchor = 'end';
      }
    } else if (anchor === 'end' && px - dx - estW < minX) {
      if (px + dx + estW <= maxX || maxX - px >= px - minX) {
        anchor = 'start';
      }
    }
    if (anchor === 'start') {
      x = Math.max(minX, Math.min(Math.max(minX, maxX - estW), px + dx));
    } else {
      x = Math.min(maxX, Math.max(Math.min(maxX, minX + estW), px - dx));
    }
  }

  let y = py + (preferAbove ? dyAbove : dyBelow);
  if (preferAbove && y - asc < minY) {
    y = py + dyBelow;
  } else if (!preferAbove && y + desc > maxY) {
    y = py + dyAbove;
  }
  y = Math.max(minY + asc, Math.min(maxY - desc, y));

  el.setAttribute('text-anchor', anchor);
  el.setAttribute('x', x.toFixed(1));
  el.setAttribute('y', y.toFixed(1));

  let left = anchor === 'end' ? x - estW : anchor === 'middle' ? x - estW / 2 : x;
  let right = left + estW;
  let top = y - asc;
  let bottom = y + desc;

  if (typeof el.getBBox === 'function') {
    try {
      const b = el.getBBox();
      if (b && b.width > 0 && b.height > 0) {
        let nx = x;
        let ny = y;
        if (b.x < minX) nx += minX - b.x;
        else if (b.x + b.width > maxX) nx -= b.x + b.width - maxX;
        if (b.y < minY) ny += minY - b.y;
        else if (b.y + b.height > maxY) ny -= b.y + b.height - maxY;
        if (nx !== x) el.setAttribute('x', nx.toFixed(1));
        if (ny !== y) el.setAttribute('y', ny.toFixed(1));
        const shiftX = nx - x;
        const shiftY = ny - y;
        x = nx;
        y = ny;
        left = b.x + shiftX;
        right = left + b.width;
        top = b.y + shiftY;
        bottom = top + b.height;
      }
    } catch {
      // Ignore if SVG is not laid out
    }
  }

  return { el, x, y, left, right, top, bottom };
}

function avoidLabelOverlap(box, fixedBoxes, minY = 26, maxY = 334) {
  if (!box) return box;
  for (let pass = 0; pass < 2; pass += 1) {
    for (const other of fixedBoxes) {
      if (!other) continue;
      const xOverlap = box.left < other.right + 4 && box.right > other.left - 4;
      const yOverlap = box.top < other.bottom + 2 && box.bottom > other.top - 2;
      if (xOverlap && yOverlap) {
        const h = box.bottom - box.top;
        const downShift = other.bottom + 3 - box.top;
        const upShift = box.bottom - (other.top - 3);
        let ny = box.y;
        if (box.bottom + downShift <= maxY) {
          ny = box.y + downShift;
        } else if (box.top - upShift >= minY) {
          ny = box.y - upShift;
        }
        if (ny !== box.y) {
          const dy = ny - box.y;
          box.y = ny;
          box.top += dy;
          box.bottom = box.top + h;
          box.el.setAttribute('y', ny.toFixed(1));
        }
      }
    }
  }
  return box;
}

/* ==========================================================================
 * 1. Inner-Product Widget ([data-widget="inner-product"])
 *    Supports data-mode="sum" and data-mode="plane"
 * ========================================================================== */
function initSumWidget(container) {
  const state = {
    sumX: [1, -2, 5],
    sumY: [3, 1, -3],
    step: 3, // Opens with Example 1.7 loaded: terms, running sum to -14, flop count to 5
    timer: null,
  };

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-playback ip-playback-only">
        <div class="ip-playback-head">
          <div>
            <span class="ip-eyebrow">Cost &amp; accumulation · Example 1.7</span>
            <h3 class="ip-title">Step through the sum in ℝᵖ</h3>
          </div>
        </div>

        <div class="ip-controls" role="group" aria-label="Sum playback controls">
          <button type="button" class="ip-btn ip-btn-primary" data-act="play" aria-label="Play sum steps">Play</button>
          <button type="button" class="ip-btn" data-act="pause" aria-label="Pause sum steps" disabled>Pause</button>
          <button type="button" class="ip-btn" data-act="back" aria-label="Step back">Step back</button>
          <button type="button" class="ip-btn" data-act="forward" aria-label="Step forward">Step forward</button>
          <button type="button" class="ip-btn" data-act="reset" aria-label="Reset sum">Reset</button>
        </div>

        <div class="ip-terms" data-terms-row aria-live="polite"></div>

        <div class="ip-sum-footer" aria-live="polite">
          <div class="ip-sum-formula" data-k-sum></div>
          <div class="ip-flop-badges">
            <span class="ip-badge" data-flop-step>Step 3 of 3</span>
            <span class="ip-badge" data-flop-detail>3 mults, 2 adds</span>
            <span class="ip-badge ip-badge-strong" data-flop-total>5 / 5 flops (2p - 1)</span>
          </div>
        </div>
      </div>
    </div>
  `;

  const elTermsRow = container.querySelector('[data-terms-row]');
  const elSumFormula = container.querySelector('[data-k-sum]');
  const elFlopStep = container.querySelector('[data-flop-step]');
  const elFlopDetail = container.querySelector('[data-flop-detail]');
  const elFlopTotal = container.querySelector('[data-flop-total]');
  const btnPlay = container.querySelector('[data-act="play"]');
  const btnPause = container.querySelector('[data-act="pause"]');
  const btnBack = container.querySelector('[data-act="back"]');
  const btnForward = container.querySelector('[data-act="forward"]');

  function stopTimer() {
    if (state.timer !== null) {
      window.clearInterval(state.timer);
      state.timer = null;
    }
    btnPlay.disabled = false;
    btnPause.disabled = true;
  }

  function drawPlayback() {
    const sx = state.sumX;
    const sy = state.sumY;
    const p = sx.length;
    const sums = partialSums(sx, sy);
    const k = state.step;

    elTermsRow.innerHTML = '';
    for (let i = 0; i < p; i += 1) {
      const active = i + 1 === k;
      const done = i + 1 <= k;
      const prod = sx[i] * sy[i];
      const card = document.createElement('div');
      card.className = `ip-term-card${done ? ' is-done' : ''}${active ? ' is-current' : ''}`;
      card.innerHTML = `
        <span class="ip-term-idx">i = ${i + 1}</span>
        <span class="ip-term-expr">(${fmt(sx[i])})(${fmt(sy[i])}) = <strong>${fmt(prod)}</strong></span>
        <span class="ip-term-sum">${done ? `sum: ${fmt(sums[i])}` : 'pending'}</span>
      `;
      elTermsRow.appendChild(card);
    }

    const mults = k;
    const adds = k > 0 ? k - 1 : 0;
    elFlopStep.textContent = `Step ${k} of ${p}`;
    elFlopDetail.textContent = `${mults} mult${mults === 1 ? '' : 's'}, ${adds} add${adds === 1 ? '' : 's'}`;
    elFlopTotal.textContent = `${flops(k)} / ${flops(p)} flops (2p - 1)`;

    btnBack.disabled = k === 0;
    btnForward.disabled = k >= p;

    if (k === 0) {
      renderTex(
        elSumFormula,
        `\\mathbf{x} = [${sx.map((v) => fmt(v)).join(',\\; ')}]^\\top,\\quad \\mathbf{y} = [${sy.map((v) => fmt(v)).join(',\\; ')}]^\\top \\;\\Rightarrow\\; \\text{ready (sum } = 0\\text{)}`,
        false,
        'Ready: running sum = 0'
      );
    } else {
      const pieces = [];
      for (let i = 0; i < k; i += 1) {
        pieces.push(`(${fmt(sx[i])})(${fmt(sy[i])})`);
      }
      const lhs = k === p ? '\\langle \\mathbf{x}, \\mathbf{y} \\rangle' : `\\sum_{i=1}^{${k}} x_i y_i`;
      renderTex(
        elSumFormula,
        `${lhs} = ${pieces.join(' + ')} = ${fmt(sums[k - 1])}`,
        false,
        `Running sum = ${fmt(sums[k - 1])}`
      );
    }
  }

  function startPlay(fromBeginning = false) {
    stopTimer();
    if (fromBeginning || state.step >= state.sumX.length) {
      state.step = 0;
    }
    if (prefersReducedMotion()) {
      state.step = state.sumX.length;
      drawPlayback();
      return;
    }
    btnPlay.disabled = true;
    btnPause.disabled = false;
    state.step += 1;
    drawPlayback();
    if (state.step >= state.sumX.length) {
      stopTimer();
      return;
    }
    state.timer = window.setInterval(() => {
      if (state.step < state.sumX.length) {
        state.step += 1;
        drawPlayback();
      }
      if (state.step >= state.sumX.length) {
        stopTimer();
      }
    }, 800);
  }

  btnForward.addEventListener('click', () => {
    stopTimer();
    if (state.step < state.sumX.length) state.step += 1;
    drawPlayback();
  });
  btnBack.addEventListener('click', () => {
    stopTimer();
    if (state.step > 0) state.step -= 1;
    drawPlayback();
  });
  container.querySelector('[data-act="reset"]').addEventListener('click', () => {
    stopTimer();
    state.step = 0;
    drawPlayback();
  });
  btnPause.addEventListener('click', () => stopTimer());
  btnPlay.addEventListener('click', () => startPlay(false));

  container._replayStation = () => startPlay(true);

  drawPlayback();
  katexRefreshCallbacks.push(drawPlayback);
}

function initPlaneWidget(container) {
  const isAnglesSet = container.dataset.presetSet === 'angles';
  const state = isAnglesSet
    ? { x: [1, 1], y: [1, 0], preset: 'ex126' }
    : { x: [3, 4], y: [3, 4], preset: 'fig110' };

  const presetsHtml = isAnglesSet
    ? `
          <button type="button" class="ip-chip" data-preset="ex125" aria-pressed="false">Example 1.25</button>
          <button type="button" class="ip-chip is-active" data-preset="ex126" aria-pressed="true">Example 1.26</button>
        `
    : `
          <button type="button" class="ip-chip is-active" data-preset="fig110" aria-pressed="true">Figure 1.10: [3, 4] with itself</button>
          <button type="button" class="ip-chip" data-preset="fig111" aria-pressed="false">Figure 1.11: orthogonal</button>
          <button type="button" class="ip-chip" data-preset="acute" aria-pressed="false">Two acute vectors</button>
        `;

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">Interactive figure · ℝ²</span>
          <h3 class="ip-title">Inner product, angle, and projection</h3>
        </div>
        <div class="ip-presets" role="group" aria-label="Vector presets from the notes">
          ${presetsHtml}
        </div>
      </div>

      <div class="ip-main-grid">
        <div class="ip-plane-wrap">
          <svg class="ip-svg" viewBox="0 0 360 360" role="group" aria-label="Two-dimensional plane with draggable vectors x and y"></svg>
          <p class="ip-hint">Drag vector tips or Tab to a tip and press arrow keys (hold Shift for 0.1 steps).</p>
        </div>

        <div class="ip-readouts" aria-live="polite">
          <div class="ip-stat-card ip-stat-primary">
            <span class="ip-stat-label">Inner product</span>
            <div class="ip-stat-math" data-k-dot></div>
          </div>
          <div class="ip-stat-row">
            <div class="ip-stat-card">
              <span class="ip-stat-label">Norm of x</span>
              <div class="ip-stat-math" data-k-nx></div>
            </div>
            <div class="ip-stat-card">
              <span class="ip-stat-label">Norm of y</span>
              <div class="ip-stat-math" data-k-ny></div>
            </div>
          </div>
          <div class="ip-stat-row">
            <div class="ip-stat-card">
              <span class="ip-stat-label">Angle</span>
              <div class="ip-stat-math" data-k-angle></div>
            </div>
            <div class="ip-stat-card">
              <span class="ip-stat-label">Projection of x on y</span>
              <div class="ip-stat-math" data-k-proj></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;

  const svg = container.querySelector('.ip-svg');
  const SIZE = 360;
  const CENTER = SIZE / 2;
  const SCALE = 30;

  const toPx = ([vx, vy]) => [CENTER + vx * SCALE, CENTER - vy * SCALE];
  const fromClient = (clientX, clientY, fine = false) => {
    const rect = svg.getBoundingClientRect();
    const sx = ((clientX - rect.left) / rect.width) * SIZE;
    const sy = ((clientY - rect.top) / rect.height) * SIZE;
    const rawX = (sx - CENTER) / SCALE;
    const rawY = (CENTER - sy) / SCALE;
    const quantum = fine ? 0.1 : 0.5;
    const snap = (v) => Math.max(-5, Math.min(5, Math.round(v / quantum) * quantum));
    return [Number(snap(rawX).toFixed(2)), Number(snap(rawY).toFixed(2))];
  };

  const defs = svgEl('defs');
  const makeMarker = (id, cls) => {
    const m = svgEl('marker', {
      id,
      viewBox: '0 0 10 10',
      refX: '8',
      refY: '5',
      markerWidth: '6',
      markerHeight: '6',
      orient: 'auto-start-reverse',
    });
    m.appendChild(svgEl('path', { d: 'M 0 1 L 10 5 L 0 9 z', class: cls }));
    return m;
  };
  const uid = Math.random().toString(36).slice(2, 7);
  defs.appendChild(makeMarker(`arr-x-${uid}`, 'ip-arrow-x'));
  defs.appendChild(makeMarker(`arr-y-${uid}`, 'ip-arrow-y'));
  defs.appendChild(makeMarker(`arr-p-${uid}`, 'ip-arrow-proj'));
  svg.appendChild(defs);

  const gridG = svgEl('g', { class: 'ip-grid' });
  for (let k = -5; k <= 5; k += 1) {
    const [gx] = toPx([k, 0]);
    const [, gy] = toPx([0, k]);
    gridG.appendChild(svgEl('line', { x1: gx, y1: 20, x2: gx, y2: SIZE - 20, class: k === 0 ? 'ip-axis' : 'ip-gridline' }));
    gridG.appendChild(svgEl('line', { x1: 20, y1: gy, x2: SIZE - 20, y2: gy, class: k === 0 ? 'ip-axis' : 'ip-gridline' }));
    if (k !== 0 && k % 2 === 0) {
      const tx = svgEl('text', { x: gx, y: CENTER + 15, 'text-anchor': 'middle', class: 'ip-tick' });
      tx.textContent = String(k);
      gridG.appendChild(tx);
      const ty = svgEl('text', { x: CENTER - 10, y: gy + 4, 'text-anchor': 'end', class: 'ip-tick' });
      ty.textContent = String(k);
      gridG.appendChild(ty);
    }
  }
  const lx1 = svgEl('text', { x: SIZE - 24, y: CENTER - 8, 'text-anchor': 'end', class: 'ip-axis-label' });
  lx1.textContent = 'x1';
  const lx2 = svgEl('text', { x: CENTER + 10, y: 32, 'text-anchor': 'start', class: 'ip-axis-label' });
  lx2.textContent = 'x2';
  gridG.append(lx1, lx2);
  svg.appendChild(gridG);

  const spanLine = svgEl('line', { class: 'ip-span-line' });
  const angleArc = svgEl('path', { class: 'ip-angle-arc' });
  const rightAnglePath = svgEl('path', { class: 'ip-right-angle' });
  const dropLine = svgEl('line', { class: 'ip-drop-line' });
  const projLine = svgEl('line', { class: 'ip-vec-proj', 'marker-end': `url(#arr-p-${uid})` });
  const yLine = svgEl('line', { class: 'ip-vec-y', 'marker-end': `url(#arr-y-${uid})` });
  const xLine = svgEl('line', { class: 'ip-vec-x', 'marker-end': `url(#arr-x-${uid})` });

  const projLabel = svgEl('text', { class: 'ip-svg-label ip-label-proj' });
  projLabel.textContent = 'proj_y(x)';
  const yLabel = svgEl('text', { class: 'ip-svg-label ip-label-y' });
  const xLabel = svgEl('text', { class: 'ip-svg-label ip-label-x' });

  function makeHandle(which, labelText) {
    const g = svgEl('g', {
      class: `ip-handle ip-handle-${which}`,
      tabindex: '0',
      role: 'slider',
      'aria-label': labelText,
      'aria-valuemin': '-5',
      'aria-valuemax': '5',
    });
    g.appendChild(svgEl('circle', { r: '18', class: 'ip-handle-hit' }));
    g.appendChild(svgEl('circle', { r: '7', class: 'ip-handle-dot' }));
    return g;
  }

  const handleY = makeHandle('y', 'Vector y tip. Use arrow keys to adjust coordinates');
  const handleX = makeHandle('x', 'Vector x tip. Use arrow keys to adjust coordinates');
  svg.append(spanLine, angleArc, rightAnglePath, dropLine, projLine, yLine, xLine, projLabel, yLabel, xLabel, handleY, handleX);

  const elDot = container.querySelector('[data-k-dot]');
  const elNx = container.querySelector('[data-k-nx]');
  const elNy = container.querySelector('[data-k-ny]');
  const elAngle = container.querySelector('[data-k-angle]');
  const elProj = container.querySelector('[data-k-proj]');

  function updatePresetButtons(presetName) {
    state.preset = presetName;
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = btn.dataset.preset === presetName;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function drawPlane() {
    const { x, y } = state;
    const [ox, oy] = toPx([0, 0]);
    const [xx, xy] = toPx(x);
    const [yx, yy] = toPx(y);

    xLine.setAttribute('x1', ox); xLine.setAttribute('y1', oy);
    xLine.setAttribute('x2', xx); xLine.setAttribute('y2', xy);
    yLine.setAttribute('x1', ox); yLine.setAttribute('y1', oy);
    yLine.setAttribute('x2', yx); yLine.setAttribute('y2', yy);

    handleX.setAttribute('transform', `translate(${xx}, ${xy})`);
    handleX.setAttribute('aria-valuetext', `x = [${fmt(x[0])}, ${fmt(x[1])}]`);
    handleY.setAttribute('transform', `translate(${yx}, ${yy})`);
    handleY.setAttribute('aria-valuetext', `y = [${fmt(y[0])}, ${fmt(y[1])}]`);

    const xBox = placePlotLabel(xLabel, xx, xy, `x = [${fmt(x[0])}, ${fmt(x[1])}]`, {
      minX: 24,
      maxX: 336,
      minY: 24,
      maxY: 336,
      preferLeft: x[0] < 0,
      preferAbove: x[1] >= 0,
      dx: 10,
      dyAbove: -10,
      dyBelow: 16,
    });

    const sameVec = Math.abs(x[0] - y[0]) < 0.05 && Math.abs(x[1] - y[1]) < 0.05;
    const yBox = placePlotLabel(yLabel, yx, yy, `y = [${fmt(y[0])}, ${fmt(y[1])}]`, {
      minX: 24,
      maxX: 336,
      minY: 24,
      maxY: 336,
      preferLeft: y[0] < 0,
      preferAbove: sameVec ? false : y[1] >= 0,
      dx: 10,
      dyAbove: -10,
      dyBelow: sameVec ? 18 : 16,
    });
    avoidLabelOverlap(yBox, [xBox], 24, 336);

    const d = dot(x, y);
    const nx = norm(x);
    const ny = norm(y);
    const ang = angleDegrees(x, y);
    const proj = projection(x, y);

    if (proj && ny > 1e-9) {
      const uy = [y[0] / ny, y[1] / ny];
      const [s1x, s1y] = toPx([-uy[0] * 5.2, -uy[1] * 5.2]);
      const [s2x, s2y] = toPx([uy[0] * 5.2, uy[1] * 5.2]);
      spanLine.setAttribute('x1', s1x); spanLine.setAttribute('y1', s1y);
      spanLine.setAttribute('x2', s2x); spanLine.setAttribute('y2', s2y);
      spanLine.style.display = '';

      const [px, py] = toPx(proj);
      dropLine.setAttribute('x1', xx); dropLine.setAttribute('y1', xy);
      dropLine.setAttribute('x2', px); dropLine.setAttribute('y2', py);
      dropLine.style.display = '';

      if (norm(proj) > 0.05 && !sameVec) {
        projLine.setAttribute('x1', ox); projLine.setAttribute('y1', oy);
        projLine.setAttribute('x2', px); projLine.setAttribute('y2', py);
        projLine.style.display = '';
        const pBox = placePlotLabel(projLabel, px, py, 'proj_y(x)', {
          minX: 24,
          maxX: 336,
          minY: 24,
          maxY: 336,
          preferLeft: proj[0] < 0,
          preferAbove: false,
          dx: 8,
          dyAbove: -9,
          dyBelow: 14,
        });
        avoidLabelOverlap(pBox, [xBox, yBox], 24, 336);
      } else {
        projLine.style.display = 'none';
        projLabel.style.display = 'none';
      }
    } else {
      spanLine.style.display = 'none';
      dropLine.style.display = 'none';
      projLine.style.display = 'none';
      projLabel.style.display = 'none';
    }

    if (ang !== null && nx > 0.2 && ny > 0.2 && ang > 1) {
      const r = 28;
      const a1 = Math.atan2(-x[1], x[0]);
      const a2 = Math.atan2(-y[1], y[0]);
      let diff = a2 - a1;
      while (diff <= -Math.PI) diff += 2 * Math.PI;
      while (diff > Math.PI) diff -= 2 * Math.PI;
      const sx = ox + r * Math.cos(a1);
      const sy = oy + r * Math.sin(a1);
      const ex = ox + r * Math.cos(a1 + diff);
      const ey = oy + r * Math.sin(a1 + diff);
      const sweep = diff >= 0 ? 1 : 0;
      angleArc.setAttribute('d', `M ${sx} ${sy} A ${r} ${r} 0 0 ${sweep} ${ex} ${ey}`);
      angleArc.style.display = '';

      if (Math.abs(ang - 90) < 0.8) {
        const u1 = [x[0] / nx, -x[1] / nx];
        const u2 = [y[0] / ny, -y[1] / ny];
        const sq = 14;
        const p1 = [ox + u1[0] * sq, oy + u1[1] * sq];
        const p12 = [ox + (u1[0] + u2[0]) * sq, oy + (u1[1] + u2[1]) * sq];
        const p2 = [ox + u2[0] * sq, oy + u2[1] * sq];
        rightAnglePath.setAttribute('d', `M ${p1[0]} ${p1[1]} L ${p12[0]} ${p12[1]} L ${p2[0]} ${p2[1]}`);
        rightAnglePath.style.display = '';
      } else {
        rightAnglePath.style.display = 'none';
      }
    } else {
      angleArc.style.display = 'none';
      rightAnglePath.style.display = 'none';
    }

    renderTex(
      elDot,
      `\\langle \\mathbf{x}, \\mathbf{y} \\rangle = (${fmt(x[0])})(${fmt(y[0])}) + (${fmt(x[1])})(${fmt(y[1])}) = ${fmt(d)}`,
      false,
      `<x, y> = (${fmt(x[0])})(${fmt(y[0])}) + (${fmt(x[1])})(${fmt(y[1])}) = ${fmt(d)}`
    );
    renderTex(elNx, `\\|\\mathbf{x}\\|_2 = ${fmt(nx)}`, false, `||x|| = ${fmt(nx)}`);
    renderTex(elNy, `\\|\\mathbf{y}\\|_2 = ${fmt(ny)}`, false, `||y|| = ${fmt(ny)}`);
    renderTex(
      elAngle,
      ang === null ? '\\theta = \\text{undefined}' : `\\theta = ${fmt(ang, 1)}^\\circ`,
      false,
      ang === null ? 'theta = undefined' : `theta = ${fmt(ang, 1)} deg`
    );
    renderTex(
      elProj,
      proj === null
        ? '\\operatorname{proj}_{\\mathbf{y}}(\\mathbf{x}) = \\text{undefined}'
        : `\\operatorname{proj}_{\\mathbf{y}}(\\mathbf{x}) = [${fmt(proj[0])},\\; ${fmt(proj[1])}]^\\top`,
      false,
      proj === null ? 'proj_y(x) = undefined' : `proj_y(x) = [${fmt(proj[0])}, ${fmt(proj[1])}]`
    );
  }

  let dragging = null;
  function attachDrag(handle, key) {
    handle.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      dragging = key;
      handle.setPointerCapture(e.pointerId);
      handle.focus();
    });
    handle.addEventListener('pointermove', (e) => {
      if (dragging !== key) return;
      state[key] = fromClient(e.clientX, e.clientY, e.shiftKey);
      updatePresetButtons('custom');
      drawPlane();
    });
    const release = (e) => {
      if (dragging === key) {
        dragging = null;
        if (handle.hasPointerCapture && handle.hasPointerCapture(e.pointerId)) {
          handle.releasePointerCapture(e.pointerId);
        }
      }
    };
    handle.addEventListener('pointerup', release);
    handle.addEventListener('pointercancel', release);

    handle.addEventListener('keydown', (e) => {
      const delta = e.shiftKey ? 0.1 : 0.5;
      let [vx, vy] = state[key];
      if (e.key === 'ArrowRight') vx += delta;
      else if (e.key === 'ArrowLeft') vx -= delta;
      else if (e.key === 'ArrowUp') vy += delta;
      else if (e.key === 'ArrowDown') vy -= delta;
      else return;
      e.preventDefault();
      state[key] = [
        Number(Math.max(-5, Math.min(5, vx)).toFixed(2)),
        Number(Math.max(-5, Math.min(5, vy)).toFixed(2)),
      ];
      updatePresetButtons('custom');
      drawPlane();
    });
  }
  attachDrag(handleX, 'x');
  attachDrag(handleY, 'y');

  function applyPreset(name) {
    if (name === 'fig110') {
      state.x = [3, 4];
      state.y = [3, 4];
    } else if (name === 'fig111') {
      state.x = [2, 3];
      state.y = [-3, 2];
    } else if (name === 'ex125') {
      state.x = [2, 2];
      state.y = [3, 0];
    } else if (name === 'ex126') {
      state.x = [1, 1];
      state.y = [1, 0];
    } else {
      state.x = [3, 1];
      state.y = [1, 3];
    }
    updatePresetButtons(name);
    drawPlane();
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });

  container._applyPreset = applyPreset;

  drawPlane();
  katexRefreshCallbacks.push(drawPlane);
}

function initInnerProductWidget(container) {
  const mode = container.dataset.mode;
  if (mode === 'sum') {
    initSumWidget(container);
  } else {
    initPlaneWidget(container);
  }
}

/* ==========================================================================
 * 1b. Linear Combination Widget ([data-widget="linear-combination"])
 * ========================================================================== */
function initLinearCombinationWidget(container) {
  const X1 = [2, 0];
  const X2 = [-1, 2];
  const state = {
    alpha1: 3.5,
    alpha2: 2,
    preset: 'ex15',
  };

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">Interactive figure · ℝ²</span>
          <h3 class="ip-title">Scale and add vectors head to tail</h3>
        </div>
        <div class="ip-presets" role="group" aria-label="Linear combination presets">
          <button type="button" class="ip-chip is-active" data-preset="ex15" aria-pressed="true">Example 1.5</button>
          <button type="button" class="ip-chip" data-preset="unit" aria-pressed="false">Unit weights</button>
          <button type="button" class="ip-chip" data-preset="flip" aria-pressed="false">Flip signs</button>
        </div>
      </div>

      <div class="ip-main-grid">
        <div class="lc-controls" role="group" aria-label="Scalar weights alpha 1 and alpha 2">
          <div class="lc-slider-row">
            <label class="lc-slider-label" for="lc-a1-range">α1</label>
            <button type="button" class="lc-step-btn" data-step-a1="-1" aria-label="Decrease alpha 1">-</button>
            <input id="lc-a1-range" class="lc-range" type="range" min="-2" max="4" step="0.1" value="3.5" aria-label="Scalar alpha 1" />
            <button type="button" class="lc-step-btn" data-step-a1="1" aria-label="Increase alpha 1">+</button>
            <span class="lc-slider-val" data-val-a1>3.5</span>
          </div>
          <div class="lc-slider-row">
            <label class="lc-slider-label" for="lc-a2-range">α2</label>
            <button type="button" class="lc-step-btn" data-step-a2="-1" aria-label="Decrease alpha 2">-</button>
            <input id="lc-a2-range" class="lc-range" type="range" min="-2" max="3" step="0.1" value="2" aria-label="Scalar alpha 2" />
            <button type="button" class="lc-step-btn" data-step-a2="1" aria-label="Increase alpha 2">+</button>
            <span class="lc-slider-val" data-val-a2>2</span>
          </div>
        </div>

        <div class="ip-plane-wrap">
          <svg class="ip-svg" viewBox="0 0 360 360" role="group" aria-label="Two-dimensional plane with basis vectors x1, x2 and combined vector y"></svg>
          <p class="ip-hint">Drag y on the plane or adjust alpha 1 and alpha 2 above (Shift for 0.1 steps).</p>
        </div>

        <div class="ip-readouts" aria-live="polite">
          <div class="ip-stat-card ip-stat-primary">
            <span class="ip-stat-label">Linear combination</span>
            <div class="ip-stat-math" data-k-comb></div>
          </div>
          <div class="ip-stat-row">
            <div class="ip-stat-card">
              <span class="ip-stat-label">First scaled vector</span>
              <div class="ip-stat-math" data-k-s1></div>
            </div>
            <div class="ip-stat-card">
              <span class="ip-stat-label">Second scaled vector</span>
              <div class="ip-stat-math" data-k-s2></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;

  const svg = container.querySelector('.ip-svg');
  const rangeA1 = container.querySelector('#lc-a1-range');
  const rangeA2 = container.querySelector('#lc-a2-range');
  const valA1 = container.querySelector('[data-val-a1]');
  const valA2 = container.querySelector('[data-val-a2]');
  const elComb = container.querySelector('[data-k-comb]');
  const elS1 = container.querySelector('[data-k-s1]');
  const elS2 = container.querySelector('[data-k-s2]');

  // Unique IDs for label-input pairing if multiple instances ever exist
  const uid = Math.random().toString(36).slice(2, 7);
  rangeA1.id = `lc-a1-${uid}`;
  rangeA2.id = `lc-a2-${uid}`;
  container.querySelector('label[for="lc-a1-range"]').setAttribute('for', rangeA1.id);
  container.querySelector('label[for="lc-a2-range"]').setAttribute('for', rangeA2.id);

  // Coordinate frame: x1 in [-4, 8], x2 in [-5, 7], span 12 -> 26 px/unit inside 24..336
  const SIZE = 360;
  const PAD = 24;
  const SCALE = 26;
  const OX = PAD + 4 * SCALE; // 128
  const OY = PAD + 7 * SCALE; // 206
  const toPx = ([vx, vy]) => [OX + vx * SCALE, OY - vy * SCALE];
  const fromClient = (clientX, clientY) => {
    const rect = svg.getBoundingClientRect();
    const sx = ((clientX - rect.left) / rect.width) * SIZE;
    const sy = ((clientY - rect.top) / rect.height) * SIZE;
    return [(sx - OX) / SCALE, (OY - sy) / SCALE];
  };

  const defs = svgEl('defs');
  const makeMarker = (id, cls) => {
    const m = svgEl('marker', {
      id,
      viewBox: '0 0 10 10',
      refX: '8',
      refY: '5',
      markerWidth: '6',
      markerHeight: '6',
      orient: 'auto-start-reverse',
    });
    m.appendChild(svgEl('path', { d: 'M 0 1 L 10 5 L 0 9 z', class: cls }));
    return m;
  };
  const lcClip = svgEl('clipPath', { id: `lc-clip-${uid}` });
  lcClip.appendChild(svgEl('rect', { x: PAD, y: PAD, width: SIZE - 2 * PAD, height: SIZE - 2 * PAD }));
  defs.appendChild(lcClip);
  defs.appendChild(makeMarker(`lc-arr-x1-${uid}`, 'ip-arrow-x'));
  defs.appendChild(makeMarker(`lc-arr-x2-${uid}`, 'ip-arrow-y'));
  defs.appendChild(makeMarker(`lc-arr-y-${uid}`, 'ip-arrow-proj'));
  svg.appendChild(defs);

  const gridG = svgEl('g', { class: 'ip-grid' });
  for (let kx = -4; kx <= 8; kx += 1) {
    const [gx] = toPx([kx, 0]);
    gridG.appendChild(svgEl('line', { x1: gx, y1: PAD, x2: gx, y2: SIZE - PAD, class: kx === 0 ? 'ip-axis' : 'ip-gridline' }));
    if (kx !== 0 && kx > -4 && kx < 8 && kx % 2 === 0) {
      const tx = svgEl('text', { x: gx, y: OY + 14, 'text-anchor': 'middle', class: 'ip-tick' });
      tx.textContent = String(kx);
      gridG.appendChild(tx);
    }
  }
  for (let ky = -5; ky <= 7; ky += 1) {
    const [, gy] = toPx([0, ky]);
    gridG.appendChild(svgEl('line', { x1: PAD, y1: gy, x2: SIZE - PAD, y2: gy, class: ky === 0 ? 'ip-axis' : 'ip-gridline' }));
    if (ky !== 0 && ky > -5 && ky < 7 && ky % 2 === 0) {
      const ty = svgEl('text', { x: OX - 8, y: gy + 3.5, 'text-anchor': 'end', class: 'ip-tick' });
      ty.textContent = String(ky);
      gridG.appendChild(ty);
    }
  }
  const ax1 = svgEl('text', { x: SIZE - PAD - 3, y: OY - 6, 'text-anchor': 'end', class: 'ip-axis-label' });
  ax1.textContent = 'x1';
  const ax2 = svgEl('text', { x: OX + 8, y: PAD + 12, 'text-anchor': 'start', class: 'ip-axis-label' });
  ax2.textContent = 'x2';
  gridG.append(ax1, ax2);
  svg.appendChild(gridG);

  const [ox, oy] = toPx([0, 0]);
  const [b1x, b1y] = toPx(X1);
  const [b2x, b2y] = toPx(X2);
  const basis1Line = svgEl('line', { x1: ox, y1: oy, x2: b1x, y2: b1y, class: 'lc-basis-x1' });
  const basis2Line = svgEl('line', { x1: ox, y1: oy, x2: b2x, y2: b2y, class: 'lc-basis-x2' });

  const vecG = svgEl('g', { 'clip-path': `url(#lc-clip-${uid})` });
  const s1Line = svgEl('line', { class: 'ip-vec-x', 'marker-end': `url(#lc-arr-x1-${uid})` });
  const tail2Line = svgEl('line', { class: 'lc-vec-tail', 'marker-end': `url(#lc-arr-x2-${uid})` });
  const resLine = svgEl('line', { class: 'lc-vec-res', 'marker-end': `url(#lc-arr-y-${uid})` });
  vecG.append(basis1Line, basis2Line, s1Line, tail2Line, resLine);

  const s1Lbl = svgEl('text', { class: 'ip-svg-label ip-label-x' });
  const tail2Lbl = svgEl('text', { class: 'ip-svg-label ip-label-y' });
  const resLbl = svgEl('text', { class: 'ip-svg-label ip-label-proj' });

  const handleRes = svgEl('g', {
    class: 'ip-handle ip-handle-res',
    tabindex: '0',
    role: 'slider',
    'aria-label': 'Combined vector y tip. Drag or use arrow keys to adjust scalars',
    'aria-valuemin': '-4',
    'aria-valuemax': '8',
  });
  handleRes.appendChild(svgEl('circle', { r: '18', class: 'ip-handle-hit' }));
  handleRes.appendChild(svgEl('circle', { r: '7', class: 'ip-handle-dot' }));

  svg.append(vecG, s1Lbl, tail2Lbl, resLbl, handleRes);

  const clampA1 = (v) => Number(Math.max(-2, Math.min(4, v)).toFixed(2));
  const clampA2 = (v) => Number(Math.max(-2, Math.min(3, v)).toFixed(2));

  function updatePresetButtons(presetName) {
    state.preset = presetName;
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = btn.dataset.preset === presetName;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function draw() {
    const { alpha1, alpha2 } = state;
    const v1 = [alpha1 * X1[0], alpha1 * X1[1]];
    const v2 = [alpha2 * X2[0], alpha2 * X2[1]];
    const y = combine(alpha1, alpha2, X1, X2);

    rangeA1.value = String(alpha1);
    rangeA2.value = String(alpha2);
    valA1.textContent = fmt(alpha1);
    valA2.textContent = fmt(alpha2);

    const [p1x, p1y] = toPx(v1);
    const [pyx, pyy] = toPx(y);
    const hx = Math.max(PAD, Math.min(SIZE - PAD, pyx));
    const hy = Math.max(PAD, Math.min(SIZE - PAD, pyy));

    s1Line.setAttribute('x1', ox); s1Line.setAttribute('y1', oy);
    s1Line.setAttribute('x2', p1x); s1Line.setAttribute('y2', p1y);
    s1Line.style.display = Math.hypot(v1[0], v1[1]) > 0.05 ? '' : 'none';

    tail2Line.setAttribute('x1', p1x); tail2Line.setAttribute('y1', p1y);
    tail2Line.setAttribute('x2', pyx); tail2Line.setAttribute('y2', pyy);
    tail2Line.style.display = Math.hypot(v2[0], v2[1]) > 0.05 ? '' : 'none';

    resLine.setAttribute('x1', ox); resLine.setAttribute('y1', oy);
    resLine.setAttribute('x2', pyx); resLine.setAttribute('y2', pyy);
    resLine.style.display = Math.hypot(y[0], y[1]) > 0.05 ? '' : 'none';

    handleRes.setAttribute('transform', `translate(${hx}, ${hy})`);
    handleRes.setAttribute('aria-valuetext', `alpha1 = ${fmt(alpha1)}, alpha2 = ${fmt(alpha2)}, y = [${fmt(y[0])}, ${fmt(y[1])}]`);

    const resBox = placePlotLabel(resLbl, hx, hy, `y = [${fmt(y[0])}, ${fmt(y[1])}]`, {
      minX: 28,
      maxX: 332,
      minY: 28,
      maxY: 332,
      preferLeft: y[0] >= 0,
      preferAbove: y[1] >= 0,
      dx: 9,
      dyAbove: -10,
      dyBelow: 16,
    });

    let s1Box = null;
    if (Math.abs(alpha1) > 0.05) {
      const s1MidX = 0.5 * (ox + Math.max(PAD, Math.min(SIZE - PAD, p1x)));
      s1Box = placePlotLabel(s1Lbl, s1MidX, p1y, `${fmt(alpha1)} x1`, {
        minX: 28,
        maxX: 332,
        minY: 28,
        maxY: 332,
        centerX: true,
        preferAbove: false,
        dyAbove: -8,
        dyBelow: 15,
      });
      avoidLabelOverlap(s1Box, [resBox], 28, 332);
    } else {
      s1Lbl.style.display = 'none';
    }

    if (Math.abs(alpha2) > 0.05) {
      const tMidX = 0.5 * (Math.max(PAD, Math.min(SIZE - PAD, p1x)) + hx);
      const tMidY = 0.5 * (p1y + hy);
      const t2Box = placePlotLabel(tail2Lbl, tMidX, tMidY, `${fmt(alpha2)} x2`, {
        minX: 28,
        maxX: 332,
        minY: 28,
        maxY: 332,
        preferLeft: tMidX > 250,
        preferAbove: true,
        dx: 8,
        dyAbove: -4,
        dyBelow: 13,
      });
      avoidLabelOverlap(t2Box, s1Box ? [resBox, s1Box] : [resBox], 28, 332);
    } else {
      tail2Lbl.style.display = 'none';
    }

    const sign2 = alpha2 < 0 ? '-' : '+';
    const absA2 = fmt(Math.abs(alpha2));
    renderTex(
      elComb,
      `\\mathbf{y} = ${fmt(alpha1)}\\mathbf{x}_1 ${sign2} ${absA2}\\mathbf{x}_2 = [${fmt(y[0])},\\; ${fmt(y[1])}]^\\top`,
      false,
      `y = ${fmt(alpha1)} x1 ${sign2} ${absA2} x2 = [${fmt(y[0])}, ${fmt(y[1])}]`
    );
    renderTex(
      elS1,
      `\\alpha_1\\mathbf{x}_1 = [${fmt(v1[0])},\\; ${fmt(v1[1])}]^\\top`,
      false,
      `alpha1 x1 = [${fmt(v1[0])}, ${fmt(v1[1])}]`
    );
    renderTex(
      elS2,
      `\\alpha_2\\mathbf{x}_2 = [${fmt(v2[0])},\\; ${fmt(v2[1])}]^\\top`,
      false,
      `alpha2 x2 = [${fmt(v2[0])}, ${fmt(v2[1])}]`
    );
  }

  rangeA1.addEventListener('input', () => {
    state.alpha1 = clampA1(Number(rangeA1.value));
    updatePresetButtons('custom');
    draw();
  });
  rangeA2.addEventListener('input', () => {
    state.alpha2 = clampA2(Number(rangeA2.value));
    updatePresetButtons('custom');
    draw();
  });

  container.querySelectorAll('[data-step-a1]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      const dir = Number(btn.dataset.stepA1);
      const step = e.shiftKey ? 0.1 : 0.5;
      state.alpha1 = clampA1(state.alpha1 + dir * step);
      updatePresetButtons('custom');
      draw();
    });
  });
  container.querySelectorAll('[data-step-a2]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      const dir = Number(btn.dataset.stepA2);
      const step = e.shiftKey ? 0.1 : 0.5;
      state.alpha2 = clampA2(state.alpha2 + dir * step);
      updatePresetButtons('custom');
      draw();
    });
  });

  let dragging = false;
  handleRes.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    dragging = true;
    handleRes.setPointerCapture(e.pointerId);
    handleRes.focus();
  });
  handleRes.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const rawY = fromClient(e.clientX, e.clientY);
    const solved = solve2(X1, X2, rawY);
    if (!solved) return;
    const q = e.shiftKey ? 0.1 : 0.5;
    state.alpha1 = clampA1(Math.round(solved[0] / q) * q);
    state.alpha2 = clampA2(Math.round(solved[1] / q) * q);
    updatePresetButtons('custom');
    draw();
  });
  const endDrag = (e) => {
    if (dragging) {
      dragging = false;
      if (handleRes.hasPointerCapture && handleRes.hasPointerCapture(e.pointerId)) {
        handleRes.releasePointerCapture(e.pointerId);
      }
    }
  };
  handleRes.addEventListener('pointerup', endDrag);
  handleRes.addEventListener('pointercancel', endDrag);

  handleRes.addEventListener('keydown', (e) => {
    const step = e.shiftKey ? 0.1 : 0.5;
    if (e.key === 'ArrowRight') state.alpha1 = clampA1(state.alpha1 + step);
    else if (e.key === 'ArrowLeft') state.alpha1 = clampA1(state.alpha1 - step);
    else if (e.key === 'ArrowUp') state.alpha2 = clampA2(state.alpha2 + step);
    else if (e.key === 'ArrowDown') state.alpha2 = clampA2(state.alpha2 - step);
    else return;
    e.preventDefault();
    updatePresetButtons('custom');
    draw();
  });

  function applyPreset(name) {
    if (name === 'ex15') {
      state.alpha1 = 3.5;
      state.alpha2 = 2;
    } else if (name === 'unit') {
      state.alpha1 = 1;
      state.alpha2 = 1;
    } else if (name === 'flip') {
      state.alpha1 = -1;
      state.alpha2 = -1;
    }
    updatePresetButtons(name);
    draw();
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
  container._applyPreset = applyPreset;

  draw();
  katexRefreshCallbacks.push(draw);
}

/* ==========================================================================
 * 1c. Quadratic Contours Widget ([data-widget="quadratic-contours"])
 * ========================================================================== */
function initQuadraticContoursWidget(container) {
  const H = [[1, 0], [0, 1]];
  const B = [3, 2];
  const xMin = quadMinimizer(H, B) || B;
  const fMin = quadValue(xMin, H, B);
  const state = {
    x: [1, 4],
    preset: 'sample',
  };

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">Interactive figure · Example 1.15</span>
          <h3 class="ip-title">Contours and gradient of a 2D quadratic</h3>
        </div>
        <div class="ip-presets" role="group" aria-label="Quadratic contour presets">
          <button type="button" class="ip-chip" data-preset="minimum" aria-pressed="false">Minimum</button>
          <button type="button" class="ip-chip is-active" data-preset="sample" aria-pressed="true">x = [1, 4]</button>
          <button type="button" class="ip-chip" data-preset="origin" aria-pressed="false">Origin</button>
        </div>
      </div>

      <div class="ip-main-grid">
        <div class="ip-plane-wrap">
          <svg class="ip-svg" viewBox="0 0 360 360" role="group" aria-label="Contour plot of f(x) centered at b = [3, 2] with draggable point x and gradient arrow"></svg>
          <p class="ip-hint">Drag point x or focus it and press arrow keys (Shift for 0.1 steps).</p>
        </div>

        <div class="ip-readouts" aria-live="polite">
          <div class="ip-stat-card ip-stat-primary">
            <span class="ip-stat-label">Function value</span>
            <div class="ip-stat-math" data-k-fval></div>
          </div>
          <div class="ip-stat-row">
            <div class="ip-stat-card">
              <span class="ip-stat-label">Gradient</span>
              <div class="ip-stat-math" data-k-grad></div>
            </div>
            <div class="ip-stat-card">
              <span class="ip-stat-label">Minimizer</span>
              <div class="ip-stat-math" data-k-min></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;

  const svg = container.querySelector('.ip-svg');
  const elFval = container.querySelector('[data-k-fval]');
  const elGrad = container.querySelector('[data-k-grad]');
  const elMin = container.querySelector('[data-k-min]');

  // Domain: x1 in [-1, 7], x2 in [-2, 6], span 8 -> 39 px/unit inside 24..336
  const SIZE = 360;
  const PAD = 24;
  const SCALE = 39;
  const X1_MIN = -1;
  const X2_MIN = -2;
  const toPx = ([vx, vy]) => [PAD + (vx - X1_MIN) * SCALE, SIZE - PAD - (vy - X2_MIN) * SCALE];
  const fromClient = (clientX, clientY, fine = false) => {
    const rect = svg.getBoundingClientRect();
    const sx = ((clientX - rect.left) / rect.width) * SIZE;
    const sy = ((clientY - rect.top) / rect.height) * SIZE;
    const rawX = X1_MIN + (sx - PAD) / SCALE;
    const rawY = X2_MIN + (SIZE - PAD - sy) / SCALE;
    const q = fine ? 0.1 : 0.5;
    const snapX = Math.max(-1, Math.min(7, Math.round(rawX / q) * q));
    const snapY = Math.max(-2, Math.min(6, Math.round(rawY / q) * q));
    return [Number(snapX.toFixed(2)), Number(snapY.toFixed(2))];
  };

  const uid = Math.random().toString(36).slice(2, 7);
  const defs = svgEl('defs');
  const clip = svgEl('clipPath', { id: `qc-clip-${uid}` });
  clip.appendChild(svgEl('rect', { x: PAD, y: PAD, width: SIZE - 2 * PAD, height: SIZE - 2 * PAD }));
  defs.appendChild(clip);

  const gradMarker = svgEl('marker', {
    id: `qc-arr-g-${uid}`,
    viewBox: '0 0 10 10',
    refX: '8',
    refY: '5',
    markerWidth: '6',
    markerHeight: '6',
    orient: 'auto-start-reverse',
  });
  gradMarker.appendChild(svgEl('path', { d: 'M 0 1 L 10 5 L 0 9 z', class: 'ip-arrow-y' }));
  defs.appendChild(gradMarker);
  svg.appendChild(defs);

  const gridG = svgEl('g', { class: 'ip-grid' });
  const [ox, oy] = toPx([0, 0]);
  for (let kx = -1; kx <= 7; kx += 1) {
    const [gx] = toPx([kx, 0]);
    gridG.appendChild(svgEl('line', { x1: gx, y1: PAD, x2: gx, y2: SIZE - PAD, class: kx === 0 ? 'ip-axis' : 'ip-gridline' }));
    if (kx > 0 && kx < 7 && kx % 2 === 1) {
      const tx = svgEl('text', { x: gx, y: oy + 14, 'text-anchor': 'middle', class: 'ip-tick' });
      tx.textContent = String(kx);
      gridG.appendChild(tx);
    }
  }
  for (let ky = -2; ky <= 6; ky += 1) {
    const [, gy] = toPx([0, ky]);
    gridG.appendChild(svgEl('line', { x1: PAD, y1: gy, x2: SIZE - PAD, y2: gy, class: ky === 0 ? 'ip-axis' : 'ip-gridline' }));
    if (ky !== 0 && ky > -2 && ky < 6 && ky % 2 === 0) {
      const ty = svgEl('text', { x: ox - 7, y: gy + 3.5, 'text-anchor': 'end', class: 'ip-tick' });
      ty.textContent = String(ky);
      gridG.appendChild(ty);
    }
  }
  const ax1 = svgEl('text', { x: SIZE - PAD - 3, y: oy - 6, 'text-anchor': 'end', class: 'ip-axis-label' });
  ax1.textContent = 'x1';
  const ax2 = svgEl('text', { x: ox + 8, y: PAD + 12, 'text-anchor': 'start', class: 'ip-axis-label' });
  ax2.textContent = 'x2';
  gridG.append(ax1, ax2);
  svg.appendChild(gridG);

  const [bx, by] = toPx(xMin);
  const contourG = svgEl('g', { 'clip-path': `url(#qc-clip-${uid})` });
  [0.8, 1.6, 2.4, 3.2, 4.0].forEach((r) => {
    contourG.appendChild(svgEl('circle', { cx: bx, cy: by, r: (r * SCALE).toFixed(1), class: 'qc-contour' }));
  });
  const activeContour = svgEl('circle', { cx: bx, cy: by, r: '0', class: 'qc-contour-active' });
  contourG.appendChild(activeContour);
  svg.appendChild(contourG);

  // Dashed coordinate guides and marked minimizer b = [3, 2]
  const [bxAxis] = toPx([xMin[0], 0]);
  const [, byAxis] = toPx([0, xMin[1]]);
  const guideV = svgEl('line', { x1: bx, y1: by, x2: bxAxis, y2: oy, class: 'qc-guide' });
  const guideH = svgEl('line', { x1: bx, y1: by, x2: ox, y2: byAxis, class: 'qc-guide' });
  const minDot = svgEl('circle', { cx: bx, cy: by, r: '5.5', class: 'qc-min-dot' });
  const minLbl = svgEl('text', { class: 'ip-svg-label ip-label-proj' });
  const minLblText = `b = [${fmt(xMin[0])}, ${fmt(xMin[1])}], f = ${fmt(fMin)}`;

  const gradLine = svgEl('line', { class: 'qc-grad-line', 'marker-end': `url(#qc-arr-g-${uid})` });
  const gradLbl = svgEl('text', { class: 'ip-svg-label ip-label-y' });
  const xLbl = svgEl('text', { class: 'ip-svg-label ip-label-x' });

  const handleX = svgEl('g', {
    class: 'ip-handle ip-handle-x',
    tabindex: '0',
    role: 'slider',
    'aria-label': 'Point x on contour plot. Drag or use arrow keys',
    'aria-valuemin': '-2',
    'aria-valuemax': '7',
  });
  handleX.appendChild(svgEl('circle', { r: '18', class: 'ip-handle-hit' }));
  handleX.appendChild(svgEl('circle', { r: '7', class: 'ip-handle-dot' }));

  svg.append(guideV, guideH, minDot, minLbl, gradLine, gradLbl, xLbl, handleX);

  function updatePresetButtons(presetName) {
    state.preset = presetName;
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = btn.dataset.preset === presetName;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function draw() {
    const { x } = state;
    const fx = quadValue(x, H, B);
    const g = quadGradient(x, H, B);
    const gNorm = Math.hypot(g[0], g[1]);
    const [px, py] = toPx(x);

    activeContour.setAttribute('r', (gNorm * SCALE).toFixed(1));
    activeContour.style.display = gNorm > 0.03 ? '' : 'none';

    handleX.setAttribute('transform', `translate(${px}, ${py})`);
    handleX.setAttribute('aria-valuetext', `x = [${fmt(x[0])}, ${fmt(x[1])}], f(x) = ${fmt(fx)}, gradient = [${fmt(g[0])}, ${fmt(g[1])}]`);

    const minBox = placePlotLabel(minLbl, bx, by, minLblText, {
      minX: 28,
      maxX: 332,
      minY: 28,
      maxY: 332,
      preferLeft: false,
      preferAbove: false,
      dx: 8,
      dyAbove: -10,
      dyBelow: 15,
    });

    const xBox = placePlotLabel(xLbl, px, py, `x = [${fmt(x[0])}, ${fmt(x[1])}]`, {
      minX: 28,
      maxX: 332,
      minY: 28,
      maxY: 332,
      preferLeft: gNorm > 0.05 ? g[0] > 0 : true,
      preferAbove: gNorm > 0.05 ? g[1] < 0 : true,
      dx: 9,
      dyAbove: -10,
      dyBelow: 16,
    });
    avoidLabelOverlap(xBox, [minBox], 28, 332);

    if (gNorm > 0.05) {
      // Scale gradient arrow along its exact direction so the tip stays inside the plot frame
      let arrowScale = Math.min(0.55, 1.5 / gNorm);
      if (g[0] < 0) arrowScale = Math.min(arrowScale, Math.max(0, (-0.84 - x[0]) / g[0]));
      else if (g[0] > 0) arrowScale = Math.min(arrowScale, Math.max(0, (6.84 - x[0]) / g[0]));
      if (g[1] < 0) arrowScale = Math.min(arrowScale, Math.max(0, (-1.84 - x[1]) / g[1]));
      else if (g[1] > 0) arrowScale = Math.min(arrowScale, Math.max(0, (5.84 - x[1]) / g[1]));

      const tipMath = [x[0] + g[0] * arrowScale, x[1] + g[1] * arrowScale];
      const [tx, ty] = toPx(tipMath);
      if (Math.hypot(tx - px, ty - py) >= 6) {
        gradLine.setAttribute('x1', px); gradLine.setAttribute('y1', py);
        gradLine.setAttribute('x2', tx); gradLine.setAttribute('y2', ty);
        gradLine.style.display = '';
      } else {
        gradLine.style.display = 'none';
      }
      const gBox = placePlotLabel(gradLbl, tx, ty, `x - b = [${fmt(g[0])}, ${fmt(g[1])}]`, {
        minX: 28,
        maxX: 332,
        minY: 28,
        maxY: 332,
        preferLeft: g[0] < 0,
        preferAbove: g[1] >= 0,
        dx: 7,
        dyAbove: -8,
        dyBelow: 14,
      });
      avoidLabelOverlap(gBox, [xBox, minBox], 28, 332);
    } else {
      gradLine.style.display = 'none';
      gradLbl.style.display = 'none';
    }

    renderTex(
      elFval,
      `f(\\mathbf{x}) = \\tfrac{1}{2}(x_1^2 + x_2^2) - (3x_1 + 2x_2) = ${fmt(fx)}`,
      false,
      `f(x) = ${fmt(fx)}`
    );
    renderTex(
      elGrad,
      `\\mathbf{x} - \\mathbf{b} = [${fmt(g[0])},\\; ${fmt(g[1])}]^\\top`,
      false,
      `x - b = [${fmt(g[0])}, ${fmt(g[1])}]`
    );
    renderTex(
      elMin,
      `\\mathbf{b} = [${fmt(xMin[0])},\\; ${fmt(xMin[1])}]^\\top,\\; f(\\mathbf{b}) = ${fmt(fMin)}`,
      false,
      `b = [${fmt(xMin[0])}, ${fmt(xMin[1])}], f(b) = ${fmt(fMin)}`
    );
  }

  let dragging = false;
  handleX.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    dragging = true;
    handleX.setPointerCapture(e.pointerId);
    handleX.focus();
  });
  handleX.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    state.x = fromClient(e.clientX, e.clientY, e.shiftKey);
    updatePresetButtons('custom');
    draw();
  });
  const endDrag = (e) => {
    if (dragging) {
      dragging = false;
      if (handleX.hasPointerCapture && handleX.hasPointerCapture(e.pointerId)) {
        handleX.releasePointerCapture(e.pointerId);
      }
    }
  };
  handleX.addEventListener('pointerup', endDrag);
  handleX.addEventListener('pointercancel', endDrag);

  handleX.addEventListener('keydown', (e) => {
    const step = e.shiftKey ? 0.1 : 0.5;
    let [vx, vy] = state.x;
    if (e.key === 'ArrowRight') vx += step;
    else if (e.key === 'ArrowLeft') vx -= step;
    else if (e.key === 'ArrowUp') vy += step;
    else if (e.key === 'ArrowDown') vy -= step;
    else return;
    e.preventDefault();
    state.x = [
      Number(Math.max(-1, Math.min(7, vx)).toFixed(2)),
      Number(Math.max(-2, Math.min(6, vy)).toFixed(2)),
    ];
    updatePresetButtons('custom');
    draw();
  });

  function applyPreset(name) {
    if (name === 'minimum') {
      state.x = [...xMin];
    } else if (name === 'origin') {
      state.x = [0, 0];
    } else {
      state.x = [1, 4];
    }
    updatePresetButtons(name);
    draw();
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
  container._applyPreset = applyPreset;

  draw();
  katexRefreshCallbacks.push(draw);
}

/* ==========================================================================
 * 1d. Norm Balls Widget ([data-widget="norm-balls"])
 * ========================================================================== */
function initNormBallsWidget(container) {
  const state = {
    x: [0.8, 0.6],
    bound: 1.6,
    preset: 'unit',
  };

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">Interactive figure · Section 1.5.2</span>
          <h3 class="ip-title">Unit balls of the three norms</h3>
        </div>
        <div class="ip-presets" role="group" aria-label="Norm ball presets">
          <button type="button" class="ip-chip is-active" data-preset="unit" aria-pressed="true">Unit view</button>
          <button type="button" class="ip-chip" data-preset="ex119" aria-pressed="false">Example 1.19</button>
          <button type="button" class="ip-chip" data-preset="axis" aria-pressed="false">Axis corner</button>
        </div>
      </div>

      <div class="ip-main-grid">
        <div class="ip-plane-wrap">
          <svg class="ip-svg" viewBox="0 0 360 360" role="group" aria-label="Unit balls of the l1, l2, and l-infinity norms with draggable vector x"></svg>
          <div class="nb-legend" aria-hidden="true">
            <span class="nb-legend-item"><span class="nb-swatch nb-swatch-l1"></span>ℓ1 &le; 1</span>
            <span class="nb-legend-item"><span class="nb-swatch nb-swatch-l2"></span>ℓ2 &le; 1</span>
            <span class="nb-legend-item"><span class="nb-swatch nb-swatch-linf"></span>ℓ∞ &le; 1</span>
          </div>
          <p class="ip-hint">Drag vector x or focus its tip and press arrow keys (Shift for fine steps).</p>
        </div>

        <div class="ip-readouts" aria-live="polite">
          <div class="ip-stat-card ip-stat-primary">
            <span class="ip-stat-label">Vector x</span>
            <div class="ip-stat-math" data-k-vec></div>
          </div>
          <div class="ip-stat-row-3">
            <div class="ip-stat-card">
              <span class="ip-stat-label">l2 norm</span>
              <div class="ip-stat-math" data-k-n2></div>
            </div>
            <div class="ip-stat-card">
              <span class="ip-stat-label">l1 norm</span>
              <div class="ip-stat-math" data-k-n1></div>
            </div>
            <div class="ip-stat-card">
              <span class="ip-stat-label">l-inf norm</span>
              <div class="ip-stat-math" data-k-ninf></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;

  const svg = container.querySelector('.ip-svg');
  const elVec = container.querySelector('[data-k-vec]');
  const elN2 = container.querySelector('[data-k-n2]');
  const elN1 = container.querySelector('[data-k-n1]');
  const elNinf = container.querySelector('[data-k-ninf]');

  const SIZE = 360;
  const CENTER = SIZE / 2;
  const HALF_SPAN = 156; // 24..336
  const scaleNow = () => HALF_SPAN / state.bound;
  const toPx = ([vx, vy]) => {
    const sc = scaleNow();
    return [CENTER + vx * sc, CENTER - vy * sc];
  };
  const fromClient = (clientX, clientY, fine = false) => {
    const rect = svg.getBoundingClientRect();
    const sx = ((clientX - rect.left) / rect.width) * SIZE;
    const sy = ((clientY - rect.top) / rect.height) * SIZE;
    const sc = scaleNow();
    const rawX = (sx - CENTER) / sc;
    const rawY = (CENTER - sy) / sc;
    const q = state.bound <= 2 ? (fine ? 0.05 : 0.1) : (fine ? 0.1 : 0.5);
    const lim = state.bound <= 2 ? 1.55 : 4.5;
    const snap = (v) => Math.max(-lim, Math.min(lim, Math.round(v / q) * q));
    return [Number(snap(rawX).toFixed(2)), Number(snap(rawY).toFixed(2))];
  };

  const uid = Math.random().toString(36).slice(2, 7);
  const defs = svgEl('defs');
  const xMarker = svgEl('marker', {
    id: `nb-arr-x-${uid}`,
    viewBox: '0 0 10 10',
    refX: '8',
    refY: '5',
    markerWidth: '6',
    markerHeight: '6',
    orient: 'auto-start-reverse',
  });
  xMarker.appendChild(svgEl('path', { d: 'M 0 1 L 10 5 L 0 9 z', class: 'ip-arrow-x' }));
  defs.appendChild(xMarker);
  svg.appendChild(defs);

  const gridG = svgEl('g', { class: 'ip-grid' });
  const polyLinf = svgEl('polygon', { class: 'nb-ball-linf' });
  const polyL2 = svgEl('polygon', { class: 'nb-ball-l2' });
  const polyL1 = svgEl('polygon', { class: 'nb-ball-l1' });
  const vecLine = svgEl('line', { class: 'ip-vec-x', 'marker-end': `url(#nb-arr-x-${uid})` });
  const vecLbl = svgEl('text', { class: 'ip-svg-label ip-label-x' });

  const handleX = svgEl('g', {
    class: 'ip-handle ip-handle-x',
    tabindex: '0',
    role: 'slider',
    'aria-label': 'Vector x tip. Drag or use arrow keys to adjust coordinates',
    'aria-valuemin': '-4.5',
    'aria-valuemax': '4.5',
  });
  handleX.appendChild(svgEl('circle', { r: '18', class: 'ip-handle-hit' }));
  handleX.appendChild(svgEl('circle', { r: '7', class: 'ip-handle-dot' }));

  svg.append(gridG, polyLinf, polyL2, polyL1, vecLine, vecLbl, handleX);

  function sampleBallPoints(kind, samples) {
    const pts = [];
    for (let i = 0; i < samples; i += 1) {
      const [ux, uy] = unitBallPoint(kind, i / samples);
      const [px, py] = toPx([ux, uy]);
      pts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
    }
    return pts.join(' ');
  }

  function rebuildGridAndBalls() {
    gridG.innerHTML = '';
    const ticks = state.bound <= 2 ? [-1, -0.5, 0, 0.5, 1] : [-4, -3, -2, -1, 0, 1, 2, 3, 4];
    ticks.forEach((k) => {
      const [gx] = toPx([k, 0]);
      const [, gy] = toPx([0, k]);
      gridG.appendChild(svgEl('line', { x1: gx, y1: 24, x2: gx, y2: SIZE - 24, class: k === 0 ? 'ip-axis' : 'ip-gridline' }));
      gridG.appendChild(svgEl('line', { x1: 24, y1: gy, x2: SIZE - 24, y2: gy, class: k === 0 ? 'ip-axis' : 'ip-gridline' }));
      const showLbl = state.bound <= 2 ? Math.abs(k) === 1 : k !== 0 && k % 2 === 0;
      if (showLbl) {
        const tx = svgEl('text', { x: gx, y: CENTER + 14, 'text-anchor': 'middle', class: 'ip-tick' });
        tx.textContent = String(k);
        gridG.appendChild(tx);
        const ty = svgEl('text', { x: CENTER - 8, y: gy + 3.5, 'text-anchor': 'end', class: 'ip-tick' });
        ty.textContent = String(k);
        gridG.appendChild(ty);
      }
    });
    const ax1 = svgEl('text', { x: SIZE - 27, y: CENTER - 7, 'text-anchor': 'end', class: 'ip-axis-label' });
    ax1.textContent = 'x1';
    const ax2 = svgEl('text', { x: CENTER + 8, y: 36, 'text-anchor': 'start', class: 'ip-axis-label' });
    ax2.textContent = 'x2';
    gridG.append(ax1, ax2);

    polyLinf.setAttribute('points', sampleBallPoints('linf', 4));
    polyL2.setAttribute('points', sampleBallPoints('l2', 64));
    polyL1.setAttribute('points', sampleBallPoints('l1', 4));
  }

  function updatePresetButtons(presetName) {
    state.preset = presetName;
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = btn.dataset.preset === presetName;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  let lastBound = 0;
  function draw() {
    if (state.bound !== lastBound) {
      lastBound = state.bound;
      rebuildGridAndBalls();
    }
    const { x } = state;
    const n2 = norm2(x);
    const n1 = norm1(x);
    const nInf = normInf(x);

    const [px, py] = toPx(x);
    vecLine.setAttribute('x1', CENTER); vecLine.setAttribute('y1', CENTER);
    vecLine.setAttribute('x2', px); vecLine.setAttribute('y2', py);
    vecLine.style.display = n2 > 0.02 ? '' : 'none';

    handleX.setAttribute('transform', `translate(${px}, ${py})`);
    handleX.setAttribute('aria-valuetext', `x = [${fmt(x[0])}, ${fmt(x[1])}], l2 = ${fmt(n2)}, l1 = ${fmt(n1)}, linf = ${fmt(nInf)}`);

    placePlotLabel(vecLbl, px, py, `x = [${fmt(x[0])}, ${fmt(x[1])}]`, {
      minX: 28,
      maxX: 332,
      minY: 28,
      maxY: 332,
      preferLeft: x[0] < 0,
      preferAbove: x[1] >= 0,
      dx: 8,
      dyAbove: -10,
      dyBelow: 15,
    });

    renderTex(elVec, `\\mathbf{x} = [${fmt(x[0])},\\; ${fmt(x[1])}]^\\top`, false, `x = [${fmt(x[0])}, ${fmt(x[1])}]`);
    renderTex(elN2, `\\|\\mathbf{x}\\|_2 = ${fmt(n2)}`, false, `||x||_2 = ${fmt(n2)}`);
    renderTex(elN1, `\\|\\mathbf{x}\\|_1 = ${fmt(n1)}`, false, `||x||_1 = ${fmt(n1)}`);
    renderTex(elNinf, `\\|\\mathbf{x}\\|_\\infty = ${fmt(nInf)}`, false, `||x||_inf = ${fmt(nInf)}`);
  }

  let dragging = false;
  handleX.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    dragging = true;
    handleX.setPointerCapture(e.pointerId);
    handleX.focus();
  });
  handleX.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    state.x = fromClient(e.clientX, e.clientY, e.shiftKey);
    updatePresetButtons('custom');
    draw();
  });
  const endDrag = (e) => {
    if (dragging) {
      dragging = false;
      if (handleX.hasPointerCapture && handleX.hasPointerCapture(e.pointerId)) {
        handleX.releasePointerCapture(e.pointerId);
      }
    }
  };
  handleX.addEventListener('pointerup', endDrag);
  handleX.addEventListener('pointercancel', endDrag);

  handleX.addEventListener('keydown', (e) => {
    const step = state.bound <= 2 ? (e.shiftKey ? 0.05 : 0.1) : (e.shiftKey ? 0.1 : 0.5);
    let [vx, vy] = state.x;
    if (e.key === 'ArrowRight') vx += step;
    else if (e.key === 'ArrowLeft') vx -= step;
    else if (e.key === 'ArrowUp') vy += step;
    else if (e.key === 'ArrowDown') vy -= step;
    else return;
    e.preventDefault();
    if (Math.max(Math.abs(vx), Math.abs(vy)) > 1.55 && state.bound <= 2) {
      state.bound = 4.5;
    }
    const lim = state.bound <= 2 ? 1.55 : 4.5;
    state.x = [
      Number(Math.max(-lim, Math.min(lim, vx)).toFixed(2)),
      Number(Math.max(-lim, Math.min(lim, vy)).toFixed(2)),
    ];
    updatePresetButtons('custom');
    draw();
  });

  function applyPreset(name) {
    if (name === 'ex119') {
      state.x = [3, -4];
      state.bound = 4.5;
    } else if (name === 'axis') {
      state.x = [1, 0];
      state.bound = 1.6;
    } else {
      state.x = [0.8, 0.6];
      state.bound = 1.6;
    }
    updatePresetButtons(name);
    draw();
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
  container._applyPreset = applyPreset;

  draw();
  katexRefreshCallbacks.push(draw);
}

/* ==========================================================================
 * 1e. Chapter 2 Shared Number Formatting & Four Interactive Widgets
 * ========================================================================== */
function fmtPlain(n, digits = 3) {
  if (n === null || n === undefined || Number.isNaN(n)) return 'undefined';
  if (!Number.isFinite(n)) return n > 0 ? 'inf' : '-inf';
  const abs = Math.abs(n);
  if (abs === 0) return '0';
  if (abs >= 1e4 || abs < 1e-3) {
    const exp = Math.floor(Math.log10(abs));
    const mant = (n / 10 ** exp).toFixed(2);
    return `${mant} × 10${toSuperscript(exp)}`;
  }
  return fmt(n, digits);
}

function fmtSciTex(n, digits = 3) {
  if (n === null || n === undefined || Number.isNaN(n)) return '\\text{undefined}';
  if (!Number.isFinite(n)) return n > 0 ? '\\infty' : '-\\infty';
  const abs = Math.abs(n);
  if (abs === 0) return '0';
  if (abs >= 1e4 || abs < 1e-3) {
    const exp = Math.floor(Math.log10(abs));
    const mant = (n / 10 ** exp).toFixed(2);
    return `${mant} \\times 10^{${exp}}`;
  }
  return fmt(n, digits);
}

function initGd1dWidget(container) {
  const uid = Math.random().toString(36).slice(2, 7);
  const MAX_STEPS = 12;
  const X0_INIT = 2;
  const X_STAR = -2 / 3;
  const Y_STAR = ex21Value(X_STAR);

  const state = {
    eta: 0.1,
    step: 4,
    preset: 'ex21',
    timer: null,
  };

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">Interactive figure · Example 2.1</span>
          <h3 class="ip-title">Gradient descent on a 1D quadratic</h3>
        </div>
        <div class="ip-presets" role="group" aria-label="Step size presets">
          <button type="button" class="ip-chip is-active" data-preset="ex21" aria-pressed="true">Example 2.1 (0.1)</button>
          <button type="button" class="ip-chip" data-preset="slow" aria-pressed="false">Slow (0.04)</button>
          <button type="button" class="ip-chip" data-preset="diverge" aria-pressed="false">Diverging (0.36)</button>
        </div>
      </div>

      <div class="ip-main-grid">
        <div class="ip-plane-wrap">
          <svg class="ip-svg ip-svg-wide" viewBox="0 0 360 248" tabindex="0" role="group" aria-label="Parabola f(x) = 3x^2 + 4x - 2 on [-3, 3] with gradient descent iterates from x0 = 2. Press Left or Right arrow keys to step"></svg>
          <p class="ip-hint">Adjust step size η or step through the iterates. Above η = 1/3 each step overshoots by more than the last, and the iterates leave the plot.</p>
        </div>

        <div class="lc-controls" role="group" aria-label="Step size eta control">
          <div class="lc-slider-row">
            <label class="lc-slider-label" for="gd1d-eta-${uid}">η</label>
            <button type="button" class="lc-step-btn" data-eta-delta="-0.01" aria-label="Decrease step size eta">-</button>
            <input id="gd1d-eta-${uid}" class="lc-range" type="range" min="0.01" max="0.40" step="0.01" value="0.10" aria-label="Step size eta from 0.01 to 0.40" />
            <button type="button" class="lc-step-btn" data-eta-delta="0.01" aria-label="Increase step size eta">+</button>
            <output class="lc-slider-val" data-eta-out>0.10</output>
          </div>
        </div>

        <div class="ip-controls" role="group" aria-label="1D gradient descent playback controls">
          <button type="button" class="ip-btn ip-btn-primary" data-act="play" aria-label="Play gradient descent steps">Play</button>
          <button type="button" class="ip-btn" data-act="pause" aria-label="Pause gradient descent steps" disabled>Pause</button>
          <button type="button" class="ip-btn" data-act="back" aria-label="Step back">Step back</button>
          <button type="button" class="ip-btn" data-act="forward" aria-label="Step forward">Step forward</button>
          <button type="button" class="ip-btn" data-act="reset" aria-label="Reset to x0 = 2">Reset</button>
        </div>

        <div class="ip-readouts" aria-live="polite">
          <div class="ip-stat-card ip-stat-primary">
            <span class="ip-stat-label" data-step-badge>Iterate t = 4 of 12</span>
            <div class="ip-stat-math" data-k-iter></div>
          </div>
          <div class="gd-table-wrap">
            <table class="gd-iter-table" aria-label="Gradient descent iterates from x0 = 2">
              <thead>
                <tr>
                  <th scope="col">t</th>
                  <th scope="col">x_t</th>
                  <th scope="col">f(x_t)</th>
                  <th scope="col">|x_t - x*|</th>
                </tr>
              </thead>
              <tbody data-iter-tbody></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  `;

  const svg = container.querySelector('svg');
  const rangeEta = container.querySelector(`#gd1d-eta-${uid}`);
  const outEta = container.querySelector('[data-eta-out]');
  const btnPlay = container.querySelector('[data-act="play"]');
  const btnPause = container.querySelector('[data-act="pause"]');
  const btnBack = container.querySelector('[data-act="back"]');
  const btnForward = container.querySelector('[data-act="forward"]');
  const btnReset = container.querySelector('[data-act="reset"]');
  const elStepBadge = container.querySelector('[data-step-badge]');
  const elIterMath = container.querySelector('[data-k-iter]');
  const elTbody = container.querySelector('[data-iter-tbody]');

  const PX0 = 42;
  const PX1 = 342;
  const PY0 = 16;
  const PY1 = 202;
  const X_MIN = -3;
  const X_MAX = 3;
  const Y_MIN = -6;
  const Y_MAX = 38;

  const sx = (x) => PX0 + ((x - X_MIN) / (X_MAX - X_MIN)) * (PX1 - PX0);
  const sy = (y) => PY1 - ((y - Y_MIN) / (Y_MAX - Y_MIN)) * (PY1 - PY0);

  const defs = svgEl('defs');
  const clip = svgEl('clipPath', { id: `gd1d-clip-${uid}` });
  clip.appendChild(svgEl('rect', { x: PX0, y: PY0, width: PX1 - PX0, height: PY1 - PY0 }));
  defs.appendChild(clip);
  svg.appendChild(defs);

  const bgRect = svgEl('rect', { x: PX0, y: PY0, width: PX1 - PX0, height: PY1 - PY0, class: 'cs-plot-bg' });
  const gridG = svgEl('g');

  [0, 10, 20, 30].forEach((yt) => {
    const gy = sy(yt);
    gridG.appendChild(svgEl('line', { x1: PX0, y1: gy.toFixed(1), x2: PX1, y2: gy.toFixed(1), class: yt === 0 ? 'ip-axis' : 'ip-gridline' }));
    const lbl = svgEl('text', { x: PX0 - 6, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'ip-tick' });
    lbl.textContent = String(yt);
    gridG.appendChild(lbl);
  });

  [-3, -2, -1, 0, 1, 2, 3].forEach((xt) => {
    const gx = sx(xt);
    gridG.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: PY0, x2: gx.toFixed(1), y2: PY1, class: xt === 0 ? 'ip-axis' : 'ip-gridline' }));
    if (xt > -3 && xt < 3) {
      const lbl = svgEl('text', { x: gx.toFixed(1), y: PY1 + 14, 'text-anchor': 'middle', class: 'ip-tick' });
      lbl.textContent = String(xt);
      gridG.appendChild(lbl);
    }
  });
  const xAxisTitle = svgEl('text', { x: PX1 - 2, y: PY1 + 14, 'text-anchor': 'end', class: 'ip-axis-label' });
  xAxisTitle.textContent = 'x';
  gridG.appendChild(xAxisTitle);

  const curvePts = [];
  for (let i = 0; i <= 120; i += 1) {
    const xv = X_MIN + ((X_MAX - X_MIN) * i) / 120;
    curvePts.push(`${sx(xv).toFixed(1)},${sy(ex21Value(xv)).toFixed(1)}`);
  }
  const curvePoly = svgEl('polyline', { points: curvePts.join(' '), class: 'gd-curve', 'clip-path': `url(#gd1d-clip-${uid})` });

  const minXpx = sx(X_STAR);
  const minYpx = sy(Y_STAR);
  const minLine = svgEl('line', { x1: minXpx.toFixed(1), y1: minYpx.toFixed(1), x2: minXpx.toFixed(1), y2: '224', class: 'gd-min-line' });
  const minDot = svgEl('circle', { cx: minXpx.toFixed(1), cy: minYpx.toFixed(1), r: '4.5', class: 'qc-min-dot' });
  const minLbl = svgEl('text', { x: minXpx.toFixed(1), y: '237', 'text-anchor': 'middle', class: 'ip-svg-label ip-label-proj' });
  minLbl.textContent = 'x* = −2/3';

  const pathPoly = svgEl('polyline', { class: 'gd-path', 'clip-path': `url(#gd1d-clip-${uid})` });
  const dotsG = svgEl('g');
  const curLeader = svgEl('line', { class: 'gd-leader' });
  const curPill = svgEl('rect', { rx: '2', class: 'gd-cur-pill' });
  const curLbl = svgEl('text', { class: 'ip-svg-label ip-label-y' });

  svg.append(bgRect, gridG, minLine, curvePoly, pathPoly, minDot, dotsG, minLbl, curLeader, curPill, curLbl);

  function stopTimer() {
    if (state.timer !== null) {
      window.clearInterval(state.timer);
      state.timer = null;
    }
    btnPlay.disabled = false;
    btnPause.disabled = true;
  }

  function updatePresetButtons(name) {
    state.preset = name;
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = btn.dataset.preset === name;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function clampDrawPoint(xv) {
    const capped = xv < X_MIN || xv > X_MAX;
    const cx = Math.max(X_MIN, Math.min(X_MAX, xv));
    const cy = Math.max(Y_MIN, Math.min(Y_MAX, ex21Value(cx)));
    const rawPx = sx(cx);
    const rawPy = sy(cy);
    const px = capped ? Math.max(PX0 + 5, Math.min(PX1 - 5, rawPx)) : rawPx;
    const py = capped ? Math.max(PY0 + 5, Math.min(PY1 - 5, rawPy)) : rawPy;
    return { px, py, capped };
  }

  function draw() {
    outEta.textContent = state.eta.toFixed(2);
    rangeEta.value = state.eta.toFixed(2);

    const xs = gd1d(ex21Prime, X0_INIT, state.eta, MAX_STEPS);
    const k = state.step;

    btnBack.disabled = k <= 0;
    btnForward.disabled = k >= MAX_STEPS;

    const polyPts = [];
    dotsG.innerHTML = '';
    let curPt = clampDrawPoint(xs[0]);
    for (let t = 0; t <= k; t += 1) {
      const pt = clampDrawPoint(xs[t]);
      polyPts.push(`${pt.px.toFixed(1)},${pt.py.toFixed(1)}`);
      if (t === k) {
        curPt = pt;
      } else {
        dotsG.appendChild(svgEl('circle', {
          cx: pt.px.toFixed(1),
          cy: pt.py.toFixed(1),
          r: pt.capped ? '4.2' : '3.4',
          class: pt.capped ? 'gd-dot-cap' : 'gd-dot-past',
        }));
      }
    }
    dotsG.appendChild(svgEl('circle', {
      cx: curPt.px.toFixed(1),
      cy: curPt.py.toFixed(1),
      r: curPt.capped ? '5.8' : '5.2',
      class: curPt.capped ? 'gd-dot-cap' : 'gd-dot-cur',
    }));
    pathPoly.setAttribute('points', polyPts.join(' '));

    const curText = curPt.capped
      ? `x_${k} = ${fmtPlain(xs[k], 2)} (capped)`
      : `x_${k} = ${fmtPlain(xs[k], 3)}`;
    curLbl.textContent = curText;

    let textW = curText.length * 6.5 + 2;
    if (typeof curLbl.getBBox === 'function') {
      try {
        const b = curLbl.getBBox();
        if (b && b.width > 0) textW = b.width;
      } catch {
        // Fallback width estimate before layout
      }
    }
    const pillPadX = 5;
    const pillH = 17;
    let pillX = PX0 + 6;
    let pillY = PY0 + 6;
    if (state.eta > 0.18) {
      curLbl.setAttribute('text-anchor', 'start');
      curLbl.setAttribute('x', (pillX + pillPadX).toFixed(1));
      curLbl.setAttribute('y', (pillY + 12).toFixed(1));
      curLeader.style.display = 'none';
    } else if (curPt.py <= 154) {
      const rightEdge = Math.max(PX0 + textW + 2 * pillPadX + 4, curPt.px - 10);
      pillX = rightEdge - textW - 2 * pillPadX;
      pillY = Math.max(PY0 + 5, Math.min(138, curPt.py - pillH / 2));
      curLbl.setAttribute('text-anchor', 'start');
      curLbl.setAttribute('x', (pillX + pillPadX).toFixed(1));
      curLbl.setAttribute('y', (pillY + 12).toFixed(1));
      curLeader.setAttribute('x1', (pillX + textW + 2 * pillPadX).toFixed(1));
      curLeader.setAttribute('y1', (pillY + pillH / 2).toFixed(1));
      curLeader.setAttribute('x2', (curPt.px - 6).toFixed(1));
      curLeader.setAttribute('y2', curPt.py.toFixed(1));
      curLeader.style.display = '';
    } else {
      const cx = Math.max(115, Math.min(165, curPt.px));
      pillX = Math.max(PX0 + 6, cx - textW / 2 - pillPadX);
      pillY = 126;
      curLbl.setAttribute('text-anchor', 'start');
      curLbl.setAttribute('x', (pillX + pillPadX).toFixed(1));
      curLbl.setAttribute('y', (pillY + 12).toFixed(1));
      const leadX = Math.max(pillX + 6, Math.min(pillX + textW + 2 * pillPadX - 6, curPt.px));
      curLeader.setAttribute('x1', leadX.toFixed(1));
      curLeader.setAttribute('y1', (pillY + pillH).toFixed(1));
      curLeader.setAttribute('x2', curPt.px.toFixed(1));
      curLeader.setAttribute('y2', (curPt.py - 6).toFixed(1));
      curLeader.style.display = '';
    }
    curPill.setAttribute('x', pillX.toFixed(1));
    curPill.setAttribute('y', pillY.toFixed(1));
    curPill.setAttribute('width', (textW + 2 * pillPadX).toFixed(1));
    curPill.setAttribute('height', String(pillH));

    const xk = xs[k];
    const fk = ex21Value(xk);
    const factor = Math.abs(1 - 6 * state.eta);
    const regime = state.eta > 1 / 3 + 1e-9 ? 'diverges (η > 1/3)' : Math.abs(state.eta - 1 / 3) <= 1e-9 ? 'oscillates (η = 1/3)' : 'converges';
    elStepBadge.textContent = `Iterate t = ${k} of ${MAX_STEPS} · ${regime}`;
    renderTex(
      elIterMath,
      `x_{${k}} = ${fmtSciTex(xk, 4)},\\quad f(x_{${k}}) = ${fmtSciTex(fk, 3)},\\quad |1 - 6\\eta| = ${fmt(factor, 2)}`,
      false,
      `x_${k} = ${fmtPlain(xk, 4)}, f(x_${k}) = ${fmtPlain(fk, 3)}, |1 - 6η| = ${fmt(factor, 2)}`
    );

    const indices = k <= 4 ? [0, 1, 2, 3, 4] : [0, k - 3, k - 2, k - 1, k];
    elTbody.innerHTML = '';
    indices.forEach((idx) => {
      const xv = xs[idx];
      const fv = ex21Value(xv);
      const dist = Math.abs(xv - X_STAR);
      const tr = document.createElement('tr');
      if (idx === k) tr.className = 'is-current';
      tr.innerHTML = `
        <td>${idx}</td>
        <td>${fmtPlain(xv, 4)}</td>
        <td>${fmtPlain(fv, 3)}</td>
        <td>${fmtPlain(dist, 4)}</td>
      `;
      tr.addEventListener('click', () => {
        stopTimer();
        state.step = idx;
        draw();
      });
      elTbody.appendChild(tr);
    });
  }

  function setEta(nextEta, presetName = 'custom') {
    stopTimer();
    const clamped = Math.max(0.01, Math.min(0.4, Math.round(nextEta * 100) / 100));
    state.eta = clamped;
    updatePresetButtons(presetName);
    draw();
  }

  rangeEta.addEventListener('input', () => {
    setEta(Number(rangeEta.value), 'custom');
  });
  container.querySelectorAll('[data-eta-delta]').forEach((btn) => {
    btn.addEventListener('click', () => {
      setEta(state.eta + Number(btn.dataset.etaDelta), 'custom');
    });
  });

  function startPlay() {
    stopTimer();
    if (state.step >= MAX_STEPS) state.step = 0;
    if (prefersReducedMotion()) {
      state.step = MAX_STEPS;
      draw();
      return;
    }
    btnPlay.disabled = true;
    btnPause.disabled = false;
    state.step += 1;
    draw();
    if (state.step >= MAX_STEPS) {
      stopTimer();
      return;
    }
    state.timer = window.setInterval(() => {
      if (state.step < MAX_STEPS) {
        state.step += 1;
        draw();
      }
      if (state.step >= MAX_STEPS) stopTimer();
    }, 520);
  }

  btnPlay.addEventListener('click', startPlay);
  btnPause.addEventListener('click', stopTimer);
  btnForward.addEventListener('click', () => {
    stopTimer();
    if (state.step < MAX_STEPS) state.step += 1;
    draw();
  });
  btnBack.addEventListener('click', () => {
    stopTimer();
    if (state.step > 0) state.step -= 1;
    draw();
  });
  btnReset.addEventListener('click', () => {
    stopTimer();
    state.step = 0;
    draw();
  });

  svg.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      stopTimer();
      if (state.step < MAX_STEPS) state.step += 1;
      draw();
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      stopTimer();
      if (state.step > 0) state.step -= 1;
      draw();
    }
  });

  function applyPreset(name) {
    stopTimer();
    if (name === 'slow') {
      state.eta = 0.04;
      state.step = 6;
    } else if (name === 'diverge') {
      state.eta = 0.36;
      state.step = 5;
    } else {
      state.eta = 0.1;
      state.step = 4;
    }
    updatePresetButtons(name);
    draw();
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
  container._applyPreset = applyPreset;

  draw();
  katexRefreshCallbacks.push(draw);
}

function initTaylorWidget(container) {
  const uid = Math.random().toString(36).slice(2, 7);
  const state = {
    k: 3,
    x: 0.5,
    preset: 'inside',
  };

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">Interactive figure · Example 2.7</span>
          <h3 class="ip-title">Taylor polynomials of ln(1 + x)</h3>
        </div>
        <div class="ip-presets" role="group" aria-label="Point presets">
          <button type="button" class="ip-chip is-active" data-preset="inside" aria-pressed="true">Inside (0.5)</button>
          <button type="button" class="ip-chip" data-preset="boundary" aria-pressed="false">Boundary (1)</button>
          <button type="button" class="ip-chip" data-preset="outside" aria-pressed="false">Outside (1.6)</button>
        </div>
      </div>

      <div class="ip-main-grid">
        <div class="ip-plane-wrap">
          <svg class="ip-svg ip-svg-wide" viewBox="0 0 360 256" role="group" aria-label="Graph of ln(1 + x) and its order-k Taylor polynomial at 0 on (-1, 3]"></svg>
          <div class="nb-legend" aria-hidden="true">
            <span class="nb-legend-item"><span class="nb-swatch nb-swatch-l2"></span>ln(1 + x)</span>
            <span class="nb-legend-item"><span class="nb-swatch nb-swatch-l1"></span>Order-k Taylor</span>
            <span class="nb-legend-item"><span class="nb-swatch nb-swatch-linf"></span>Error at x</span>
          </div>
          <p class="ip-hint">Drag the point along x or press Left and Right arrow keys (Shift for fine steps).</p>
        </div>

        <div class="lc-controls" role="group" aria-label="Taylor order k control">
          <div class="lc-slider-row">
            <label class="lc-slider-label" for="taylor-k-${uid}">k</label>
            <button type="button" class="lc-step-btn" data-k-delta="-1" aria-label="Decrease polynomial order k">-</button>
            <input id="taylor-k-${uid}" class="lc-range" type="range" min="1" max="12" step="1" value="3" aria-label="Taylor polynomial order k from 1 to 12" />
            <button type="button" class="lc-step-btn" data-k-delta="1" aria-label="Increase polynomial order k">+</button>
            <output class="lc-slider-val" data-k-out>3</output>
          </div>
        </div>

        <div class="ip-readouts" aria-live="polite">
          <div class="ip-stat-card ip-stat-primary">
            <span class="ip-stat-label" data-tl-head>At x = 0.5 · order k = 3</span>
            <div class="ip-stat-math" data-k-vals></div>
          </div>
          <div class="ip-stat-card">
            <span class="ip-stat-label">Absolute error</span>
            <div class="ip-stat-math" data-k-err></div>
          </div>
        </div>
      </div>
    </div>
  `;

  const svg = container.querySelector('svg');
  const rangeK = container.querySelector(`#taylor-k-${uid}`);
  const outK = container.querySelector('[data-k-out]');
  const elHead = container.querySelector('[data-tl-head]');
  const elVals = container.querySelector('[data-k-vals]');
  const elErr = container.querySelector('[data-k-err]');

  const PX0 = 38;
  const PX1 = 346;
  const PY0 = 16;
  const PY1 = 220;
  const X_MIN = -1;
  const X_MAX = 3;
  const Y_MIN = -2.8;
  const Y_MAX = 2.4;

  const sx = (x) => PX0 + ((x - X_MIN) / (X_MAX - X_MIN)) * (PX1 - PX0);
  const sy = (y) => PY1 - ((y - Y_MIN) / (Y_MAX - Y_MIN)) * (PY1 - PY0);

  const defs = svgEl('defs');
  const clip = svgEl('clipPath', { id: `tl-clip-${uid}` });
  clip.appendChild(svgEl('rect', { x: PX0, y: PY0, width: PX1 - PX0, height: PY1 - PY0 }));
  defs.appendChild(clip);
  svg.appendChild(defs);

  const bgRect = svgEl('rect', { x: PX0, y: PY0, width: PX1 - PX0, height: PY1 - PY0, class: 'cs-plot-bg' });
  const x1Px = sx(1);
  const divergeBg = svgEl('rect', { x: x1Px.toFixed(1), y: PY0, width: (PX1 - x1Px).toFixed(1), height: PY1 - PY0, class: 'tl-diverge-bg' });
  const gridG = svgEl('g');

  [-2, -1, 0, 1, 2].forEach((yt) => {
    const gy = sy(yt);
    gridG.appendChild(svgEl('line', { x1: PX0, y1: gy.toFixed(1), x2: PX1, y2: gy.toFixed(1), class: yt === 0 ? 'ip-axis' : 'ip-gridline' }));
    const lbl = svgEl('text', { x: PX0 - 6, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'ip-tick' });
    lbl.textContent = String(yt);
    gridG.appendChild(lbl);
  });

  [0, 1, 2].forEach((xt) => {
    const gx = sx(xt);
    if (xt !== 1) {
      gridG.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: PY0, x2: gx.toFixed(1), y2: PY1, class: xt === 0 ? 'ip-axis' : 'ip-gridline' }));
    }
    const lbl = svgEl('text', { x: gx.toFixed(1), y: PY1 + 15, 'text-anchor': 'middle', class: 'ip-tick' });
    lbl.textContent = String(xt);
    gridG.appendChild(lbl);
  });
  const asymLine = svgEl('line', { x1: PX0, y1: PY0, x2: PX0, y2: PY1, class: 'tl-asym-line' });
  const boundLine = svgEl('line', { x1: x1Px.toFixed(1), y1: PY0, x2: x1Px.toFixed(1), y2: PY1, class: 'tl-bound-line' });
  const boundTag = svgEl('text', { x: (x1Px - 5).toFixed(1), y: PY0 + 13, 'text-anchor': 'end', class: 'ip-svg-label ip-label-y' });
  boundTag.textContent = 'x = 1';
  const xAxisTitle = svgEl('text', { x: ((PX0 + PX1) / 2).toFixed(1), y: 249, 'text-anchor': 'middle', class: 'ip-axis-label' });
  xAxisTitle.textContent = 'x';
  gridG.append(asymLine, boundLine, boundTag, xAxisTitle);

  const truePts = [];
  for (let i = 0; i <= 160; i += 1) {
    const xv = -0.96 + ((3.0 - -0.96) * i) / 160;
    const yv = Math.log(1 + xv);
    truePts.push(`${sx(xv).toFixed(1)},${Math.max(-300, Math.min(500, sy(yv))).toFixed(1)}`);
  }
  const truePoly = svgEl('polyline', { points: truePts.join(' '), class: 'tl-true-curve', 'clip-path': `url(#tl-clip-${uid})` });
  const polyCurve = svgEl('polyline', { class: 'tl-poly-curve', 'clip-path': `url(#tl-clip-${uid})` });

  const errBar = svgEl('line', { class: 'tl-err-bar' });
  const polyDot = svgEl('circle', { r: '4.5', class: 'gd-dot-cur' });
  const errPill = svgEl('rect', { rx: '2', class: 'tl-err-pill' });
  const errLbl = svgEl('text', { class: 'ip-svg-label ip-label-proj tl-err-label' });

  const divergePill = svgEl('rect', { x: '196', y: '185', width: '146', height: '31', rx: '2', class: 'tl-diverge-pill' });
  const divergeText = svgEl('text', { class: 'tl-diverge-note' });
  const tsp1 = svgEl('tspan', { x: '200', y: '197' });
  tsp1.textContent = 'Past x = 1 the series diverges:';
  const tsp2 = svgEl('tspan', { x: '200', y: '209' });
  tsp2.textContent = 'more terms make it worse.';
  divergeText.append(tsp1, document.createTextNode(' '), tsp2);

  const handleX = svgEl('g', {
    class: 'ip-handle ip-handle-x',
    tabindex: '0',
    role: 'slider',
    'aria-label': 'Evaluation point x. Drag horizontally or press Left and Right arrow keys',
    'aria-valuemin': '-0.9',
    'aria-valuemax': '2.8',
  });
  handleX.appendChild(svgEl('circle', { r: '18', class: 'ip-handle-hit' }));
  handleX.appendChild(svgEl('circle', { r: '6.5', class: 'ip-handle-dot' }));

  svg.append(bgRect, divergeBg, gridG, truePoly, polyCurve, errBar, polyDot, divergePill, divergeText, errPill, errLbl, handleX);

  function updatePresetButtons(name) {
    state.preset = name;
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = btn.dataset.preset === name;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function xFromClient(clientX, fine = false) {
    const rect = svg.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * 360;
    const rawX = X_MIN + ((px - PX0) / (PX1 - PX0)) * (X_MAX - X_MIN);
    const q = fine ? 0.02 : 0.05;
    const snapped = Math.round(rawX / q) * q;
    return Number(Math.max(-0.9, Math.min(2.8, snapped)).toFixed(2));
  }

  function draw() {
    outK.textContent = String(state.k);
    rangeK.value = String(state.k);

    const pts = [];
    for (let i = 0; i <= 180; i += 1) {
      const xv = -0.96 + ((3.0 - -0.96) * i) / 180;
      const tv = lnTaylor(xv, state.k);
      const py = Math.max(-400, Math.min(600, sy(tv)));
      pts.push(`${sx(xv).toFixed(1)},${py.toFixed(1)}`);
    }
    polyCurve.setAttribute('points', pts.join(' '));

    const xv = state.x;
    const trueVal = Math.log(1 + xv);
    const polyVal = lnTaylor(xv, state.k);
    const errVal = Math.abs(polyVal - trueVal);

    const px = sx(xv);
    const pyTrue = Math.max(PY0 + 4, Math.min(PY1 - 4, sy(trueVal)));
    const rawPyPoly = sy(polyVal);
    const polyCapped = rawPyPoly < PY0 + 4 || rawPyPoly > PY1 - 4;
    const pyPoly = Math.max(PY0 + 5, Math.min(PY1 - 5, rawPyPoly));

    errBar.setAttribute('x1', px.toFixed(1));
    errBar.setAttribute('y1', pyTrue.toFixed(1));
    errBar.setAttribute('x2', px.toFixed(1));
    errBar.setAttribute('y2', pyPoly.toFixed(1));

    polyDot.setAttribute('cx', px.toFixed(1));
    polyDot.setAttribute('cy', pyPoly.toFixed(1));
    polyDot.setAttribute('class', polyCapped ? 'gd-dot-cap' : 'gd-dot-cur');

    handleX.setAttribute('transform', `translate(${px.toFixed(1)}, ${pyTrue.toFixed(1)})`);
    handleX.setAttribute('aria-valuenow', String(xv));
    handleX.setAttribute('aria-valuetext', `x = ${fmt(xv, 2)}, error = ${fmtPlain(errVal, 4)}`);

    const errText = `err = ${fmtPlain(errVal, 3)}`;
    errLbl.textContent = errText;
    errLbl.setAttribute('text-anchor', 'start');
    const errX = PX0 + 9;
    const errY = PY0 + 16;
    errLbl.setAttribute('x', String(errX));
    errLbl.setAttribute('y', String(errY));
    let errW = errText.length * 5.8 + 2;
    if (typeof errLbl.getBBox === 'function') {
      try {
        const b = errLbl.getBBox();
        if (b && b.width > 0) errW = b.width;
      } catch {
        // Fallback width estimate before layout
      }
    }
    errPill.setAttribute('x', (errX - 5).toFixed(1));
    errPill.setAttribute('y', (PY0 + 5).toFixed(1));
    errPill.setAttribute('width', (errW + 10).toFixed(1));
    errPill.setAttribute('height', '16');

    elHead.textContent = `At x = ${fmt(xv, 2)} · order k = ${state.k}`;
    renderTex(
      elVals,
      `T_{${state.k}}(${fmt(xv, 2)}) = ${fmtSciTex(polyVal, 4)},\\quad \\ln(1 + ${fmt(xv, 2)}) = ${fmtSciTex(trueVal, 4)}`,
      false,
      `T_${state.k}(${fmt(xv, 2)}) = ${fmtPlain(polyVal, 4)}, ln(1 + ${fmt(xv, 2)}) = ${fmtPlain(trueVal, 4)}`
    );
    renderTex(
      elErr,
      `|T_{${state.k}}(x) - \\ln(1 + x)| = ${fmtSciTex(errVal, 4)}`,
      false,
      `|T_${state.k}(x) - ln(1 + x)| = ${fmtPlain(errVal, 4)}`
    );
  }

  let dragging = false;
  const startDrag = (e) => {
    e.preventDefault();
    dragging = true;
    if (svg.setPointerCapture) svg.setPointerCapture(e.pointerId);
    handleX.focus();
    state.x = xFromClient(e.clientX, e.shiftKey);
    updatePresetButtons('custom');
    draw();
  };
  svg.addEventListener('pointerdown', startDrag);
  svg.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    state.x = xFromClient(e.clientX, e.shiftKey);
    updatePresetButtons('custom');
    draw();
  });
  const stopDrag = (e) => {
    if (dragging) {
      dragging = false;
      if (svg.hasPointerCapture && svg.hasPointerCapture(e.pointerId)) {
        svg.releasePointerCapture(e.pointerId);
      }
    }
  };
  svg.addEventListener('pointerup', stopDrag);
  svg.addEventListener('pointercancel', stopDrag);

  handleX.addEventListener('keydown', (e) => {
    const delta = e.shiftKey ? 0.02 : 0.1;
    let nx = state.x;
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') nx += delta;
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') nx -= delta;
    else return;
    e.preventDefault();
    state.x = Number(Math.max(-0.9, Math.min(2.8, nx)).toFixed(2));
    updatePresetButtons('custom');
    draw();
  });

  function setOrder(nextK) {
    state.k = Math.max(1, Math.min(12, Math.round(nextK)));
    draw();
  }
  rangeK.addEventListener('input', () => setOrder(Number(rangeK.value)));
  container.querySelectorAll('[data-k-delta]').forEach((btn) => {
    btn.addEventListener('click', () => setOrder(state.k + Number(btn.dataset.kDelta)));
  });

  function applyPreset(name) {
    if (name === 'boundary') state.x = 1.0;
    else if (name === 'outside') state.x = 1.6;
    else state.x = 0.5;
    updatePresetButtons(name);
    draw();
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
  container._applyPreset = applyPreset;

  draw();
  katexRefreshCallbacks.push(draw);
}

function initGd2dWidget(container) {
  const uid = Math.random().toString(36).slice(2, 7);
  const presetSetKey = container.dataset.presetSet || 'quadratic';
  const cfg = GD_2D_SETS[presetSetKey] || GD_2D_SETS.quadratic;
  const isBowl = presetSetKey === 'ellipticalBowl';

  const H = cfg.H;
  const B = cfg.b;
  const X0 = cfg.x0;
  const X_STAR = quadMinimizer(H, B) || [0, 0];
  const F_STAR = quadValue(X_STAR, H, B);
  const MAX_STEPS = isBowl ? 50 : 24;

  const defaultPresetIdx = cfg.presets.findIndex((p) => Math.abs(p.eta - cfg.etaDefault) < 1e-9);
  const initPresetKey = String(defaultPresetIdx >= 0 ? defaultPresetIdx : 0);

  const state = {
    eta: cfg.etaDefault,
    step: isBowl ? 0 : 10,
    preset: initPresetKey,
    timer: null,
  };

  const presetsHtml = cfg.presets
    .map((p, idx) => {
      const key = String(idx);
      const active = key === initPresetKey;
      return `<button type="button" class="ip-chip${active ? ' is-active' : ''}" data-preset="${key}" aria-pressed="${active ? 'true' : 'false'}">${p.label}</button>`;
    })
    .join('\n          ');

  const eyebrowText = isBowl ? 'Interactive figure · Example 6.28' : 'Interactive figure · Section 2.3.14';
  const titleText = isBowl ? 'Step sizes on an elliptical bowl' : 'Gradient descent on 2D contours';
  const svgViewBox = isBowl ? '0 0 360 306' : '0 0 360 292';
  const svgAria = isBowl
    ? 'Contours of f(x1, x2) = 5x1^2 + 0.5x2^2 with gradient descent path from (1, 10) to (0, 0). Press Left or Right arrow keys to step'
    : 'Contours of f(x) = 1/2 x^T H x - b^T x with H = diag(4, 1) and gradient descent path from [-2, 3] to [1, 1]. Press Left or Right arrow keys to step';
  const hintText = isBowl
    ? 'Slide step size η from 0.01 to 0.25 or step through the iterates from (1, 10).'
    : 'Compare presets or slide step size η from 0.05 to 0.60 (diverges past 0.50).';
  const resetAria = isBowl
    ? 'Reset path to x0 = [1, 10]'
    : 'Reset path to x0 = [-2, 3]';
  const extraReadoutHtml = isBowl
    ? `
          <div class="ip-stat-card">
            <span class="ip-stat-label gd-step-rule-label">Each step multiplies x₁ by 1 − 10η and x₂ by 1 − η</span>
            <div class="ip-stat-math" data-k-factors></div>
          </div>`
    : '';

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">${eyebrowText}</span>
          <h3 class="ip-title">${titleText}</h3>
        </div>
        <div class="ip-presets" role="group" aria-label="Step size presets">
          ${presetsHtml}
        </div>
      </div>

      <div class="ip-main-grid">
        <div class="ip-plane-wrap">
          <svg class="ip-svg ip-svg-wide" viewBox="${svgViewBox}" tabindex="0" role="group" aria-label="${svgAria}"></svg>
          <p class="ip-hint">${hintText}</p>
        </div>

        <div class="lc-controls" role="group" aria-label="Step size eta control">
          <div class="lc-slider-row">
            <label class="lc-slider-label" for="gd2d-eta-${uid}">η</label>
            <button type="button" class="lc-step-btn" data-eta-delta="-0.01" aria-label="Decrease step size eta">-</button>
            <input id="gd2d-eta-${uid}" class="lc-range" type="range" min="${cfg.etaMin.toFixed(2)}" max="${cfg.etaMax.toFixed(2)}" step="0.01" value="${cfg.etaDefault.toFixed(2)}" aria-label="Step size eta from ${cfg.etaMin.toFixed(2)} to ${cfg.etaMax.toFixed(2)}" />
            <button type="button" class="lc-step-btn" data-eta-delta="0.01" aria-label="Increase step size eta">+</button>
            <output class="lc-slider-val" data-eta-out>${cfg.etaDefault.toFixed(2)}</output>
          </div>
        </div>

        <div class="ip-controls" role="group" aria-label="2D gradient descent playback controls">
          <button type="button" class="ip-btn ip-btn-primary" data-act="play" aria-label="Play gradient descent path">Play</button>
          <button type="button" class="ip-btn" data-act="pause" aria-label="Pause gradient descent path" disabled>Pause</button>
          <button type="button" class="ip-btn" data-act="back" aria-label="Step back">Step back</button>
          <button type="button" class="ip-btn" data-act="forward" aria-label="Step forward">Step forward</button>
          <button type="button" class="ip-btn" data-act="reset" aria-label="${resetAria}">Reset</button>
        </div>

        <div class="ip-readouts" aria-live="polite">
          <div class="ip-stat-row">
            <div class="ip-stat-card">
              <span class="ip-stat-label">Step number</span>
              <div class="ip-stat-math" data-k-step></div>
            </div>
            <div class="ip-stat-card">
              <span class="ip-stat-label">Objective f(x_t)</span>
              <div class="ip-stat-math" data-k-f></div>
            </div>
          </div>
          <div class="ip-stat-card ip-stat-primary">
            <span class="ip-stat-label">Current point</span>
            <div class="ip-stat-math" data-k-pt></div>
          </div>${extraReadoutHtml}
        </div>
      </div>
    </div>
  `;

  const svg = container.querySelector('svg');
  const rangeEta = container.querySelector(`#gd2d-eta-${uid}`);
  const outEta = container.querySelector('[data-eta-out]');
  const btnPlay = container.querySelector('[data-act="play"]');
  const btnPause = container.querySelector('[data-act="pause"]');
  const btnBack = container.querySelector('[data-act="back"]');
  const btnForward = container.querySelector('[data-act="forward"]');
  const btnReset = container.querySelector('[data-act="reset"]');
  const elStep = container.querySelector('[data-k-step]');
  const elF = container.querySelector('[data-k-f]');
  const elPt = container.querySelector('[data-k-pt]');
  const elFactors = container.querySelector('[data-k-factors]');

  const PX0 = isBowl ? 38 : 36;
  const PX1 = isBowl ? 346 : 344;
  const PY0 = 14;
  const PY1 = isBowl ? 280 : 266;
  const X1_MIN = isBowl ? -7.7 : -4.5;
  const X1_MAX = isBowl ? 7.7 : 6.5;
  const X2_MIN = isBowl ? -1.8 : -3.5;
  const X2_MAX = isBowl ? 11.5 : 5.5;
  const SCALE = isBowl ? 20 : 28;

  const sx = (x1) => PX0 + (x1 - X1_MIN) * SCALE;
  const sy = (x2) => PY1 - (x2 - X2_MIN) * SCALE;

  const defs = svgEl('defs');
  const clip = svgEl('clipPath', { id: `gd2d-clip-${uid}` });
  clip.appendChild(svgEl('rect', { x: PX0, y: PY0, width: PX1 - PX0, height: PY1 - PY0 }));
  defs.appendChild(clip);
  svg.appendChild(defs);

  const bgRect = svgEl('rect', { x: PX0, y: PY0, width: PX1 - PX0, height: PY1 - PY0, class: 'cs-plot-bg' });
  const gridG = svgEl('g');

  const xTicks = isBowl ? [-6, -4, -2, 0, 2, 4, 6] : [-4, -2, 0, 2, 4, 6];
  const yTicks = isBowl ? [0, 2, 4, 6, 8, 10] : [-2, 0, 2, 4];

  xTicks.forEach((xt) => {
    const gx = sx(xt);
    gridG.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: PY0, x2: gx.toFixed(1), y2: PY1, class: xt === 0 ? 'ip-axis' : 'ip-gridline' }));
    const lbl = svgEl('text', { x: gx.toFixed(1), y: PY1 + 14, 'text-anchor': 'middle', class: 'ip-tick' });
    lbl.textContent = String(xt);
    gridG.appendChild(lbl);
  });
  yTicks.forEach((yt) => {
    const gy = sy(yt);
    gridG.appendChild(svgEl('line', { x1: PX0, y1: gy.toFixed(1), x2: PX1, y2: gy.toFixed(1), class: yt === 0 ? 'ip-axis' : 'ip-gridline' }));
    const lbl = svgEl('text', { x: PX0 - 6, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'ip-tick' });
    lbl.textContent = String(yt);
    gridG.appendChild(lbl);
  });
  const ax1 = svgEl('text', { x: PX1 - 4, y: sy(0) - 6, 'text-anchor': 'end', class: 'ip-axis-label' });
  ax1.textContent = isBowl ? 'x₁' : 'x1';
  const ax2 = svgEl('text', { x: sx(0) + 6, y: PY0 + 12, 'text-anchor': 'start', class: 'ip-axis-label' });
  ax2.textContent = isBowl ? 'x₂' : 'x2';
  gridG.append(ax1, ax2);

  const contoursG = svgEl('g', { 'clip-path': `url(#gd2d-clip-${uid})` });
  const cxStar = sx(X_STAR[0]);
  const cyStar = sy(X_STAR[1]);
  const contourLevels = isBowl ? [2, 8, 18, 32, 55, 85] : [0.5, 1.5, 3.5, 7, 12, 20, 30];
  contourLevels.forEach((c) => {
    contoursG.appendChild(svgEl('ellipse', {
      cx: cxStar.toFixed(1),
      cy: cyStar.toFixed(1),
      rx: (SCALE * Math.sqrt((2 * c) / H[0][0])).toFixed(1),
      ry: (SCALE * Math.sqrt((2 * c) / H[1][1])).toFixed(1),
      class: 'qc-contour',
    }));
  });
  const activeContour = svgEl('ellipse', {
    cx: cxStar.toFixed(1),
    cy: cyStar.toFixed(1),
    class: 'qc-contour-active',
  });
  contoursG.appendChild(activeContour);

  const pathPoly = svgEl('polyline', { class: 'gd-path-solid', 'clip-path': `url(#gd2d-clip-${uid})` });
  const minDot = svgEl('circle', { cx: cxStar.toFixed(1), cy: cyStar.toFixed(1), r: '4.6', class: 'qc-min-dot' });
  const dotsG = svgEl('g');
  const lblCls = isBowl ? 'lm-svg-label ' : 'ip-svg-label ';
  const minLbl = svgEl('text', { class: `${lblCls}${isBowl ? 'ip-label-proj' : 'ip-label-proj'}` });
  const startLbl = svgEl('text', { class: `${lblCls}ip-label-x` });
  const curLbl = svgEl('text', { class: `${lblCls}ip-label-y` });

  svg.append(bgRect, gridG, contoursG, pathPoly, minDot, dotsG, minLbl, startLbl, curLbl);

  function stopTimer() {
    if (state.timer !== null) {
      window.clearInterval(state.timer);
      state.timer = null;
    }
    btnPlay.disabled = false;
    btnPause.disabled = true;
  }

  function updatePresetButtons(name) {
    state.preset = name;
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = btn.dataset.preset === name;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function clamp2dPoint([x1, x2]) {
    const out = x1 < X1_MIN || x1 > X1_MAX || x2 < X2_MIN || x2 > X2_MAX;
    const c1 = Math.max(X1_MIN, Math.min(X1_MAX, x1));
    const c2 = Math.max(X2_MIN, Math.min(X2_MAX, x2));
    const px = out ? Math.max(PX0 + 5, Math.min(PX1 - 5, sx(c1))) : sx(c1);
    const py = out ? Math.max(PY0 + 5, Math.min(PY1 - 5, sy(c2))) : sy(c2);
    return { px, py, capped: out };
  }

  function draw() {
    outEta.textContent = state.eta.toFixed(2);
    rangeEta.value = state.eta.toFixed(2);

    const pts = gdPath(H, B, X0, state.eta, MAX_STEPS);
    const k = state.step;

    btnBack.disabled = k <= 0;
    btnForward.disabled = k >= MAX_STEPS;

    const polyCoords = [];
    dotsG.innerHTML = '';
    for (let t = 0; t <= k; t += 1) {
      const [vx, vy] = pts[t];
      const rx = Math.max(-800, Math.min(1200, sx(vx)));
      const ry = Math.max(-800, Math.min(1200, sy(vy)));
      polyCoords.push(`${rx.toFixed(1)},${ry.toFixed(1)}`);
      if (t < k) {
        const pt = clamp2dPoint(pts[t]);
        if (!pt.capped) {
          dotsG.appendChild(svgEl('circle', {
            cx: pt.px.toFixed(1),
            cy: pt.py.toFixed(1),
            r: t === 0 ? '4.0' : '3.0',
            class: 'gd-dot-past',
          }));
        }
      }
    }
    pathPoly.setAttribute('points', polyCoords.join(' '));

    const curVec = pts[k];
    const curVal = quadValue(curVec, H, B);
    const levelC = curVal - F_STAR;
    const maxContourC = isBowl ? 180 : 75;
    if (levelC > 0.01 && levelC <= maxContourC) {
      activeContour.style.display = '';
      activeContour.setAttribute('rx', (SCALE * Math.sqrt((2 * levelC) / H[0][0])).toFixed(1));
      activeContour.setAttribute('ry', (SCALE * Math.sqrt((2 * levelC) / H[1][1])).toFixed(1));
    } else {
      activeContour.style.display = 'none';
    }

    const curDraw = clamp2dPoint(curVec);
    dotsG.appendChild(svgEl('circle', {
      cx: curDraw.px.toFixed(1),
      cy: curDraw.py.toFixed(1),
      r: curDraw.capped ? '5.8' : '5.2',
      class: curDraw.capped ? 'gd-dot-cap' : 'gd-dot-cur',
    }));

    const minText = isBowl ? 'x* = (0, 0)' : 'x* = [1, 1]';
    const startText = isBowl ? 'x₀ = (1, 10)' : 'x0 = [-2, 3]';

    const minBox = placePlotLabel(minLbl, cxStar, cyStar, minText, {
      minX: PX0 + 4,
      maxX: PX1 - 4,
      minY: PY0 + 4,
      maxY: PY1 - 4,
      preferLeft: false,
      preferAbove: false,
      dx: 7,
      dyAbove: -8,
      dyBelow: 14,
    });
    const startPx = sx(X0[0]);
    const startPy = sy(X0[1]);
    const startBox = placePlotLabel(startLbl, startPx, startPy, startText, {
      minX: PX0 + 4,
      maxX: PX1 - 4,
      minY: PY0 + 4,
      maxY: PY1 - 4,
      preferLeft: false,
      preferAbove: true,
      dx: 7,
      dyAbove: -8,
      dyBelow: 14,
    });
    avoidLabelOverlap(startBox, [minBox], PY0 + 4, PY1 - 4);

    if (k > 0) {
      const curName = isBowl ? `x${toSubscript(k)}` : `x_${k}`;
      const curText = curDraw.capped ? `${curName} (off plot)` : curName;
      if (isBowl) {
        const bounds = { minX: PX0 + 6, maxX: PX1 - 6, minY: PY0 + 6, maxY: PY1 - 6 };
        const fixedBoxes = [
          minBox,
          startBox,
          { left: PX1 - 24, right: PX1 - 2, top: sy(0) - 16, bottom: sy(0) - 2 },
          { left: sx(0) + 4, right: sx(0) + 24, top: PY0 + 2, bottom: PY0 + 16 },
        ];
        const segs = [];
        for (let t = Math.max(0, k - 6); t < k; t += 1) {
          const a = clamp2dPoint(pts[t]);
          const bPt = clamp2dPoint(pts[t + 1]);
          segs.push([a.px, a.py, bPt.px, bPt.py]);
        }
        const dots = [
          { x: cxStar, y: cyStar, r: 6 },
          { x: startPx, y: startPy, r: 6 },
          { x: curDraw.px, y: curDraw.py, r: 7 },
        ];
        placeSmartMapLabel(curLbl, curDraw.px, curDraw.py, curText, fixedBoxes, segs, dots, bounds);
      } else {
        const curBox = placePlotLabel(curLbl, curDraw.px, curDraw.py, curText, {
          minX: PX0 + 4,
          maxX: PX1 - 4,
          minY: PY0 + 4,
          maxY: PY1 - 4,
          preferLeft: curDraw.px > (PX0 + PX1) / 2,
          preferAbove: true,
          dx: 7,
          dyAbove: -8,
          dyBelow: 14,
        });
        avoidLabelOverlap(curBox, [minBox, startBox], PY0 + 4, PY1 - 4);
      }
    } else {
      curLbl.style.display = 'none';
    }

    renderTex(elStep, `t = ${k} \\;/\\; ${MAX_STEPS},\\; \\eta = ${fmt(state.eta, 2)}`, false, `t = ${k} / ${MAX_STEPS}, η = ${fmt(state.eta, 2)}`);
    renderTex(elF, `f(\\mathbf{x}_{${k}}) = ${fmtSciTex(curVal, 3)}`, false, `f(x_${k}) = ${fmtPlain(curVal, 3)}`);
    renderTex(
      elPt,
      `\\mathbf{x}_{${k}} = [${fmtSciTex(curVec[0], 3)},\\; ${fmtSciTex(curVec[1], 3)}]^\\top`,
      false,
      `x_${k} = [${fmtPlain(curVec[0], 3)}, ${fmtPlain(curVec[1], 3)}]`
    );
    if (elFactors) {
      const f1 = 1 - 10 * state.eta;
      const f2 = 1 - state.eta;
      renderTex(
        elFactors,
        `1 - 10\\eta = ${fmt(f1, 2)},\\quad 1 - \\eta = ${fmt(f2, 2)}`,
        false,
        `1 - 10η = ${fmt(f1, 2)}, 1 - η = ${fmt(f2, 2)}`
      );
    }
  }

  function setEta(nextEta, presetName = 'custom') {
    stopTimer();
    const clamped = Math.max(cfg.etaMin, Math.min(cfg.etaMax, Math.round(nextEta * 100) / 100));
    state.eta = clamped;
    updatePresetButtons(presetName);
    draw();
  }

  rangeEta.addEventListener('input', () => setEta(Number(rangeEta.value), 'custom'));
  container.querySelectorAll('[data-eta-delta]').forEach((btn) => {
    btn.addEventListener('click', () => setEta(state.eta + Number(btn.dataset.etaDelta), 'custom'));
  });

  const playIntervalMs = isBowl ? 190 : 380;
  function startPlay() {
    stopTimer();
    if (state.step >= MAX_STEPS) state.step = 0;
    if (prefersReducedMotion()) {
      state.step = MAX_STEPS;
      draw();
      return;
    }
    btnPlay.disabled = true;
    btnPause.disabled = false;
    state.step += 1;
    draw();
    if (state.step >= MAX_STEPS) {
      stopTimer();
      return;
    }
    state.timer = window.setInterval(() => {
      if (state.step < MAX_STEPS) {
        state.step += 1;
        draw();
      }
      if (state.step >= MAX_STEPS) stopTimer();
    }, playIntervalMs);
  }

  btnPlay.addEventListener('click', startPlay);
  btnPause.addEventListener('click', stopTimer);
  btnForward.addEventListener('click', () => {
    stopTimer();
    if (state.step < MAX_STEPS) state.step += 1;
    draw();
  });
  btnBack.addEventListener('click', () => {
    stopTimer();
    if (state.step > 0) state.step -= 1;
    draw();
  });
  btnReset.addEventListener('click', () => {
    stopTimer();
    state.step = 0;
    draw();
  });

  svg.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      stopTimer();
      if (state.step < MAX_STEPS) state.step += 1;
      draw();
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      stopTimer();
      if (state.step > 0) state.step -= 1;
      draw();
    } else if (isBowl && e.key === 'Home') {
      e.preventDefault();
      stopTimer();
      state.step = 0;
      draw();
    } else if (isBowl && e.key === 'End') {
      e.preventDefault();
      stopTimer();
      state.step = MAX_STEPS;
      draw();
    }
  });

  function applyPreset(name) {
    stopTimer();
    let idx = Number.parseInt(name, 10);
    if (Number.isNaN(idx)) {
      if (name === 'small') idx = 0;
      else if (name === 'large') idx = 2;
      else idx = 1;
    }
    const chosen = cfg.presets[idx] || cfg.presets[0];
    const chosenIdx = cfg.presets.indexOf(chosen);
    state.eta = chosen.eta;
    if (isBowl) {
      state.step = 0;
    } else if (chosenIdx === 0) {
      state.step = 16;
    } else if (chosenIdx === 2) {
      state.step = 4;
    } else {
      state.step = 10;
    }
    updatePresetButtons(String(chosenIdx));
    draw();
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
  container._applyPreset = applyPreset;

  draw();
  katexRefreshCallbacks.push(draw);
}

function initAutodiffDiamondWidget(container) {
  const uid = Math.random().toString(36).slice(2, 7);
  const MAX_STAGE = 9;
  const state = {
    x1: 3,
    x2: 2,
    stage: 0,
    timer: null,
  };

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">Interactive figure · Example 2.19</span>
          <h3 class="ip-title">Sending messages back along the arrows</h3>
        </div>
        <div class="ip-presets" role="group" aria-label="Input presets">
          <button type="button" class="ip-chip is-active" data-preset="ex219" aria-pressed="true">Example 2.19 (3, 2)</button>
          <button type="button" class="ip-chip" data-preset="neg" aria-pressed="false">Try (-1, 3)</button>
        </div>
      </div>

      <div class="ip-main-grid">
        <div class="ip-plane-wrap">
          <svg class="ad-svg" viewBox="0 0 480 248" tabindex="0" role="group" aria-label="Computation graph of y = (x1 x2 + 1)(x1 - x2) with boxes x1, x2, v1, v2, v3, y and directed arrows. Press Left or Right arrow keys to step"></svg>
          <div class="nb-legend" aria-hidden="true">
            <span class="nb-legend-item"><span class="nb-swatch ad-swatch-val"></span>Value (black)</span>
            <span class="nb-legend-item"><span class="nb-swatch ad-swatch-edge"></span>Edge number (blue)</span>
            <span class="nb-legend-item"><span class="nb-swatch ad-swatch-msg"></span>Message &amp; box (red)</span>
          </div>
        </div>

        <div class="ip-controls" role="group" aria-label="Autodiff stepper controls">
          <button type="button" class="ip-btn ip-btn-primary" data-act="play" aria-label="Play forward and reverse steps">Play</button>
          <button type="button" class="ip-btn" data-act="pause" aria-label="Pause stepper" disabled>Pause</button>
          <button type="button" class="ip-btn" data-act="back" aria-label="Step back">Step back</button>
          <button type="button" class="ip-btn" data-act="forward" aria-label="Step forward">Step forward</button>
          <button type="button" class="ip-btn" data-act="reset" aria-label="Reset stepper to forward values">Reset</button>
        </div>

        <div class="ad-stage-card" aria-live="polite">
          <span class="ad-stage-head" data-stage-head>Step 1 of 10 · Forward values</span>
          <div class="ip-stat-math" data-k-stage></div>
        </div>

        <div class="lc-controls" role="group" aria-label="Inputs x1 and x2">
          <div class="lc-slider-row">
            <label class="lc-slider-label" for="ad-x1-${uid}">x1</label>
            <button type="button" class="lc-step-btn" data-inp="x1" data-delta="-0.5" aria-label="Decrease x1">-</button>
            <input id="ad-x1-${uid}" class="lc-range" type="range" min="-4" max="4" step="0.5" value="3" aria-label="Input x1" />
            <button type="button" class="lc-step-btn" data-inp="x1" data-delta="0.5" aria-label="Increase x1">+</button>
            <output class="lc-slider-val" data-x1-out>3</output>
          </div>
          <div class="lc-slider-row">
            <label class="lc-slider-label" for="ad-x2-${uid}">x2</label>
            <button type="button" class="lc-step-btn" data-inp="x2" data-delta="-0.5" aria-label="Decrease x2">-</button>
            <input id="ad-x2-${uid}" class="lc-range" type="range" min="-4" max="4" step="0.5" value="2" aria-label="Input x2" />
            <button type="button" class="lc-step-btn" data-inp="x2" data-delta="0.5" aria-label="Increase x2">+</button>
            <output class="lc-slider-val" data-x2-out>2</output>
          </div>
        </div>
      </div>
    </div>
  `;

  const svg = container.querySelector('svg');
  const btnPlay = container.querySelector('[data-act="play"]');
  const btnPause = container.querySelector('[data-act="pause"]');
  const btnBack = container.querySelector('[data-act="back"]');
  const btnForward = container.querySelector('[data-act="forward"]');
  const btnReset = container.querySelector('[data-act="reset"]');
  const rangeX1 = container.querySelector(`#ad-x1-${uid}`);
  const rangeX2 = container.querySelector(`#ad-x2-${uid}`);
  const outX1 = container.querySelector('[data-x1-out]');
  const outX2 = container.querySelector('[data-x2-out]');
  const elStageHead = container.querySelector('[data-stage-head]');
  const elStageMath = container.querySelector('[data-k-stage]');

  const defs = svgEl('defs');
  const mkNorm = svgEl('marker', {
    id: `ad-arr-${uid}`,
    viewBox: '0 0 10 10',
    refX: '9',
    refY: '5',
    markerWidth: '5.5',
    markerHeight: '5.5',
    orient: 'auto',
  });
  mkNorm.appendChild(svgEl('path', { d: 'M 0 1.2 L 10 5 L 0 8.8 z', class: 'ad-arrow-head' }));
  const mkAct = svgEl('marker', {
    id: `ad-arr-act-${uid}`,
    viewBox: '0 0 10 10',
    refX: '9',
    refY: '5',
    markerWidth: '5.5',
    markerHeight: '5.5',
    orient: 'auto',
  });
  mkAct.appendChild(svgEl('path', { d: 'M 0 1.2 L 10 5 L 0 8.8 z', class: 'ad-arrow-head-active' }));
  defs.append(mkNorm, mkAct);
  svg.appendChild(defs);

  const BOX_LAYOUT = {
    x1: { x: 6, y: 18, w: 86, h: 58 },
    x2: { x: 6, y: 172, w: 86, h: 58 },
    v1: { x: 138, y: 18, w: 98, h: 58 },
    v3: { x: 138, y: 172, w: 98, h: 58 },
    v2: { x: 278, y: 18, w: 94, h: 58 },
    y: { x: 394, y: 95, w: 80, h: 58 },
  };

  const ARROW_SPECS = [
    { key: 'x1->v1', x1: 92, y1: 47, x2: 138, y2: 47, ex: 115, ey: 39, ea: 'middle', mx: 115, my: 61, ma: 'middle' },
    { key: 'x2->v1', x1: 92, y1: 182, x2: 138, y2: 66, ex: 98, ey: 147, ea: 'middle', mx: 132, my: 105, ma: 'middle' },
    { key: 'x1->v3', x1: 92, y1: 66, x2: 138, y2: 182, ex: 108, ey: 84, ea: 'middle', mx: 124, my: 169, ma: 'middle' },
    { key: 'x2->v3', x1: 92, y1: 201, x2: 138, y2: 201, ex: 115, ey: 193, ea: 'middle', mx: 115, my: 215, ma: 'middle' },
    { key: 'v1->v2', x1: 236, y1: 47, x2: 278, y2: 47, ex: 257, ey: 39, ea: 'middle', mx: 257, my: 61, ma: 'middle' },
    { key: 'v2->y', x1: 372, y1: 58, x2: 394, y2: 108, ex: 391, ey: 76, ea: 'start', mx: 375, my: 95, ma: 'end' },
    { key: 'v3->y', x1: 236, y1: 192, x2: 394, y2: 136, ex: 311, ey: 154, ea: 'middle', mx: 318, my: 178, ma: 'middle' },
  ];

  const edgesG = svgEl('g');
  const boxesG = svgEl('g');
  const labelsG = svgEl('g');
  svg.append(edgesG, boxesG, labelsG);

  const arrowDom = {};
  ARROW_SPECS.forEach((sp) => {
    const line = svgEl('line', {
      x1: sp.x1,
      y1: sp.y1,
      x2: sp.x2,
      y2: sp.y2,
      class: 'ad-edge-line',
      'marker-end': `url(#ad-arr-${uid})`,
    });
    const edgeLbl = svgEl('text', { x: sp.ex, y: sp.ey, 'text-anchor': sp.ea, class: 'ad-edge-text' });
    const msgLbl = svgEl('text', { x: sp.mx, y: sp.my, 'text-anchor': sp.ma, class: 'ad-msg-text' });
    edgesG.appendChild(line);
    labelsG.append(edgeLbl, msgLbl);
    arrowDom[sp.key] = { line, edgeLbl, msgLbl };
  });

  const boxDom = {};
  Object.entries(BOX_LAYOUT).forEach(([id, b]) => {
    const g = svgEl('g', { class: 'ad-box-group' });
    const rect = svgEl('rect', { x: b.x, y: b.y, width: b.w, height: b.h, rx: '3', class: 'ad-box-rect' });
    const valTxt = svgEl('text', { x: (b.x + b.w / 2).toFixed(1), y: b.y + 23, 'text-anchor': 'middle', class: 'ad-val-text' });
    const numTxt = svgEl('text', { x: (b.x + b.w / 2).toFixed(1), y: b.y + 44, 'text-anchor': 'middle', class: 'ad-boxnum-text' });
    g.append(rect, valTxt, numTxt);
    boxesG.appendChild(g);
    boxDom[id] = { g, valTxt, numTxt };
  });

  const MSG_KEYS_ORDER = ['v2->y', 'v3->y', 'v1->v2', 'x1->v1', 'x2->v1', 'x1->v3', 'x2->v3'];
  const BOX_VISIBLE_STAGE = { y: 2, v2: 2, v3: 3, v1: 4, x1: 9, x2: 9 };

  function stopTimer() {
    if (state.timer !== null) {
      window.clearInterval(state.timer);
      state.timer = null;
    }
    btnPlay.disabled = false;
    btnPause.disabled = true;
  }

  function updatePresetButtons(name) {
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = btn.dataset.preset === name;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function parenIfNeg(n) {
    const s = fmt(n, 2);
    return n < 0 ? `(${s})` : s;
  }

  function draw() {
    outX1.textContent = fmt(state.x1, 2);
    outX2.textContent = fmt(state.x2, 2);
    rangeX1.value = String(state.x1);
    rangeX2.value = String(state.x2);

    const d = diamond(state.x1, state.x2);
    const st = state.stage;

    btnBack.disabled = st <= 0;
    btnForward.disabled = st >= MAX_STAGE;

    const fwdLabels = {
      x1: `x₁ = ${fmt(d.values.x1, 2)}`,
      x2: `x₂ = ${fmt(d.values.x2, 2)}`,
      v1: `v₁ = x₁x₂ = ${fmt(d.values.v1, 2)}`,
      v3: `v₃ = x₁-x₂ = ${fmt(d.values.v3, 2)}`,
      v2: `v₂ = v₁+1 = ${fmt(d.values.v2, 2)}`,
      y: `y = v₂v₃ = ${fmt(d.values.y, 2)}`,
    };
    const boxSymbols = { x1: 'x₁', x2: 'x₂', v1: 'v₁', v3: 'v₃', v2: 'v₂', y: 'y' };

    const activeEdgeKey = st >= 2 && st <= 8 ? MSG_KEYS_ORDER[st - 2] : null;
    const activeBoxes = new Set();
    if (st === 0) ['x1', 'x2', 'v1', 'v3', 'v2', 'y'].forEach((k) => activeBoxes.add(k));
    else if (st === 2) { activeBoxes.add('y'); activeBoxes.add('v2'); }
    else if (st === 3) activeBoxes.add('v3');
    else if (st === 4) activeBoxes.add('v1');
    else if (st === 5 || st === 7) activeBoxes.add('x1');
    else if (st === 6 || st === 8) activeBoxes.add('x2');
    else if (st === 9) { activeBoxes.add('x1'); activeBoxes.add('x2'); }

    Object.entries(boxDom).forEach(([id, dom]) => {
      dom.valTxt.textContent = fwdLabels[id];
      const showBoxNum = st >= BOX_VISIBLE_STAGE[id];
      dom.numTxt.textContent = showBoxNum ? `∂y/∂${boxSymbols[id]} = ${fmt(d.boxes[id], 2)}` : '';
      dom.g.classList.toggle('is-active', activeBoxes.has(id) && st > 0);
    });

    const msgByKey = {};
    d.messages.forEach((m, idx) => {
      msgByKey[`${m.from}->${m.to}`] = { ...m, stageIdx: idx + 2 };
    });

    Object.entries(arrowDom).forEach(([key, dom]) => {
      const showEdge = st >= 1;
      const mInfo = msgByKey[key];
      const showMsg = st >= mInfo.stageIdx;
      const isAct = activeEdgeKey === key;
      dom.edgeLbl.textContent = showEdge ? fmt(d.edges[key], 2) : '';
      dom.msgLbl.textContent = showMsg ? fmt(mInfo.value, 2) : '';
      dom.line.classList.toggle('is-active', isAct);
      dom.line.setAttribute('marker-end', isAct ? `url(#ad-arr-act-${uid})` : `url(#ad-arr-${uid})`);
    });

    const stepNum = st + 1;
    if (st === 0) {
      elStageHead.textContent = `Step ${stepNum} of 10 · Forward values`;
      renderTex(
        elStageMath,
        `v_1 = x_1 x_2 = ${fmt(d.values.v1, 2)},\\; v_3 = x_1 - x_2 = ${fmt(d.values.v3, 2)},\\; v_2 = v_1 + 1 = ${fmt(d.values.v2, 2)},\\; y = v_2 v_3 = ${fmt(d.values.y, 2)}`,
        false,
        `v1 = ${fmt(d.values.v1, 2)}, v3 = ${fmt(d.values.v3, 2)}, v2 = ${fmt(d.values.v2, 2)}, y = ${fmt(d.values.y, 2)}`
      );
    } else if (st === 1) {
      elStageHead.textContent = `Step ${stepNum} of 10 · Edge numbers (local derivatives)`;
      renderTex(
        elStageMath,
        `x_1\\!\\to\\!v_1: ${fmt(d.edges['x1->v1'], 2)},\\; x_2\\!\\to\\!v_1: ${fmt(d.edges['x2->v1'], 2)},\\; x_1\\!\\to\\!v_3: 1,\\; x_2\\!\\to\\!v_3: -1,\\; v_1\\!\\to\\!v_2: 1,\\; v_2\\!\\to\\!y: ${fmt(d.edges['v2->y'], 2)},\\; v_3\\!\\to\\!y: ${fmt(d.edges['v3->y'], 2)}`,
        false,
        `Edges: x1->v1 = ${fmt(d.edges['x1->v1'], 2)}, x2->v1 = ${fmt(d.edges['x2->v1'], 2)}, v2->y = ${fmt(d.edges['v2->y'], 2)}, v3->y = ${fmt(d.edges['v3->y'], 2)}`
      );
    } else if (st >= 2 && st <= 8) {
      const m = d.messages[st - 2];
      const texNames = { x1: 'x_1', x2: 'x_2', v1: 'v_1', v2: 'v_2', v3: 'v_3', y: 'y' };
      const fTex = texNames[m.from];
      const tTex = texNames[m.to];
      const headVal = d.boxes[m.to];
      const edgeVal = d.edges[`${m.from}->${m.to}`];
      let tailTex = '';
      if (st === 2) {
        tailTex = `\\;\\Rightarrow\\; \\frac{\\partial y}{\\partial v_2} = ${fmt(d.boxes.v2, 2)} \\;(\\text{after } \\frac{\\partial y}{\\partial y} = 1)`;
      } else if (st === 3) {
        tailTex = `\\;\\Rightarrow\\; \\frac{\\partial y}{\\partial v_3} = ${fmt(d.boxes.v3, 2)}`;
      } else if (st === 4) {
        tailTex = `\\;\\Rightarrow\\; \\frac{\\partial y}{\\partial v_1} = ${fmt(d.boxes.v1, 2)}`;
      }
      elStageHead.textContent = `Step ${stepNum} of 10 · Message ${m.from} to ${m.to}`;
      renderTex(
        elStageMath,
        `${fTex} \\to ${tTex} \\text{ sends } ${parenIfNeg(headVal)} \\times ${parenIfNeg(edgeVal)} = ${fmt(m.value, 2)}${tailTex}`,
        false,
        `${m.from} -> ${m.to} sends ${fmt(headVal, 2)} * ${fmt(edgeVal, 2)} = ${fmt(m.value, 2)}`
      );
    } else {
      const m1 = d.messages[3].value;
      const m2 = d.messages[5].value;
      const m3 = d.messages[4].value;
      const m4 = d.messages[6].value;
      const sum1Tex = m2 < 0 ? `${fmt(m1, 2)} - ${fmt(Math.abs(m2), 2)}` : `${fmt(m1, 2)} + ${fmt(m2, 2)}`;
      const sum2Tex = m4 < 0 ? `${fmt(m3, 2)} - ${fmt(Math.abs(m4), 2)}` : `${fmt(m3, 2)} + ${fmt(m4, 2)}`;
      elStageHead.textContent = `Step ${stepNum} of 10 · Input box numbers`;
      renderTex(
        elStageMath,
        `\\frac{\\partial y}{\\partial x_1} = ${sum1Tex} = ${fmt(d.boxes.x1, 2)},\\quad \\frac{\\partial y}{\\partial x_2} = ${sum2Tex} = ${fmt(d.boxes.x2, 2)}`,
        false,
        `dy/dx1 = ${fmt(d.boxes.x1, 2)}, dy/dx2 = ${fmt(d.boxes.x2, 2)}`
      );
    }
  }

  function startPlay() {
    stopTimer();
    const wrapped = state.stage >= MAX_STAGE;
    if (wrapped) state.stage = 0;
    if (prefersReducedMotion()) {
      state.stage = MAX_STAGE;
      draw();
      return;
    }
    btnPlay.disabled = true;
    btnPause.disabled = false;
    if (!wrapped) state.stage += 1;
    draw();
    if (state.stage >= MAX_STAGE) {
      stopTimer();
      return;
    }
    state.timer = window.setInterval(() => {
      if (state.stage < MAX_STAGE) {
        state.stage += 1;
        draw();
      }
      if (state.stage >= MAX_STAGE) stopTimer();
    }, 700);
  }

  btnPlay.addEventListener('click', startPlay);
  btnPause.addEventListener('click', stopTimer);
  btnForward.addEventListener('click', () => {
    stopTimer();
    if (state.stage < MAX_STAGE) state.stage += 1;
    draw();
  });
  btnBack.addEventListener('click', () => {
    stopTimer();
    if (state.stage > 0) state.stage -= 1;
    draw();
  });
  btnReset.addEventListener('click', () => {
    stopTimer();
    state.stage = 0;
    draw();
  });

  svg.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      stopTimer();
      if (state.stage < MAX_STAGE) state.stage += 1;
      draw();
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      stopTimer();
      if (state.stage > 0) state.stage -= 1;
      draw();
    }
  });

  function setInput(which, val) {
    stopTimer();
    const clamped = Math.max(-4, Math.min(4, Math.round(val * 2) / 2));
    state[which] = clamped;
    const isEx = state.x1 === 3 && state.x2 === 2;
    const isNeg = state.x1 === -1 && state.x2 === 3;
    updatePresetButtons(isEx ? 'ex219' : isNeg ? 'neg' : 'custom');
    draw();
  }

  rangeX1.addEventListener('input', () => setInput('x1', Number(rangeX1.value)));
  rangeX2.addEventListener('input', () => setInput('x2', Number(rangeX2.value)));
  container.querySelectorAll('[data-inp]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const which = btn.dataset.inp;
      setInput(which, state[which] + Number(btn.dataset.delta));
    });
  });

  function applyPreset(name) {
    stopTimer();
    if (name === 'neg') {
      state.x1 = -1;
      state.x2 = 3;
    } else {
      state.x1 = 3;
      state.x2 = 2;
    }
    state.stage = 0;
    updatePresetButtons(name);
    draw();
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
  container._applyPreset = applyPreset;

  draw();
  katexRefreshCallbacks.push(draw);
}

/* ==========================================================================
 * 1f. Chapter 3 Linear-Map Widget ([data-widget="linear-map"])
 * ========================================================================== */
function ptSegDist(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-9) return Math.hypot(px - x1, py - y1);
  const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / lenSq));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function placeSmartMapLabel(el, px, py, text, fixedBoxes, segments, dots, bounds) {
  el.textContent = text;
  el.style.display = '';
  let w = text.length * 6.5 + 3;
  const asc = 9.5;
  const desc = 2.5;
  if (typeof el.getBBox === 'function') {
    try {
      const b0 = el.getBBox();
      if (b0 && b0.width > 0) w = b0.width + 2;
    } catch {
      // Fallback width estimate when SVG is not laid out
    }
  }

  const candidates = [
    ['start', 10, -8],
    ['start', 10, 14],
    ['end', -10, -8],
    ['end', -10, 14],
    ['middle', 0, -12],
    ['middle', 0, 18],
    ['start', 12, 4],
    ['end', -12, 4],
  ];

  let best = null;
  for (const [anchor, ox, oy] of candidates) {
    let x = px + ox;
    let y = py + oy;
    let left = anchor === 'end' ? x - w : anchor === 'middle' ? x - w / 2 : x;
    let right = left + w;
    if (left < bounds.minX) {
      const shift = bounds.minX - left;
      x += shift;
      left += shift;
      right += shift;
    } else if (right > bounds.maxX) {
      const shift = right - bounds.maxX;
      x -= shift;
      left -= shift;
      right -= shift;
    }
    let top = y - asc;
    let bottom = y + desc;
    if (top < bounds.minY) {
      const shift = bounds.minY - top;
      y += shift;
      top += shift;
      bottom += shift;
    } else if (bottom > bounds.maxY) {
      const shift = bottom - bounds.maxY;
      y -= shift;
      top -= shift;
      bottom -= shift;
    }

    let penalty = 0;
    for (const box of fixedBoxes) {
      if (left < box.right + 4 && right > box.left - 4 && top < box.bottom + 3 && bottom > box.top - 3) {
        const ow = Math.min(right + 4, box.right + 4) - Math.max(left - 4, box.left - 4);
        const oh = Math.min(bottom + 3, box.bottom + 3) - Math.max(top - 3, box.top - 3);
        penalty += 10000 + ow * oh;
      }
    }

    for (const d of dots) {
      const cx = Math.max(left, Math.min(right, d.x));
      const cy = Math.max(top, Math.min(bottom, d.y));
      const dist = Math.hypot(cx - d.x, cy - d.y);
      if (dist < d.r + 2) {
        penalty += 5000 + (d.r + 2 - dist) * 200;
      }
    }

    const samples = [
      [left, top],
      [right, top],
      [left, bottom],
      [right, bottom],
      [(left + right) / 2, (top + bottom) / 2],
      [(left + right) / 2, top],
      [(left + right) / 2, bottom],
    ];
    let minSegDist = 999;
    for (const seg of segments) {
      for (const [sx, sy] of samples) {
        const d = ptSegDist(sx, sy, seg[0], seg[1], seg[2], seg[3]);
        if (d < minSegDist) minSegDist = d;
      }
    }
    if (minSegDist < 4.5) {
      penalty += (4.5 - minSegDist) * 350;
    } else {
      penalty -= Math.min(minSegDist, 18);
    }

    if (!best || penalty < best.penalty) {
      best = { anchor, x, y, left, right, top, bottom, penalty };
    }
  }

  el.setAttribute('text-anchor', best.anchor);
  el.setAttribute('x', best.x.toFixed(1));
  el.setAttribute('y', best.y.toFixed(1));
  const box = { left: best.left, right: best.right, top: best.top, bottom: best.bottom };
  fixedBoxes.push(box);
  return box;
}

function initLinearMapWidget(container) {
  const uid = Math.random().toString(36).slice(2, 7);
  const presetSetKey = container.dataset.presetSet || 'default';
  const isOrthogonalSet = presetSetKey === 'orthogonal';
  let presets = LINEAR_MAP_PRESET_SETS[presetSetKey] || LINEAR_MAP_PRESET_SETS.default;
  if (container.dataset.presets) {
    try {
      const parsed = JSON.parse(container.dataset.presets);
      if (Array.isArray(parsed) && parsed.length > 0) {
        presets = parsed;
      }
    } catch {
      // Fallback to LINEAR_MAP_PRESET_SETS
    }
  }

  const initial = presets[0];
  const state = {
    a1: [initial.a1[0], initial.a1[1]],
    a2: [initial.a2[0], initial.a2[1]],
    x: Array.isArray(initial.x) && initial.x.length === 2 ? [initial.x[0], initial.x[1]] : [3, 1],
    preset: initial.id,
    view: 'column',
  };

  const eyebrowText = isOrthogonalSet
    ? 'Interactive figure · Section 4.4.3'
    : 'Interactive figure · Section 3.2.1';
  const titleText = isOrthogonalSet
    ? 'Energy under orthogonal transformations'
    : 'Column and row views of Ax';
  const energyCardHtml = isOrthogonalSet
    ? `
          <div class="ip-stat-card">
            <span class="ip-stat-label">Energy (Section 4.4.3): ‖x‖₂² and ‖Ax‖₂²</span>
            <div class="ip-stat-math" data-k-energy></div>
          </div>`
    : '';

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">${eyebrowText}</span>
          <h3 class="ip-title">${titleText}</h3>
        </div>
        <div class="lm-toolbar">
          <div class="ip-presets" data-presets-bar role="group" aria-label="Matrix presets"></div>
          <div class="lm-view-toggle" role="group" aria-label="Matrix-vector product view">
            <button type="button" class="ip-chip is-active" data-view="column" aria-pressed="true">Column view</button>
            <button type="button" class="ip-chip" data-view="row" aria-pressed="false">Row view</button>
          </div>
        </div>
      </div>

      <div class="ip-main-grid">
        <p class="lm-preset-note" data-preset-note hidden></p>

        <div class="ip-plane-wrap">
          <svg class="ip-svg" viewBox="0 0 360 360" role="group" aria-label="Two-dimensional plane showing mapped grid lines, draggable columns a1 and a2, draggable point x, and product Ax"></svg>
          <div class="nb-legend" aria-hidden="true">
            <span class="nb-legend-item"><span class="nb-swatch lm-swatch-a1"></span>a₁</span>
            <span class="nb-legend-item"><span class="nb-swatch lm-swatch-a2"></span>a₂</span>
            <span class="nb-legend-item"><span class="nb-swatch lm-swatch-x"></span>x</span>
            <span class="nb-legend-item"><span class="nb-swatch lm-swatch-ax"></span>Ax</span>
          </div>
          <p class="ip-hint">Drag columns a₁, a₂ or point x, or Tab to a handle and press arrow keys (Shift for 0.1 steps).</p>
        </div>

        <div class="ip-readouts" aria-live="polite">
          <div class="ip-stat-row">
            <div class="ip-stat-card">
              <span class="ip-stat-label">Matrix A = [a₁  a₂]</span>
              <div class="ip-stat-math" data-k-mat></div>
            </div>
            <div class="ip-stat-card">
              <span class="ip-stat-label">Vector x</span>
              <div class="ip-stat-math" data-k-x></div>
            </div>
          </div>${energyCardHtml}
          <div class="ip-stat-card ip-stat-primary">
            <span class="ip-stat-label" data-view-label>Column view: Ax = x₁a₁ + x₂a₂</span>
            <div class="ip-stat-math" data-k-prod></div>
          </div>
        </div>
      </div>
    </div>
  `;

  const presetsBar = container.querySelector('[data-presets-bar]');
  presets.forEach((p, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `ip-chip${idx === 0 ? ' is-active' : ''}`;
    btn.dataset.preset = p.id;
    btn.setAttribute('aria-pressed', idx === 0 ? 'true' : 'false');
    btn.textContent = p.label;
    presetsBar.appendChild(btn);
  });

  const elPresetNote = container.querySelector('[data-preset-note]');
  const svg = container.querySelector('.ip-svg');
  const elMat = container.querySelector('[data-k-mat]');
  const elX = container.querySelector('[data-k-x]');
  const elEnergy = container.querySelector('[data-k-energy]');
  const elViewLabel = container.querySelector('[data-view-label]');
  const elProd = container.querySelector('[data-k-prod]');

  const SIZE = 360;
  const PAD = 18;
  const CENTER = SIZE / 2;
  const SCALE = isOrthogonalSet ? 36 : 18; // [-4.5, 4.5] for orthogonal set, [-9, 9] for default
  const DOMAIN_LIM = isOrthogonalSet ? 4.5 : 9;

  const toPx = ([vx, vy]) => [CENTER + vx * SCALE, CENTER - vy * SCALE];
  const fromClient = (clientX, clientY, lim, fine = false) => {
    const rect = svg.getBoundingClientRect();
    const sx = ((clientX - rect.left) / rect.width) * SIZE;
    const sy = ((clientY - rect.top) / rect.height) * SIZE;
    const rawX = (sx - CENTER) / SCALE;
    const rawY = (CENTER - sy) / SCALE;
    const q = fine ? 0.1 : 0.5;
    const snap = (v) => Math.max(-lim, Math.min(lim, Math.round(v / q) * q));
    return [Number(snap(rawX).toFixed(2)), Number(snap(rawY).toFixed(2))];
  };

  const defs = svgEl('defs');
  const clip = svgEl('clipPath', { id: `lm-clip-${uid}` });
  clip.appendChild(svgEl('rect', { x: PAD, y: PAD, width: SIZE - 2 * PAD, height: SIZE - 2 * PAD }));
  defs.appendChild(clip);

  const makeMarker = (id, cls) => {
    const m = svgEl('marker', {
      id,
      viewBox: '0 0 10 10',
      refX: '8',
      refY: '5',
      markerWidth: '5.6',
      markerHeight: '5.6',
      orient: 'auto-start-reverse',
    });
    m.appendChild(svgEl('path', { d: 'M 0 1.2 L 10 5 L 0 8.8 z', class: cls }));
    return m;
  };
  defs.append(
    makeMarker(`lm-arr-a1-${uid}`, 'lm-arrow-a1'),
    makeMarker(`lm-arr-a2-${uid}`, 'lm-arrow-a2'),
    makeMarker(`lm-arr-ax-${uid}`, 'lm-arrow-ax')
  );
  svg.appendChild(defs);

  const bgRect = svgEl('rect', { x: PAD, y: PAD, width: SIZE - 2 * PAD, height: SIZE - 2 * PAD, class: 'cs-plot-bg' });
  const mappedGridG = svgEl('g', { 'clip-path': `url(#lm-clip-${uid})` });
  const gridLinesA1 = [];
  const gridLinesA2 = [];
  for (let k = -6; k <= 6; k += 1) {
    const l1 = svgEl('line', { class: k === 0 ? 'lm-map-axis' : 'lm-map-gridline' });
    const l2 = svgEl('line', { class: k === 0 ? 'lm-map-axis' : 'lm-map-gridline' });
    mappedGridG.append(l1, l2);
    gridLinesA1.push({ k, line: l1 });
    gridLinesA2.push({ k, line: l2 });
  }
  const collinearSpanLine = svgEl('line', { class: 'lm-collinear-line', style: 'display:none' });
  mappedGridG.appendChild(collinearSpanLine);

  const baseAxesG = svgEl('g', { class: 'ip-grid' });
  baseAxesG.appendChild(svgEl('line', { x1: PAD, y1: CENTER, x2: SIZE - PAD, y2: CENTER, class: 'ip-axis' }));
  baseAxesG.appendChild(svgEl('line', { x1: CENTER, y1: PAD, x2: CENTER, y2: SIZE - PAD, class: 'ip-axis' }));

  const staticBoxes = [];
  (isOrthogonalSet ? [-4, -2, 2, 4] : [-8, -4, 4, 8]).forEach((tk) => {
    const [gx] = toPx([tk, 0]);
    const [, gy] = toPx([0, tk]);
    baseAxesG.appendChild(svgEl('line', { x1: gx, y1: CENTER - 3, x2: gx, y2: CENTER + 3, class: 'ip-axis' }));
    baseAxesG.appendChild(svgEl('line', { x1: CENTER - 3, y1: gy, x2: CENTER + 3, y2: gy, class: 'ip-axis' }));
    const tx = svgEl('text', { x: gx, y: CENTER + 13, 'text-anchor': 'middle', class: 'ip-tick' });
    tx.textContent = String(tk);
    baseAxesG.appendChild(tx);
    staticBoxes.push({ left: gx - 9, right: gx + 9, top: CENTER + 3, bottom: CENTER + 15 });

    const ty = svgEl('text', { x: CENTER - 6, y: gy + 3.5, 'text-anchor': 'end', class: 'ip-tick' });
    ty.textContent = String(tk);
    baseAxesG.appendChild(ty);
    staticBoxes.push({ left: CENTER - 22, right: CENTER - 5, top: gy - 6, bottom: gy + 5 });
  });
  const ax1Title = svgEl('text', { x: SIZE - PAD - 3, y: CENTER - 6, 'text-anchor': 'end', class: 'ip-axis-label' });
  ax1Title.textContent = 'x₁';
  staticBoxes.push({ left: SIZE - PAD - 18, right: SIZE - PAD - 2, top: CENTER - 16, bottom: CENTER - 4 });
  const ax2Title = svgEl('text', { x: CENTER + 6, y: PAD + 11, 'text-anchor': 'start', class: 'ip-axis-label' });
  ax2Title.textContent = 'x₂';
  staticBoxes.push({ left: CENTER + 5, right: CENTER + 20, top: PAD + 1, bottom: PAD + 13 });
  baseAxesG.append(ax1Title, ax2Title);

  const vecClippedG = svgEl('g', { 'clip-path': `url(#lm-clip-${uid})` });
  const energyCircle = isOrthogonalSet
    ? svgEl('circle', { cx: CENTER, cy: CENTER, r: '0', class: 'lm-energy-circle', style: 'display:none' })
    : null;
  if (energyCircle) vecClippedG.appendChild(energyCircle);
  const step1Line = svgEl('line', { class: 'lm-step-a1', 'marker-end': `url(#lm-arr-a1-${uid})` });
  const step2Line = svgEl('line', { class: 'lm-step-a2', 'marker-end': `url(#lm-arr-a2-${uid})` });
  const stepJoint = svgEl('circle', { r: '3.2', class: 'lm-step-joint' });

  const rowDropX = svgEl('line', { class: 'lm-row-drop' });
  const rowDropY = svgEl('line', { class: 'lm-row-drop' });
  const rowDotX = svgEl('circle', { r: '3.4', class: 'lm-row-proj-dot' });
  const rowDotY = svgEl('circle', { r: '3.4', class: 'lm-row-proj-dot' });

  const a1Line = svgEl('line', { class: 'lm-vec-a1', 'marker-end': `url(#lm-arr-a1-${uid})` });
  const a2Line = svgEl('line', { class: 'lm-vec-a2', 'marker-end': `url(#lm-arr-a2-${uid})` });
  const axLine = svgEl('line', { class: 'lm-vec-ax', 'marker-end': `url(#lm-arr-ax-${uid})` });
  const axCapDot = svgEl('circle', { r: '5.2', class: 'gd-dot-cap', style: 'display:none' });
  vecClippedG.append(step1Line, step2Line, stepJoint, rowDropX, rowDropY, rowDotX, rowDotY, a1Line, a2Line, axLine, axCapDot);

  const labelsG = svgEl('g');
  const lblA1 = svgEl('text', { class: 'lm-svg-label lm-lbl-a1' });
  const lblA2 = svgEl('text', { class: 'lm-svg-label lm-lbl-a2' });
  const lblX = svgEl('text', { class: 'lm-svg-label lm-lbl-x' });
  const lblAx = svgEl('text', { class: 'lm-svg-label lm-lbl-ax' });
  const lblStep1 = svgEl('text', { class: 'lm-svg-label lm-lbl-a1' });
  const lblStep2 = svgEl('text', { class: 'lm-svg-label lm-lbl-a2' });
  labelsG.append(lblStep1, lblStep2, lblA1, lblA2, lblX, lblAx);

  function makeColumnHandle(cls, ariaLabel) {
    const g = svgEl('g', {
      class: `ip-handle ${cls}`,
      tabindex: '0',
      role: 'slider',
      'aria-label': ariaLabel,
      'aria-valuemin': '-4',
      'aria-valuemax': '4',
    });
    g.appendChild(svgEl('circle', { r: '18', class: 'ip-handle-hit' }));
    g.appendChild(svgEl('circle', { r: '6', class: 'ip-handle-dot' }));
    return g;
  }

  const handleA1 = makeColumnHandle('lm-handle-a1', 'Column a1 tip. Drag or press arrow keys to adjust');
  const handleA2 = makeColumnHandle('lm-handle-a2', 'Column a2 tip. Drag or press arrow keys to adjust');
  const handleX = svgEl('g', {
    class: 'ip-handle lm-handle-x',
    tabindex: '0',
    role: 'slider',
    'aria-label': 'Input point x. Drag or press arrow keys to adjust',
    'aria-valuemin': '-3.5',
    'aria-valuemax': '3.5',
  });
  handleX.appendChild(svgEl('circle', { r: '18', class: 'ip-handle-hit' }));
  handleX.appendChild(svgEl('circle', { r: '8.5', class: 'lm-x-ring' }));
  handleX.appendChild(svgEl('circle', { r: '2.8', class: 'lm-x-core' }));

  svg.append(bgRect, mappedGridG, baseAxesG, vecClippedG, labelsG, handleA1, handleA2, handleX);

  function updatePresetButtons(presetId) {
    state.preset = presetId;
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = btn.dataset.preset === presetId;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    const matched = presets.find((p) => p.id === presetId);
    const note = matched && matched.note ? matched.note : '';
    if (note) {
      elPresetNote.textContent = note;
      elPresetNote.hidden = false;
    } else {
      elPresetNote.textContent = '';
      elPresetNote.hidden = true;
    }
  }

  function syncPresetFromColumns() {
    const matched = presets.find(
      (p) =>
        Math.abs(p.a1[0] - state.a1[0]) < 1e-6 &&
        Math.abs(p.a1[1] - state.a1[1]) < 1e-6 &&
        Math.abs(p.a2[0] - state.a2[0]) < 1e-6 &&
        Math.abs(p.a2[1] - state.a2[1]) < 1e-6
    );
    updatePresetButtons(matched ? matched.id : 'custom');
  }

  function updateViewButtons(view) {
    state.view = view;
    container.querySelectorAll('[data-view]').forEach((btn) => {
      const active = btn.dataset.view === view;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function parenIfNeg(v) {
    const s = fmt(v);
    return v < 0 ? `(${s})` : s;
  }

  function draw() {
    const { a1, a2, x, view } = state;
    const A = fromColumns(a1, a2);
    const axCol = combineColumns(a1, a2, x);
    const axRow = applyMatrix(A, x);
    const ax = view === 'row' ? axRow : axCol;
    const s1 = [x[0] * a1[0], x[0] * a1[1]];
    const s2 = [x[1] * a2[0], x[1] * a2[1]];

    const EXT = 12;
    gridLinesA1.forEach(({ k, line }) => {
      const pStart = toPx(combineColumns(a1, a2, [k, -EXT]));
      const pEnd = toPx(combineColumns(a1, a2, [k, EXT]));
      line.setAttribute('x1', pStart[0].toFixed(1));
      line.setAttribute('y1', pStart[1].toFixed(1));
      line.setAttribute('x2', pEnd[0].toFixed(1));
      line.setAttribute('y2', pEnd[1].toFixed(1));
    });
    gridLinesA2.forEach(({ k, line }) => {
      const pStart = toPx(combineColumns(a1, a2, [-EXT, k]));
      const pEnd = toPx(combineColumns(a1, a2, [EXT, k]));
      line.setAttribute('x1', pStart[0].toFixed(1));
      line.setAttribute('y1', pStart[1].toFixed(1));
      line.setAttribute('x2', pEnd[0].toFixed(1));
      line.setAttribute('y2', pEnd[1].toFixed(1));
    });

    const det = a1[0] * a2[1] - a1[1] * a2[0];
    const dirVec = Math.hypot(a1[0], a1[1]) >= Math.hypot(a2[0], a2[1]) ? a1 : a2;
    const dirNorm = Math.hypot(dirVec[0], dirVec[1]);
    if (Math.abs(det) < 1e-6 && dirNorm > 1e-6) {
      const ux = dirVec[0] / dirNorm;
      const uy = dirVec[1] / dirNorm;
      const [lx1, ly1] = toPx([-ux * 14, -uy * 14]);
      const [lx2, ly2] = toPx([ux * 14, uy * 14]);
      collinearSpanLine.setAttribute('x1', lx1.toFixed(1));
      collinearSpanLine.setAttribute('y1', ly1.toFixed(1));
      collinearSpanLine.setAttribute('x2', lx2.toFixed(1));
      collinearSpanLine.setAttribute('y2', ly2.toFixed(1));
      collinearSpanLine.style.display = '';
    } else {
      collinearSpanLine.style.display = 'none';
    }

    const [ox, oy] = toPx([0, 0]);
    const [pA1x, pA1y] = toPx(a1);
    const [pA2x, pA2y] = toPx(a2);
    const [pXx, pXy] = toPx(x);
    const [pS1x, pS1y] = toPx(s1);
    const [pAXx, pAXy] = toPx(ax);

    const setVec = (lineEl, x1, y1, x2, y2, minPx = 2) => {
      lineEl.setAttribute('x1', x1.toFixed(1));
      lineEl.setAttribute('y1', y1.toFixed(1));
      lineEl.setAttribute('x2', x2.toFixed(1));
      lineEl.setAttribute('y2', y2.toFixed(1));
      lineEl.style.display = Math.hypot(x2 - x1, y2 - y1) >= minPx ? '' : 'none';
    };

    setVec(a1Line, ox, oy, pA1x, pA1y);
    setVec(a2Line, ox, oy, pA2x, pA2y);
    setVec(axLine, ox, oy, pAXx, pAXy);

    if (energyCircle) {
      const rPx = Math.hypot(x[0], x[1]) * SCALE;
      if (rPx >= 4) {
        energyCircle.setAttribute('r', rPx.toFixed(1));
        energyCircle.style.display = '';
      } else {
        energyCircle.style.display = 'none';
      }
    }

    const axOffPlot = Math.abs(ax[0]) > DOMAIN_LIM || Math.abs(ax[1]) > DOMAIN_LIM;
    let dispAXx = pAXx;
    let dispAXy = pAXy;
    if (axOffPlot) {
      const scaleIn = Math.min(
        Math.abs(ax[0]) > 1e-9 ? (DOMAIN_LIM - 0.35) / Math.abs(ax[0]) : 1,
        Math.abs(ax[1]) > 1e-9 ? (DOMAIN_LIM - 0.35) / Math.abs(ax[1]) : 1
      );
      [dispAXx, dispAXy] = toPx([ax[0] * scaleIn, ax[1] * scaleIn]);
      axCapDot.setAttribute('cx', dispAXx.toFixed(1));
      axCapDot.setAttribute('cy', dispAXy.toFixed(1));
      axCapDot.style.display = '';
    } else {
      axCapDot.style.display = 'none';
    }

    if (view === 'column') {
      setVec(step1Line, ox, oy, pS1x, pS1y);
      setVec(step2Line, pS1x, pS1y, pAXx, pAXy);
      if (Math.hypot(pS1x - ox, pS1y - oy) >= 4 && Math.hypot(pAXx - pS1x, pAXy - pS1y) >= 4) {
        stepJoint.setAttribute('cx', pS1x.toFixed(1));
        stepJoint.setAttribute('cy', pS1y.toFixed(1));
        stepJoint.style.display = '';
      } else {
        stepJoint.style.display = 'none';
      }
      rowDropX.style.display = 'none';
      rowDropY.style.display = 'none';
      rowDotX.style.display = 'none';
      rowDotY.style.display = 'none';
    } else {
      step1Line.style.display = 'none';
      step2Line.style.display = 'none';
      stepJoint.style.display = 'none';
      if (!axOffPlot && Math.hypot(pAXx - ox, pAXy - oy) >= 4) {
        rowDropX.setAttribute('x1', pAXx.toFixed(1));
        rowDropX.setAttribute('y1', pAXy.toFixed(1));
        rowDropX.setAttribute('x2', pAXx.toFixed(1));
        rowDropX.setAttribute('y2', oy.toFixed(1));
        rowDropX.style.display = '';

        rowDropY.setAttribute('x1', pAXx.toFixed(1));
        rowDropY.setAttribute('y1', pAXy.toFixed(1));
        rowDropY.setAttribute('x2', ox.toFixed(1));
        rowDropY.setAttribute('y2', pAXy.toFixed(1));
        rowDropY.style.display = '';

        rowDotX.setAttribute('cx', pAXx.toFixed(1));
        rowDotX.setAttribute('cy', oy.toFixed(1));
        rowDotX.style.display = '';

        rowDotY.setAttribute('cx', ox.toFixed(1));
        rowDotY.setAttribute('cy', pAXy.toFixed(1));
        rowDotY.style.display = '';
      } else {
        rowDropX.style.display = 'none';
        rowDropY.style.display = 'none';
        rowDotX.style.display = 'none';
        rowDotY.style.display = 'none';
      }
    }

    handleA1.setAttribute('transform', `translate(${pA1x.toFixed(1)}, ${pA1y.toFixed(1)})`);
    handleA1.setAttribute('aria-valuetext', `a1 = [${fmt(a1[0])}, ${fmt(a1[1])}]`);
    handleA2.setAttribute('transform', `translate(${pA2x.toFixed(1)}, ${pA2y.toFixed(1)})`);
    handleA2.setAttribute('aria-valuetext', `a2 = [${fmt(a2[0])}, ${fmt(a2[1])}]`);
    handleX.setAttribute('transform', `translate(${pXx.toFixed(1)}, ${pXy.toFixed(1)})`);
    handleX.setAttribute('aria-valuetext', `x = [${fmt(x[0])}, ${fmt(x[1])}], Ax = [${fmt(ax[0])}, ${fmt(ax[1])}]`);

    const bounds = { minX: PAD + 5, maxX: SIZE - PAD - 5, minY: PAD + 5, maxY: SIZE - PAD - 5 };
    const fixedBoxes = staticBoxes.map((b) => ({ ...b }));
    const segments = [
      [PAD, CENTER, SIZE - PAD, CENTER],
      [CENTER, PAD, CENTER, SIZE - PAD],
      [ox, oy, pA1x, pA1y],
      [ox, oy, pA2x, pA2y],
      [ox, oy, dispAXx, dispAXy],
    ];
    if (view === 'column') {
      segments.push([ox, oy, pS1x, pS1y], [pS1x, pS1y, dispAXx, dispAXy]);
    } else if (!axOffPlot) {
      segments.push([pAXx, pAXy, pAXx, oy], [pAXx, pAXy, ox, pAXy]);
    }

    const dots = [
      { x: ox, y: oy, r: 5 },
      { x: pA1x, y: pA1y, r: 8 },
      { x: pA2x, y: pA2y, r: 8 },
      { x: pXx, y: pXy, r: 10 },
      { x: dispAXx, y: dispAXy, r: 8 },
    ];

    const sameAxX = !axOffPlot && Math.hypot(dispAXx - pXx, dispAXy - pXy) < 9;
    const sameA1X = !sameAxX && Math.hypot(pA1x - pXx, pA1y - pXy) < 9;
    const sameA2X = !sameAxX && !sameA1X && Math.hypot(pA2x - pXx, pA2y - pXy) < 9;
    const sameA1A2 = Math.hypot(pA1x - pA2x, pA1y - pA2y) < 9;

    const axText = axOffPlot ? 'Ax (off plot)' : sameAxX ? 'Ax = x' : 'Ax';
    placeSmartMapLabel(lblAx, dispAXx, dispAXy, axText, fixedBoxes, segments, dots, bounds);

    if (sameAxX || sameA1X || sameA2X) {
      lblX.style.display = 'none';
    } else {
      placeSmartMapLabel(lblX, pXx, pXy, 'x', fixedBoxes, segments, dots, bounds);
    }

    if (Math.hypot(pA1x - ox, pA1y - oy) >= 4) {
      const a1Text = sameA1A2 ? (sameA1X ? 'a₁, a₂, x' : 'a₁ = a₂') : sameA1X ? 'a₁, x' : 'a₁';
      placeSmartMapLabel(lblA1, pA1x, pA1y, a1Text, fixedBoxes, segments, dots, bounds);
    } else {
      lblA1.style.display = 'none';
    }

    if (!sameA1A2 && Math.hypot(pA2x - ox, pA2y - oy) >= 4) {
      const a2Text = sameA2X ? 'a₂, x' : 'a₂';
      placeSmartMapLabel(lblA2, pA2x, pA2y, a2Text, fixedBoxes, segments, dots, bounds);
    } else {
      lblA2.style.display = 'none';
    }

    const s1InBounds =
      Math.abs(s1[0]) <= DOMAIN_LIM - 0.5 &&
      Math.abs(s1[1]) <= DOMAIN_LIM - 0.5 &&
      Math.hypot(pS1x - ox, pS1y - oy) >= 28 &&
      Math.hypot(pS1x - pA1x, pS1y - pA1y) >= 24 &&
      Math.hypot(pS1x - pA2x, pS1y - pA2y) >= 24 &&
      Math.hypot(pS1x - pXx, pS1y - pXy) >= 24 &&
      Math.hypot(pS1x - dispAXx, pS1y - dispAXy) >= 24;
    if (view === 'column' && s1InBounds) {
      dots.push({ x: pS1x, y: pS1y, r: 5 });
      placeSmartMapLabel(lblStep1, pS1x, pS1y, 'x₁a₁', fixedBoxes, segments, dots, bounds);
    } else {
      lblStep1.style.display = 'none';
    }

    const mid2 = [0.5 * (pS1x + dispAXx), 0.5 * (pS1y + dispAXy)];
    const s2Clear =
      !axOffPlot &&
      Math.abs(s1[0]) <= DOMAIN_LIM - 0.5 &&
      Math.abs(s1[1]) <= DOMAIN_LIM - 0.5 &&
      Math.hypot(dispAXx - pS1x, dispAXy - pS1y) >= 42 &&
      Math.hypot(pS1x - ox, pS1y - oy) >= 12;
    if (view === 'column' && s2Clear) {
      placeSmartMapLabel(lblStep2, mid2[0], mid2[1], 'x₂a₂', fixedBoxes, segments, dots, bounds);
    } else {
      lblStep2.style.display = 'none';
    }

    renderTex(
      elMat,
      `\\mathbf{A} = \\begin{bmatrix} ${fmt(A[0][0])} & ${fmt(A[0][1])} \\\\ ${fmt(A[1][0])} & ${fmt(A[1][1])} \\end{bmatrix}`,
      false,
      `A = [[${fmt(A[0][0])}, ${fmt(A[0][1])}], [${fmt(A[1][0])}, ${fmt(A[1][1])}]]`
    );
    renderTex(
      elX,
      `\\mathbf{x} = \\begin{bmatrix} ${fmt(x[0])} \\\\ ${fmt(x[1])} \\end{bmatrix}`,
      false,
      `x = [${fmt(x[0])}, ${fmt(x[1])}]`
    );

    if (elEnergy) {
      const energyX = x[0] * x[0] + x[1] * x[1];
      const energyAx = axRow[0] * axRow[0] + axRow[1] * axRow[1];
      renderTex(
        elEnergy,
        `\\|\\mathbf{x}\\|_2^2 = ${fmt(energyX)}, \\quad \\|\\mathbf{A}\\mathbf{x}\\|_2^2 = ${fmt(energyAx)}`,
        false,
        `‖x‖₂² = ${fmt(energyX)}, ‖Ax‖₂² = ${fmt(energyAx)}`
      );
    }

    if (view === 'column') {
      elViewLabel.textContent = 'Column view: Ax = x₁a₁ + x₂a₂';
      renderTex(
        elProd,
        `\\begin{aligned} \\mathbf{A}\\mathbf{x} &= x_1\\mathbf{a}_1 + x_2\\mathbf{a}_2 \\\\ &= ${parenIfNeg(x[0])}\\begin{bmatrix} ${fmt(a1[0])} \\\\ ${fmt(a1[1])} \\end{bmatrix} + ${parenIfNeg(x[1])}\\begin{bmatrix} ${fmt(a2[0])} \\\\ ${fmt(a2[1])} \\end{bmatrix} = \\begin{bmatrix} ${fmt(s1[0])} \\\\ ${fmt(s1[1])} \\end{bmatrix} + \\begin{bmatrix} ${fmt(s2[0])} \\\\ ${fmt(s2[1])} \\end{bmatrix} = \\begin{bmatrix} ${fmt(axCol[0])} \\\\ ${fmt(axCol[1])} \\end{bmatrix} \\end{aligned}`,
        false,
        `Ax = x1 a1 + x2 a2 = ${fmt(x[0])}[${fmt(a1[0])}, ${fmt(a1[1])}] + ${fmt(x[1])}[${fmt(a2[0])}, ${fmt(a2[1])}] = [${fmt(axCol[0])}, ${fmt(axCol[1])}]`
      );
    } else {
      elViewLabel.textContent = 'Row view: each row of A times x';
      renderTex(
        elProd,
        `\\begin{aligned} (\\mathbf{A}\\mathbf{x})_1 &= (${fmt(A[0][0])})(${fmt(x[0])}) + (${fmt(A[0][1])})(${fmt(x[1])}) = ${fmt(axRow[0])} \\\\ (\\mathbf{A}\\mathbf{x})_2 &= (${fmt(A[1][0])})(${fmt(x[0])}) + (${fmt(A[1][1])})(${fmt(x[1])}) = ${fmt(axRow[1])} \\\\ \\mathbf{A}\\mathbf{x} &= \\begin{bmatrix} ${fmt(axRow[0])} \\\\ ${fmt(axRow[1])} \\end{bmatrix} \\end{aligned}`,
        false,
        `(Ax)_1 = (${fmt(A[0][0])})(${fmt(x[0])}) + (${fmt(A[0][1])})(${fmt(x[1])}) = ${fmt(axRow[0])}, (Ax)_2 = (${fmt(A[1][0])})(${fmt(x[0])}) + (${fmt(A[1][1])})(${fmt(x[1])}) = ${fmt(axRow[1])}`
      );
    }
  }

  let draggingKey = null;
  function bindDraggable(handle, key, lim, isColumn) {
    handle.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      draggingKey = key;
      if (handle.setPointerCapture) handle.setPointerCapture(e.pointerId);
      handle.focus();
    });
    handle.addEventListener('pointermove', (e) => {
      if (draggingKey !== key) return;
      state[key] = fromClient(e.clientX, e.clientY, lim, e.shiftKey);
      if (isColumn) syncPresetFromColumns();
      draw();
    });
    const end = (e) => {
      if (draggingKey === key) {
        draggingKey = null;
        if (handle.hasPointerCapture && handle.hasPointerCapture(e.pointerId)) {
          handle.releasePointerCapture(e.pointerId);
        }
      }
    };
    handle.addEventListener('pointerup', end);
    handle.addEventListener('pointercancel', end);

    handle.addEventListener('keydown', (e) => {
      const delta = e.shiftKey ? 0.1 : 0.5;
      let [vx, vy] = state[key];
      if (e.key === 'ArrowRight') vx += delta;
      else if (e.key === 'ArrowLeft') vx -= delta;
      else if (e.key === 'ArrowUp') vy += delta;
      else if (e.key === 'ArrowDown') vy -= delta;
      else return;
      e.preventDefault();
      state[key] = [
        Number(Math.max(-lim, Math.min(lim, vx)).toFixed(2)),
        Number(Math.max(-lim, Math.min(lim, vy)).toFixed(2)),
      ];
      if (isColumn) syncPresetFromColumns();
      draw();
    });
  }

  bindDraggable(handleA1, 'a1', isOrthogonalSet ? 3.5 : 4, true);
  bindDraggable(handleA2, 'a2', isOrthogonalSet ? 3.5 : 4, true);
  bindDraggable(handleX, 'x', isOrthogonalSet ? 3 : 3.5, false);

  function applyPreset(presetId) {
    const found = presets.find((p) => p.id === presetId) || presets[0];
    state.a1 = [found.a1[0], found.a1[1]];
    state.a2 = [found.a2[0], found.a2[1]];
    if (Array.isArray(found.x) && found.x.length === 2) {
      state.x = [found.x[0], found.x[1]];
    }
    updatePresetButtons(found.id);
    draw();
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
  container.querySelectorAll('[data-view]').forEach((btn) => {
    btn.addEventListener('click', () => {
      updateViewButtons(btn.dataset.view);
      draw();
    });
  });

  container._applyPreset = applyPreset;
  updatePresetButtons(initial.id);
  draw();
  katexRefreshCallbacks.push(draw);
}

function initEigenDirectionsWidget(container) {
  const uid = Math.random().toString(36).slice(2, 7);
  const presets = [
    {
      id: 'example-4-13',
      label: 'Example 4.13',
      A: [
        [2.5, -1.5],
        [-1.5, 2.5],
      ],
    },
    {
      id: 'example-4-9',
      label: 'Example 4.9',
      A: [
        [3, 0],
        [0, 0.5],
      ],
    },
  ];

  const state = {
    preset: presets[0].id,
    A: presets[0].A.map((row) => [...row]),
    thetaDeg: 20,
    showEigDirs: false,
  };

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">Interactive figure · Section 4.3</span>
          <h3 class="ip-title">Vectors scaled without changing direction</h3>
        </div>
        <div class="lm-toolbar">
          <div class="ip-presets" data-presets-bar role="group" aria-label="Matrix presets"></div>
          <button type="button" class="ip-chip" data-toggle-eigdirs aria-pressed="false">Show the eigenvector directions</button>
        </div>
      </div>

      <div class="ip-main-grid">
        <div class="ip-plane-wrap">
          <svg class="ip-svg" viewBox="0 0 360 360" role="group" aria-label="Unit circle with rotatable unit vector x and matrix product Ax"></svg>
          <div class="nb-legend" aria-hidden="true">
            <span class="nb-legend-item"><span class="nb-swatch nb-swatch-l2"></span>x (‖x‖₂ = 1)</span>
            <span class="nb-legend-item"><span class="nb-swatch lm-swatch-ax"></span>Ax</span>
            <span class="nb-legend-item" data-eig-legend hidden><span class="nb-swatch ed-swatch-eig"></span>eigenvector lines</span>
          </div>
          <p class="ip-hint">Turn unit vector x around the circle (drag, touch, or arrow keys; Shift for 1° steps).</p>
        </div>

        <div class="ip-readouts" aria-live="polite">
          <div class="ip-stat-row">
            <div class="ip-stat-card">
              <span class="ip-stat-label">Matrix A</span>
              <div class="ip-stat-math" data-k-mat></div>
            </div>
            <div class="ip-stat-card">
              <span class="ip-stat-label">Unit vector x and Ax</span>
              <div class="ip-stat-math" data-k-vecs></div>
            </div>
          </div>
          <div class="ip-stat-card ip-stat-primary" data-status-card>
            <span class="ip-stat-label" data-status-label>Angle between x and A x</span>
            <div class="ip-stat-math" data-k-status></div>
          </div>
        </div>
      </div>
    </div>
  `;

  const presetsBar = container.querySelector('[data-presets-bar]');
  presets.forEach((p, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `ip-chip${idx === 0 ? ' is-active' : ''}`;
    btn.dataset.preset = p.id;
    btn.setAttribute('aria-pressed', idx === 0 ? 'true' : 'false');
    btn.textContent = p.label;
    presetsBar.appendChild(btn);
  });

  const btnToggleDirs = container.querySelector('[data-toggle-eigdirs]');
  const elEigLegend = container.querySelector('[data-eig-legend]');
  const svg = container.querySelector('.ip-svg');
  const elMat = container.querySelector('[data-k-mat]');
  const elVecs = container.querySelector('[data-k-vecs]');
  const elStatusCard = container.querySelector('[data-status-card]');
  const elStatusLabel = container.querySelector('[data-status-label]');
  const elStatusMath = container.querySelector('[data-k-status]');

  const SIZE = 360;
  const PAD = 18;
  const CENTER = SIZE / 2;
  const DOMAIN_LIM = 4.5;
  const SCALE = (CENTER - PAD) / DOMAIN_LIM; // 36 px per unit

  const toPx = ([vx, vy]) => [CENTER + vx * SCALE, CENTER - vy * SCALE];
  const wrapDeg = (deg) => {
    let d = deg;
    while (d <= -180) d += 360;
    while (d > 180) d -= 360;
    return Number(d.toFixed(2));
  };

  const defs = svgEl('defs');
  const clip = svgEl('clipPath', { id: `ed-clip-${uid}` });
  clip.appendChild(svgEl('rect', { x: PAD, y: PAD, width: SIZE - 2 * PAD, height: SIZE - 2 * PAD }));
  defs.appendChild(clip);

  const makeMarker = (id, cls) => {
    const m = svgEl('marker', {
      id,
      viewBox: '0 0 10 10',
      refX: '8',
      refY: '5',
      markerWidth: '5.6',
      markerHeight: '5.6',
      orient: 'auto-start-reverse',
    });
    m.appendChild(svgEl('path', { d: 'M 0 1.2 L 10 5 L 0 8.8 z', class: cls }));
    return m;
  };
  defs.append(
    makeMarker(`ed-arr-x-${uid}`, 'lm-arrow-a1'),
    makeMarker(`ed-arr-ax-${uid}`, 'lm-arrow-ax'),
    makeMarker(`ed-arr-lit-${uid}`, 'ed-arrow-lit')
  );
  svg.appendChild(defs);

  const bgRect = svgEl('rect', { x: PAD, y: PAD, width: SIZE - 2 * PAD, height: SIZE - 2 * PAD, class: 'cs-plot-bg' });
  const baseAxesG = svgEl('g', { class: 'ip-grid' });
  const staticBoxes = [];
  [-4, -2, 2, 4].forEach((tk) => {
    const [gx] = toPx([tk, 0]);
    const [, gy] = toPx([0, tk]);
    baseAxesG.appendChild(svgEl('line', { x1: gx, y1: PAD, x2: gx, y2: SIZE - PAD, class: 'ip-gridline' }));
    baseAxesG.appendChild(svgEl('line', { x1: PAD, y1: gy, x2: SIZE - PAD, y2: gy, class: 'ip-gridline' }));

    const tx = svgEl('text', { x: gx, y: CENTER + 13, 'text-anchor': 'middle', class: 'ip-tick' });
    tx.textContent = String(tk);
    baseAxesG.appendChild(tx);
    staticBoxes.push({ left: gx - 9, right: gx + 9, top: CENTER + 3, bottom: CENTER + 15 });

    const ty = svgEl('text', { x: CENTER - 6, y: gy + 3.5, 'text-anchor': 'end', class: 'ip-tick' });
    ty.textContent = String(tk);
    baseAxesG.appendChild(ty);
    staticBoxes.push({ left: CENTER - 22, right: CENTER - 5, top: gy - 6, bottom: gy + 5 });
  });
  baseAxesG.appendChild(svgEl('line', { x1: PAD, y1: CENTER, x2: SIZE - PAD, y2: CENTER, class: 'ip-axis' }));
  baseAxesG.appendChild(svgEl('line', { x1: CENTER, y1: PAD, x2: CENTER, y2: SIZE - PAD, class: 'ip-axis' }));

  const ax1Title = svgEl('text', { x: SIZE - PAD - 3, y: CENTER - 6, 'text-anchor': 'end', class: 'ip-axis-label' });
  ax1Title.textContent = 'x₁';
  staticBoxes.push({ left: SIZE - PAD - 18, right: SIZE - PAD - 2, top: CENTER - 16, bottom: CENTER - 4 });
  const ax2Title = svgEl('text', { x: CENTER + 6, y: PAD + 11, 'text-anchor': 'start', class: 'ip-axis-label' });
  ax2Title.textContent = 'x₂';
  staticBoxes.push({ left: CENTER + 5, right: CENTER + 20, top: PAD + 1, bottom: PAD + 13 });
  baseAxesG.append(ax1Title, ax2Title);

  const sceneG = svgEl('g', { 'clip-path': `url(#ed-clip-${uid})` });
  const imageEllipse = svgEl('polygon', { class: 'ed-image-ellipse' });
  const unitCircle = svgEl('circle', { cx: CENTER, cy: CENTER, r: SCALE.toFixed(1), class: 'ed-unit-circle' });
  const eigLine1 = svgEl('line', { class: 'ed-eig-line', style: 'display:none' });
  const eigLine2 = svgEl('line', { class: 'ed-eig-line', style: 'display:none' });
  const angleArc = svgEl('path', { class: 'ip-angle-arc', style: 'display:none' });
  const glowAx = svgEl('line', { class: 'ed-vec-glow', style: 'display:none' });
  const glowX = svgEl('line', { class: 'ed-vec-glow', style: 'display:none' });
  const axLine = svgEl('line', { class: 'ed-vec-ax', 'marker-end': `url(#ed-arr-ax-${uid})` });
  const xLine = svgEl('line', { class: 'ed-vec-x', 'marker-end': `url(#ed-arr-x-${uid})` });
  sceneG.append(imageEllipse, unitCircle, eigLine1, eigLine2, angleArc, glowAx, glowX, axLine, xLine);

  const labelsG = svgEl('g');
  const lblEig1 = svgEl('text', { class: 'lm-svg-label lm-lbl-a2', style: 'display:none' });
  const lblEig2 = svgEl('text', { class: 'lm-svg-label lm-lbl-a2', style: 'display:none' });
  const lblX = svgEl('text', { class: 'lm-svg-label lm-lbl-a1' });
  const lblAx = svgEl('text', { class: 'lm-svg-label lm-lbl-ax' });
  labelsG.append(lblEig1, lblEig2, lblX, lblAx);

  const handleX = svgEl('g', {
    class: 'ip-handle ip-handle-x ed-handle-x',
    tabindex: '0',
    role: 'slider',
    'aria-label': 'Unit vector x on the unit circle. Drag or press arrow keys to turn',
    'aria-valuemin': '-180',
    'aria-valuemax': '180',
  });
  handleX.appendChild(svgEl('circle', { r: '18', class: 'ip-handle-hit' }));
  handleX.appendChild(svgEl('circle', { r: '6.2', class: 'ip-handle-dot' }));

  svg.append(bgRect, baseAxesG, sceneG, labelsG, handleX);

  function updatePresetButtons(presetId) {
    state.preset = presetId;
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = btn.dataset.preset === presetId;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function updateImageCurve() {
    const pts = [];
    for (let k = 0; k < 72; k += 1) {
      const rad = (k / 72) * 2 * Math.PI;
      const ux = Math.cos(rad);
      const uy = Math.sin(rad);
      const [px, py] = toPx(applyMatrix(state.A, [ux, uy]));
      pts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
    }
    imageEllipse.setAttribute('points', pts.join(' '));
  }

  function draw() {
    const { A, thetaDeg, showEigDirs } = state;
    const rad = (thetaDeg * Math.PI) / 180;
    const x = [Math.cos(rad), Math.sin(rad)];
    const ax = applyMatrix(A, x);
    const aligned = isEigenDirection(A, x, 1);
    const ang = angleBetween(x, ax);
    const lam = rayleigh(A, x);
    const { values, vectors } = symEig2(A);

    const [ox, oy] = toPx([0, 0]);
    const [pXx, pXy] = toPx(x);
    const [pAXx, pAXy] = toPx(ax);

    xLine.setAttribute('x1', ox.toFixed(1));
    xLine.setAttribute('y1', oy.toFixed(1));
    xLine.setAttribute('x2', pXx.toFixed(1));
    xLine.setAttribute('y2', pXy.toFixed(1));

    const axPxLen = Math.hypot(pAXx - ox, pAXy - oy);
    axLine.setAttribute('x1', ox.toFixed(1));
    axLine.setAttribute('y1', oy.toFixed(1));
    axLine.setAttribute('x2', pAXx.toFixed(1));
    axLine.setAttribute('y2', pAXy.toFixed(1));
    axLine.style.display = axPxLen >= 2 ? '' : 'none';

    xLine.classList.toggle('is-lit', aligned);
    axLine.classList.toggle('is-lit', aligned);
    handleX.classList.toggle('is-lit', aligned);
    xLine.setAttribute('marker-end', `url(#${aligned ? `ed-arr-lit-${uid}` : `ed-arr-x-${uid}`})`);
    axLine.setAttribute('marker-end', `url(#${aligned ? `ed-arr-lit-${uid}` : `ed-arr-ax-${uid}`})`);

    if (aligned) {
      glowX.setAttribute('x1', ox.toFixed(1));
      glowX.setAttribute('y1', oy.toFixed(1));
      glowX.setAttribute('x2', pXx.toFixed(1));
      glowX.setAttribute('y2', pXy.toFixed(1));
      glowX.style.display = '';
      if (axPxLen >= 2) {
        glowAx.setAttribute('x1', ox.toFixed(1));
        glowAx.setAttribute('y1', oy.toFixed(1));
        glowAx.setAttribute('x2', pAXx.toFixed(1));
        glowAx.setAttribute('y2', pAXy.toFixed(1));
        glowAx.style.display = '';
      } else {
        glowAx.style.display = 'none';
      }
      angleArc.style.display = 'none';
    } else {
      glowX.style.display = 'none';
      glowAx.style.display = 'none';
      if (axPxLen > 8 && ang > 1 && ang < 179) {
        const rArc = 21;
        const a1 = Math.atan2(-x[1], x[0]);
        const a2 = Math.atan2(-ax[1], ax[0]);
        let diff = a2 - a1;
        while (diff <= -Math.PI) diff += 2 * Math.PI;
        while (diff > Math.PI) diff -= 2 * Math.PI;
        const sx = ox + rArc * Math.cos(a1);
        const sy = oy + rArc * Math.sin(a1);
        const ex = ox + rArc * Math.cos(a1 + diff);
        const ey = oy + rArc * Math.sin(a1 + diff);
        const sweep = diff >= 0 ? 1 : 0;
        angleArc.setAttribute('d', `M ${sx.toFixed(1)} ${sy.toFixed(1)} A ${rArc} ${rArc} 0 0 ${sweep} ${ex.toFixed(1)} ${ey.toFixed(1)}`);
        angleArc.style.display = '';
      } else {
        angleArc.style.display = 'none';
      }
    }

    const bounds = { minX: PAD + 5, maxX: SIZE - PAD - 5, minY: PAD + 5, maxY: SIZE - PAD - 5 };
    const fixedBoxes = staticBoxes.map((b) => ({ ...b }));
    const segments = [
      [PAD, CENTER, SIZE - PAD, CENTER],
      [CENTER, PAD, CENTER, SIZE - PAD],
      [ox, oy, pXx, pXy],
      [ox, oy, pAXx, pAXy],
    ];
    const dots = [
      { x: ox, y: oy, r: 5 },
      { x: pXx, y: pXy, r: 9 },
      { x: pAXx, y: pAXy, r: 8 },
    ];

    if (showEigDirs) {
      const EXT = 5.4;
      const [e1a, e1b] = [toPx([-EXT * vectors[0][0], -EXT * vectors[0][1]]), toPx([EXT * vectors[0][0], EXT * vectors[0][1]])];
      const [e2a, e2b] = [toPx([-EXT * vectors[1][0], -EXT * vectors[1][1]]), toPx([EXT * vectors[1][0], EXT * vectors[1][1]])];
      eigLine1.setAttribute('x1', e1a[0].toFixed(1));
      eigLine1.setAttribute('y1', e1a[1].toFixed(1));
      eigLine1.setAttribute('x2', e1b[0].toFixed(1));
      eigLine1.setAttribute('y2', e1b[1].toFixed(1));
      eigLine1.style.display = '';

      eigLine2.setAttribute('x1', e2a[0].toFixed(1));
      eigLine2.setAttribute('y1', e2a[1].toFixed(1));
      eigLine2.setAttribute('x2', e2b[0].toFixed(1));
      eigLine2.setAttribute('y2', e2b[1].toFixed(1));
      eigLine2.style.display = '';

      segments.push([e1a[0], e1a[1], e1b[0], e1b[1]], [e2a[0], e2a[1], e2b[0], e2b[1]]);

      const anchor1 = toPx([-3.3 * vectors[0][0], -3.3 * vectors[0][1]]);
      const anchor2 = toPx([-3.3 * vectors[1][0], -3.3 * vectors[1][1]]);
      placeSmartMapLabel(lblEig1, anchor1[0], anchor1[1], `λ₁ = ${fmt(values[0])}`, fixedBoxes, segments, dots, bounds);
      placeSmartMapLabel(lblEig2, anchor2[0], anchor2[1], `λ₂ = ${fmt(values[1])}`, fixedBoxes, segments, dots, bounds);
    } else {
      eigLine1.style.display = 'none';
      eigLine2.style.display = 'none';
      lblEig1.style.display = 'none';
      lblEig2.style.display = 'none';
    }

    const sameAxX = Math.hypot(pAXx - pXx, pAXy - pXy) < 9;
    lblAx.classList.toggle('lm-lbl-a2', aligned);
    lblAx.classList.toggle('lm-lbl-ax', !aligned);
    lblX.classList.toggle('lm-lbl-a2', aligned);
    lblX.classList.toggle('lm-lbl-a1', !aligned);

    if (sameAxX) {
      placeSmartMapLabel(lblAx, pAXx, pAXy, 'Ax = x', fixedBoxes, segments, dots, bounds);
      lblX.style.display = 'none';
    } else {
      placeSmartMapLabel(lblAx, pAXx, pAXy, 'Ax', fixedBoxes, segments, dots, bounds);
      placeSmartMapLabel(lblX, pXx, pXy, 'x', fixedBoxes, segments, dots, bounds);
    }

    handleX.setAttribute('transform', `translate(${pXx.toFixed(1)}, ${pXy.toFixed(1)})`);
    handleX.setAttribute('aria-valuenow', String(Math.round(thetaDeg)));
    handleX.setAttribute(
      'aria-valuetext',
      aligned
        ? `angle ${fmt(thetaDeg, 1)}°, eigenvector direction with A x = ${fmt(lam)} x`
        : `angle ${fmt(thetaDeg, 1)}°, angle between x and A x is ${fmt(ang, 1)}°`
    );

    renderTex(
      elMat,
      `\\mathbf{A} = \\begin{bmatrix} ${fmt(A[0][0])} & ${fmt(A[0][1])} \\\\ ${fmt(A[1][0])} & ${fmt(A[1][1])} \\end{bmatrix}`,
      false,
      `A = [[${fmt(A[0][0])}, ${fmt(A[0][1])}], [${fmt(A[1][0])}, ${fmt(A[1][1])}]]`
    );
    renderTex(
      elVecs,
      `\\mathbf{x} = \\begin{bmatrix} ${fmt(x[0])} \\\\ ${fmt(x[1])} \\end{bmatrix}, \\; \\mathbf{A}\\mathbf{x} = \\begin{bmatrix} ${fmt(ax[0])} \\\\ ${fmt(ax[1])} \\end{bmatrix}`,
      false,
      `x = [${fmt(x[0])}, ${fmt(x[1])}], Ax = [${fmt(ax[0])}, ${fmt(ax[1])}]`
    );

    elStatusCard.classList.toggle('is-eigen-match', aligned);
    if (aligned) {
      elStatusLabel.textContent = 'Direction unchanged: A x = λ x';
      renderTex(
        elStatusMath,
        `\\mathbf{A}\\mathbf{x} = \\lambda\\mathbf{x}, \\quad \\lambda = \\frac{\\mathbf{x}^\\top\\mathbf{A}\\mathbf{x}}{\\mathbf{x}^\\top\\mathbf{x}} = ${fmt(lam)}`,
        false,
        `A x = λ x, λ = ${fmt(lam)}`
      );
    } else {
      elStatusLabel.textContent = 'Angle between x and A x';
      renderTex(
        elStatusMath,
        `\\theta = ${fmt(ang, 1)}^\\circ`,
        false,
        `angle = ${fmt(ang, 1)}°`
      );
    }
  }

  function pointerToAngle(clientX, clientY, fine = false) {
    const rect = svg.getBoundingClientRect();
    const sx = ((clientX - rect.left) / rect.width) * SIZE;
    const sy = ((clientY - rect.top) / rect.height) * SIZE;
    const rawX = (sx - CENTER) / SCALE;
    const rawY = (CENTER - sy) / SCALE;
    if (Math.hypot(rawX, rawY) < 0.04) return state.thetaDeg;
    const rawDeg = (Math.atan2(rawY, rawX) * 180) / Math.PI;
    const q = fine ? 0.1 : 0.5;
    return wrapDeg(Math.round(rawDeg / q) * q);
  }

  let turning = false;
  svg.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    turning = true;
    if (svg.setPointerCapture) svg.setPointerCapture(e.pointerId);
    handleX.focus();
    state.thetaDeg = pointerToAngle(e.clientX, e.clientY, e.shiftKey);
    draw();
  });
  svg.addEventListener('pointermove', (e) => {
    if (!turning) return;
    state.thetaDeg = pointerToAngle(e.clientX, e.clientY, e.shiftKey);
    draw();
  });
  const endTurn = (e) => {
    if (!turning) return;
    turning = false;
    if (svg.hasPointerCapture && svg.hasPointerCapture(e.pointerId)) {
      svg.releasePointerCapture(e.pointerId);
    }
  };
  svg.addEventListener('pointerup', endTurn);
  svg.addEventListener('pointercancel', endTurn);

  handleX.addEventListener('keydown', (e) => {
    const step = e.shiftKey ? 1 : 5;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
      e.preventDefault();
      state.thetaDeg = wrapDeg(state.thetaDeg + step);
      draw();
    } else if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
      e.preventDefault();
      state.thetaDeg = wrapDeg(state.thetaDeg - step);
      draw();
    }
  });

  function applyPreset(presetId) {
    const found = presets.find((p) => p.id === presetId) || presets[0];
    state.A = found.A.map((row) => [...row]);
    updatePresetButtons(found.id);
    updateImageCurve();
    draw();
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });

  btnToggleDirs.addEventListener('click', () => {
    state.showEigDirs = !state.showEigDirs;
    btnToggleDirs.classList.toggle('is-active', state.showEigDirs);
    btnToggleDirs.setAttribute('aria-pressed', state.showEigDirs ? 'true' : 'false');
    elEigLegend.hidden = !state.showEigDirs;
    draw();
  });

  container._applyPreset = applyPreset;
  updateImageCurve();
  draw();
  katexRefreshCallbacks.push(draw);
}

/* ==========================================================================
 * 1h. Chapter 5 Widgets ([data-widget="svd-image"] & [data-widget="power-method"])
 * ========================================================================== */
const SUB_DIGITS = {
  '0': '₀',
  '1': '₁',
  '2': '₂',
  '3': '₃',
  '4': '₄',
  '5': '₅',
  '6': '₆',
  '7': '₇',
  '8': '₈',
  '9': '₉',
  '-': '₋',
};

function toSubscript(value) {
  return String(value)
    .split('')
    .map((ch) => SUB_DIGITS[ch] || ch)
    .join('');
}

function fmtCommaTex(n) {
  return Number(n).toLocaleString('en-US').replace(/,/g, '{,}');
}

function initSvdImageWidget(container) {
  const uid = Math.random().toString(36).slice(2, 7);
  const presetRanks = [1, 5, 10, 20];
  const state = {
    k: 5,
    n: 64,
    rec: null,
    fullGrid: null,
    vmin: 0,
    vmax: 1,
  };

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">Interactive figure · Section 5.1.4</span>
          <h3 class="ip-title">Rank-k truncation of an image</h3>
        </div>
        <div class="ip-presets" role="group" aria-label="Rank presets">
          ${presetRanks
            .map(
              (rk) =>
                `<button type="button" class="ip-chip${rk === 5 ? ' is-active' : ''}" data-preset="${rk}" aria-pressed="${rk === 5 ? 'true' : 'false'}">Rank ${rk}</button>`
            )
            .join('')}
        </div>
      </div>

      <div class="ip-main-grid">
        <div class="svd-img-pair">
          <div class="svd-img-card">
            <span class="svd-img-caption" data-svd-cap-k>Rank k = 5</span>
            <canvas class="svd-canvas" width="64" height="64" data-canvas-approx role="img" aria-label="Rank 5 approximation of the 64 by 64 test image"></canvas>
          </div>
          <div class="svd-img-card">
            <span class="svd-img-caption">Full image (k = 64)</span>
            <canvas class="svd-canvas" width="64" height="64" data-canvas-full role="img" aria-label="Full 64 by 64 test image at rank 64"></canvas>
          </div>
        </div>
        <p class="ip-hint">Slide k from 1 to 64 or choose a preset; both panels share one grayscale scale.</p>

        <div class="lc-controls" role="group" aria-label="Rank k control">
          <div class="lc-slider-row">
            <label class="lc-slider-label" for="svd-k-${uid}">k</label>
            <button type="button" class="lc-step-btn" data-k-delta="-1" aria-label="Decrease rank k">-</button>
            <input id="svd-k-${uid}" class="lc-range" type="range" min="1" max="64" step="1" value="5" aria-label="Rank k from 1 to 64" />
            <button type="button" class="lc-step-btn" data-k-delta="1" aria-label="Increase rank k">+</button>
            <output class="lc-slider-val" data-k-out>5</output>
          </div>
        </div>

        <div class="ip-readouts" aria-live="polite">
          <div class="ip-stat-row">
            <div class="ip-stat-card">
              <span class="ip-stat-label">Rank</span>
              <div class="ip-stat-math" data-k-rank></div>
            </div>
            <div class="ip-stat-card">
              <span class="ip-stat-label">Relative error</span>
              <div class="ip-stat-math" data-k-err></div>
            </div>
          </div>
          <div class="ip-stat-card ip-stat-primary">
            <span class="ip-stat-label">Numbers stored vs. n² = 4,096</span>
            <div class="ip-stat-math" data-k-stored></div>
          </div>
        </div>
      </div>
    </div>
  `;

  const rangeK = container.querySelector(`#svd-k-${uid}`);
  const outK = container.querySelector('[data-k-out]');
  const elCapK = container.querySelector('[data-svd-cap-k]');
  const canvasApprox = container.querySelector('[data-canvas-approx]');
  const canvasFull = container.querySelector('[data-canvas-full]');
  const elRank = container.querySelector('[data-k-rank]');
  const elErr = container.querySelector('[data-k-err]');
  const elStored = container.querySelector('[data-k-stored]');

  function paintGrid(canvas, grid, vmin, vmax) {
    if (!canvas || !grid || typeof canvas.getContext !== 'function') return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const rows = grid.length;
    const cols = rows > 0 ? grid[0].length : 0;
    if (rows === 0 || cols === 0) return;
    if (canvas.width !== cols) canvas.width = cols;
    if (canvas.height !== rows) canvas.height = rows;
    const imgData = ctx.createImageData(cols, rows);
    const data = imgData.data;
    const span = vmax - vmin > 1e-12 ? vmax - vmin : 1;
    let p = 0;
    for (let i = 0; i < rows; i += 1) {
      const row = grid[i];
      for (let j = 0; j < cols; j += 1) {
        const gray = Math.max(0, Math.min(255, Math.round(((row[j] - vmin) / span) * 255)));
        data[p] = gray;
        data[p + 1] = gray;
        data[p + 2] = gray;
        data[p + 3] = 255;
        p += 4;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }

  function updatePresetButtons(kVal) {
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = Number(btn.dataset.preset) === kVal;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function draw() {
    const { k, n, rec, fullGrid, vmin, vmax } = state;
    rangeK.value = String(k);
    outK.textContent = String(k);
    elCapK.textContent = `Rank k = ${k}`;
    canvasApprox.setAttribute('aria-label', `Rank ${k} approximation of the ${n} by ${n} test image`);

    const stored = storedNumbers(n, k);
    const totalNums = n * n;

    renderTex(
      elRank,
      `k = ${k} \\;\\text{(of } ${n}\\text{)}`,
      false,
      `k = ${k} (of ${n})`
    );
    renderTex(
      elStored,
      `k(2n + 1) = ${fmtCommaTex(stored)} \\;\\text{vs.}\\; n^2 = ${fmtCommaTex(totalNums)}`,
      false,
      `k(2n + 1) = ${stored.toLocaleString('en-US')} vs. n² = ${totalNums.toLocaleString('en-US')}`
    );

    if (rec && Array.isArray(rec.U) && Array.isArray(rec.s) && Array.isArray(rec.Vt)) {
      const errVal =
        Array.isArray(rec.err) && typeof rec.err[k] === 'number'
          ? rec.err[k]
          : relativeError(rec.s, k);

      let errTex;
      let errFallback;
      if (errVal === 0) {
        errTex = '0 \\;(0\\%)';
        errFallback = '0 (0%)';
      } else if (errVal >= 1e-3) {
        const pct = errVal * 100 >= 1 ? (errVal * 100).toFixed(1) : (errVal * 100).toFixed(2);
        errTex = `${errVal.toFixed(4)} \\;(${pct}\\%)`;
        errFallback = `${errVal.toFixed(4)} (${pct}%)`;
      } else {
        errTex = `${fmtSciTex(errVal, 2)}`;
        errFallback = fmtPlain(errVal, 2);
      }
      renderTex(elErr, errTex, false, errFallback);

      const grid = k >= n && fullGrid ? fullGrid : reconstruct(rec.U, rec.s, rec.Vt, k);
      paintGrid(canvasApprox, grid, vmin, vmax);
    } else {
      elErr.textContent = '…';
    }
  }

  function setRank(nextK) {
    const clamped = Math.max(1, Math.min(state.n, Math.round(nextK)));
    state.k = clamped;
    updatePresetButtons(clamped);
    draw();
  }

  rangeK.addEventListener('input', () => setRank(Number(rangeK.value)));
  container.querySelectorAll('[data-k-delta]').forEach((btn) => {
    btn.addEventListener('click', () => setRank(state.k + Number(btn.dataset.kDelta)));
  });
  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => setRank(Number(btn.dataset.preset)));
  });
  container._applyPreset = (val) => setRank(Number(val));

  draw();
  katexRefreshCallbacks.push(draw);

  fetchJsonAsset('./low_rank_image.json').then((rec) => {
    if (!rec || !Array.isArray(rec.U) || !Array.isArray(rec.s) || !Array.isArray(rec.Vt)) return;
    const n = Number(rec.n) || rec.s.length || 64;
    const fullGrid = reconstruct(rec.U, rec.s, rec.Vt, n);
    let vmin = Infinity;
    let vmax = -Infinity;
    for (let i = 0; i < fullGrid.length; i += 1) {
      const row = fullGrid[i];
      for (let j = 0; j < row.length; j += 1) {
        if (row[j] < vmin) vmin = row[j];
        if (row[j] > vmax) vmax = row[j];
      }
    }
    state.n = n;
    state.rec = rec;
    state.fullGrid = fullGrid;
    state.vmin = Number.isFinite(vmin) ? vmin : 0;
    state.vmax = Number.isFinite(vmax) ? vmax : 1;
    rangeK.max = String(n);
    paintGrid(canvasFull, fullGrid, state.vmin, state.vmax);
    draw();
  });
}

function initPowerMethodWidget(container) {
  const uid = Math.random().toString(36).slice(2, 7);
  const MAX_T = 30;
  const presets = [
    {
      id: 'ex-5-13',
      label: 'Example 5.13',
      matSym: 'A',
      M: [
        [3, 1],
        [1, 3],
      ],
      x0: [1, 0],
      q1: [Math.SQRT1_2, Math.SQRT1_2],
    },
    {
      id: 'ex-5-15-b',
      label: 'Example 5.15, B',
      matSym: 'B',
      M: [
        [4, 0],
        [0, 3.8],
      ],
      x0: [Math.SQRT1_2, Math.SQRT1_2],
      q1: [1, 0],
    },
  ];

  const state = {
    preset: presets[0],
    iterates: powerIterates(presets[0].M, presets[0].x0, MAX_T),
    t: 0,
    timer: null,
  };

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">Interactive figure · Example 5.13</span>
          <h3 class="ip-title">Power method iterates on the unit circle</h3>
        </div>
        <div class="ip-presets" role="group" aria-label="Power method presets">
          ${presets
            .map(
              (p, idx) =>
                `<button type="button" class="ip-chip${idx === 0 ? ' is-active' : ''}" data-preset="${p.id}" aria-pressed="${idx === 0 ? 'true' : 'false'}">${p.label}</button>`
            )
            .join('')}
        </div>
      </div>

      <div class="ip-main-grid">
        <div class="ip-plane-wrap">
          <svg class="ip-svg" viewBox="0 0 360 360" tabindex="0" role="group" aria-label="Unit circle with dominant eigenvector line q1 and power method iterates x_t. Press Left or Right arrow keys to step"></svg>
          <div class="nb-legend" aria-hidden="true">
            <span class="nb-legend-item"><span class="nb-swatch pm-swatch-circle"></span>unit circle</span>
            <span class="nb-legend-item"><span class="nb-swatch pm-swatch-q1"></span>line of q₁</span>
            <span class="nb-legend-item"><span class="nb-swatch pm-swatch-xt"></span>iterates</span>
          </div>
          <p class="ip-hint">Use the playback buttons, slider t, or Left and Right arrow keys.</p>
        </div>

        <div class="ip-controls" role="group" aria-label="Power method playback controls">
          <button type="button" class="ip-btn ip-btn-primary" data-act="play" aria-label="Play power method steps">Play</button>
          <button type="button" class="ip-btn" data-act="pause" aria-label="Pause power method steps" disabled>Pause</button>
          <button type="button" class="ip-btn" data-act="back" aria-label="Step back" disabled>Step back</button>
          <button type="button" class="ip-btn" data-act="forward" aria-label="Step forward">Step forward</button>
          <button type="button" class="ip-btn" data-act="reset" aria-label="Reset to t = 0">Reset</button>
        </div>

        <div class="lc-controls" role="group" aria-label="Iteration step t">
          <div class="lc-slider-row">
            <label class="lc-slider-label" for="pm-t-${uid}">t</label>
            <button type="button" class="lc-step-btn" data-t-delta="-1" aria-label="Decrease step t">-</button>
            <input id="pm-t-${uid}" class="lc-range" type="range" min="0" max="${MAX_T}" step="1" value="0" aria-label="Step t from 0 to ${MAX_T}" />
            <button type="button" class="lc-step-btn" data-t-delta="1" aria-label="Increase step t">+</button>
            <output class="lc-slider-val" data-t-out>0</output>
          </div>
        </div>

        <div class="ip-readouts" aria-live="polite">
          <div class="ip-stat-row">
            <div class="ip-stat-card">
              <span class="ip-stat-label">Step</span>
              <div class="ip-stat-math" data-k-step></div>
            </div>
            <div class="ip-stat-card">
              <span class="ip-stat-label">Angle to line of q₁</span>
              <div class="ip-stat-math" data-k-ang></div>
            </div>
          </div>
          <div class="ip-stat-card ip-stat-primary">
            <span class="ip-stat-label">Current iterate</span>
            <div class="ip-stat-math" data-k-xt></div>
          </div>
          <div class="ip-stat-card">
            <span class="ip-stat-label">Rayleigh quotient (eigenvalue estimate)</span>
            <div class="ip-stat-math" data-k-rq></div>
          </div>
        </div>
      </div>
    </div>
  `;

  const svg = container.querySelector('svg');
  const btnPlay = container.querySelector('[data-act="play"]');
  const btnPause = container.querySelector('[data-act="pause"]');
  const btnBack = container.querySelector('[data-act="back"]');
  const btnForward = container.querySelector('[data-act="forward"]');
  const btnReset = container.querySelector('[data-act="reset"]');
  const rangeT = container.querySelector(`#pm-t-${uid}`);
  const outT = container.querySelector('[data-t-out]');
  const elStep = container.querySelector('[data-k-step]');
  const elAng = container.querySelector('[data-k-ang]');
  const elXt = container.querySelector('[data-k-xt]');
  const elRq = container.querySelector('[data-k-rq]');

  const SIZE = 360;
  const PAD = 20;
  const CENTER = SIZE / 2;
  const SCALE = 115;

  const toPx = ([vx, vy]) => [CENTER + vx * SCALE, CENTER - vy * SCALE];

  const defs = svgEl('defs');
  const clip = svgEl('clipPath', { id: `pm-clip-${uid}` });
  clip.appendChild(svgEl('rect', { x: PAD, y: PAD, width: SIZE - 2 * PAD, height: SIZE - 2 * PAD }));
  defs.appendChild(clip);

  const arrMarker = svgEl('marker', {
    id: `pm-arr-xt-${uid}`,
    viewBox: '0 0 10 10',
    refX: '8',
    refY: '5',
    markerWidth: '5.6',
    markerHeight: '5.6',
    orient: 'auto-start-reverse',
  });
  arrMarker.appendChild(svgEl('path', { d: 'M 0 1.2 L 10 5 L 0 8.8 z', class: 'lm-arrow-ax' }));
  defs.appendChild(arrMarker);
  svg.appendChild(defs);

  const bgRect = svgEl('rect', { x: PAD, y: PAD, width: SIZE - 2 * PAD, height: SIZE - 2 * PAD, class: 'cs-plot-bg' });
  const baseAxesG = svgEl('g', { class: 'ip-grid' });
  const staticBoxes = [];

  [-1, 1].forEach((tk) => {
    const [gx] = toPx([tk, 0]);
    const [, gy] = toPx([0, tk]);
    baseAxesG.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: PAD, x2: gx.toFixed(1), y2: SIZE - PAD, class: 'ip-gridline' }));
    baseAxesG.appendChild(svgEl('line', { x1: PAD, y1: gy.toFixed(1), x2: SIZE - PAD, y2: gy.toFixed(1), class: 'ip-gridline' }));

    const tx = svgEl('text', { x: (gx + (tk < 0 ? -4 : 4)).toFixed(1), y: CENTER + 14, 'text-anchor': tk < 0 ? 'end' : 'start', class: 'ip-tick' });
    tx.textContent = String(tk);
    baseAxesG.appendChild(tx);
    staticBoxes.push({ left: gx - 16, right: gx + 16, top: CENTER + 3, bottom: CENTER + 16 });

    const ty = svgEl('text', { x: CENTER - 7, y: (gy + (tk > 0 ? -4 : 11)).toFixed(1), 'text-anchor': 'end', class: 'ip-tick' });
    ty.textContent = String(tk);
    baseAxesG.appendChild(ty);
    staticBoxes.push({ left: CENTER - 24, right: CENTER - 5, top: gy - 14, bottom: gy + 13 });
  });
  baseAxesG.appendChild(svgEl('line', { x1: PAD, y1: CENTER, x2: SIZE - PAD, y2: CENTER, class: 'ip-axis' }));
  baseAxesG.appendChild(svgEl('line', { x1: CENTER, y1: PAD, x2: CENTER, y2: SIZE - PAD, class: 'ip-axis' }));

  const ax1Title = svgEl('text', { x: SIZE - PAD - 4, y: CENTER - 7, 'text-anchor': 'end', class: 'ip-axis-label' });
  ax1Title.textContent = 'x₁';
  staticBoxes.push({ left: SIZE - PAD - 20, right: SIZE - PAD - 2, top: CENTER - 17, bottom: CENTER - 4 });
  const ax2Title = svgEl('text', { x: CENTER + 7, y: PAD + 12, 'text-anchor': 'start', class: 'ip-axis-label' });
  ax2Title.textContent = 'x₂';
  staticBoxes.push({ left: CENTER + 5, right: CENTER + 22, top: PAD + 1, bottom: PAD + 14 });
  baseAxesG.append(ax1Title, ax2Title);

  const sceneG = svgEl('g', { 'clip-path': `url(#pm-clip-${uid})` });
  const unitCircle = svgEl('circle', { cx: CENTER, cy: CENTER, r: SCALE.toFixed(1), class: 'ed-unit-circle' });
  const q1Line = svgEl('line', { class: 'pm-q1-line' });
  const angleArc = svgEl('path', { class: 'ip-angle-arc', style: 'display:none' });
  const trailPoly = svgEl('polyline', { class: 'pm-trail' });
  const x0Vec = svgEl('line', { class: 'pm-x0-vec', style: 'display:none' });
  const pastDotsG = svgEl('g');
  const xtVec = svgEl('line', { class: 'pm-xt-vec', 'marker-end': `url(#pm-arr-xt-${uid})` });
  const xtDot = svgEl('circle', { r: '4.6', class: 'gd-dot-cur' });
  sceneG.append(unitCircle, q1Line, angleArc, trailPoly, x0Vec, pastDotsG, xtVec, xtDot);

  const labelsG = svgEl('g');
  const lblQ1 = svgEl('text', { class: 'lm-svg-label lm-lbl-a2' });
  const lblX0 = svgEl('text', { class: 'lm-svg-label lm-lbl-a1', style: 'display:none' });
  const lblXt = svgEl('text', { class: 'lm-svg-label lm-lbl-ax' });
  labelsG.append(lblQ1, lblX0, lblXt);

  svg.append(bgRect, baseAxesG, sceneG, labelsG);

  function stopTimer() {
    if (state.timer !== null) {
      window.clearInterval(state.timer);
      state.timer = null;
    }
    btnPlay.disabled = false;
    btnPause.disabled = true;
  }

  function updatePresetButtons(presetId) {
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = btn.dataset.preset === presetId;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function fmt3(v) {
    const clean = Math.abs(v) < 5e-7 ? 0 : v;
    return clean.toFixed(3);
  }

  function fmtAngleTex(ang) {
    if (ang === 0) return { tex: '0^\\circ', plain: '0°' };
    if (ang >= 0.1) return { tex: `${ang.toFixed(1)}^\\circ`, plain: `${ang.toFixed(1)}°` };
    if (ang >= 1e-3) return { tex: `${ang.toFixed(4)}^\\circ`, plain: `${ang.toFixed(4)}°` };
    return { tex: `${fmtSciTex(ang, 2)}{}^\\circ`, plain: `${fmtPlain(ang, 2)}°` };
  }

  function fmtRqVal(v) {
    const clean = Math.abs(v) < 1e-12 ? 0 : v;
    const r4 = Math.round(clean * 10000) / 10000;
    if (Math.abs(clean - Math.round(clean)) < 1e-9) return String(Math.round(clean));
    return Number(r4.toFixed(4)).toString();
  }

  function draw() {
    const { preset, iterates, t } = state;
    const { M, q1, matSym } = preset;
    const x0 = iterates[0];
    const xt = iterates[t];
    const ang = angleToLine(xt, q1);
    const rq = powerRayleigh(M, xt);

    rangeT.value = String(t);
    outT.textContent = String(t);
    btnBack.disabled = t <= 0;
    btnForward.disabled = t >= MAX_T;

    const [ox, oy] = toPx([0, 0]);
    const [pX0x, pX0y] = toPx(x0);
    const [pXtx, pXty] = toPx(xt);

    const EXT = 1.55;
    const [q1a, q1b] = [toPx([-EXT * q1[0], -EXT * q1[1]]), toPx([EXT * q1[0], EXT * q1[1]])];
    q1Line.setAttribute('x1', q1a[0].toFixed(1));
    q1Line.setAttribute('y1', q1a[1].toFixed(1));
    q1Line.setAttribute('x2', q1b[0].toFixed(1));
    q1Line.setAttribute('y2', q1b[1].toFixed(1));

    const trailCoords = [];
    pastDotsG.innerHTML = '';
    for (let k = 0; k <= t; k += 1) {
      const [px, py] = toPx(iterates[k]);
      trailCoords.push(`${px.toFixed(1)},${py.toFixed(1)}`);
      if (k < t) {
        pastDotsG.appendChild(
          svgEl('circle', {
            cx: px.toFixed(1),
            cy: py.toFixed(1),
            r: k === 0 ? '3.8' : '2.8',
            class: 'gd-dot-past',
          })
        );
      }
    }
    trailPoly.setAttribute('points', trailCoords.join(' '));

    if (t > 0) {
      x0Vec.setAttribute('x1', ox.toFixed(1));
      x0Vec.setAttribute('y1', oy.toFixed(1));
      x0Vec.setAttribute('x2', pX0x.toFixed(1));
      x0Vec.setAttribute('y2', pX0y.toFixed(1));
      x0Vec.style.display = '';
    } else {
      x0Vec.style.display = 'none';
    }

    xtVec.setAttribute('x1', ox.toFixed(1));
    xtVec.setAttribute('y1', oy.toFixed(1));
    xtVec.setAttribute('x2', pXtx.toFixed(1));
    xtVec.setAttribute('y2', pXty.toFixed(1));
    xtDot.setAttribute('cx', pXtx.toFixed(1));
    xtDot.setAttribute('cy', pXty.toFixed(1));

    const dotSign = xt[0] * q1[0] + xt[1] * q1[1] >= 0 ? 1 : -1;
    const qRay = [dotSign * q1[0], dotSign * q1[1]];
    if (ang >= 1.5) {
      const rArc = 32;
      const a1 = Math.atan2(-xt[1], xt[0]);
      const a2 = Math.atan2(-qRay[1], qRay[0]);
      let diff = a2 - a1;
      while (diff <= -Math.PI) diff += 2 * Math.PI;
      while (diff > Math.PI) diff -= 2 * Math.PI;
      const sxArc = ox + rArc * Math.cos(a1);
      const syArc = oy + rArc * Math.sin(a1);
      const exArc = ox + rArc * Math.cos(a1 + diff);
      const eyArc = oy + rArc * Math.sin(a1 + diff);
      const sweep = diff >= 0 ? 1 : 0;
      angleArc.setAttribute(
        'd',
        `M ${sxArc.toFixed(1)} ${syArc.toFixed(1)} A ${rArc} ${rArc} 0 0 ${sweep} ${exArc.toFixed(1)} ${eyArc.toFixed(1)}`
      );
      angleArc.style.display = '';
    } else {
      angleArc.style.display = 'none';
    }

    const bounds = { minX: PAD + 5, maxX: SIZE - PAD - 5, minY: PAD + 5, maxY: SIZE - PAD - 5 };
    const fixedBoxes = staticBoxes.map((b) => ({ ...b }));
    const segments = [
      [PAD, CENTER, SIZE - PAD, CENTER],
      [CENTER, PAD, CENTER, SIZE - PAD],
      [q1a[0], q1a[1], q1b[0], q1b[1]],
      [ox, oy, pXtx, pXty],
    ];
    if (t > 0) segments.push([ox, oy, pX0x, pX0y]);
    const dots = [
      { x: ox, y: oy, r: 5 },
      { x: pXtx, y: pXty, r: 8 },
    ];
    if (t > 0) dots.push({ x: pX0x, y: pX0y, r: 6 });

    const q1Anchor = toPx([-0.82 * q1[0], -0.82 * q1[1]]);
    placeSmartMapLabel(lblQ1, q1Anchor[0], q1Anchor[1], 'q₁', fixedBoxes, segments, dots, bounds);

    const xtName = `x${toSubscript(t)}`;
    placeSmartMapLabel(lblXt, pXtx, pXty, xtName, fixedBoxes, segments, dots, bounds);

    if (t > 0 && Math.hypot(pXtx - pX0x, pXty - pX0y) >= 16) {
      placeSmartMapLabel(lblX0, pX0x, pX0y, 'x₀', fixedBoxes, segments, dots, bounds);
    } else {
      lblX0.style.display = 'none';
    }

    const angFmt = fmtAngleTex(ang);
    renderTex(elStep, `t = ${t}`, false, `t = ${t}`);
    renderTex(elAng, angFmt.tex, false, angFmt.plain);
    renderTex(
      elXt,
      `\\mathbf{x}_{${t}} = [${fmt3(xt[0])},\\; ${fmt3(xt[1])}]^\\top`,
      false,
      `x_${t} = [${fmt3(xt[0])}, ${fmt3(xt[1])}]`
    );
    renderTex(
      elRq,
      `\\mathbf{x}_{${t}}^\\top \\mathbf{${matSym}} \\mathbf{x}_{${t}} = ${fmtRqVal(rq)}`,
      false,
      `x_${t}^T ${matSym} x_${t} = ${fmtRqVal(rq)}`
    );
  }

  function setStep(nextT) {
    stopTimer();
    state.t = Math.max(0, Math.min(MAX_T, Math.round(nextT)));
    draw();
  }

  function startPlay() {
    stopTimer();
    if (state.t >= MAX_T) state.t = 0;
    if (prefersReducedMotion()) {
      state.t = MAX_T;
      draw();
      return;
    }
    btnPlay.disabled = true;
    btnPause.disabled = false;
    state.t += 1;
    draw();
    if (state.t >= MAX_T) {
      stopTimer();
      return;
    }
    state.timer = window.setInterval(() => {
      if (state.t < MAX_T) {
        state.t += 1;
        draw();
      }
      if (state.t >= MAX_T) stopTimer();
    }, 360);
  }

  btnPlay.addEventListener('click', startPlay);
  btnPause.addEventListener('click', stopTimer);
  btnForward.addEventListener('click', () => {
    stopTimer();
    if (state.t < MAX_T) state.t += 1;
    draw();
  });
  btnBack.addEventListener('click', () => {
    stopTimer();
    if (state.t > 0) state.t -= 1;
    draw();
  });
  btnReset.addEventListener('click', () => {
    stopTimer();
    state.t = 0;
    draw();
  });

  rangeT.addEventListener('input', () => setStep(Number(rangeT.value)));
  container.querySelectorAll('[data-t-delta]').forEach((btn) => {
    btn.addEventListener('click', () => setStep(state.t + Number(btn.dataset.tDelta)));
  });

  svg.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault();
      if (state.t < MAX_T) setStep(state.t + 1);
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault();
      if (state.t > 0) setStep(state.t - 1);
    } else if (e.key === 'Home') {
      e.preventDefault();
      setStep(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      setStep(MAX_T);
    }
  });

  function applyPreset(presetId) {
    stopTimer();
    const found = presets.find((p) => p.id === presetId) || presets[0];
    state.preset = found;
    state.iterates = powerIterates(found.M, found.x0, MAX_T);
    state.t = 0;
    updatePresetButtons(found.id);
    draw();
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
  container._applyPreset = applyPreset;

  draw();
  katexRefreshCallbacks.push(draw);
}

/* ==========================================================================
 * 1h. Chapter 6 Hessian-Landscape Widget ([data-widget="hessian-landscape"])
 * ========================================================================== */
const HESSIAN_VERDICTS = {
  'strict min': 'Positive definite: a strict local minimum',
  'strict max': 'Negative definite: a strict local maximum',
  saddle: 'Indefinite: a saddle point',
  inconclusive: 'Semidefinite: the test is inconclusive',
};

function initHessianLandscapeWidget(container) {
  const uid = Math.random().toString(36).slice(2, 7);
  const initial = HESSIAN_PRESETS[0];
  const state = {
    l1: initial.l1,
    l2: initial.l2,
    theta: initial.theta,
    preset: initial.id,
  };

  const presetsHtml = HESSIAN_PRESETS.map(
    (p, idx) =>
      `<button type="button" class="ip-chip${idx === 0 ? ' is-active' : ''}" data-preset="${p.id}" aria-pressed="${idx === 0 ? 'true' : 'false'}">${p.label}</button>`
  ).join('\n          ');

  container.innerHTML = `
    <div class="ip-widget" data-ui>
      <div class="ip-header">
        <div>
          <span class="ip-eyebrow">Interactive figure · Example 6.12</span>
          <h3 class="ip-title">Contours and eigenvectors of ½ xᵀ H x</h3>
        </div>
        <div class="ip-presets" role="group" aria-label="Example 6.12 landscape presets">
          ${presetsHtml}
        </div>
      </div>

      <div class="ip-main-grid">
        <div class="ip-plane-wrap">
          <svg class="ip-svg ip-svg-wide" viewBox="0 0 360 352" tabindex="0" role="group" aria-label="Contours of f(x) = 1/2 x^T H x with red eigenvector arrows. Press Left or Right arrow keys to rotate theta"></svg>
          <div class="nb-legend" aria-hidden="true">
            <span class="nb-legend-item"><span class="nb-swatch hl-swatch-pos"></span>f &gt; 0</span>
            <span class="nb-legend-item"><span class="nb-swatch hl-swatch-neg"></span>f &lt; 0</span>
            <span class="nb-legend-item"><span class="nb-swatch hl-swatch-eig"></span>eigenvectors</span>
          </div>
          <p class="ip-hint">Slide λ₁, λ₂ and θ, or choose a preset from Example 6.12.</p>
        </div>

        <div class="lc-controls" role="group" aria-label="Eigenvalues and rotation angle controls">
          <div class="lc-slider-row">
            <label class="lc-slider-label" for="hl-l1-${uid}">λ₁</label>
            <button type="button" class="lc-step-btn" data-hl-param="l1" data-delta="-0.1" aria-label="Decrease lambda 1">-</button>
            <input id="hl-l1-${uid}" class="lc-range" type="range" min="-3" max="3" step="0.1" value="2" aria-label="Eigenvalue lambda 1 from -3 to 3" />
            <button type="button" class="lc-step-btn" data-hl-param="l1" data-delta="0.1" aria-label="Increase lambda 1">+</button>
            <output class="lc-slider-val" data-l1-out>2.0</output>
          </div>
          <div class="lc-slider-row">
            <label class="lc-slider-label" for="hl-l2-${uid}">λ₂</label>
            <button type="button" class="lc-step-btn" data-hl-param="l2" data-delta="-0.1" aria-label="Decrease lambda 2">-</button>
            <input id="hl-l2-${uid}" class="lc-range" type="range" min="-3" max="3" step="0.1" value="2" aria-label="Eigenvalue lambda 2 from -3 to 3" />
            <button type="button" class="lc-step-btn" data-hl-param="l2" data-delta="0.1" aria-label="Increase lambda 2">+</button>
            <output class="lc-slider-val" data-l2-out>2.0</output>
          </div>
          <div class="lc-slider-row">
            <label class="lc-slider-label" for="hl-th-${uid}">θ</label>
            <button type="button" class="lc-step-btn" data-hl-param="theta" data-delta="-5" aria-label="Decrease angle theta">-</button>
            <input id="hl-th-${uid}" class="lc-range" type="range" min="0" max="180" step="1" value="0" aria-label="Rotation angle theta from 0 to 180 degrees" />
            <button type="button" class="lc-step-btn" data-hl-param="theta" data-delta="5" aria-label="Increase angle theta">+</button>
            <output class="lc-slider-val" data-th-out>0°</output>
          </div>
        </div>

        <div class="ip-readouts" aria-live="polite">
          <div class="ip-stat-card ip-stat-primary">
            <span class="ip-stat-label">Eigenvalue test</span>
            <div class="hl-verdict-text" data-hl-verdict></div>
          </div>
          <div class="ip-stat-card">
            <span class="ip-stat-label">Hessian matrix H</span>
            <div class="ip-stat-math" data-k-hess></div>
          </div>
        </div>
      </div>
    </div>
  `;

  const svg = container.querySelector('svg');
  const rangeL1 = container.querySelector(`#hl-l1-${uid}`);
  const rangeL2 = container.querySelector(`#hl-l2-${uid}`);
  const rangeTh = container.querySelector(`#hl-th-${uid}`);
  const outL1 = container.querySelector('[data-l1-out]');
  const outL2 = container.querySelector('[data-l2-out]');
  const outTh = container.querySelector('[data-th-out]');
  const elVerdict = container.querySelector('[data-hl-verdict]');
  const elHess = container.querySelector('[data-k-hess]');

  const PX0 = 40;
  const PX1 = 340;
  const PY0 = 14;
  const PY1 = 314;
  const CX = 190;
  const CY = 164;
  const SCALE = 50; // [-3, 3] on 300 x 300 square

  const toPx = ([vx, vy]) => [CX + vx * SCALE, CY - vy * SCALE];

  const defs = svgEl('defs');
  const clip = svgEl('clipPath', { id: `hl-clip-${uid}` });
  clip.appendChild(svgEl('rect', { x: PX0, y: PY0, width: PX1 - PX0, height: PY1 - PY0 }));
  const arrMarker = svgEl('marker', {
    id: `hl-arr-eig-${uid}`,
    viewBox: '0 0 10 10',
    refX: '8',
    refY: '5',
    markerWidth: '5.6',
    markerHeight: '5.6',
    orient: 'auto-start-reverse',
  });
  arrMarker.appendChild(svgEl('path', { d: 'M 0 1.2 L 10 5 L 0 8.8 z', class: 'lm-arrow-ax' }));
  defs.append(clip, arrMarker);
  svg.appendChild(defs);

  const bgRect = svgEl('rect', { x: PX0, y: PY0, width: PX1 - PX0, height: PY1 - PY0, class: 'cs-plot-bg' });
  const gridG = svgEl('g', { class: 'ip-grid' });

  [-2, -1, 0, 1, 2].forEach((k) => {
    const [gx] = toPx([k, 0]);
    const [, gy] = toPx([0, k]);
    gridG.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: PY0, x2: gx.toFixed(1), y2: PY1, class: k === 0 ? 'ip-axis' : 'ip-gridline' }));
    gridG.appendChild(svgEl('line', { x1: PX0, y1: gy.toFixed(1), x2: PX1, y2: gy.toFixed(1), class: k === 0 ? 'ip-axis' : 'ip-gridline' }));
    if (k % 2 === 0) {
      const tx = svgEl('text', { x: gx.toFixed(1), y: PY1 + 14, 'text-anchor': 'middle', class: 'ip-tick' });
      tx.textContent = String(k);
      gridG.appendChild(tx);
      const ty = svgEl('text', { x: PX0 - 6, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'ip-tick' });
      ty.textContent = String(k);
      gridG.appendChild(ty);
    }
  });
  const xTitle = svgEl('text', { x: CX.toFixed(1), y: 346, 'text-anchor': 'middle', class: 'ip-axis-label' });
  xTitle.textContent = 'x₁';
  const yTitle = svgEl('text', {
    x: 13,
    y: CY.toFixed(1),
    'text-anchor': 'middle',
    transform: `rotate(-90 13 ${CY.toFixed(1)})`,
    class: 'ip-axis-label',
  });
  yTitle.textContent = 'x₂';
  gridG.append(xTitle, yTitle);

  const contoursG = svgEl('g', { 'clip-path': `url(#hl-clip-${uid})` });
  const originDot = svgEl('circle', { cx: CX, cy: CY, r: '4.2', class: 'qc-min-dot' });
  const arrow1 = svgEl('line', { class: 'hl-eig-arrow', 'marker-end': `url(#hl-arr-eig-${uid})` });
  const arrow2 = svgEl('line', { class: 'hl-eig-arrow', 'marker-end': `url(#hl-arr-eig-${uid})` });

  const pill1 = svgEl('rect', { rx: '2.5', class: 'hl-lbl-pill' });
  const lbl1 = svgEl('text', { 'text-anchor': 'middle', class: 'lm-svg-label lm-lbl-ax' });
  lbl1.textContent = 'q₁';
  const pill2 = svgEl('rect', { rx: '2.5', class: 'hl-lbl-pill' });
  const lbl2 = svgEl('text', { 'text-anchor': 'middle', class: 'lm-svg-label lm-lbl-ax' });
  lbl2.textContent = 'q₂';

  svg.append(bgRect, gridG, contoursG, originDot, arrow1, arrow2, pill1, lbl1, pill2, lbl2);

  function updatePresetButtons(presetId) {
    state.preset = presetId;
    container.querySelectorAll('[data-preset]').forEach((btn) => {
      const active = btn.dataset.preset === presetId;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function placeEigPill(pillEl, textEl, qVec) {
    const [lx, ly] = toPx([2.2 * qVec[0], 2.2 * qVec[1]]);
    const w = 22;
    const h = 15;
    textEl.setAttribute('x', lx.toFixed(1));
    textEl.setAttribute('y', (ly + 3.8).toFixed(1));
    pillEl.setAttribute('x', (lx - w / 2).toFixed(1));
    pillEl.setAttribute('y', (ly - h / 2).toFixed(1));
    pillEl.setAttribute('width', String(w));
    pillEl.setAttribute('height', String(h));
  }

  const LEVELS = [0.2, 0.6, 1.2, 2.0, 3.0, 4.4];

  function draw() {
    const { l1, l2, theta } = state;
    outL1.textContent = l1.toFixed(1);
    outL2.textContent = l2.toFixed(1);
    outTh.textContent = `${theta}°`;
    rangeL1.value = l1.toFixed(1);
    rangeL2.value = l2.toFixed(1);
    rangeTh.value = String(theta);

    const [q1, q2] = eigenFrame(theta);
    const fromRotated = (u1, u2) => toPx([u1 * q1[0] + u2 * q2[0], u1 * q1[1] + u2 * q2[1]]);

    contoursG.innerHTML = '';

    if (l1 > 0 && l2 > 0) {
      LEVELS.forEach((c) => {
        const a = Math.sqrt((2 * c) / l1);
        const b = Math.sqrt((2 * c) / l2);
        const pts = [];
        for (let k = 0; k < 84; k += 1) {
          const ang = (2 * Math.PI * k) / 84;
          const [px, py] = fromRotated(a * Math.cos(ang), b * Math.sin(ang));
          pts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
        }
        contoursG.appendChild(svgEl('polygon', { points: pts.join(' '), class: 'hl-contour-pos' }));
      });
      originDot.setAttribute('class', 'qc-min-dot');
      originDot.style.display = '';
    } else if (l1 < 0 && l2 < 0) {
      LEVELS.forEach((c) => {
        const a = Math.sqrt((2 * c) / Math.abs(l1));
        const b = Math.sqrt((2 * c) / Math.abs(l2));
        const pts = [];
        for (let k = 0; k < 84; k += 1) {
          const ang = (2 * Math.PI * k) / 84;
          const [px, py] = fromRotated(a * Math.cos(ang), b * Math.sin(ang));
          pts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
        }
        contoursG.appendChild(svgEl('polygon', { points: pts.join(' '), class: 'hl-contour-neg' }));
      });
      originDot.setAttribute('class', 'hl-max-dot');
      originDot.style.display = '';
    } else if (l1 * l2 < 0) {
      const a1 = Math.sqrt(Math.abs(l1));
      const a2 = Math.sqrt(Math.abs(l2));
      [-1, 1].forEach((sgn) => {
        const span = 4.6;
        const pA = fromRotated(-span * a2, -sgn * span * a1);
        const pB = fromRotated(span * a2, sgn * span * a1);
        contoursG.appendChild(svgEl('line', {
          x1: pA[0].toFixed(1),
          y1: pA[1].toFixed(1),
          x2: pB[0].toFixed(1),
          y2: pB[1].toFixed(1),
          class: 'hl-contour-zero',
        }));
      });
      LEVELS.forEach((c) => {
        [-1, 1].forEach((sgn) => {
          const posPts = [];
          const negPts = [];
          const steps = 64;
          for (let i = 0; i <= steps; i += 1) {
            const t = -4.4 + (8.8 * i) / steps;
            if (l1 > 0) {
              const u1Pos = sgn * Math.sqrt((2 * c + Math.abs(l2) * t * t) / l1);
              const [pxP, pyP] = fromRotated(u1Pos, t);
              posPts.push(`${pxP.toFixed(1)},${pyP.toFixed(1)}`);
              const u2Neg = sgn * Math.sqrt((2 * c + l1 * t * t) / Math.abs(l2));
              const [pxN, pyN] = fromRotated(t, u2Neg);
              negPts.push(`${pxN.toFixed(1)},${pyN.toFixed(1)}`);
            } else {
              const u2Pos = sgn * Math.sqrt((2 * c + Math.abs(l1) * t * t) / l2);
              const [pxP, pyP] = fromRotated(t, u2Pos);
              posPts.push(`${pxP.toFixed(1)},${pyP.toFixed(1)}`);
              const u1Neg = sgn * Math.sqrt((2 * c + l2 * t * t) / Math.abs(l1));
              const [pxN, pyN] = fromRotated(u1Neg, t);
              negPts.push(`${pxN.toFixed(1)},${pyN.toFixed(1)}`);
            }
          }
          contoursG.appendChild(svgEl('polyline', { points: posPts.join(' '), class: 'hl-contour-pos' }));
          contoursG.appendChild(svgEl('polyline', { points: negPts.join(' '), class: 'hl-contour-neg' }));
        });
      });
      originDot.setAttribute('class', 'hl-saddle-dot');
      originDot.style.display = '';
    } else if (l1 !== 0 || l2 !== 0) {
      const firstNonzero = l1 !== 0;
      const lam = firstNonzero ? l1 : l2;
      const cls = lam > 0 ? 'hl-contour-pos' : 'hl-contour-neg';
      const vA = firstNonzero ? fromRotated(0, -4.6) : fromRotated(-4.6, 0);
      const vB = firstNonzero ? fromRotated(0, 4.6) : fromRotated(4.6, 0);
      contoursG.appendChild(svgEl('line', {
        x1: vA[0].toFixed(1),
        y1: vA[1].toFixed(1),
        x2: vB[0].toFixed(1),
        y2: vB[1].toFixed(1),
        class: 'hl-valley-line',
      }));
      LEVELS.forEach((c) => {
        const d = Math.sqrt((2 * c) / Math.abs(lam));
        [-d, d].forEach((off) => {
          const pA = firstNonzero ? fromRotated(off, -4.6) : fromRotated(-4.6, off);
          const pB = firstNonzero ? fromRotated(off, 4.6) : fromRotated(4.6, off);
          contoursG.appendChild(svgEl('line', {
            x1: pA[0].toFixed(1),
            y1: pA[1].toFixed(1),
            x2: pB[0].toFixed(1),
            y2: pB[1].toFixed(1),
            class: cls,
          }));
        });
      });
      originDot.style.display = 'none';
    } else {
      originDot.setAttribute('class', 'hl-saddle-dot');
      originDot.style.display = '';
    }

    const ARR_LEN = 1.72;
    const [tip1x, tip1y] = toPx([ARR_LEN * q1[0], ARR_LEN * q1[1]]);
    const [tip2x, tip2y] = toPx([ARR_LEN * q2[0], ARR_LEN * q2[1]]);
    arrow1.setAttribute('x1', CX.toFixed(1));
    arrow1.setAttribute('y1', CY.toFixed(1));
    arrow1.setAttribute('x2', tip1x.toFixed(1));
    arrow1.setAttribute('y2', tip1y.toFixed(1));
    arrow2.setAttribute('x1', CX.toFixed(1));
    arrow2.setAttribute('y1', CY.toFixed(1));
    arrow2.setAttribute('x2', tip2x.toFixed(1));
    arrow2.setAttribute('y2', tip2y.toFixed(1));

    placeEigPill(pill1, lbl1, q1);
    placeEigPill(pill2, lbl2, q2);

    const kind = classifyHessian(l1, l2);
    elVerdict.textContent = HESSIAN_VERDICTS[kind] || HESSIAN_VERDICTS.inconclusive;

    const H = hessianFrom(l1, l2, theta);
    const fmtEntry = (v) => fmt(Math.abs(v) < 1e-12 ? 0 : v, 2);
    renderTex(
      elHess,
      `\\mathbf{H} = \\begin{bmatrix} ${fmtEntry(H[0][0])} & ${fmtEntry(H[0][1])} \\\\ ${fmtEntry(H[1][0])} & ${fmtEntry(H[1][1])} \\end{bmatrix},\\quad \\lambda_1 = ${fmt(l1, 1)},\\; \\lambda_2 = ${fmt(l2, 1)}`,
      false,
      `H = [[${fmtEntry(H[0][0])}, ${fmtEntry(H[0][1])}], [${fmtEntry(H[1][0])}, ${fmtEntry(H[1][1])}]], λ₁ = ${fmt(l1, 1)}, λ₂ = ${fmt(l2, 1)}`
    );
  }

  function setL1(v) {
    state.l1 = Math.max(-3, Math.min(3, Math.round(v * 10) / 10));
    if (Object.is(state.l1, -0)) state.l1 = 0;
    updatePresetButtons('custom');
    draw();
  }
  function setL2(v) {
    state.l2 = Math.max(-3, Math.min(3, Math.round(v * 10) / 10));
    if (Object.is(state.l2, -0)) state.l2 = 0;
    updatePresetButtons('custom');
    draw();
  }
  function setTheta(v) {
    state.theta = Math.max(0, Math.min(180, Math.round(v)));
    updatePresetButtons('custom');
    draw();
  }

  rangeL1.addEventListener('input', () => setL1(Number(rangeL1.value)));
  rangeL2.addEventListener('input', () => setL2(Number(rangeL2.value)));
  rangeTh.addEventListener('input', () => setTheta(Number(rangeTh.value)));

  container.querySelectorAll('[data-hl-param]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const param = btn.dataset.hlParam;
      const delta = Number(btn.dataset.delta);
      if (param === 'l1') setL1(state.l1 + delta);
      else if (param === 'l2') setL2(state.l2 + delta);
      else if (param === 'theta') setTheta(state.theta + delta);
    });
  });

  svg.addEventListener('keydown', (e) => {
    const step = e.shiftKey ? 1 : 5;
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault();
      setTheta(state.theta + step);
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault();
      setTheta(state.theta - step);
    }
  });

  function applyPreset(presetId) {
    const found = HESSIAN_PRESETS.find((p) => p.id === presetId) || HESSIAN_PRESETS[0];
    state.l1 = found.l1;
    state.l2 = found.l2;
    state.theta = found.theta;
    updatePresetButtons(found.id);
    draw();
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
  container._applyPreset = applyPreset;

  draw();
  katexRefreshCallbacks.push(draw);
}

/* ==========================================================================
 * 2. Station-Scoped "Load ... in workbench" Buttons
 * ========================================================================== */
function initStationLoadButtons() {
  document.querySelectorAll('[data-load-station]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const anchorId = btn.dataset.loadStation;
      const preset = btn.dataset.preset;
      const station = document.querySelector(`[data-station][data-anchor="${anchorId}"]`);
      if (!station) return;
      const widget = station.querySelector('[data-widget]');
      if (!widget) return;

      if (preset === 'ex17' && typeof widget._replayStation === 'function') {
        widget._replayStation();
      } else if (typeof widget._applyPreset === 'function') {
        widget._applyPreset(preset);
      }

      if (window.matchMedia('(max-width: 1079.98px)').matches) {
        station.scrollIntoView({
          behavior: prefersReducedMotion() ? 'auto' : 'smooth',
          block: 'nearest',
        });
      }
    });
  });
}

/* ==========================================================================
 * 3. Code Boxes ([data-codebox]): Stepper via loopTrace() & static boxes
 * ========================================================================== */
function initLoopStepperCodeBox(container) {
  const steps = loopTrace([1, -2, 5], [3, 1, -3]);
  let cursor = -1;

  const lines = container.querySelectorAll('.cb-code-line');
  const elLine = container.querySelector('[data-cb-line]');
  const elI = container.querySelector('[data-cb-i]');
  const elResult = container.querySelector('[data-cb-result]');
  const elFlops = container.querySelector('[data-cb-flops]');
  const btnNext = container.querySelector('[data-cb-next]');
  const btnPrev = container.querySelector('[data-cb-prev]');
  const btnReset = container.querySelector('[data-cb-reset]');

  if (!btnNext || !btnPrev || !btnReset) return;

  function render() {
    if (cursor < 0) {
      lines.forEach((ln) => ln.classList.remove('is-active'));
      if (elLine) elLine.textContent = '-';
      if (elI) elI.textContent = '-';
      if (elResult) elResult.textContent = '-';
      if (elFlops) elFlops.textContent = '0';
      btnPrev.disabled = true;
      btnReset.disabled = true;
      return;
    }

    const snap = steps[cursor];
    lines.forEach((ln) => {
      ln.classList.toggle('is-active', Number(ln.dataset.line) === snap.line);
    });
    if (elLine) elLine.textContent = String(snap.line);
    if (elI) elI.textContent = snap.i === null ? 'None' : String(snap.i);
    if (elResult) elResult.textContent = snap.result === null ? 'None' : String(snap.result);
    if (elFlops) elFlops.textContent = `${snap.flops} / 5`;
    btnPrev.disabled = false;
    btnReset.disabled = false;
  }

  btnNext.addEventListener('click', () => {
    cursor = cursor < steps.length - 1 ? cursor + 1 : 0;
    render();
  });
  btnPrev.addEventListener('click', () => {
    cursor -= 1;
    render();
  });
  btnReset.addEventListener('click', () => {
    cursor = -1;
    render();
  });

  render();
}

function initCodeBox(container) {
  if (container.dataset.snippetId === 'inner-product-loop') {
    initLoopStepperCodeBox(container);
  }
}

/* ==========================================================================
 * 4. Copy Code Buttons ([data-copy-code="<id>"])
 * ========================================================================== */
function extractCleanCode(preEl) {
  if (!preEl) return '';
  const clone = preEl.cloneNode(true);
  clone.querySelectorAll('[data-ln]').forEach((ln) => ln.remove());
  return clone.textContent.trim();
}

function initCopyButtons() {
  document.querySelectorAll('[data-copy-code]').forEach((btn) => {
    const id = btn.dataset.copyCode;
    const defaultLabel = btn.textContent;
    btn.addEventListener('click', async () => {
      const setupEl = document.querySelector(`[data-code-setup="${id}"]`);
      const codeEl = document.querySelector(`[data-code="${id}"]`);
      const setupText = setupEl ? setupEl.textContent.trim() : '';
      const codeText = extractCleanCode(codeEl);
      const full = setupText ? `${setupText}\n\n${codeText}\n` : `${codeText}\n`;

      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(full);
          btn.textContent = 'Copied';
          window.setTimeout(() => {
            btn.textContent = defaultLabel;
          }, 1600);
        }
      } catch {
        // Clipboard unavailable in restricted context
      }
    });
  });
}

/* ==========================================================================
 * 5. Code Session Log-Log Chart ([data-chart="loop-vs-numpy"])
 * ========================================================================== */
const SUP_DIGITS = {
  '0': '⁰',
  '1': '¹',
  '2': '²',
  '3': '³',
  '4': '⁴',
  '5': '⁵',
  '6': '⁶',
  '7': '⁷',
  '8': '⁸',
  '9': '⁹',
  '-': '⁻',
};

function toSuperscript(value) {
  return String(value)
    .split('')
    .map((ch) => SUP_DIGITS[ch] || ch)
    .join('');
}

function fmtSecondsSup(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) return String(seconds);
  const exp = Math.floor(Math.log10(seconds));
  const mant = (seconds / 10 ** exp).toFixed(2);
  if (exp === 0) return `${mant} s`;
  return `${mant} × 10${toSuperscript(exp)} s`;
}

function renderLoopVsNumpySvg(svg, rows) {
  if (!svg || !Array.isArray(rows) || rows.length < 2) return;
  const x0 = 68;
  const x1 = 492;
  const y0 = 20;
  const y1 = 223;
  const logPMin = Math.log10(rows[0].p);
  const logPMax = Math.log10(rows[rows.length - 1].p);
  const logTMin = -7;
  const logTMax = 0;

  const sx = (p) => x0 + ((Math.log10(p) - logPMin) / (logPMax - logPMin)) * (x1 - x0);
  const sy = (t) => y1 - ((Math.log10(t) - logTMin) / (logTMax - logTMin)) * (y1 - y0);

  svg.setAttribute('viewBox', '0 0 520 276');
  svg.innerHTML = '';
  svg.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

  for (let exp = -7; exp <= 0; exp += 1) {
    const gy = y1 - ((exp - logTMin) / (logTMax - logTMin)) * (y1 - y0);
    svg.appendChild(svgEl('line', {
      x1: x0,
      y1: gy.toFixed(1),
      x2: x1,
      y2: gy.toFixed(1),
      class: exp === -7 || exp === 0 ? 'cs-axis' : 'cs-gridline',
    }));
    const t = svgEl('text', { x: x0 - 8, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
    t.textContent = exp === 0 ? '1 s' : `10${toSuperscript(exp)} s`;
    svg.appendChild(t);
  }

  rows.forEach((r) => {
    const gx = sx(r.p);
    const exp = Math.round(Math.log10(r.p));
    svg.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: y0, x2: gx.toFixed(1), y2: y1, class: 'cs-gridline' }));
    const lbl = svgEl('text', { x: gx.toFixed(1), y: y1 + 18, 'text-anchor': 'middle', class: 'cs-tick' });
    lbl.textContent = `10${toSuperscript(exp)}`;
    svg.appendChild(lbl);
  });

  const xTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 264, 'text-anchor': 'middle', class: 'cs-axis-title' });
  xTitle.textContent = 'vector length p (log scale)';
  svg.appendChild(xTitle);

  const loopPts = rows.map((r) => `${sx(r.p).toFixed(1)},${sy(r.loop_s).toFixed(1)}`).join(' ');
  const numpPts = rows.map((r) => `${sx(r.p).toFixed(1)},${sy(r.numpy_s).toFixed(1)}`).join(' ');
  svg.appendChild(svgEl('polyline', { points: loopPts, class: 'cs-line-loop', fill: 'none' }));
  svg.appendChild(svgEl('polyline', { points: numpPts, class: 'cs-line-numpy', fill: 'none' }));

  const last = rows[rows.length - 1];
  const lx = sx(last.p);
  const lyLoop = sy(last.loop_s);
  const lyNump = sy(last.numpy_s);
  svg.appendChild(svgEl('line', {
    x1: lx.toFixed(1),
    y1: (lyLoop + 6).toFixed(1),
    x2: lx.toFixed(1),
    y2: (lyNump - 6).toFixed(1),
    class: 'cs-gap-line',
  }));
  const gapLbl = svgEl('text', {
    x: (lx - 8).toFixed(1),
    y: ((lyLoop + lyNump) / 2 + 4).toFixed(1),
    'text-anchor': 'end',
    class: 'cs-gap-label',
  });
  gapLbl.textContent = `${last.ratio}x`;
  svg.appendChild(gapLbl);

  rows.forEach((r) => {
    const px = sx(r.p).toFixed(1);
    const cLoop = svgEl('circle', { cx: px, cy: sy(r.loop_s).toFixed(1), r: '4.2', class: 'cs-dot-loop' });
    const tLoop = svgEl('title');
    tLoop.textContent = `p = ${r.p.toLocaleString('en-US')}: Python loop ${fmtSecondsSup(r.loop_s)}`;
    cLoop.appendChild(tLoop);
    svg.appendChild(cLoop);

    const cNump = svgEl('circle', { cx: px, cy: sy(r.numpy_s).toFixed(1), r: '4.2', class: 'cs-dot-numpy' });
    const tNump = svgEl('title');
    tNump.textContent = `p = ${r.p.toLocaleString('en-US')}: NumPy ${fmtSecondsSup(r.numpy_s)} (${r.ratio}x faster)`;
    cNump.appendChild(tNump);
    svg.appendChild(cNump);
  });

  const mid = rows[Math.floor(rows.length / 2)];
  const loopSeries = svgEl('text', {
    x: (sx(mid.p) - 10).toFixed(1),
    y: (sy(mid.loop_s) - 12).toFixed(1),
    'text-anchor': 'end',
    class: 'cs-series-label cs-series-loop',
  });
  loopSeries.textContent = 'Python loop';
  svg.appendChild(loopSeries);

  const numpSeries = svgEl('text', {
    x: (sx(mid.p) + 10).toFixed(1),
    y: (sy(mid.numpy_s) + 18).toFixed(1),
    'text-anchor': 'start',
    class: 'cs-series-label cs-series-numpy',
  });
  numpSeries.textContent = 'NumPy';
  svg.appendChild(numpSeries);
}

function renderLoopVsNumpyMiniSvg(svg, rows) {
  if (!svg || !Array.isArray(rows) || rows.length < 2) return;
  const x0 = 54;
  const x1 = 342;
  const y0 = 16;
  const y1 = 163;
  const logPMin = Math.log10(rows[0].p);
  const logPMax = Math.log10(rows[rows.length - 1].p);
  const logTMin = -7;
  const logTMax = 0;

  const sx = (p) => x0 + ((Math.log10(p) - logPMin) / (logPMax - logPMin)) * (x1 - x0);
  const sy = (t) => y1 - ((Math.log10(t) - logTMin) / (logTMax - logTMin)) * (y1 - y0);

  svg.setAttribute('viewBox', '0 0 360 202');
  svg.innerHTML = '';
  svg.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

  for (let exp = -7; exp <= 0; exp += 1) {
    const gy = y1 - ((exp - logTMin) / (logTMax - logTMin)) * (y1 - y0);
    svg.appendChild(svgEl('line', {
      x1: x0,
      y1: gy.toFixed(1),
      x2: x1,
      y2: gy.toFixed(1),
      class: exp === -7 || exp === 0 ? 'cs-axis' : 'cs-gridline',
    }));
    if (exp === 0 || exp % 2 !== 0) {
      const t = svgEl('text', { x: x0 - 7, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
      t.textContent = exp === 0 ? '1 s' : `10${toSuperscript(exp)} s`;
      svg.appendChild(t);
    }
  }

  rows.forEach((r) => {
    const gx = sx(r.p);
    const exp = Math.round(Math.log10(r.p));
    svg.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: y0, x2: gx.toFixed(1), y2: y1, class: 'cs-gridline' }));
    const lbl = svgEl('text', { x: gx.toFixed(1), y: y1 + 16, 'text-anchor': 'middle', class: 'cs-tick' });
    lbl.textContent = `10${toSuperscript(exp)}`;
    svg.appendChild(lbl);
  });

  const xTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 196, 'text-anchor': 'middle', class: 'cs-axis-title' });
  xTitle.textContent = 'vector length p (log scale)';
  svg.appendChild(xTitle);

  const loopPts = rows.map((r) => `${sx(r.p).toFixed(1)},${sy(r.loop_s).toFixed(1)}`).join(' ');
  const numpPts = rows.map((r) => `${sx(r.p).toFixed(1)},${sy(r.numpy_s).toFixed(1)}`).join(' ');
  svg.appendChild(svgEl('polyline', { points: loopPts, class: 'cs-line-loop', fill: 'none' }));
  svg.appendChild(svgEl('polyline', { points: numpPts, class: 'cs-line-numpy', fill: 'none' }));

  const last = rows[rows.length - 1];
  const lx = sx(last.p);
  const lyLoop = sy(last.loop_s);
  const lyNump = sy(last.numpy_s);
  svg.appendChild(svgEl('line', {
    x1: lx.toFixed(1),
    y1: (lyLoop + 5.5).toFixed(1),
    x2: lx.toFixed(1),
    y2: (lyNump - 5.5).toFixed(1),
    class: 'cs-gap-line',
  }));
  const gapLbl = svgEl('text', {
    x: (lx - 8).toFixed(1),
    y: ((lyLoop + lyNump) / 2 + 3.5).toFixed(1),
    'text-anchor': 'end',
    class: 'cs-gap-label',
  });
  gapLbl.textContent = `${last.ratio}x`;
  svg.appendChild(gapLbl);

  rows.forEach((r) => {
    const px = sx(r.p).toFixed(1);
    svg.appendChild(svgEl('circle', { cx: px, cy: sy(r.loop_s).toFixed(1), r: '3.6', class: 'cs-dot-loop' }));
    svg.appendChild(svgEl('circle', { cx: px, cy: sy(r.numpy_s).toFixed(1), r: '3.6', class: 'cs-dot-numpy' }));
  });

  const mid = rows[Math.floor(rows.length / 2)];
  const loopSeries = svgEl('text', {
    x: (sx(mid.p) - 8).toFixed(1),
    y: (sy(mid.loop_s) - 11.7).toFixed(1),
    'text-anchor': 'end',
    class: 'cs-series-label cs-series-loop',
  });
  loopSeries.textContent = 'Python loop';
  svg.appendChild(loopSeries);

  const numpSeries = svgEl('text', {
    x: (sx(mid.p) + 8).toFixed(1),
    y: (sy(mid.numpy_s) + 15.8).toFixed(1),
    'text-anchor': 'start',
    class: 'cs-series-label cs-series-numpy',
  });
  numpSeries.textContent = 'NumPy';
  svg.appendChild(numpSeries);
}

function renderSmallPSvg(svg, rows) {
  if (!svg || !Array.isArray(rows) || rows.length < 2) return;
  const x0 = 68;
  const x1 = 492;
  const y0 = 20;
  const y1 = 223;
  const log2Min = Math.log2(rows[0].p);
  const log2Max = Math.log2(rows[rows.length - 1].p);
  const logTMin = Math.log10(100);
  const logTMax = Math.log10(4000);

  const sx = (p) => x0 + ((Math.log2(p) - log2Min) / (log2Max - log2Min)) * (x1 - x0);
  const sy = (ns) => y1 - ((Math.log10(ns) - logTMin) / (logTMax - logTMin)) * (y1 - y0);

  svg.setAttribute('viewBox', '0 0 520 276');
  svg.innerHTML = '';
  svg.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

  [100, 200, 400, 1000, 2000, 4000].forEach((tickNs) => {
    const gy = sy(tickNs);
    svg.appendChild(svgEl('line', {
      x1: x0,
      y1: gy.toFixed(1),
      x2: x1,
      y2: gy.toFixed(1),
      class: tickNs === 100 || tickNs === 4000 ? 'cs-axis' : 'cs-gridline',
    }));
    const t = svgEl('text', { x: x0 - 8, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
    t.textContent = `${tickNs.toLocaleString('en-US')} ns`;
    svg.appendChild(t);
  });

  rows.forEach((r) => {
    const gx = sx(r.p);
    svg.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: y0, x2: gx.toFixed(1), y2: y1, class: 'cs-gridline' }));
    const lbl = svgEl('text', { x: gx.toFixed(1), y: y1 + 18, 'text-anchor': 'middle', class: 'cs-tick' });
    lbl.textContent = String(r.p);
    svg.appendChild(lbl);
  });

  const xTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 264, 'text-anchor': 'middle', class: 'cs-axis-title' });
  xTitle.textContent = 'vector length p (log scale)';
  svg.appendChild(xTitle);

  const crossX = 0.5 * (sx(8) + sx(16));
  svg.appendChild(svgEl('line', { x1: crossX.toFixed(1), y1: y0, x2: crossX.toFixed(1), y2: y1, class: 'cs-gap-line' }));
  const crossLbl = svgEl('text', { x: crossX.toFixed(1), y: y0 + 13, 'text-anchor': 'middle', class: 'cs-gap-label' });
  crossLbl.textContent = 'crossover';
  svg.appendChild(crossLbl);

  const loopPts = rows.map((r) => `${sx(r.p).toFixed(1)},${sy(r.loop_ns).toFixed(1)}`).join(' ');
  const numpPts = rows.map((r) => `${sx(r.p).toFixed(1)},${sy(r.numpy_ns).toFixed(1)}`).join(' ');
  svg.appendChild(svgEl('polyline', { points: loopPts, class: 'cs-line-loop', fill: 'none' }));
  svg.appendChild(svgEl('polyline', { points: numpPts, class: 'cs-line-numpy', fill: 'none' }));

  rows.forEach((r) => {
    const px = sx(r.p).toFixed(1);
    const cLoop = svgEl('circle', { cx: px, cy: sy(r.loop_ns).toFixed(1), r: '4.2', class: 'cs-dot-loop' });
    const tLoop = svgEl('title');
    tLoop.textContent = `p = ${r.p}: Python loop ${r.loop_ns} ns`;
    cLoop.appendChild(tLoop);
    svg.appendChild(cLoop);

    const cNump = svgEl('circle', { cx: px, cy: sy(r.numpy_ns).toFixed(1), r: '4.2', class: 'cs-dot-numpy' });
    const tNump = svgEl('title');
    tNump.textContent = `p = ${r.p}: NumPy ${r.numpy_ns} ns`;
    cNump.appendChild(tNump);
    svg.appendChild(cNump);
  });

  const rLoop = rows[rows.length - 2];
  const rNump = rows[rows.length - 3];
  const loopSeries = svgEl('text', {
    x: (sx(rLoop.p) - 10).toFixed(1),
    y: (sy(rLoop.loop_ns) - 10).toFixed(1),
    'text-anchor': 'end',
    class: 'cs-series-label cs-series-loop',
  });
  loopSeries.textContent = 'Python loop';
  svg.appendChild(loopSeries);

  const numpSeries = svgEl('text', {
    x: (sx(rNump.p) + 8).toFixed(1),
    y: (sy(rNump.numpy_ns) + 18).toFixed(1),
    'text-anchor': 'start',
    class: 'cs-series-label cs-series-numpy',
  });
  numpSeries.textContent = 'NumPy';
  svg.appendChild(numpSeries);
}

function renderSimilaritySearchSvg(svg, points) {
  if (!svg || !Array.isArray(points) || points.length === 0) return;
  const x0 = 68;
  const x1 = 492;
  const y0 = 20;
  const y1 = 223;
  const sMin = -0.4;
  const sMax = 0.4;
  const dMin = 1.0;
  const dMax = 1.8;

  const sx = (sc) => x0 + ((sc - sMin) / (sMax - sMin)) * (x1 - x0);
  const sy = (di) => y1 - ((di - dMin) / (dMax - dMin)) * (y1 - y0);

  svg.setAttribute('viewBox', '0 0 520 276');
  svg.innerHTML = '';
  svg.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

  [1.0, 1.2, 1.4, 1.6, 1.8].forEach((dTick) => {
    const gy = sy(dTick);
    svg.appendChild(svgEl('line', {
      x1: x0,
      y1: gy.toFixed(1),
      x2: x1,
      y2: gy.toFixed(1),
      class: dTick === 1.0 || dTick === 1.8 ? 'cs-axis' : 'cs-gridline',
    }));
    const t = svgEl('text', { x: x0 - 8, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
    t.textContent = dTick.toFixed(1);
    svg.appendChild(t);
  });

  [-0.4, -0.2, 0.0, 0.2, 0.4].forEach((sTick) => {
    const gx = sx(sTick);
    svg.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: y0, x2: gx.toFixed(1), y2: y1, class: 'cs-gridline' }));
    const lbl = svgEl('text', { x: gx.toFixed(1), y: y1 + 18, 'text-anchor': 'middle', class: 'cs-tick' });
    lbl.textContent = Math.abs(sTick) < 1e-9 ? '0' : sTick.toFixed(1);
    svg.appendChild(lbl);
  });

  const midY = (y0 + y1) / 2;
  const yTitle = svgEl('text', {
    x: 18,
    y: midY.toFixed(1),
    'text-anchor': 'middle',
    transform: `rotate(-90 18 ${midY.toFixed(1)})`,
    class: 'cs-axis-title',
  });
  yTitle.textContent = 'distance ‖d − q‖₂';
  svg.appendChild(yTitle);

  const xTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 264, 'text-anchor': 'middle', class: 'cs-axis-title' });
  xTitle.textContent = 'inner product ⟨d, q⟩';
  svg.appendChild(xTitle);

  const curvePts = [];
  for (let k = 0; k <= 80; k += 1) {
    const sc = sMin + (sMax - sMin) * (k / 80);
    const di = Math.sqrt(2 * (1 - sc));
    curvePts.push(`${sx(sc).toFixed(1)},${sy(di).toFixed(1)}`);
  }
  svg.appendChild(svgEl('polyline', { points: curvePts.join(' '), class: 'cs-curve-theory', fill: 'none' }));

  const order = points.map((_, idx) => idx).sort((a, b) => points[b][0] - points[a][0]);
  const top3 = order.slice(0, 3);
  const top3Set = new Set(top3);

  points.forEach(([sc, di], idx) => {
    if (top3Set.has(idx)) return;
    svg.appendChild(svgEl('circle', { cx: sx(sc).toFixed(1), cy: sy(di).toFixed(1), r: '2.1', class: 'cs-dot-doc' }));
  });

  [...top3].reverse().forEach((idx, revPos) => {
    const rank = top3.length - revPos;
    const [sc, di] = points[idx];
    const c = svgEl('circle', { cx: sx(sc).toFixed(1), cy: sy(di).toFixed(1), r: '4.3', class: 'cs-dot-top' });
    const title = svgEl('title');
    title.textContent = `Rank #${rank} (doc ${idx}): score = ${sc.toFixed(4)}, dist = ${di.toFixed(4)}`;
    c.appendChild(title);
    svg.appendChild(c);
  });

  const curveLbl = svgEl('text', {
    x: sx(0.06).toFixed(1),
    y: sy(1.52).toFixed(1),
    'text-anchor': 'start',
    class: 'cs-series-label cs-series-numpy',
  });
  curveLbl.textContent = 'dist = √(2(1 − score))';
  svg.appendChild(curveLbl);

  if (top3.length > 0) {
    const [bestSc, bestDi] = points[top3[0]];
    const topLbl = svgEl('text', {
      x: (sx(bestSc) - 8).toFixed(1),
      y: (sy(bestDi) + 18).toFixed(1),
      'text-anchor': 'end',
      class: 'cs-gap-label',
    });
    topLbl.textContent = `top 3 (${top3.map((i) => `#${i}`).join(', ')})`;
    svg.appendChild(topLbl);
  }
}

const jsonAssetCache = new Map();

async function fetchJsonAsset(relName) {
  if (jsonAssetCache.has(relName)) {
    return jsonAssetCache.get(relName);
  }
  const promise = (async () => {
    try {
      const url = new URL(relName, import.meta.url);
      const res = await fetch(url);
      if (!res.ok) return null;
      return await res.json();
    } catch {
      return null;
    }
  })();
  jsonAssetCache.set(relName, promise);
  return promise;
}

function interpSeries(xs, ys, target) {
  if (target <= xs[0]) return ys[0];
  if (target >= xs[xs.length - 1]) return ys[ys.length - 1];
  for (let i = 0; i < xs.length - 1; i += 1) {
    if (xs[i] <= target && target <= xs[i + 1]) {
      const span = xs[i + 1] - xs[i];
      const t = span === 0 ? 0 : (target - xs[i]) / span;
      return ys[i] + t * (ys[i + 1] - ys[i]);
    }
  }
  return ys[ys.length - 1];
}

function renderThreeBestConstantsSvg(svg, rec) {
  if (!svg || !rec || !Array.isArray(rec.w) || !rec.best) return;
  const ws = rec.w;
  const best = rec.best;
  const x0 = 64;
  const x1 = 496;
  const wMin = ws[0];
  const wMax = ws[ws.length - 1];
  const sx = (wv) => x0 + ((wv - wMin) / (wMax - wMin)) * (x1 - x0);

  const panels = [
    {
      key: 'l2',
      title: 'ℓ₂² loss',
      y0: 14,
      y1: 84,
      vmin: 0,
      vmax: 50000,
      ticks: [[0, '0'], [25000, '25k'], [50000, '50k']],
      lineCls: 'cs-line-numpy',
      lblCls: 'cs-series-numpy',
      titlePos: [72, 28, 'start'],
      bestY: 30,
    },
    {
      key: 'l1',
      title: 'ℓ₁ loss',
      y0: 100,
      y1: 170,
      vmin: 0,
      vmax: 480,
      ticks: [[0, '0'], [240, '240'], [480, '480']],
      lineCls: 'cs-line-loop',
      lblCls: 'cs-series-loop',
      titlePos: [488, 162, 'end'],
      bestY: 116,
    },
    {
      key: 'linf',
      title: 'ℓ∞ loss',
      y0: 186,
      y1: 256,
      vmin: 0,
      vmax: 120,
      ticks: [[0, '0'], [60, '60'], [120, '120']],
      lineCls: 'cs-line-alt',
      lblCls: 'cs-series-alt',
      titlePos: [72, 248, 'start'],
      bestY: 248,
    },
  ];

  svg.setAttribute('viewBox', '0 0 520 296');
  svg.innerHTML = '';
  const wTicks = [0, 20, 40, 60, 80, 100];

  panels.forEach((p) => {
    const vals = rec[p.key];
    const sy = (val) => p.y1 - ((val - p.vmin) / (p.vmax - p.vmin)) * (p.y1 - p.y0);
    svg.appendChild(svgEl('rect', { x: x0, y: p.y0, width: x1 - x0, height: p.y1 - p.y0, class: 'cs-plot-bg' }));

    p.ticks.forEach(([tv, tlbl]) => {
      const gy = sy(tv);
      svg.appendChild(svgEl('line', {
        x1: x0,
        y1: gy.toFixed(1),
        x2: x1,
        y2: gy.toFixed(1),
        class: tv === p.vmin || tv === p.vmax ? 'cs-axis' : 'cs-gridline',
      }));
      const t = svgEl('text', { x: x0 - 8, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
      t.textContent = tlbl;
      svg.appendChild(t);
    });

    wTicks.forEach((wt) => {
      const gx = sx(wt);
      svg.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: p.y0, x2: gx.toFixed(1), y2: p.y1, class: 'cs-gridline' }));
    });

    const pts = ws.map((wi, idx) => `${sx(wi).toFixed(1)},${sy(vals[idx]).toFixed(1)}`).join(' ');
    svg.appendChild(svgEl('polyline', { points: pts, class: p.lineCls, fill: 'none' }));

    const bw = Number(best[p.key]);
    const bx = sx(bw);
    const by = sy(interpSeries(ws, vals, bw));
    svg.appendChild(svgEl('line', { x1: bx.toFixed(1), y1: p.y0, x2: bx.toFixed(1), y2: p.y1, class: 'cs-gap-line' }));
    const c = svgEl('circle', { cx: bx.toFixed(1), cy: by.toFixed(1), r: '4.0', class: 'cs-dot-top' });
    const title = svgEl('title');
    title.textContent = `${p.title}: best w = ${bw}`;
    c.appendChild(title);
    svg.appendChild(c);

    const bLbl = svgEl('text', { x: (bx + 6.5).toFixed(1), y: p.bestY, 'text-anchor': 'start', class: 'cs-gap-label' });
    bLbl.textContent = `best w = ${Number.isInteger(bw) ? String(bw) : String(bw)}`;
    svg.appendChild(bLbl);

    const [tx, ty, tanc] = p.titlePos;
    const sLbl = svgEl('text', { x: tx, y: ty, 'text-anchor': tanc, class: `cs-series-label ${p.lblCls}` });
    sLbl.textContent = p.title;
    svg.appendChild(sLbl);
  });

  wTicks.forEach((wt) => {
    const gx = sx(wt);
    const lbl = svgEl('text', { x: gx.toFixed(1), y: 272, 'text-anchor': 'middle', class: 'cs-tick' });
    lbl.textContent = String(wt);
    svg.appendChild(lbl);
  });

  const xTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 289, 'text-anchor': 'middle', class: 'cs-axis-title' });
  xTitle.textContent = 'candidate constant w';
  svg.appendChild(xTitle);
}

function renderLsGdSvg(svg, rec) {
  if (!svg || !rec || !rec.curves) return;
  const { curves } = rec;
  const x0 = 68;
  const x1 = 492;
  const y0 = 20;
  const y1 = 223;
  const tMax = 40;
  const logMin = -3;
  const logMax = 6;

  const sx = (step) => x0 + (step / tMax) * (x1 - x0);
  const sy = (loss) => {
    const clamped = Math.max(10 ** logMin, Math.min(10 ** logMax, loss));
    return y1 - ((Math.log10(clamped) - logMin) / (logMax - logMin)) * (y1 - y0);
  };

  svg.setAttribute('viewBox', '0 0 520 276');
  svg.innerHTML = '';
  svg.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

  for (let exp = -3; exp <= 6; exp += 1) {
    const gy = y1 - ((exp - logMin) / (logMax - logMin)) * (y1 - y0);
    svg.appendChild(svgEl('line', {
      x1: x0,
      y1: gy.toFixed(1),
      x2: x1,
      y2: gy.toFixed(1),
      class: exp === -3 || exp === 6 ? 'cs-axis' : 'cs-gridline',
    }));
    if ([-2, 0, 2, 4, 6].includes(exp)) {
      const t = svgEl('text', { x: x0 - 8, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
      t.textContent = exp === 0 ? '1' : `10${toSuperscript(exp)}`;
      svg.appendChild(t);
    }
  }

  [0, 10, 20, 30, 40].forEach((st) => {
    const gx = sx(st);
    svg.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: y0, x2: gx.toFixed(1), y2: y1, class: 'cs-gridline' }));
    const lbl = svgEl('text', { x: gx.toFixed(1), y: y1 + 18, 'text-anchor': 'middle', class: 'cs-tick' });
    lbl.textContent = String(st);
    svg.appendChild(lbl);
  });

  const midY = (y0 + y1) / 2;
  const yTitle = svgEl('text', {
    x: 18,
    y: midY.toFixed(1),
    'text-anchor': 'middle',
    transform: `rotate(-90 18 ${midY.toFixed(1)})`,
    class: 'cs-axis-title',
  });
  yTitle.textContent = 'loss (log scale)';
  svg.appendChild(yTitle);

  const xTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 264, 'text-anchor': 'middle', class: 'cs-axis-title' });
  xTitle.textContent = 'step t';
  svg.appendChild(xTitle);

  const seriesSpecs = [
    ['0.02', 'cs-line-alt', 'cs-dot-alt', 'cs-series-alt', 'η = 0.02', 26, -10, 'start'],
    ['0.3', 'cs-line-numpy', 'cs-dot-numpy', 'cs-series-numpy', 'η = 0.3', 20, -10, 'start'],
    ['1.2', 'cs-line-loop', 'cs-dot-loop', 'cs-series-loop', 'η = 1.2', 22, -6, 'end'],
  ];

  seriesSpecs.forEach(([key, lineCls, dotCls, lblCls, lblTxt, lblStep, dy, anc]) => {
    const vals = curves[key];
    if (!Array.isArray(vals)) return;
    const pts = vals.map((v, idx) => `${sx(idx).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
    svg.appendChild(svgEl('polyline', { points: pts, class: lineCls, fill: 'none' }));
    [0, 10, 20, 30, 40].forEach((t) => {
      const c = svgEl('circle', { cx: sx(t).toFixed(1), cy: sy(vals[t]).toFixed(1), r: '3.4', class: dotCls });
      const title = svgEl('title');
      title.textContent = `η = ${key}, step ${t}: loss = ${fmtPlain(vals[t], 4)}`;
      c.appendChild(title);
      svg.appendChild(c);
    });
    const lx = sx(lblStep) + (anc === 'end' ? -8 : 4);
    const ly = sy(vals[lblStep]) + dy;
    const sLbl = svgEl('text', { x: lx.toFixed(1), y: ly.toFixed(1), 'text-anchor': anc, class: `cs-series-label ${lblCls}` });
    sLbl.textContent = lblTxt;
    svg.appendChild(sLbl);
  });
}

function renderAnisotropicGdSvg(svg, rec) {
  if (!svg || !rec || !rec.vals) return;
  const { vals } = rec;
  const x0 = 72;
  const x1 = 492;
  const y0 = 20;
  const y1 = 223;
  const kMax = 30;
  const logMin = -18;
  const logMax = 3;

  const sx = (step) => x0 + (step / kMax) * (x1 - x0);
  const sy = (fv) => {
    const clamped = Math.max(10 ** logMin, Math.min(10 ** logMax, fv));
    return y1 - ((Math.log10(clamped) - logMin) / (logMax - logMin)) * (y1 - y0);
  };

  svg.setAttribute('viewBox', '0 0 520 276');
  svg.innerHTML = '';
  svg.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

  for (let exp = -18; exp <= 3; exp += 3) {
    const gy = y1 - ((exp - logMin) / (logMax - logMin)) * (y1 - y0);
    svg.appendChild(svgEl('line', {
      x1: x0,
      y1: gy.toFixed(1),
      x2: x1,
      y2: gy.toFixed(1),
      class: exp === -18 || exp === 3 ? 'cs-axis' : 'cs-gridline',
    }));
    const t = svgEl('text', { x: x0 - 8, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
    t.textContent = exp === 0 ? '1' : `10${toSuperscript(exp)}`;
    svg.appendChild(t);
  }

  [0, 5, 10, 15, 20, 25, 30].forEach((k) => {
    const gx = sx(k);
    svg.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: y0, x2: gx.toFixed(1), y2: y1, class: 'cs-gridline' }));
    const lbl = svgEl('text', { x: gx.toFixed(1), y: y1 + 18, 'text-anchor': 'middle', class: 'cs-tick' });
    lbl.textContent = String(k);
    svg.appendChild(lbl);
  });

  const midY = (y0 + y1) / 2;
  const yTitle = svgEl('text', {
    x: 16,
    y: midY.toFixed(1),
    'text-anchor': 'middle',
    transform: `rotate(-90 16 ${midY.toFixed(1)})`,
    class: 'cs-axis-title',
  });
  yTitle.textContent = 'f(x) (log scale)';
  svg.appendChild(yTitle);

  const xTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 264, 'text-anchor': 'middle', class: 'cs-axis-title' });
  xTitle.textContent = 'step k';
  svg.appendChild(xTitle);

  const scalarVals = vals.scalar;
  const perCoordVals = vals['per-coordinate'];

  if (Array.isArray(scalarVals)) {
    const pts = scalarVals.map((v, k) => `${sx(k).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
    svg.appendChild(svgEl('polyline', { points: pts, class: 'cs-line-loop', fill: 'none' }));
    [0, 5, 10, 15, 20, 25, 30].forEach((k) => {
      const c = svgEl('circle', { cx: sx(k).toFixed(1), cy: sy(scalarVals[k]).toFixed(1), r: '3.5', class: 'cs-dot-loop' });
      const title = svgEl('title');
      title.textContent = `one step size, step ${k}: f = ${fmtPlain(scalarVals[k], 4)}`;
      c.appendChild(title);
      svg.appendChild(c);
    });
    const sLbl = svgEl('text', {
      x: sx(14).toFixed(1),
      y: (sy(scalarVals[14]) + 20).toFixed(1),
      'text-anchor': 'start',
      class: 'cs-series-label cs-series-loop',
    });
    sLbl.textContent = 'one step size (η = 0.015)';
    svg.appendChild(sLbl);
  }

  if (Array.isArray(perCoordVals)) {
    const pts = perCoordVals.map((v, k) => `${sx(k).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
    svg.appendChild(svgEl('polyline', { points: pts, class: 'cs-line-numpy', fill: 'none' }));
    [0, 5, 10, 15, 20, 25, 30].forEach((k) => {
      const c = svgEl('circle', { cx: sx(k).toFixed(1), cy: sy(perCoordVals[k]).toFixed(1), r: '3.5', class: 'cs-dot-numpy' });
      const title = svgEl('title');
      title.textContent = `per-coordinate, step ${k}: f = ${fmtPlain(perCoordVals[k], 4)}`;
      c.appendChild(title);
      svg.appendChild(c);
    });
    const pLbl = svgEl('text', {
      x: (sx(15) - 14).toFixed(1),
      y: (sy(perCoordVals[15]) + 24).toFixed(1),
      'text-anchor': 'end',
      class: 'cs-series-label cs-series-numpy',
    });
    pLbl.textContent = 'per-coordinate (0.015, 0.5)';
    svg.appendChild(pLbl);
  }
}

function renderChainOrderSvg(svg, rec) {
  if (!svg || !rec || !rec.mults || !rec.times_us) return;
  const { mults, times_us: timesUs } = rec;
  const py0 = 34;
  const py1 = 214;
  const barW = 42;

  svg.setAttribute('viewBox', '0 0 520 264');
  svg.innerHTML = '';

  const panels = [
    {
      title: 'Multiplications',
      px0: 56,
      px1: 238,
      vmax: 900000,
      ticks: [[0, '0'], [300000, '300k'], [600000, '600k'], [900000, '900k']],
      vFast: Number(mults['(AB)C']),
      vSlow: Number(mults['A(BC)']),
      fmtVal: (v) => v.toLocaleString('en-US'),
      foot: `${Math.round(Number(mults['A(BC)']) / Number(mults['(AB)C']))}× multiplications`,
    },
    {
      title: 'Time (microseconds)',
      px0: 312,
      px1: 494,
      vmax: 45,
      ticks: [[0, '0'], [15, '15'], [30, '30'], [45, '45']],
      vFast: Number(timesUs['(AB)C']),
      vSlow: Number(timesUs['A(BC)']),
      fmtVal: (v) => `${v.toFixed(2)} µs`,
      foot: `${(Number(timesUs['A(BC)']) / Number(timesUs['(AB)C'])).toFixed(1)}× runtime`,
    },
  ];

  panels.forEach((p) => {
    const pMid = (p.px0 + p.px1) / 2;
    const sy = (val) => py1 - (val / p.vmax) * (py1 - py0);

    const hTitle = svgEl('text', { x: pMid.toFixed(1), y: 21, 'text-anchor': 'middle', class: 'cs-axis-title' });
    hTitle.textContent = p.title;
    svg.appendChild(hTitle);

    svg.appendChild(svgEl('rect', { x: p.px0, y: py0, width: p.px1 - p.px0, height: py1 - py0, class: 'cs-plot-bg' }));

    p.ticks.forEach(([tv, tlbl]) => {
      const gy = sy(tv);
      svg.appendChild(svgEl('line', {
        x1: p.px0,
        y1: gy.toFixed(1),
        x2: p.px1,
        y2: gy.toFixed(1),
        class: tv === 0 || tv === p.vmax ? 'cs-axis' : 'cs-gridline',
      }));
      const t = svgEl('text', { x: p.px0 - 8, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
      t.textContent = tlbl;
      svg.appendChild(t);
    });

    const bars = [
      { name: '(AB)C', val: p.vFast, cx: p.px0 + 53, cls: 'cs-bar-fast', valCls: 'cs-bar-val cs-bar-val-fast' },
      { name: 'A(BC)', val: p.vSlow, cx: p.px0 + 129, cls: 'cs-bar-slow', valCls: 'cs-bar-val cs-bar-val-slow' },
    ];
    bars.forEach((b) => {
      const topY = sy(b.val);
      const bh = Math.max(1.5, py1 - topY);
      const rect = svgEl('rect', {
        x: (b.cx - barW / 2).toFixed(1),
        y: (py1 - bh).toFixed(1),
        width: barW,
        height: bh.toFixed(1),
        class: b.cls,
      });
      const tip = svgEl('title');
      tip.textContent = `${b.name}: ${p.fmtVal(b.val)}`;
      rect.appendChild(tip);
      svg.appendChild(rect);

      const vLbl = svgEl('text', { x: b.cx.toFixed(1), y: (py1 - bh - 7).toFixed(1), 'text-anchor': 'middle', class: b.valCls });
      vLbl.textContent = p.fmtVal(b.val);
      svg.appendChild(vLbl);

      const cLbl = svgEl('text', { x: b.cx.toFixed(1), y: py1 + 18, 'text-anchor': 'middle', class: 'cs-tick' });
      cLbl.textContent = b.name;
      svg.appendChild(cLbl);
    });

    const fLbl = svgEl('text', { x: pMid.toFixed(1), y: 252, 'text-anchor': 'middle', class: 'cs-gap-label' });
    fLbl.textContent = p.foot;
    svg.appendChild(fLbl);
  });
}

function renderPerturbationSvg(svg, rec) {
  if (!svg || !rec || !Array.isArray(rec.entries) || !Array.isArray(rec.x2)) return;
  const { entries, x2 } = rec;
  const x0 = 64;
  const x1 = 492;
  const y0 = 20;
  const y1 = 223;
  const eMin = 1.00005;
  const eMax = 1.0003;
  const vMin = 0;
  const vMax = 2;

  const sx = (ev) => x0 + ((ev - eMin) / (eMax - eMin)) * (x1 - x0);
  const sy = (vv) => y1 - ((vv - vMin) / (vMax - vMin)) * (y1 - y0);

  svg.setAttribute('viewBox', '0 0 520 276');
  svg.innerHTML = '';
  svg.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

  [
    [0, '0'],
    [0.5, '0.5'],
    [1, '1'],
    [1.5, '1.5'],
    [2, '2'],
  ].forEach(([yt, ylbl]) => {
    const gy = sy(yt);
    svg.appendChild(svgEl('line', {
      x1: x0,
      y1: gy.toFixed(1),
      x2: x1,
      y2: gy.toFixed(1),
      class: yt === 0 || yt === 2 ? 'cs-axis' : 'cs-gridline',
    }));
    const t = svgEl('text', { x: x0 - 8, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
    t.textContent = ylbl;
    svg.appendChild(t);
  });

  [
    [1.00005, '1.00005'],
    [1.0001, '1.0001'],
    [1.00015, '1.00015'],
    [1.0002, '1.0002'],
    [1.00025, '1.00025'],
    [1.0003, '1.0003'],
  ].forEach(([et, elbl]) => {
    const gx = sx(et);
    svg.appendChild(svgEl('line', { x1: gx.toFixed(1), y1: y0, x2: gx.toFixed(1), y2: y1, class: 'cs-gridline' }));
    const t = svgEl('text', { x: gx.toFixed(1), y: y1 + 18, 'text-anchor': 'middle', class: 'cs-tick' });
    t.textContent = elbl;
    svg.appendChild(t);
  });

  const midY = (y0 + y1) / 2;
  const yTitle = svgEl('text', {
    x: 18,
    y: midY.toFixed(1),
    'text-anchor': 'middle',
    transform: `rotate(-90 18 ${midY.toFixed(1)})`,
    class: 'cs-axis-title',
  });
  yTitle.textContent = 'second coordinate x₂';
  svg.appendChild(yTitle);

  const xTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 264, 'text-anchor': 'middle', class: 'cs-axis-title' });
  xTitle.textContent = 'bottom-right entry of A';
  svg.appendChild(xTitle);

  const pts = entries.map((ev, idx) => `${sx(ev).toFixed(1)},${sy(x2[idx]).toFixed(1)}`).join(' ');
  svg.appendChild(svgEl('polyline', { points: pts, class: 'cs-line-numpy', fill: 'none' }));

  const dotA = svgEl('circle', { cx: sx(1.0001).toFixed(1), cy: sy(1).toFixed(1), r: '4.4', class: 'cs-dot-numpy' });
  const tipA = svgEl('title');
  tipA.textContent = 'A bottom-right = 1.0001: solution x = (1, 1)';
  dotA.appendChild(tipA);
  svg.appendChild(dotA);

  const lblA = svgEl('text', {
    x: (sx(1.0001) + 9).toFixed(1),
    y: (sy(1) - 9).toFixed(1),
    'text-anchor': 'start',
    class: 'cs-series-label cs-series-numpy',
  });
  lblA.textContent = '1.0001: x₂ = 1';
  svg.appendChild(lblA);

  const dotB = svgEl('circle', { cx: sx(1.0002).toFixed(1), cy: sy(0.5).toFixed(1), r: '4.4', class: 'cs-dot-loop' });
  const tipB = svgEl('title');
  tipB.textContent = 'A bottom-right = 1.0002: solution x = (1.5, 0.5)';
  dotB.appendChild(tipB);
  svg.appendChild(dotB);

  const lblB = svgEl('text', {
    x: (sx(1.0002) + 9).toFixed(1),
    y: (sy(0.5) - 9).toFixed(1),
    'text-anchor': 'start',
    class: 'cs-series-label cs-series-loop',
  });
  lblB.textContent = '1.0002: x₂ = 0.5';
  svg.appendChild(lblB);
}

function renderPcaByHandPanels(host, rec) {
  if (!host || !rec || !rec.example || !Array.isArray(rec.cloud)) return;
  const uid = Math.random().toString(36).slice(2, 7);
  const exPts = rec.example.points;
  const exQ1 = rec.example.q1;
  const { cloud, mean, eigvals, q1, q2 } = rec;

  const x0 = 40;
  const x1 = 244;
  const y0 = 28;
  const y1 = 191.2;
  const midY = (y0 + y1) / 2;

  host.innerHTML = '';

  const makeArrowMarker = (id, cls, size = '5.4') => {
    const m = svgEl('marker', {
      id,
      viewBox: '0 0 10 10',
      refX: '8',
      refY: '5',
      markerWidth: size,
      markerHeight: size,
      orient: 'auto-start-reverse',
    });
    m.appendChild(svgEl('path', { d: 'M 0 1.2 L 10 5 L 0 8.8 z', class: cls }));
    return m;
  };

  // Panel 1: Example 4.16 (exact 1:1 aspect ratio: 34 px per unit on both axes)
  const svg1 = svgEl('svg', {
    class: 'cs-chart cs-pca-panel',
    'data-pca-panel': 'example',
    viewBox: '0 0 256 236',
    role: 'img',
    'aria-label': 'Example 4.16: three points and first principal component line',
  });
  const defs1 = svgEl('defs');
  defs1.appendChild(makeArrowMarker(`pca-arr-ex-${uid}`, 'lm-arrow-ax'));
  svg1.appendChild(defs1);

  const sx1 = (vx) => x0 + (vx / 6) * (x1 - x0);
  const sy1 = (vy) => y1 - ((vy - -0.4) / 4.8) * (y1 - y0);

  const t1 = svgEl('text', { x: '142.0', y: 18, 'text-anchor': 'middle', class: 'cs-axis-title' });
  t1.textContent = 'Example 4.16 (3 points)';
  svg1.appendChild(t1);
  svg1.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

  [0, 1, 2, 3, 4].forEach((yt) => {
    const gy = sy1(yt);
    svg1.appendChild(svgEl('line', { x1: x0, y1: gy.toFixed(1), x2: x1, y2: gy.toFixed(1), class: 'cs-gridline' }));
    const lbl = svgEl('text', { x: x0 - 7, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
    lbl.textContent = String(yt);
    svg1.appendChild(lbl);
  });
  [0, 2, 4, 6].forEach((xt) => {
    const gx = sx1(xt);
    svg1.appendChild(svgEl('line', {
      x1: gx.toFixed(1),
      y1: y0,
      x2: gx.toFixed(1),
      y2: y1.toFixed(1),
      class: xt === 0 || xt === 6 ? 'cs-axis' : 'cs-gridline',
    }));
    const lbl = svgEl('text', { x: gx.toFixed(1), y: (y1 + 16.8).toFixed(1), 'text-anchor': 'middle', class: 'cs-tick' });
    lbl.textContent = String(xt);
    svg1.appendChild(lbl);
  });
  svg1.appendChild(svgEl('line', { x1: x0, y1: y0, x2: x1, y2: y0, class: 'cs-axis' }));
  svg1.appendChild(svgEl('line', { x1: x0, y1: y1.toFixed(1), x2: x1, y2: y1.toFixed(1), class: 'cs-axis' }));

  const y1Title = svgEl('text', {
    x: 13,
    y: midY.toFixed(1),
    'text-anchor': 'middle',
    transform: `rotate(-90 13 ${midY.toFixed(1)})`,
    class: 'cs-axis-title',
  });
  y1Title.textContent = 'x₂';
  svg1.appendChild(y1Title);
  const x1Title = svgEl('text', { x: '142.0', y: 228, 'text-anchor': 'middle', class: 'cs-axis-title' });
  x1Title.textContent = 'x₁';
  svg1.appendChild(x1Title);

  const mxEx = exPts.reduce((acc, p) => acc + p[0], 0) / exPts.length;
  const myEx = exPts.reduce((acc, p) => acc + p[1], 0) / exPts.length;
  const tLo = (0 - mxEx) / exQ1[0];
  const tHi = (6 - mxEx) / exQ1[0];
  svg1.appendChild(svgEl('line', {
    x1: sx1(0).toFixed(1),
    y1: sy1(myEx + tLo * exQ1[1]).toFixed(1),
    x2: sx1(6).toFixed(1),
    y2: sy1(myEx + tHi * exQ1[1]).toFixed(1),
    class: 'cs-pca-line',
  }));
  svg1.appendChild(svgEl('line', {
    x1: sx1(mxEx).toFixed(1),
    y1: sy1(myEx).toFixed(1),
    x2: sx1(mxEx + 1.5 * exQ1[0]).toFixed(1),
    y2: sy1(myEx + 1.5 * exQ1[1]).toFixed(1),
    class: 'cs-pca-axis1',
    'marker-end': `url(#pca-arr-ex-${uid})`,
  }));
  const exQ1Lbl = svgEl('text', { x: '160.0', y: '82.0', 'text-anchor': 'end', class: 'cs-series-label cs-series-loop' });
  exQ1Lbl.textContent = 'q₁';
  svg1.appendChild(exQ1Lbl);

  const ptOffsets = [
    [6, 15, 'start'],
    [6, 15, 'start'],
    [-5, -12, 'end'],
  ];
  exPts.forEach(([px, py], idx) => {
    const cx = sx1(px);
    const cy = sy1(py);
    const [dx, dy, anc] = ptOffsets[idx] || [6, 14, 'start'];
    const dot = svgEl('circle', { cx: cx.toFixed(1), cy: cy.toFixed(1), r: '4.2', class: 'cs-dot-numpy' });
    const tip = svgEl('title');
    tip.textContent = `Example 4.16 point (${fmt(px)}, ${fmt(py)})`;
    dot.appendChild(tip);
    svg1.appendChild(dot);

    const lbl = svgEl('text', { x: (cx + dx).toFixed(1), y: (cy + dy).toFixed(1), 'text-anchor': anc, class: 'cs-tick' });
    lbl.textContent = `(${fmt(px)}, ${fmt(py)})`;
    svg1.appendChild(lbl);
  });

  // Panel 2: Cloud of 200 points (exact 1:1 aspect ratio: 10.2 px per unit on both axes)
  const svg2 = svgEl('svg', {
    class: 'cs-chart cs-pca-panel',
    'data-pca-panel': 'cloud',
    viewBox: '0 0 256 236',
    role: 'img',
    'aria-label': '200-point cloud with principal axes along q1 and q2 scaled by the square roots of their eigenvalues',
  });
  const defs2 = svgEl('defs');
  defs2.append(
    makeArrowMarker(`pca-arr-cl1-${uid}`, 'lm-arrow-ax', '5.4'),
    makeArrowMarker(`pca-arr-cl2-${uid}`, 'lm-arrow-a2', '5.0')
  );
  svg2.appendChild(defs2);

  const sx2 = (vx) => x0 + ((vx - -10) / 20) * (x1 - x0);
  const sy2 = (vy) => y1 - ((vy - -8) / 16) * (y1 - y0);

  const t2 = svgEl('text', { x: '142.0', y: 18, 'text-anchor': 'middle', class: 'cs-axis-title' });
  t2.textContent = 'Cloud (200 points)';
  svg2.appendChild(t2);
  svg2.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

  [-8, -4, 0, 4, 8].forEach((yt) => {
    const gy = sy2(yt);
    svg2.appendChild(svgEl('line', {
      x1: x0,
      y1: gy.toFixed(1),
      x2: x1,
      y2: gy.toFixed(1),
      class: yt === -8 || yt === 8 ? 'cs-axis' : 'cs-gridline',
    }));
    const lbl = svgEl('text', { x: x0 - 7, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
    lbl.textContent = String(yt);
    svg2.appendChild(lbl);
  });
  [-10, -5, 0, 5, 10].forEach((xt) => {
    const gx = sx2(xt);
    svg2.appendChild(svgEl('line', {
      x1: gx.toFixed(1),
      y1: y0,
      x2: gx.toFixed(1),
      y2: y1.toFixed(1),
      class: xt === -10 || xt === 10 ? 'cs-axis' : 'cs-gridline',
    }));
    const lbl = svgEl('text', { x: gx.toFixed(1), y: (y1 + 16.8).toFixed(1), 'text-anchor': 'middle', class: 'cs-tick' });
    lbl.textContent = String(xt);
    svg2.appendChild(lbl);
  });

  const y2Title = svgEl('text', {
    x: 13,
    y: midY.toFixed(1),
    'text-anchor': 'middle',
    transform: `rotate(-90 13 ${midY.toFixed(1)})`,
    class: 'cs-axis-title',
  });
  y2Title.textContent = 'x₂';
  svg2.appendChild(y2Title);
  const x2Title = svgEl('text', { x: '142.0', y: 228, 'text-anchor': 'middle', class: 'cs-axis-title' });
  x2Title.textContent = 'x₁';
  svg2.appendChild(x2Title);

  cloud.forEach(([cx, cy]) => {
    svg2.appendChild(svgEl('circle', { cx: sx2(cx).toFixed(1), cy: sy2(cy).toFixed(1), r: '1.9', class: 'cs-pca-dot' }));
  });

  const axisScale = 0.145;
  const r1 = axisScale * Math.sqrt(Number(eigvals[1]));
  const r2 = axisScale * Math.sqrt(Number(eigvals[0]));
  const q1Tail = [sx2(mean[0] - r1 * q1[0]), sy2(mean[1] - r1 * q1[1])];
  const q1Head = [sx2(mean[0] + r1 * q1[0]), sy2(mean[1] + r1 * q1[1])];
  const q2Tail = [sx2(mean[0] - r2 * q2[0]), sy2(mean[1] - r2 * q2[1])];
  const q2Head = [sx2(mean[0] + r2 * q2[0]), sy2(mean[1] + r2 * q2[1])];

  svg2.appendChild(svgEl('line', {
    x1: q1Tail[0].toFixed(1),
    y1: q1Tail[1].toFixed(1),
    x2: q1Head[0].toFixed(1),
    y2: q1Head[1].toFixed(1),
    class: 'cs-pca-axis1',
    'marker-end': `url(#pca-arr-cl1-${uid})`,
  }));
  svg2.appendChild(svgEl('line', {
    x1: q2Tail[0].toFixed(1),
    y1: q2Tail[1].toFixed(1),
    x2: q2Head[0].toFixed(1),
    y2: q2Head[1].toFixed(1),
    class: 'cs-pca-axis2',
    'marker-end': `url(#pca-arr-cl2-${uid})`,
  }));
  svg2.appendChild(svgEl('circle', { cx: sx2(mean[0]).toFixed(1), cy: sy2(mean[1]).toFixed(1), r: '2.8', class: 'cs-pca-mean' }));

  svg2.appendChild(svgEl('line', {
    x1: q1Head[0].toFixed(1),
    y1: (q1Head[1] - 3).toFixed(1),
    x2: '198.0',
    y2: '66.0',
    class: 'cs-pca-leader',
  }));
  const q1ClLbl = svgEl('text', { x: '198.0', y: '62.0', 'text-anchor': 'middle', class: 'cs-series-label cs-series-loop' });
  q1ClLbl.textContent = 'q₁';
  svg2.appendChild(q1ClLbl);

  svg2.appendChild(svgEl('line', {
    x1: (q2Head[0] + 1).toFixed(1),
    y1: (q2Head[1] + 2.5).toFixed(1),
    x2: '154.5',
    y2: '149.0',
    class: 'cs-pca-leader',
  }));
  const q2ClLbl = svgEl('text', { x: '156.0', y: '154.0', 'text-anchor': 'start', class: 'cs-gap-label' });
  q2ClLbl.textContent = 'q₂';
  svg2.appendChild(q2ClLbl);

  host.append(svg1, svg2);
}

function renderLowRankImageSvg(svg, rec) {
  if (!svg || !rec || !Array.isArray(rec.err) || rec.err.length < 2) return;
  const { err } = rec;
  const x0 = 72;
  const x1 = 492;
  const y0 = 20;
  const y1 = 223;
  const nMax = err.length - 1;
  const logMin = -12;
  const logMax = 0;

  const sx = (kVal) => x0 + (kVal / nMax) * (x1 - x0);
  const sy = (ev) => {
    const clamped = Math.max(10 ** logMin, Math.min(10 ** logMax, ev));
    return y1 - ((Math.log10(clamped) - logMin) / (logMax - logMin)) * (y1 - y0);
  };

  svg.setAttribute('viewBox', '0 0 520 276');
  svg.innerHTML = '';
  svg.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

  for (let exp = -12; exp <= 0; exp += 2) {
    const gy = y1 - ((exp - logMin) / (logMax - logMin)) * (y1 - y0);
    svg.appendChild(svgEl('line', {
      x1: x0,
      y1: gy.toFixed(1),
      x2: x1,
      y2: gy.toFixed(1),
      class: exp === -12 || exp === 0 ? 'cs-axis' : 'cs-gridline',
    }));
    const t = svgEl('text', { x: x0 - 8, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
    t.textContent = exp === 0 ? '1' : `10${toSuperscript(exp)}`;
    svg.appendChild(t);
  }

  [0, 16, 32, 48, 64].forEach((kTick) => {
    const gx = sx(kTick);
    svg.appendChild(svgEl('line', {
      x1: gx.toFixed(1),
      y1: y0,
      x2: gx.toFixed(1),
      y2: y1,
      class: kTick === 0 || kTick === 64 ? 'cs-axis' : 'cs-gridline',
    }));
    const lbl = svgEl('text', { x: gx.toFixed(1), y: y1 + 18, 'text-anchor': 'middle', class: 'cs-tick' });
    lbl.textContent = String(kTick);
    svg.appendChild(lbl);
  });

  const midY = (y0 + y1) / 2;
  const yTitle = svgEl('text', {
    x: 16,
    y: midY.toFixed(1),
    'text-anchor': 'middle',
    transform: `rotate(-90 16 ${midY.toFixed(1)})`,
    class: 'cs-axis-title',
  });
  yTitle.textContent = 'relative error (log scale)';
  svg.appendChild(yTitle);

  const xTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 264, 'text-anchor': 'middle', class: 'cs-axis-title' });
  xTitle.textContent = 'rank k';
  svg.appendChild(xTitle);

  const pts = err.map((v, k) => `${sx(k).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
  svg.appendChild(svgEl('polyline', { points: pts, class: 'cs-line-numpy', fill: 'none' }));

  const markerSpecs = [
    [1, 0, 5.2, 84, 78, 84, 89, 'start'],
    [5, 3.5, -3.8, 120, 31, 123, 34, 'start'],
    [10, 2, 5, 148, 74, 148, 85, 'start'],
    [20, 3.5, -3.8, 218, 44, 221, 47, 'start'],
  ];
  markerSpecs.forEach(([mk, ldx, ldy, lx2, ly2, tx, ty, anc]) => {
    const px = sx(mk);
    const py = sy(err[mk]);
    svg.appendChild(svgEl('line', {
      x1: (px + ldx).toFixed(1),
      y1: (py + ldy).toFixed(1),
      x2: lx2.toFixed(1),
      y2: ly2.toFixed(1),
      class: 'cs-pca-leader',
    }));
    const dot = svgEl('circle', { cx: px.toFixed(1), cy: py.toFixed(1), r: '4.3', class: 'cs-dot-top' });
    const tip = svgEl('title');
    tip.textContent = `rank ${mk}: ${mk * (2 * nMax + 1)} numbers, relative error ${err[mk].toFixed(4)}`;
    dot.appendChild(tip);
    svg.appendChild(dot);

    const lbl = svgEl('text', { x: tx.toFixed(1), y: ty.toFixed(1), 'text-anchor': anc, class: 'cs-gap-label' });
    lbl.textContent = `k = ${mk}`;
    svg.appendChild(lbl);
  });
}

function renderSpectralGapSvg(svg, rec) {
  if (!svg || !rec || !rec.angles || !Array.isArray(rec.angles.A) || !Array.isArray(rec.angles.B)) return;
  const aVals = rec.angles.A;
  const bVals = rec.angles.B;
  const x0 = 72;
  const x1 = 492;
  const y0 = 20;
  const y1 = 223;
  const tMax = 30;
  const logMin = -8;
  const logMax = 2;

  const sx = (step) => x0 + (step / tMax) * (x1 - x0);
  const sy = (ang) => {
    const clamped = Math.max(10 ** logMin, Math.min(10 ** logMax, ang));
    return y1 - ((Math.log10(clamped) - logMin) / (logMax - logMin)) * (y1 - y0);
  };

  svg.setAttribute('viewBox', '0 0 520 276');
  svg.innerHTML = '';
  svg.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

  for (let exp = -8; exp <= 2; exp += 2) {
    const gy = y1 - ((exp - logMin) / (logMax - logMin)) * (y1 - y0);
    svg.appendChild(svgEl('line', {
      x1: x0,
      y1: gy.toFixed(1),
      x2: x1,
      y2: gy.toFixed(1),
      class: exp === -8 || exp === 2 ? 'cs-axis' : 'cs-gridline',
    }));
    const t = svgEl('text', { x: x0 - 8, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
    t.textContent = exp === 0 ? '1' : `10${toSuperscript(exp)}`;
    svg.appendChild(t);
  }

  [0, 5, 10, 15, 20, 25, 30].forEach((st) => {
    const gx = sx(st);
    svg.appendChild(svgEl('line', {
      x1: gx.toFixed(1),
      y1: y0,
      x2: gx.toFixed(1),
      y2: y1,
      class: st === 0 || st === 30 ? 'cs-axis' : 'cs-gridline',
    }));
    const lbl = svgEl('text', { x: gx.toFixed(1), y: y1 + 18, 'text-anchor': 'middle', class: 'cs-tick' });
    lbl.textContent = String(st);
    svg.appendChild(lbl);
  });

  const midY = (y0 + y1) / 2;
  const yTitle = svgEl('text', {
    x: 16,
    y: midY.toFixed(1),
    'text-anchor': 'middle',
    transform: `rotate(-90 16 ${midY.toFixed(1)})`,
    class: 'cs-axis-title',
  });
  yTitle.textContent = 'angle in degrees (log scale)';
  svg.appendChild(yTitle);

  const xTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 264, 'text-anchor': 'middle', class: 'cs-axis-title' });
  xTitle.textContent = 'step t';
  svg.appendChild(xTitle);

  const bPts = bVals.map((v, t) => `${sx(t).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
  svg.appendChild(svgEl('polyline', { points: bPts, class: 'cs-line-loop', fill: 'none' }));
  [0, 2, 5, 10, 15, 20, 25, 30].forEach((t) => {
    const dot = svgEl('circle', { cx: sx(t).toFixed(1), cy: sy(bVals[t]).toFixed(1), r: '3.5', class: 'cs-dot-loop' });
    const tip = svgEl('title');
    tip.textContent = `B, step ${t}: ${fmtPlain(bVals[t], 2)}°`;
    dot.appendChild(tip);
    svg.appendChild(dot);
  });
  const bLbl = svgEl('text', {
    x: sx(18).toFixed(1),
    y: (sy(bVals[18]) + 19).toFixed(1),
    'text-anchor': 'middle',
    class: 'cs-series-label cs-series-loop',
  });
  bLbl.textContent = 'B (λ₂/λ₁ = 0.95)';
  svg.appendChild(bLbl);

  const aPts = aVals.map((v, t) => `${sx(t).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
  svg.appendChild(svgEl('polyline', { points: aPts, class: 'cs-line-numpy', fill: 'none' }));
  [0, 2, 5, 10, 15, 20, 25, 30].forEach((t) => {
    const dot = svgEl('circle', { cx: sx(t).toFixed(1), cy: sy(aVals[t]).toFixed(1), r: '3.5', class: 'cs-dot-numpy' });
    const tip = svgEl('title');
    tip.textContent = `A, step ${t}: ${fmtPlain(aVals[t], 2)}°`;
    dot.appendChild(tip);
    svg.appendChild(dot);
  });
  const aLbl = svgEl('text', {
    x: (sx(17) + 14).toFixed(1),
    y: (sy(aVals[17]) - 4).toFixed(1),
    'text-anchor': 'start',
    class: 'cs-series-label cs-series-numpy',
  });
  aLbl.textContent = 'A (λ₂/λ₁ = 0.5)';
  svg.appendChild(aLbl);
}

function renderNewtonVsGdPanels(host, rec) {
  if (!host || !rec || !rec.runs) return;
  const runs = rec.runs;
  const lsNewton = runs['least squares, Newton'];
  const lsGd = runs['least squares, gradient descent'];
  const lrNewton = runs['logistic, Newton'];
  const lrGd = runs['logistic, gradient descent'];
  if (!Array.isArray(lsNewton) || !Array.isArray(lsGd) || !Array.isArray(lrNewton) || !Array.isArray(lrGd)) return;

  host.innerHTML = '';

  const x0 = 62;
  const x1 = 246;
  const y0 = 28;
  const y1 = 196;
  const logMin = -16;
  const logMax = 4;
  const midY = (y0 + y1) / 2;

  const sy = (val) => {
    const clamped = Math.max(10 ** logMin, Math.min(10 ** logMax, val));
    return y1 - ((Math.log10(clamped) - logMin) / (logMax - logMin)) * (y1 - y0);
  };

  function buildPanel(panelKey, titleText, ariaText, xMax, xTicks, newtonVals, gdVals, gdLabelPos, newtonLabelPos) {
    const svg = svgEl('svg', {
      class: 'cs-chart cs-pca-panel',
      'data-nvgd-panel': panelKey,
      viewBox: '0 0 258 240',
      role: 'img',
      'aria-label': ariaText,
    });
    const pTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 18, 'text-anchor': 'middle', class: 'cs-axis-title' });
    pTitle.textContent = titleText;
    svg.appendChild(pTitle);
    svg.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

    for (let exp = logMin; exp <= logMax; exp += 4) {
      const gy = y1 - ((exp - logMin) / (logMax - logMin)) * (y1 - y0);
      svg.appendChild(svgEl('line', {
        x1: x0,
        y1: gy.toFixed(1),
        x2: x1,
        y2: gy.toFixed(1),
        class: exp === logMin || exp === logMax ? 'cs-axis' : 'cs-gridline',
      }));
      const lbl = svgEl('text', { x: x0 - 6, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
      lbl.textContent = exp === 0 ? '1' : `10${toSuperscript(exp)}`;
      svg.appendChild(lbl);
    }

    const sx = (step) => x0 + (step / xMax) * (x1 - x0);
    xTicks.forEach((xt) => {
      const gx = sx(xt);
      svg.appendChild(svgEl('line', {
        x1: gx.toFixed(1),
        y1: y0,
        x2: gx.toFixed(1),
        y2: y1,
        class: xt === 0 || xt === xMax ? 'cs-axis' : 'cs-gridline',
      }));
      const lbl = svgEl('text', { x: gx.toFixed(1), y: y1 + 17, 'text-anchor': 'middle', class: 'cs-tick' });
      lbl.textContent = String(xt);
      svg.appendChild(lbl);
    });

    const yAxisTitle = svgEl('text', {
      x: 12,
      y: midY.toFixed(1),
      'text-anchor': 'middle',
      transform: `rotate(-90 12 ${midY.toFixed(1)})`,
      class: 'cs-axis-title',
    });
    yAxisTitle.textContent = 'gradient size (log scale)';
    svg.appendChild(yAxisTitle);

    const xAxisTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 232, 'text-anchor': 'middle', class: 'cs-axis-title' });
    xAxisTitle.textContent = 'step t';
    svg.appendChild(xAxisTitle);

    const denom = Math.max(1, gdVals.length - 1);
    const sxIdx = (idx) => x0 + (idx / denom) * (x1 - x0);

    const gdPts = gdVals.map((v, idx) => `${sxIdx(idx).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
    svg.appendChild(svgEl('polyline', { points: gdPts, class: 'cs-line-numpy', fill: 'none' }));

    const nwPts = newtonVals.map((v, idx) => `${sxIdx(idx).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
    svg.appendChild(svgEl('polyline', { points: nwPts, class: 'cs-line-loop', fill: 'none' }));

    const gdLbl = svgEl('text', {
      x: gdLabelPos[0].toFixed(1),
      y: gdLabelPos[1].toFixed(1),
      'text-anchor': gdLabelPos[2],
      class: 'cs-series-label cs-series-numpy',
    });
    gdLbl.textContent = 'gradient descent';
    svg.appendChild(gdLbl);

    const nwLbl = svgEl('text', {
      x: newtonLabelPos[0].toFixed(1),
      y: newtonLabelPos[1].toFixed(1),
      'text-anchor': newtonLabelPos[2],
      class: 'cs-series-label cs-series-loop',
    });
    nwLbl.textContent = 'Newton';
    svg.appendChild(nwLbl);

    return svg;
  }

  host.appendChild(
    buildPanel(
      'least-squares',
      'Least squares',
      'Least squares: gradient size on a log scale over steps 0 to 30 for Newton and gradient descent',
      30,
      [0, 10, 20, 30],
      lsNewton.slice(0, 31),
      lsGd.slice(0, 31),
      [138, 78, 'start'],
      [76, 166, 'start']
    )
  );
  host.appendChild(
    buildPanel(
      'logistic',
      'Logistic regression',
      'Logistic regression: gradient size on a log scale over steps 0 to 1000 for Newton and gradient descent',
      1000,
      [0, 250, 500, 750, 1000],
      lrNewton,
      lrGd,
      [154, 92, 'middle'],
      [78, 174, 'start']
    )
  );
}

function renderKappaStepsSvg(svg, rec) {
  if (!svg || !rec || !Array.isArray(rec.kappas) || !Array.isArray(rec.steps)) return;
  const kappas = rec.kappas;
  const steps = rec.steps;
  const x0 = 72;
  const x1 = 492;
  const y0 = 20;
  const y1 = 223;
  const logKMin = 0;
  const logKMax = 3;
  const logSMin = 1;
  const logSMax = 5;

  const sx = (kv) => x0 + ((Math.log10(kv) - logKMin) / (logKMax - logKMin)) * (x1 - x0);
  const sy = (sv) => y1 - ((Math.log10(sv) - logSMin) / (logSMax - logSMin)) * (y1 - y0);

  svg.setAttribute('viewBox', '0 0 520 276');
  svg.innerHTML = '';
  svg.appendChild(svgEl('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'cs-plot-bg' }));

  for (let exp = logSMin; exp <= logSMax; exp += 1) {
    const gy = y1 - ((exp - logSMin) / (logSMax - logSMin)) * (y1 - y0);
    svg.appendChild(svgEl('line', {
      x1: x0,
      y1: gy.toFixed(1),
      x2: x1,
      y2: gy.toFixed(1),
      class: exp === logSMin || exp === logSMax ? 'cs-axis' : 'cs-gridline',
    }));
    const lbl = svgEl('text', { x: x0 - 8, y: (gy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'cs-tick' });
    lbl.textContent = exp === 1 ? '10' : `10${toSuperscript(exp)}`;
    svg.appendChild(lbl);
  }

  for (let exp = logKMin; exp <= logKMax; exp += 1) {
    const gx = x0 + ((exp - logKMin) / (logKMax - logKMin)) * (x1 - x0);
    svg.appendChild(svgEl('line', {
      x1: gx.toFixed(1),
      y1: y0,
      x2: gx.toFixed(1),
      y2: y1,
      class: exp === logKMin || exp === logKMax ? 'cs-axis' : 'cs-gridline',
    }));
    const lbl = svgEl('text', { x: gx.toFixed(1), y: y1 + 18, 'text-anchor': 'middle', class: 'cs-tick' });
    lbl.textContent = exp === 0 ? '1' : exp === 1 ? '10' : `10${toSuperscript(exp)}`;
    svg.appendChild(lbl);
  }

  const midY = (y0 + y1) / 2;
  const yTitle = svgEl('text', {
    x: 16,
    y: midY.toFixed(1),
    'text-anchor': 'middle',
    transform: `rotate(-90 16 ${midY.toFixed(1)})`,
    class: 'cs-axis-title',
  });
  yTitle.textContent = 'steps (log scale)';
  svg.appendChild(yTitle);

  const xTitle = svgEl('text', { x: ((x0 + x1) / 2).toFixed(1), y: 264, 'text-anchor': 'middle', class: 'cs-axis-title' });
  xTitle.textContent = 'condition number κ (log scale)';
  svg.appendChild(xTitle);

  const pts = kappas.map((kv, idx) => `${sx(kv).toFixed(1)},${sy(steps[idx]).toFixed(1)}`).join(' ');
  svg.appendChild(svgEl('polyline', { points: pts, class: 'cs-line-numpy', fill: 'none' }));

  kappas.forEach((kv, idx) => {
    const sv = steps[idx];
    const px = sx(kv);
    const py = sy(sv);
    const isEx = kv === 10;
    if (isEx) {
      svg.appendChild(svgEl('line', {
        x1: (px + 4).toFixed(1),
        y1: (py + 3.5).toFixed(1),
        x2: '236.0',
        y2: '185.0',
        class: 'cs-pca-leader',
      }));
      const callout = svgEl('text', { x: '240.0', y: '188.5', 'text-anchor': 'start', class: 'cs-gap-label' });
      callout.textContent = `Example 6.28: ${sv} steps`;
      svg.appendChild(callout);
    }
    const dot = svgEl('circle', {
      cx: px.toFixed(1),
      cy: py.toFixed(1),
      r: isEx ? '4.8' : '3.8',
      class: isEx ? 'cs-dot-top' : 'cs-dot-numpy',
    });
    const tip = svgEl('title');
    tip.textContent = `κ = ${kv}: ${sv.toLocaleString('en-US')} steps (${(sv / kv).toFixed(1)} per unit of κ)`;
    dot.appendChild(tip);
    svg.appendChild(dot);
  });
}

async function initSingleSessionChart(el) {
  if (!el || el.dataset.chartMounted === 'true') return;
  el.dataset.chartMounted = 'true';
  const kind = el.dataset.chart;
  if (kind === 'loop-vs-numpy') {
    const rec = await fetchJsonAsset('./loop_vs_numpy.json');
    if (rec && rec.rows) renderLoopVsNumpySvg(el, rec.rows);
  } else if (kind === 'small-p') {
    const rec = await fetchJsonAsset('./small_p.json');
    if (rec && rec.rows) renderSmallPSvg(el, rec.rows);
  } else if (kind === 'similarity-search') {
    const rec = await fetchJsonAsset('./similarity_search.json');
    if (rec && rec.points) renderSimilaritySearchSvg(el, rec.points);
  } else if (kind === 'three-best-constants') {
    const rec = await fetchJsonAsset('./three_best_constants.json');
    if (rec && rec.w) renderThreeBestConstantsSvg(el, rec);
  } else if (kind === 'ls-gd') {
    const rec = await fetchJsonAsset('./ls_gd.json');
    if (rec && rec.curves) renderLsGdSvg(el, rec);
  } else if (kind === 'anisotropic-gd') {
    const rec = await fetchJsonAsset('./anisotropic_gd.json');
    if (rec && rec.vals) renderAnisotropicGdSvg(el, rec);
  } else if (kind === 'chain-order') {
    const rec = await fetchJsonAsset('./chain_order.json');
    if (rec && rec.mults) renderChainOrderSvg(el, rec);
  } else if (kind === 'perturbation') {
    const rec = await fetchJsonAsset('./perturbation.json');
    if (rec && rec.entries) renderPerturbationSvg(el, rec);
  } else if (kind === 'pca-by-hand') {
    const rec = await fetchJsonAsset('./pca_by_hand.json');
    if (rec && rec.example) renderPcaByHandPanels(el, rec);
  } else if (kind === 'low-rank-image') {
    const rec = await fetchJsonAsset('./low_rank_image.json');
    if (rec && rec.err) renderLowRankImageSvg(el, rec);
  } else if (kind === 'spectral-gap') {
    const rec = await fetchJsonAsset('./spectral_gap.json');
    if (rec && rec.angles) renderSpectralGapSvg(el, rec);
  } else if (kind === 'newton-vs-gd') {
    const rec = await fetchJsonAsset('./newton_vs_gd.json');
    if (rec && rec.runs) renderNewtonVsGdPanels(el, rec);
  } else if (kind === 'kappa-steps') {
    const rec = await fetchJsonAsset('./kappa_steps.json');
    if (rec && rec.kappas) renderKappaStepsSvg(el, rec);
  }
}

async function initCodeSessionChart() {
  const miniSvg = document.querySelector('[data-mini-chart="loop-vs-numpy"]');
  if (miniSvg) {
    const rec = await fetchJsonAsset('./loop_vs_numpy.json');
    if (rec && rec.rows) {
      renderLoopVsNumpyMiniSvg(miniSvg, rec.rows);
    }
  }
  const eagerCharts = Array.from(document.querySelectorAll('[data-chart]')).filter(
    (el) => !el.closest('[data-gallery-item]')
  );
  await Promise.all(eagerCharts.map((el) => initSingleSessionChart(el)));
}

/* ==========================================================================
 * 6. Desktop Station Pinning & Section-in-View Errata Prefill
 * ========================================================================== */
function buildErrataHref(whereLabel) {
  const encoded = encodeURIComponent(whereLabel).replace(/%20/g, '+');
  return `${ERRATA_BASE}&edition=Web+edition&where=${encoded}&title=%5BErrata%5D+${encoded}`;
}

function initScrollSync() {
  const stations = Array.from(document.querySelectorAll('[data-station]'));
  const errataLink = document.querySelector('[data-errata-link]');
  const currentSecLink = document.querySelector('[data-current-section]');
  const headings = Array.from(
    document.querySelectorAll('article.book-text h2[id^="sec-"], article.book-text h3[id^="sec-"]')
  ).map((el) => {
    const numEl = el.querySelector('.sec-num');
    const num = numEl ? numEl.textContent.trim() : '';
    const rawTitle = (el.dataset.title || el.textContent).replace(/\s+/g, ' ').trim();
    const label = num ? `Section ${num}` : rawTitle;
    const whereLabel = num ? `Section ${num}` : rawTitle;
    return { el, id: el.id, num, label, whereLabel };
  });
  const tocNav = document.getElementById('wb-toc-nav');
  const tocLinks = Array.from(document.querySelectorAll('#wb-toc-nav a[href^="#sec-"]'));

  if (stations.length === 0 && !errataLink && headings.length === 0) return null;

  const bar = document.querySelector('.bp-bar');
  const pairs = stations.map((station) => ({
    station,
    panel: station.querySelector('.wb-station-panel') || station,
    anchor: document.getElementById(station.dataset.anchor || ''),
  }));

  let ticking = false;
  let lastActiveId = null;

  function keepTocLinkInView(activeLink, instant = false) {
    if (!tocNav || !activeLink) return;
    if (tocNav.scrollHeight <= tocNav.clientHeight) return;
    const navRect = tocNav.getBoundingClientRect();
    if (navRect.height <= 0) return;
    const linkRect = activeLink.getBoundingClientRect();
    const linkTop = linkRect.top - navRect.top + tocNav.scrollTop;
    const linkBottom = linkTop + linkRect.height;
    const pad = 28;
    const viewTop = tocNav.scrollTop + pad;
    const viewBottom = tocNav.scrollTop + tocNav.clientHeight - pad;
    if (linkTop < viewTop || linkBottom > viewBottom) {
      const maxScroll = Math.max(0, tocNav.scrollHeight - tocNav.clientHeight);
      const target = Math.max(0, Math.min(maxScroll, linkTop - tocNav.clientHeight / 2 + linkRect.height / 2));
      tocNav.scrollTo({
        top: target,
        behavior: instant || prefersReducedMotion() ? 'auto' : 'smooth',
      });
    }
  }

  function sync(forceTocScroll = false) {
    ticking = false;
    const barH = bar ? Math.round(bar.getBoundingClientRect().height) : 52;
    document.documentElement.style.setProperty('--bar-h', `${barH}px`);

    if (headings.length > 0) {
      let active = headings[0];
      if (window.scrollY > 8) {
        const threshold = barH + Math.min(180, Math.round(window.innerHeight * 0.28));
        for (const h of headings) {
          if (h.el.getBoundingClientRect().top <= threshold) {
            active = h;
          }
        }
        const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 8;
        if (atBottom) {
          const last = headings[headings.length - 1];
          const rect = last.el.getBoundingClientRect();
          if (rect.top < window.innerHeight * 0.75) {
            active = last;
          }
        }
      }

      if (errataLink) {
        errataLink.setAttribute('href', buildErrataHref(active.whereLabel));
      }
      if (currentSecLink) {
        currentSecLink.textContent = active.label;
        currentSecLink.setAttribute('href', `#${active.id}`);
      }
      let activeTocLink = null;
      tocLinks.forEach((a) => {
        if (a.getAttribute('href') === `#${active.id}`) {
          a.setAttribute('aria-current', 'location');
          activeTocLink = a;
        } else {
          a.removeAttribute('aria-current');
        }
      });

      if (activeTocLink && (forceTocScroll === true || active.id !== lastActiveId)) {
        const isFirstSync = lastActiveId === null;
        lastActiveId = active.id;
        keepTocLinkInView(activeTocLink, isFirstSync || forceTocScroll === true);
      }
    }

    if (pairs.length > 0) {
      const isDesktop = window.matchMedia('(min-width: 1080px)').matches;
      if (!isDesktop) {
        pairs.forEach(({ station, anchor }) => {
          station.classList.remove('is-pinned');
          if (anchor) anchor.classList.remove('is-pinned');
        });
      } else {
        const stickyTop = barH + 14;
        pairs.forEach(({ station, panel, anchor }) => {
          const sRect = station.getBoundingClientRect();
          const pRect = panel.getBoundingClientRect();
          const pinned = sRect.top <= stickyTop + 4 && pRect.bottom > stickyTop + 20 && sRect.bottom > stickyTop + 24;
          station.classList.toggle('is-pinned', pinned);
          if (anchor) anchor.classList.toggle('is-pinned', pinned);
        });
      }
    }
  }

  function requestSync() {
    if (!ticking) {
      ticking = true;
      window.requestAnimationFrame(() => sync(false));
    }
  }

  window.addEventListener('scroll', requestSync, { passive: true });
  window.addEventListener('resize', () => sync(true));
  window.addEventListener('hashchange', () => sync(true));
  sync(true);
  return sync;
}

/* ==========================================================================
 * 7. Chapter Search ([data-search]): Cmd-K, Ctrl-K, or "/", Esc closes
 * ========================================================================== */
function expandSearchAliases(str) {
  return str
    .replace(/ℓ₂/g, 'ℓ₂ l2 ell2 l_2')
    .replace(/ℓ₁/g, 'ℓ₁ l1 ell1 l_1')
    .replace(/ℓ∞/g, 'ℓ∞ linf linfty l_inf');
}

function initChapterSearch(searchBackdrop) {
  const input = searchBackdrop.querySelector('input[type="search"]');
  const resultsList = searchBackdrop.querySelector('[data-search-results]');
  const closeBtn = searchBackdrop.querySelector('[data-close-search]');
  const article = document.querySelector('article.book-text');
  if (!input || !resultsList || !article) return;

  const items = [];
  const walker = article.querySelectorAll(
    'h2[id], h3[id], h4[id], .book-env[id], .book-example[id], figure.book-figure[id], figure.book-table-wrap[id], figure.book-algorithm[id], [data-station][id], [data-code-session][id]'
  );

  const seenIds = new Set();
  walker.forEach((el) => {
    if (!el.id || seenIds.has(el.id)) return;
    seenIds.add(el.id);

    if (el.matches('h2[id], h3[id], h4[id]')) {
      const numEl = el.querySelector('.sec-num');
      const num = numEl ? numEl.textContent.trim() : '';
      let title = el.dataset.title || '';
      if (!title) {
        const full = el.textContent.replace(/\s+/g, ' ').trim();
        title = num && full.startsWith(num) ? full.slice(num.length).trim() : full;
      }
      const badge = num ? `Section ${num}` : el.tagName === 'H4' ? 'Subheading' : 'Section';
      items.push({
        id: el.id,
        badge,
        title,
        haystack: expandSearchAliases(`${badge} ${num} ${title}`).toLowerCase(),
      });
    } else if (el.matches('.book-env[id], .book-example[id]')) {
      const kind = el.dataset.envKind || 'Example';
      const num = el.dataset.envNum || '';
      let badge = num ? `${kind} ${num}` : kind;
      let title = el.dataset.envTitle || '';
      if (!num || !title) {
        const lbl = el.querySelector('.ex-label');
        const raw = lbl ? lbl.textContent.replace(/\s+/g, ' ').trim() : el.id;
        const m = raw.match(/^([A-Za-z]+\s+[\d.]+)\s*\((.+)\)\.?$/);
        if (m) {
          badge = m[1];
          title = title || m[2];
        } else {
          badge = raw.replace(/\.$/, '');
          title = title || badge;
        }
      }
      items.push({
        id: el.id,
        badge,
        title,
        haystack: expandSearchAliases(`${badge} ${title}`).toLowerCase(),
      });
    } else if (el.matches('figure.book-figure[id]')) {
      const cap = el.querySelector(':scope > figcaption') || el.querySelector('figcaption');
      const strong = cap ? cap.querySelector('strong') : null;
      const badge = el.dataset.badge || (strong ? strong.textContent.replace(':', '').trim() : el.id);
      let title = el.dataset.title || '';
      if (!title) {
        const img = el.querySelector(':scope > img') || el.querySelector('img');
        const altTitle = img ? img.getAttribute('alt') || '' : '';
        title = altTitle.replace(/^Figure\s+[\d.()a-z]+:\s*/i, '').trim();
      }
      items.push({
        id: el.id,
        badge,
        title,
        haystack: expandSearchAliases(`${badge} ${title}`).toLowerCase(),
      });
    } else if (el.matches('figure.book-table-wrap[id], figure.book-algorithm[id]')) {
      const cap = el.querySelector(':scope > figcaption') || el.querySelector('figcaption');
      const strong = cap ? cap.querySelector('strong') : null;
      const badge = strong ? strong.textContent.replace(':', '').trim() : el.id;
      const title = el.dataset.title || (cap ? cap.textContent.replace(/\s+/g, ' ').trim() : badge);
      items.push({
        id: el.id,
        badge,
        title,
        haystack: expandSearchAliases(`${badge} ${title}`).toLowerCase(),
      });
    } else if (el.hasAttribute('data-station')) {
      const anchorLabel = el.dataset.stationLabel || '';
      const stTitle = el.dataset.stationTitle || '';
      const badge = anchorLabel ? `Workbench · ${anchorLabel}` : 'Workbench';
      items.push({
        id: el.id,
        badge,
        title: stTitle,
        haystack: expandSearchAliases(`workbench ${anchorLabel} ${stTitle}`).toLowerCase(),
      });
    } else if (el.hasAttribute('data-code-session')) {
      const eyebrow = el.querySelector('.cs-eyebrow');
      const h = el.querySelector('.cs-title');
      const badge = eyebrow ? eyebrow.textContent.replace(/\s+/g, ' ').trim() : 'Code session';
      const title = h ? h.textContent.replace(/\s+/g, ' ').trim() : el.dataset.codeSession;
      items.push({
        id: el.id,
        badge,
        title,
        haystack: `${badge} ${title} ${el.dataset.codeSession}`.toLowerCase(),
      });
    }
  });

  let filtered = [...items];
  let activeIdx = 0;
  let lastFocused = null;

  function renderResults() {
    resultsList.innerHTML = '';
    if (filtered.length === 0) {
      const li = document.createElement('li');
      li.className = 'search-empty';
      li.textContent = 'No matching item in this chapter.';
      resultsList.appendChild(li);
      return;
    }
    filtered.forEach((item, idx) => {
      const li = document.createElement('li');
      const a = document.createElement('a');
      a.href = `#${item.id}`;
      a.className = `search-item${idx === activeIdx ? ' is-selected' : ''}`;
      a.setAttribute('role', 'option');
      a.setAttribute('aria-selected', idx === activeIdx ? 'true' : 'false');

      const bSpan = document.createElement('span');
      bSpan.className = 'search-badge';
      bSpan.textContent = item.badge;
      const tSpan = document.createElement('span');
      tSpan.className = 'search-title';
      tSpan.textContent = item.title;
      a.append(bSpan, tSpan);

      a.addEventListener('click', (e) => {
        e.preventDefault();
        jumpTo(item.id);
      });
      li.appendChild(a);
      resultsList.appendChild(li);
    });
  }

  function updateFilter() {
    const q = input.value.trim().toLowerCase();
    const tokens = q ? q.split(/\s+/) : [];
    filtered = items.filter((it) => tokens.every((tk) => it.haystack.includes(tk)));
    activeIdx = 0;
    renderResults();
  }

  function openSearch() {
    if (!searchBackdrop.hidden) {
      input.focus();
      input.select();
      return;
    }
    lastFocused = document.activeElement;
    searchBackdrop.hidden = false;
    searchBackdrop.setAttribute('aria-hidden', 'false');
    input.value = '';
    updateFilter();
    input.focus();
  }

  function closeSearch(restoreFocus = true) {
    if (searchBackdrop.hidden) return;
    searchBackdrop.hidden = true;
    searchBackdrop.setAttribute('aria-hidden', 'true');
    if (restoreFocus && lastFocused && typeof lastFocused.focus === 'function') {
      lastFocused.focus();
    }
  }

  function jumpTo(targetId) {
    closeSearch(false);
    const el = document.getElementById(targetId);
    if (el) {
      el.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'start' });
      history.replaceState(null, '', `#${targetId}`);
    }
  }

  input.addEventListener('input', updateFilter);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      if (filtered.length > 0) {
        activeIdx = (activeIdx + 1) % filtered.length;
        renderResults();
      }
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      if (filtered.length > 0) {
        activeIdx = (activeIdx - 1 + filtered.length) % filtered.length;
        renderResults();
      }
    } else if (e.key === 'Enter') {
      e.preventDefault();
      if (filtered[activeIdx]) {
        jumpTo(filtered[activeIdx].id);
      }
    }
  });

  if (closeBtn) closeBtn.addEventListener('click', () => closeSearch(true));
  searchBackdrop.addEventListener('click', (e) => {
    if (e.target === searchBackdrop) closeSearch(true);
  });

  document.querySelectorAll('[data-open-search]').forEach((btn) => {
    btn.addEventListener('click', openSearch);
  });

  document.addEventListener('keydown', (e) => {
    const tag = e.target && e.target.tagName ? e.target.tagName.toLowerCase() : '';
    const editable =
      tag === 'input' ||
      tag === 'textarea' ||
      tag === 'select' ||
      Boolean(e.target && e.target.isContentEditable);

    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (searchBackdrop.hidden) openSearch();
      else closeSearch(true);
      return;
    }
    if (e.key === '/' && !editable && !e.metaKey && !e.ctrlKey && !e.altKey && searchBackdrop.hidden) {
      e.preventDefault();
      openSearch();
      return;
    }
    if (e.key === 'Escape' && !searchBackdrop.hidden) {
      e.preventDefault();
      closeSearch(true);
    }
  });
}

/* ==========================================================================
 * 8. Live Vector Stage ([data-hero-stage]) for Hub & Landing Pages
 * ========================================================================== */
function initHeroStage(container) {
  let phase = 0.55;
  let paused = prefersReducedMotion();
  let rafId = null;

  const svg = svgEl('svg', {
    viewBox: '0 0 320 220',
    class: 'hero-stage-svg',
    role: 'img',
    'aria-label': 'Interactive inner product preview showing vectors x, y, and projection',
  });

  const cx = 160;
  const cy = 128;
  const sc = 26;
  const toP = ([vx, vy]) => [cx + vx * sc, cy - vy * sc];

  for (let k = -5; k <= 5; k += 1) {
    const [gx] = toP([k, 0]);
    svg.appendChild(svgEl('line', { x1: gx, y1: 14, x2: gx, y2: 206, class: k === 0 ? 'hs-axis' : 'hs-grid' }));
  }
  for (let k = -3; k <= 4; k += 1) {
    const [, gy] = toP([0, k]);
    svg.appendChild(svgEl('line', { x1: 16, y1: gy, x2: 304, y2: gy, class: k === 0 ? 'hs-axis' : 'hs-grid' }));
  }

  const drop = svgEl('line', { class: 'hs-drop' });
  const projL = svgEl('line', { class: 'hs-proj' });
  const yL = svgEl('line', { class: 'hs-y' });
  const xL = svgEl('line', { class: 'hs-x' });
  const xDot = svgEl('circle', { r: '5', class: 'hs-x-dot' });
  const yDot = svgEl('circle', { r: '5', class: 'hs-y-dot' });
  svg.append(drop, projL, yL, xL, yDot, xDot);

  const bar = document.createElement('div');
  bar.className = 'hero-stage-bar';
  bar.innerHTML = `
    <span class="hero-stage-readout" data-hs-readout></span>
    <button type="button" class="hero-stage-toggle" data-hs-toggle></button>
  `;
  container.append(svg, bar);

  const readout = bar.querySelector('[data-hs-readout]');
  const toggleBtn = bar.querySelector('[data-hs-toggle]');
  const yFixed = [3.2, 0.8];

  function drawFrame() {
    const xVec = [Number((2.8 * Math.cos(phase)).toFixed(2)), Number((2.6 * Math.sin(phase) + 0.8).toFixed(2))];
    const pr = projection(xVec, yFixed) || [0, 0];
    const d = dot(xVec, yFixed);
    const ang = angleDegrees(xVec, yFixed);

    const [ox, oy] = toP([0, 0]);
    const [xx, xy] = toP(xVec);
    const [yx, yy] = toP(yFixed);
    const [px, py] = toP(pr);

    xL.setAttribute('x1', ox); xL.setAttribute('y1', oy); xL.setAttribute('x2', xx); xL.setAttribute('y2', xy);
    yL.setAttribute('x1', ox); yL.setAttribute('y1', oy); yL.setAttribute('x2', yx); yL.setAttribute('y2', yy);
    projL.setAttribute('x1', ox); projL.setAttribute('y1', oy); projL.setAttribute('x2', px); projL.setAttribute('y2', py);
    drop.setAttribute('x1', xx); drop.setAttribute('y1', xy); drop.setAttribute('x2', px); drop.setAttribute('y2', py);
    xDot.setAttribute('cx', xx); xDot.setAttribute('cy', xy);
    yDot.setAttribute('cx', yx); yDot.setAttribute('cy', yy);

    readout.textContent = `<x, y> = ${fmt(d, 1)}  |  angle = ${fmt(ang, 0)} deg`;
    toggleBtn.textContent = paused ? 'Animate vectors' : 'Pause motion';
  }

  function tick() {
    if (!paused) {
      phase += 0.012;
      drawFrame();
      rafId = window.requestAnimationFrame(tick);
    }
  }

  toggleBtn.addEventListener('click', () => {
    paused = !paused;
    if (!paused) {
      rafId = window.requestAnimationFrame(tick);
    } else if (rafId) {
      window.cancelAnimationFrame(rafId);
      rafId = null;
    }
    drawFrame();
  });

  drawFrame();
  if (!paused) {
    rafId = window.requestAnimationFrame(tick);
  }
}

/* ==========================================================================
 * 9. Phone Chapter Index "Contents" Toggle ([data-toc-toggle], < 1080px)
 * ========================================================================== */
function initTocToggle() {
  const toggleBtn = document.querySelector('[data-toc-toggle]');
  if (!toggleBtn) return;
  const rail = toggleBtn.closest('.wb-toc-rail');
  const navId = toggleBtn.getAttribute('aria-controls');
  const nav = navId ? document.getElementById(navId) : null;

  toggleBtn.addEventListener('click', () => {
    const expanded = toggleBtn.getAttribute('aria-expanded') === 'true';
    toggleBtn.setAttribute('aria-expanded', expanded ? 'false' : 'true');
    if (!expanded) {
      fitWideMathNowrap();
    }
  });

  if (nav) {
    nav.querySelectorAll('a[href^="#"]').forEach((link) => {
      link.addEventListener('click', () => {
        if (window.matchMedia('(max-width: 1079.98px)').matches) {
          toggleBtn.setAttribute('aria-expanded', 'false');
        }
      });
    });
  }

  document.addEventListener('keydown', (e) => {
    if (
      e.key === 'Escape' &&
      toggleBtn.getAttribute('aria-expanded') === 'true' &&
      window.matchMedia('(max-width: 1079.98px)').matches
    ) {
      const searchOpen = document.querySelector('[data-search]:not([hidden])');
      if (searchOpen) return;
      toggleBtn.setAttribute('aria-expanded', 'false');
      if (rail && rail.contains(document.activeElement)) {
        toggleBtn.focus();
      }
    }
  });
}

/* ==========================================================================
 * Bootstrap
 * ========================================================================== */
const WIDGET_INITIALIZERS = {
  'inner-product': initInnerProductWidget,
  'linear-combination': initLinearCombinationWidget,
  'quadratic-contours': initQuadraticContoursWidget,
  'norm-balls': initNormBallsWidget,
  'gd-1d': initGd1dWidget,
  'taylor-1d': initTaylorWidget,
  'gd-2d': initGd2dWidget,
  'autodiff-diamond': initAutodiffDiamondWidget,
  'linear-map': initLinearMapWidget,
  'eigen-directions': initEigenDirectionsWidget,
  'svd-image': initSvdImageWidget,
  'power-method': initPowerMethodWidget,
  'hessian-landscape': initHessianLandscapeWidget,
};

function mountGalleryTarget(el) {
  if (!el || el.dataset.galleryMounted === 'true') return;
  el.dataset.galleryMounted = 'true';
  const wType = el.dataset.widget;
  if (wType && WIDGET_INITIALIZERS[wType]) {
    WIDGET_INITIALIZERS[wType](el);
  } else if (el.hasAttribute('data-codebox')) {
    initCodeBox(el);
  } else if (el.hasAttribute('data-chart')) {
    initSingleSessionChart(el);
  }
}

function initLazyGalleryFigures() {
  const targets = Array.from(
    document.querySelectorAll(
      '[data-gallery-item] [data-widget], [data-gallery-item] [data-codebox], [data-gallery-item] [data-chart]'
    )
  );
  if (targets.length === 0) return;

  const pending = new Set(targets);
  const marginPx = Math.max(600, Math.min(1000, Math.round(window.innerHeight || 900)));
  const initScrollY = window.scrollY || window.pageYOffset || 0;
  const initVh = window.innerHeight || 900;
  let minBandDocY = initScrollY - marginPx;
  let maxBandDocY = initScrollY + initVh + marginPx;

  const observer =
    typeof window !== 'undefined' && typeof window.IntersectionObserver === 'function'
      ? new window.IntersectionObserver(
          (entries) => {
            entries.forEach((entry) => {
              if (entry.isIntersecting) {
                observer.unobserve(entry.target);
                pending.delete(entry.target);
                mountGalleryTarget(entry.target);
              }
            });
            checkNearViewport();
          },
          { root: null, rootMargin: `${marginPx}px 0px` }
        )
      : null;

  function checkNearViewport() {
    const sy = window.scrollY || window.pageYOffset || 0;
    const vh = window.innerHeight || 900;
    if (sy - marginPx < minBandDocY) minBandDocY = sy - marginPx;
    if (sy + vh + marginPx > maxBandDocY) maxBandDocY = sy + vh + marginPx;

    for (const el of Array.from(pending)) {
      const rect = el.getBoundingClientRect();
      const docTop = rect.top + sy;
      const docBottom = rect.bottom + sy;
      if (docBottom >= minBandDocY && docTop <= maxBandDocY) {
        if (observer) observer.unobserve(el);
        pending.delete(el);
        mountGalleryTarget(el);
      }
    }
    if (pending.size === 0) {
      cleanup();
    }
  }

  function cleanup() {
    window.removeEventListener('scroll', checkNearViewport);
    window.removeEventListener('resize', checkNearViewport);
    if (observer) observer.disconnect();
  }

  if (observer) {
    targets.forEach((el) => observer.observe(el));
  }
  checkNearViewport();
  window.addEventListener('scroll', checkNearViewport, { passive: true });
  window.addEventListener('resize', checkNearViewport, { passive: true });
}

let scrollSyncFn = null;

function bootAll() {
  renderProseMath();
  Object.entries(WIDGET_INITIALIZERS).forEach(([name, initFn]) => {
    document.querySelectorAll(`[data-widget="${name}"]`).forEach((el) => {
      if (!el.closest('[data-gallery-item]')) initFn(el);
    });
  });
  document.querySelectorAll('[data-codebox]').forEach((el) => {
    if (!el.closest('[data-gallery-item]')) initCodeBox(el);
  });
  initLazyGalleryFigures();
  document.querySelectorAll('[data-hero-stage]').forEach(initHeroStage);
  initStationLoadButtons();
  initCopyButtons();
  initCodeSessionChart();
  scrollSyncFn = initScrollSync();
  initTocToggle();
  document.querySelectorAll('[data-search]').forEach(initChapterSearch);
  window.addEventListener('resize', fitWideMathNowrap, { passive: true });
  if (window.visualViewport) {
    window.visualViewport.addEventListener('resize', fitWideMathNowrap, { passive: true });
  }
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => {
      fitWideMathNowrap();
      katexRefreshCallbacks.forEach((fn) => fn());
    });
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootAll);
} else {
  bootAll();
}

window.addEventListener('load', () => {
  renderProseMath();
  katexRefreshCallbacks.forEach((fn) => fn());
  if (typeof scrollSyncFn === 'function') scrollSyncFn(true);
});
