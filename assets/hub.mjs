import {
  DEFAULT_START,
  STEP_SIZE,
  ITERATE_COUNT,
  X2_SPAN,
  clamp,
  bowlIterates,
  bowlContours,
  wrapTitleLines,
} from "./hub_math.mjs";

const SVG_NS = "http://www.w3.org/2000/svg";
const PX_PER_IN = 44;

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function mountCover(frame, index) {
  const coverKind = frame.dataset.cover || "plain";
  const trimW = parseFloat(frame.dataset.trimW) || 8.5;
  const trimH = parseFloat(frame.dataset.trimH) || 11;
  const W = Math.round(trimW * PX_PER_IN);
  const H = Math.round(trimH * PX_PER_IN);
  const article = frame.closest("[data-book]");
  const title = article?.querySelector("h2")?.textContent.trim() || "";
  const author = frame.dataset.author || "";

  frame.style.maxWidth = `${W}px`;
  frame.style.aspectRatio = `${trimW} / ${trimH}`;

  const svg = svgEl("svg", {
    class: "cover-svg",
    viewBox: `0 0 ${W} ${H}`,
    "aria-hidden": "true",
  });
  svg.appendChild(svgEl("rect", { class: "cover-bg", x: 0, y: 0, width: W, height: H }));

  const lines = wrapTitleLines(title, trimW < 8 ? 20 : 26);
  const titleEl = svgEl("text", {
    class: "cover-title",
    x: W / 2,
    "text-anchor": "middle",
    "font-size": 22,
  });
  lines.forEach((line, i) => {
    const tspan = svgEl("tspan", { x: W / 2, y: 40 + i * 25 });
    tspan.textContent = line;
    titleEl.appendChild(tspan);
  });
  svg.appendChild(titleEl);

  const ruleY = 40 + (lines.length - 1) * 25 + 16;
  svg.appendChild(
    svgEl("line", {
      class: "cover-rule",
      x1: W / 2 - 28,
      y1: ruleY,
      x2: W / 2 + 28,
      y2: ruleY,
    })
  );

  const authorEl = svgEl("text", {
    class: "cover-author",
    x: W / 2,
    y: H - 22,
    "text-anchor": "middle",
    "font-size": 12,
  });
  authorEl.textContent = author;
  svg.appendChild(authorEl);

  if (coverKind === "plain") {
    frame.removeAttribute("data-live");
    frame.removeAttribute("tabindex");
    frame.removeAttribute("role");
    frame.replaceChildren(svg);
    return;
  }

  frame.setAttribute("data-live", "");
  frame.setAttribute("tabindex", "0");
  frame.setAttribute("role", "application");

  const plotX = 24;
  const plotW = W - 48;
  const plotY = ruleY + 18;
  const plotH = H - 44 - plotY;
  const cx = plotX + plotW / 2;
  const cy = plotY + plotH / 2;

  const clipId = `plot-clip-${index}`;
  const defs = svgEl("defs");
  const clip = svgEl("clipPath", { id: clipId });
  clip.appendChild(svgEl("rect", { x: plotX, y: plotY, width: plotW, height: plotH }));
  defs.appendChild(clip);
  svg.appendChild(defs);

  const plotGroup = svgEl("g", { "clip-path": `url(#${clipId})` });
  svg.appendChild(plotGroup);
  svg.appendChild(svgEl("rect", { class: "plot-border", x: plotX, y: plotY, width: plotW, height: plotH }));

  frame.replaceChildren(svg);

  function clientToSvg(clientX, clientY) {
    const rect = svg.getBoundingClientRect();
    const sx = ((clientX - rect.left) / Math.max(1, rect.width)) * W;
    const sy = ((clientY - rect.top) / Math.max(1, rect.height)) * H;
    return [sx, sy];
  }

  if (coverKind === "descent") {
    installBowlDrawing(frame, plotGroup, { title, plotW, plotH, cx, cy, clientToSvg });
  }
}

function installBowlDrawing(frame, plotGroup, geom) {
  const { title, plotW, plotH, cx, cy, clientToSvg } = geom;
  const scale = plotH / (2 * X2_SPAN);
  const x1Max = plotW / 2 / scale;

  for (const c of bowlContours(x1Max, X2_SPAN, 1.6)) {
    plotGroup.appendChild(
      svgEl("ellipse", {
        class: "contour-line",
        cx,
        cy,
        rx: (c.rx * scale).toFixed(2),
        ry: (c.ry * scale).toFixed(2),
      })
    );
  }
  plotGroup.appendChild(svgEl("circle", { class: "min-dot", cx, cy, r: 2.2 }));

  const pathEl = svgEl("polyline", { class: "gd-path" });
  const dotsGroup = svgEl("g");
  plotGroup.appendChild(pathEl);
  plotGroup.appendChild(dotsGroup);

  let start = [...DEFAULT_START];

  function toPx([x1, x2]) {
    return [cx + x1 * scale, cy - x2 * scale];
  }

  function render() {
    const pts = bowlIterates(start, STEP_SIZE, ITERATE_COUNT);
    const poly = pts
      .map((p) => {
        const [px, py] = toPx(p);
        return `${px.toFixed(2)},${py.toFixed(2)}`;
      })
      .join(" ");
    pathEl.setAttribute("points", poly);

    while (dotsGroup.children.length < pts.length) {
      dotsGroup.appendChild(svgEl("circle", { class: "gd-dot", r: 1.9 }));
    }
    for (let i = 0; i < pts.length; i++) {
      const [px, py] = toPx(pts[i]);
      dotsGroup.children[i].setAttribute("cx", px.toFixed(2));
      dotsGroup.children[i].setAttribute("cy", py.toFixed(2));
    }
    frame.setAttribute(
      "aria-label",
      `${title} cover: gradient descent from (${start[0].toFixed(1)}, ${start[1].toFixed(1)}). Use arrow keys to move start, Escape to reset.`
    );
  }

  function setFromClient(clientX, clientY) {
    const [sx, sy] = clientToSvg(clientX, clientY);
    const x1 = clamp((sx - cx) / scale, -x1Max, x1Max);
    const x2 = clamp((cy - sy) / scale, -X2_SPAN, X2_SPAN);
    start = [x1, x2];
    render();
  }

  bindPointerAndTouch(frame, setFromClient, () => {
    start = [...DEFAULT_START];
    render();
  });

  frame.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") {
      start = [clamp(start[0] + 0.5, -x1Max, x1Max), start[1]];
    } else if (e.key === "ArrowLeft") {
      start = [clamp(start[0] - 0.5, -x1Max, x1Max), start[1]];
    } else if (e.key === "ArrowUp") {
      start = [start[0], clamp(start[1] + 0.5, -X2_SPAN, X2_SPAN)];
    } else if (e.key === "ArrowDown") {
      start = [start[0], clamp(start[1] - 0.5, -X2_SPAN, X2_SPAN)];
    } else if (e.key === "Escape") {
      start = [...DEFAULT_START];
    } else {
      return;
    }
    e.preventDefault();
    render();
  });

  render();
}

function bindPointerAndTouch(el, onMove, onReset) {
  let touchStart = null;
  el.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") {
      if (!touchStart) return;
      const dx = Math.abs(e.clientX - touchStart[0]);
      const dy = Math.abs(e.clientY - touchStart[1]);
      if (dx >= dy) onMove(e.clientX, e.clientY);
      return;
    }
    onMove(e.clientX, e.clientY);
  });
  el.addEventListener("mousemove", (e) => {
    onMove(e.clientX, e.clientY);
  });
  el.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "touch") {
      touchStart = [e.clientX, e.clientY];
      onMove(e.clientX, e.clientY);
    }
  });
  el.addEventListener("pointerup", () => {
    touchStart = null;
  });
  el.addEventListener("pointercancel", () => {
    touchStart = null;
  });
  el.addEventListener("pointerleave", (e) => {
    if (e.pointerType !== "touch") onReset();
  });
  el.addEventListener("mouseleave", () => {
    onReset();
  });
}

document.querySelectorAll("[data-cover]").forEach((frame, index) => {
  mountCover(frame, index);
});
