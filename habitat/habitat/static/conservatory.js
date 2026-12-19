/* The conservatory plate: a lean-to glasshouse in flat isometric with one bench
 * per agent and a single lamp on a rail standing for the shared GPU.
 *
 * The lamp hangs over the bench of the agent that holds the GPU: over its plant
 * while it researches or thinks, over its bell jar while it trains. A cutting
 * under a cold jar means training is due; a cane with ties means steering is on.
 * The lamp parks at the head of the house when no listed agent holds the GPU.
 *
 * It draws HabitatStations views, owns selection, keyboard and the read-only
 * inspector, and never sends anything to the server.
 */
(function () {
  "use strict";
  const H = window.HabitatStations;
  const C = Math.cos(Math.PI / 6);
  const S = 0.5;

  // World units: x runs along the row of benches, y toward the viewer, z up.
  const BW = 48, BD = 28, BH = 14; // bench
  const PX = 58; // bench pitch
  const HEAD = 36; // bay at the head of the house where the lamp parks
  const Y0 = 10, AISLE = 24; // bench back edge; floor in front of the benches
  const SLAB = 6, WALL = 8, WH = 88, WF = 30; // slab, dwarf wall, glazing top at the back and front
  const RY = 5, RZ = 80; // rail
  const LY = Y0 + BD / 2, LZ = 61, LH = 9; // lantern line, glass bottom, glass height
  const PLANT = 13, JAR = 35; // stations on a bench
  const DOCK = 18;
  const MIN_BAYS = 3; // small rosters and an empty house keep a familiar scale
  const MOVE_MS = 650;

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  const clock = (ms) => (ms == null ? "—" : new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
  const benchX = (i) => HEAD + i * PX;

  function frame(n) {
    const L = benchX(Math.max(n, MIN_BAYS) - 1) + BW + 12;
    const W = Y0 + BD + AISLE;
    const pts = [[0, 0, WH + 4], [L, 0, WH + 4], [0, W, WF + 3], [0, W, -SLAB], [L, W, -SLAB], [L, 0, -SLAB], [L + 4, W + 10, -SLAB]];
    const xs = pts.map(([x, y]) => (x - y) * C);
    const ys = pts.map(([x, y, z]) => (x + y) * S - z);
    const pad = 4;
    const left = Math.min(...xs) - pad, top = Math.min(...ys) - pad;
    return { n, L, W, ox: -left, oy: -top, w: Math.max(...xs) + pad - left, h: Math.max(...ys) + 14 - top };
  }

  // Small isometric pen bound to one frame.
  function pen(g) {
    const P = (x, y, z) => [(x - y) * C + g.ox, (x + y) * S - z + g.oy];
    const f = (v) => v.toFixed(1);
    const at = (p) => P(...p).map(f).join(" ");
    const d = (pts, close = true) => "M" + pts.map(at).join("L") + (close ? "Z" : "");
    const path = (cls, pts, close = true) => `<path class="${cls}" d="${d(pts, close)}"/>`;
    const ring = (cx, cy, z, r, n = 28) =>
      Array.from({ length: n }, (_, i) => [cx + r * Math.cos((i / n) * 2 * Math.PI), cy + r * Math.sin((i / n) * 2 * Math.PI), z]);
    function hull(pts3) {
      const pts = pts3.map((p) => P(...p)).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const turn = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
      const lo = [], hi = [];
      for (const p of pts) {
        while (lo.length > 1 && turn(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop();
        lo.push(p);
      }
      for (const p of pts.slice().reverse()) {
        while (hi.length > 1 && turn(hi[hi.length - 2], hi[hi.length - 1], p) <= 0) hi.pop();
        hi.push(p);
      }
      return "M" + lo.slice(0, -1).concat(hi.slice(0, -1)).map((p) => p.map(f).join(" ")).join("L") + "Z";
    }
    const solid = (cls, rings) => `<path class="${cls}" d="${hull(rings.flat())}"/>`;
    const box = (x, y, z, w, dd, h, cls = "") =>
      path(`cs-side${cls}`, [[x + w, y, z], [x + w, y + dd, z], [x + w, y + dd, z + h], [x + w, y, z + h]]) +
      path(`cs-front${cls}`, [[x, y + dd, z], [x + w, y + dd, z], [x + w, y + dd, z + h], [x, y + dd, z + h]]) +
      path(`cs-top${cls}`, [[x, y, z + h], [x + w, y, z + h], [x + w, y + dd, z + h], [x, y + dd, z + h]]);
    // Upright round body tapering from r0 at z to r1 at z + h, with its top face.
    const cyl = (cx, cy, z, r0, r1, h, side = "cs-front", top = "cs-top") =>
      solid(side, [ring(cx, cy, z, r0), ring(cx, cy, z + h, r1)]) + path(top, ring(cx, cy, z + h, r1));
    // Straight rod along an axis-aligned direction; the end facing the viewer gets a cap.
    function rod(a, b, r, cls) {
      const ax = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
      const k = ax.findIndex((v) => v !== 0);
      const around = (c) =>
        Array.from({ length: 16 }, (_, i) => {
          const t = (i / 16) * 2 * Math.PI, u = r * Math.cos(t), v = r * Math.sin(t);
          return k === 0 ? [c[0], c[1] + u, c[2] + v] : k === 1 ? [c[0] + u, c[1], c[2] + v] : [c[0] + u, c[1] + v, c[2]];
        });
      const near = ax[k] > 0 ? b : a;
      return solid(cls, [around(a), around(b)]) + path(cls, around(near));
    }
    const face = (o, u, v) => {
      const [ex, ey] = P(...o);
      const du = [(u[0] - u[1]) * C, (u[0] + u[1]) * S - u[2]];
      const dv = [(v[0] - v[1]) * C, (v[0] + v[1]) * S - v[2]];
      return `matrix(${[...du, ...dv, ex, ey].map(f).join(" ")})`;
    };
    const front = (x, y, z) => face([x, y, z], [1, 0, 0], [0, 0, -1]);
    return { P, f, d, path, ring, hull, solid, box, cyl, rod, front };
  }

  function leaf(p, base, angle, len, width, up) {
    const dx = Math.cos(angle), dy = Math.sin(angle);
    const at = (u, v, h) => [base[0] + dx * u - dy * v, base[1] + dy * u + dx * v, base[2] + h];
    const tip = at(len, 0, up);
    return p.path("cs-leaf", [base, at(len * 0.45, width, up * 0.7), tip, at(len * 0.45, -width, up * 0.7)]) + p.path("cs-etch", [base, tip], false);
  }

  function stemPoints(from, to, bow) {
    return Array.from({ length: 6 }, (_, i) => {
      const t = i / 5;
      return [from[0] + (to[0] - from[0]) * t + bow * Math.sin(Math.PI * t), from[1] + (to[1] - from[1]) * t, from[2] + (to[2] - from[2]) * t];
    });
  }

  // A potted plant. Steering on: tied to a cane, one tie per active vector (up to three).
  function plant(p, x, y, a) {
    const z = BH;
    const ties = Math.min(3, a.steering.filter(([, v]) => v !== 0).length);
    const base = [x, y, z + 11];
    const top = ties ? [x + 2.6, y - 1.6, z + 31] : [x, y, z + 31];
    const stem = stemPoints(base, top, ties ? 0.4 : 1.4);
    const leaves = [[0.32, 2.5, 11, 3.8, 3.5], [0.46, -0.7, 11, 3.8, 4], [0.64, 2.9, 9.5, 3.4, 4.5], [0.8, 0.3, 8.5, 3, 4.5], [1, -2, 6.5, 2.6, 3.5]];
    const near = (l) => Math.cos(l[1]) + Math.sin(l[1]) > 0;
    const drawLeaf = (l) => leaf(p, stem[Math.round(l[0] * 5)], l[1], l[2], l[3], l[4]);
    let s = p.cyl(x, y, z, 5.2, 7, 9, "cs-pot", "cs-pot") + p.cyl(x, y, z + 9, 7.6, 7.6, 2, "cs-pot", "cs-pot");
    s += p.path("cs-soil", p.ring(x, y, z + 11, 6.2));
    s += leaves.filter((l) => !near(l)).map(drawLeaf).join("");
    const cane = [x + 4.6, y - 3];
    if (ties) s += p.rod([cane[0], cane[1], z + 10], [cane[0], cane[1], z + 35], 1.2, "cs-cane");
    s += p.path("cs-stem", stem, false);
    for (let k = 0; k < ties; k++) {
      const sp = stem[2 + k];
      s += p.path("cs-tie", [sp, [cane[0], cane[1], sp[2]]], false);
    }
    return s + leaves.filter(near).map(drawLeaf).join("");
  }

  // A bell jar on a saucer. A cutting stands in it when training is due or running;
  // while the agent trains the glass is lit and steam leaves the vent.
  function jar(p, x, y, a) {
    const z = BH + 1.6, hot = a.activity === "training", cutting = hot || a.due === true;
    const R = 9, zc = z + 9;
    let s = p.cyl(x, y, BH, 10.6, 10.6, 1.6, "cs-side", "cs-top");
    if (cutting) {
      s += p.cyl(x, y, z, 2.9, 3.8, 5, "cs-pot", "cs-pot") + p.path("cs-soil", p.ring(x, y, z + 5, 3.2, 16));
      const sprig = stemPoints([x, y, z + 5], [x + 0.6, y - 0.4, z + 13], 0.4);
      s += p.path("cs-stem", sprig, false) + leaf(p, sprig[3], 2.6, 5, 2, 2) + leaf(p, sprig[5], -0.4, 4.4, 1.8, 1.6);
    }
    const rows = [[R, z], [R, zc]];
    for (let k = 1; k <= 6; k++) rows.push([R * Math.cos((k / 6) * (Math.PI / 2)), zc + R * Math.sin((k / 6) * (Math.PI / 2))]);
    s += `<path class="cs-glass${hot ? " is-hot" : ""}" d="${p.hull(rows.flatMap(([r, zz]) => p.ring(x, y, zz, Math.max(r, 0.05), 24)))}"/>`;
    s += p.path("cs-etch", p.ring(x, y, z, R, 24).filter(([px, py]) => px - x + (py - y) > -2), false);
    s += p.path("cs-streak", [[x - R * 0.2, y + R * 0.8, z + 1.5], [x - R * 0.25, y + R * 0.75, zc + 1.5]], false);
    s += p.cyl(x, y, zc + R - 0.5, 1.3, 1.3, 2, "cs-front", "cs-top");
    if (hot) {
      const [sx, sy] = p.P(x, y, zc + R + 2);
      s += [-3.2, 0, 3.2]
        .map((dx, i) => `<path class="cs-steam" style="animation-delay:${i * 0.45}s" d="M${p.f(sx + dx)} ${p.f(sy)}c-1.6 -2 1.6 -3.2 0 -5.4c-1.4 -1.8 1.4 -2.8 0 -4.6"/>`)
        .join("");
    }
    return s;
  }

  function bench(p, i, a, selected) {
    const x = benchX(i), y = Y0;
    let s = `<g class="cs-bench${selected ? " is-selected" : ""}" data-agent="${esc(a.name)}">`;
    s += p.path("cs-cast", [[x + 2, y + 7, 0], [x + BW + 2, y + 7, 0], [x + BW + 2, y + BD + 7, 0], [x + 2, y + BD + 7, 0]]);
    if (selected) s += p.path("cs-sel", [[x - 5, y - 5, 0.3], [x + BW + 5, y - 5, 0.3], [x + BW + 5, y + BD + 5, 0.3], [x - 5, y + BD + 5, 0.3]]);
    s += p.box(x, y, 0, BW, BD, BH, " cs-bench-body");
    s += `<g transform="${p.front(x, y + BD, BH)}"><path class="cs-etch" d="M2 5.5H${BW - 2}M2 10.5H${BW - 2}"/></g>`;
    return s + plant(p, x + PLANT, LY, a) + jar(p, x + JAR, LY, a) + "</g>";
  }

  function house(p, g) {
    const { L, W } = g;
    const zTop = (y) => WH - (WH - WF) * (y / W);
    const bars = [2, ...Array.from({ length: Math.max(g.n, MIN_BAYS) + 1 }, (_, k) => benchX(k) - (PX - BW) / 2), L - 1.5];
    let s = p.path("cs-cast", [[4, 10, -SLAB], [L + 4, 10, -SLAB], [L + 4, W + 10, -SLAB], [4, W + 10, -SLAB]]);
    s += p.box(0, 0, -SLAB, L, W, SLAB, " cs-slab");
    // back wall
    s += p.box(0, 0, 0, L, 4, WALL);
    s += p.path("cs-pane", [[2, 2, WALL], [L, 2, WALL], [L, 2, WH], [2, 2, WH]]);
    for (const xb of bars) s += p.box(xb - 1.1, 1, WALL, 2.2, 2.2, WH - WALL);
    s += p.box(2, 1, 44, L - 2, 2.2, 1.8) + p.box(0, 0, WH, L, 4, 3);
    // end wall, sloping down toward the front like a lean-to
    s += p.box(0, 4, 0, 4, W - 4, WALL);
    s += p.path("cs-pane", [[2, 4, WALL], [2, W, WALL], [2, W, WF], [2, 4, zTop(4)]]);
    for (const yb of [W / 3, (2 * W) / 3, W - 1.5]) s += p.box(1, yb - 1.1, WALL, 2.2, 2.2, zTop(yb) - WALL);
    s += p.path("cs-front", [[1, 0, WH + 3], [3, 0, WH + 3], [3, W, WF + 2], [1, W, WF + 2]]);
    // rail on brackets, with an end stop at the head
    for (const xb of bars.slice(1, -1)) s += p.box(xb - 1, 2, RZ + 1.5, 2, RY - 2, 1.6);
    s += p.rod([3, RY, RZ], [L - 3, RY, RZ], 1.5, "cs-rail") + p.box(3, RY - 2.5, RZ - 2.5, 3, 5, 5);
    // where the lamp parks
    s += p.path("cs-park", [[DOCK - 11, LY - 11, 0.2], [DOCK + 11, LY - 11, 0.2], [DOCK + 11, LY + 11, 0.2], [DOCK - 11, LY + 11, 0.2]]);
    return s;
  }

  // The shared compute device: a glass lantern hung from a carriage on the rail. Its glass is lit while busy.
  function lamp(p, x, lit, floorZ, deviceLabel = "GPU") {
    const g = 4.6, b = LZ - 2;
    let s = "";
    if (lit) {
      s += p.path("cs-pool", p.ring(x, LY, floorZ + 0.3, 12.5, 32));
      const foot = [[x - g, LY - g, b], [x + g, LY - g, b], [x + g, LY + g, b], [x - g, LY + g, b]];
      s += `<path class="cs-beam" d="${p.hull([...foot, ...p.ring(x, LY, floorZ + 0.3, 12.5, 32)])}"/>`;
    }
    s += p.box(x - 8, RY - 3.5, RZ - 5, 16, 7, 9);
    s += `<g transform="${p.front(x - 8, RY + 3.5, RZ + 4)}"><text class="cs-plate" x="8" y="4.6" text-anchor="middle">${esc(deviceLabel)}</text></g>`;
    s += p.rod([x, RY + 3.5, RZ - 3], [x, LY, RZ - 3], 1.2, "cs-front");
    s += p.rod([x, LY, LZ + LH + 2.5], [x, LY, RZ - 3], 0.8, "cs-front");
    s += p.box(x - g - 0.6, LY - g - 0.6, b, 2 * g + 1.2, 2 * g + 1.2, 2);
    s += p.box(x - g, LY - g, LZ, 2 * g, 2 * g, LH, lit ? " cs-lantern is-lit" : " cs-lantern");
    s += `<g transform="${p.front(x - g, LY + g, LZ + LH)}"><path class="cs-etch" d="M${g} 0V${LH}"/></g>`;
    return s + p.box(x - g - 0.6, LY - g - 0.6, LZ + LH, 2 * g + 1.2, 2 * g + 1.2, 2.5);
  }

  // Where the lamp should be, and whether it is lit, for a view.
  function lampTarget(v) {
    const i = v.agents.findIndex((a) => a.activity);
    if (i >= 0) {
      const a = v.agents[i];
      return { x: benchX(i) + (a.activity === "training" ? JAR : PLANT), z: BH, lit: true };
    }
    return { x: DOCK, z: 0, lit: H.busy(v.gpu) };
  }

  function mount(root, opts = {}) {
    const stage = root.querySelector(".cs-stage");
    const svg = root.querySelector(".cs-scene");
    const tags = root.querySelector(".cs-stations");
    const note = root.querySelector(".cs-note");
    const readout = root.querySelector(".cs-readout");
    const inspector = root.querySelector(".cs-inspector");
    const title = root.querySelector("[data-plate-title]");
    const still = window.matchMedia("(prefers-reduced-motion: reduce)");
    const buttons = new Map();
    let v = null, g = null, p = null, selected = null, notice = "", sceneKey = "", inspectorHtml = null;
    const lampNow = { x: DOCK, from: DOCK, to: DOCK, t0: 0, lit: false, z: 0, raf: 0 };

    function agentsKey() {
      return JSON.stringify(v.agents.map((a) => [a.name, a.activity, a.due, a.steering.filter(([, x]) => x !== 0).length]));
    }

    function drawLamp() {
      const layer = svg.querySelector(".cs-lamp");
      // The beam marks the destination, never the unrelated benches it passes.
      const lit = lampNow.lit && lampNow.x === lampNow.to && v.conn === "live";
      if (layer) layer.innerHTML = lamp(p, lampNow.x, lit, lampNow.z, v?.device || "GPU");
    }

    function moveLamp(target) {
      lampNow.lit = target.lit;
      lampNow.z = target.z;
      if (target.x === lampNow.to && lampNow.raf) return;
      lampNow.from = lampNow.x;
      lampNow.to = target.x;
      cancelAnimationFrame(lampNow.raf);
      lampNow.raf = 0;
      if (still.matches || lampNow.from === lampNow.to || document.hidden) {
        lampNow.x = lampNow.to;
        return drawLamp();
      }
      lampNow.t0 = performance.now();
      drawLamp();
      const tick = (t) => {
        const k = Math.min(1, (t - lampNow.t0) / MOVE_MS), e = k * k * (3 - 2 * k);
        lampNow.x = k === 1 ? lampNow.to : lampNow.from + (lampNow.to - lampNow.from) * e;
        drawLamp();
        lampNow.raf = k < 1 ? requestAnimationFrame(tick) : 0;
      };
      lampNow.raf = requestAnimationFrame(tick);
    }

    function drawScene() {
      const key = `${v.agents.length}|${agentsKey()}|${selected}`;
      if (key === sceneKey && svg.firstChild) return;
      sceneKey = key;
      g = frame(v.agents.length);
      p = pen(g);
      svg.setAttribute("viewBox", `0 0 ${p.f(g.w)} ${p.f(g.h)}`);
      let s = house(p, g);
      if (!v.agents.length) {
        const x = benchX(0);
        s += p.path("cs-slot", [[x, Y0, 0.2], [x + BW, Y0, 0.2], [x + BW, Y0 + BD, 0.2], [x, Y0 + BD, 0.2]]);
      }
      v.agents.forEach((a, i) => (s += bench(p, i, a, a.name === selected)));
      svg.innerHTML = s + '<g class="cs-lamp"></g>';
      drawLamp();
    }

    // Spoken after the visible name and status word.
    function tagExtra(a) {
      const steer = a.steering.filter(([, x]) => x !== 0).length;
      const parts = [steer ? `${steer} steering vectors last reported` : H.emptySteering(a.wake)];
      if (a.activity !== "training" && H.statusWord(a) !== "training due") {
        parts.push(a.due === true ? "training due" : a.due === false ? "training not due" : "training status not reported");
      }
      return `, ${parts.join(", ")}`;
    }

    function placeTags() {
      const box = svg.getBoundingClientRect();
      const scale = box.width / g.w || 1;
      stage.classList.toggle("is-dense", PX * S * scale < 31);
      v.agents.forEach((a, i) => {
        const b = buttons.get(a.name);
        const [sx, sy] = p.P(benchX(i) + 9, Y0 + BD, 0); // front-left corner: the aisle there is clear
        b.style.left = `${(sx / g.w) * 100}%`;
        b.style.top = `${(sy / g.h) * 100}%`;
      });
      placeNotch();
    }

    function placeNotch() {
      const b = selected && buttons.get(selected);
      if (!b || inspector.hidden) return;
      const tb = b.getBoundingClientRect(), ib = inspector.getBoundingClientRect();
      inspector.style.setProperty("--notch-x", `${Math.max(14, Math.min(ib.width - 14, tb.left + tb.width / 2 - ib.left))}px`);
    }

    // Tags are keyed by agent name so focus and selection survive pushes, reorders and removals.
    function drawTags() {
      const focused = document.activeElement;
      const focusedName = focused && focused.parentNode === tags ? focused.dataset.agent : null;
      const focusedIndex = focusedName ? [...tags.children].indexOf(focused) : -1;
      const order = v.agents.map((a) => a.name);
      for (const [name, b] of buttons) {
        if (!order.includes(name)) {
          b.remove();
          buttons.delete(name);
        }
      }
      v.agents.forEach((a, i) => {
        let b = buttons.get(a.name);
        if (!b) {
          b = document.createElement("button");
          b.type = "button";
          b.className = "cs-tag";
          b.dataset.agent = a.name;
          b.setAttribute("aria-controls", inspector.id);
          b.innerHTML = '<span class="cs-tag-name"></span><span class="sr-only">: </span><span class="cs-tag-word"></span><span class="sr-only cs-tag-extra"></span>';
          buttons.set(a.name, b);
        }
        b.querySelector(".cs-tag-name").textContent = a.name;
        b.title = a.name;
        b.querySelector(".cs-tag-word").textContent = (v.conn !== "live" ? "last: " : "") + H.statusWord(a, v.gpu, v.device);
        b.querySelector(".cs-tag-extra").textContent = tagExtra(a);
        b.dataset.state = a.activity || (a.due === true ? "due" : "off");
        b.setAttribute("aria-expanded", String(a.name === selected));
        // DOM (and so Tab) order follows the benches; only misplaced tags move.
        if (tags.children[i] !== b) tags.insertBefore(b, tags.children[i] || null);
      });
      if (focusedName && document.activeElement !== buttons.get(focusedName)) {
        const next = buttons.get(focusedName) || buttons.get(order[Math.min(focusedIndex, order.length - 1)]);
        (next || title).focus({ preventScroll: true });
      }
      placeTags();
    }

    function drawNote() {
      let msg = "";
      if (v.conn === "connecting") msg = "Connecting… no state yet";
      else if (v.conn === "unreachable") msg = "Can’t reach Habitat · retrying";
      else if (v.conn === "held") msg = `Disconnected · held snapshot ${clock(v.at)}`;
      else if (v.conn === "resyncing") msg = `Reconnected · resyncing (held ${clock(v.at)})`;
      else if (!v.agents.length) msg = "No agents reported";
      note.textContent = msg;
      note.hidden = !msg;
      stage.dataset.conn = v.conn;
    }

    function steerRows(a) {
      if (!H.steered(a)) return `<p class="cs-dim">${H.emptySteering(a.wake)}</p>`;
      return a.steering
        .map(([k, x]) => {
          const w = Math.min(50, (Math.abs(x) / H.MAX_STRENGTH) * 50);
          return `<div class="cs-steer"><span>${esc(k)}</span><span class="cs-bar"><i style="${x < 0 ? "right:50%" : "left:50%"};width:${w}%"></i></span><span>${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x).toFixed(1)}</span></div>`;
        })
        .join("");
    }

    // Rewritten only when its text changes; the focused control is found again by its data key.
    function setInspector(html) {
      inspector.hidden = !html;
      if (inspectorHtml === html) return placeNotch();
      inspectorHtml = html;
      const had = inspector.contains(document.activeElement) ? document.activeElement : null;
      const key = had && ["step", "close", "folio"].find((k) => k in had.dataset);
      const sel = key && `[data-${key}${key === "step" ? `="${had.dataset.step}"` : ""}]`;
      inspector.innerHTML = html;
      if (had) (inspector.querySelector(sel) || inspector.querySelector("[data-close]") || buttons.get(selected) || title).focus({ preventScroll: true });
      placeNotch();
    }

    function drawInspector() {
      const a = selected && v.agents.find((x) => x.name === selected);
      inspector.classList.toggle("is-notice", !a);
      if (!a) {
        return setInspector(notice ? `<div class="cs-insp-head"><p class="cs-notice">${esc(notice)} is no longer reported, so its details closed.</p><button type="button" class="ghost" data-close aria-label="Dismiss">×</button></div>` : "");
      }
      const i = v.agents.indexOf(a);
      const live = v.conn === "live";
      const due = a.activity === "training" ? (live ? "Running now." : "Was running.") : a.due === true ? "Due in the last snapshot." : a.due === false ? "Not due." : "Not reported.";
      const calls = a.calls.slice(-4).reverse();
      setInspector(`
        <div class="cs-insp-head">
          <h3 class="cs-insp-name">${esc(a.name)}</h3>
          <span class="cs-insp-nav">
            <button type="button" class="ghost" data-step="-1" aria-label="Previous agent">‹</button>
            <span>${i + 1}/${v.agents.length}</span>
            <button type="button" class="ghost" data-step="1" aria-label="Next agent">›</button>
            <button type="button" class="ghost" data-close aria-label="Close details">×</button>
          </span>
        </div>
        <p class="cs-insp-now">${live ? "" : "<strong>Last known:</strong> "}${esc(H.gpuRelation(a, v.gpu, v.device))}</p>
        <dl class="cs-facts">
          <dt>Edition</dt><dd>${esc(a.adapter ?? "not reported")}</dd>
          <dt>Wake</dt><dd>${a.wake > 0 ? `#${esc(a.wake)}` : "not reported"}</dd>
          <dt>Training</dt><dd>${esc(due)}</dd>
        </dl>
        <div class="cs-sub">Last reported steering</div>${steerRows(a)}
        <div class="cs-sub">Recent calls${calls.length ? " (newest first)" : ""}</div>
        ${calls.length ? `<ul class="cs-calls">${calls.map((c) => `<li><b>${c.wake == null ? "" : `w${esc(c.wake)} · `}${esc(c.name)}</b> · ${c.ok ? "ok" : "error"}${c.message ? ` · ${esc(c.message)}` : ""}</li>`).join("")}</ul>` : '<p class="cs-dim">None reported.</p>'}
        <p class="cs-dim">Details as of the snapshot at ${esc(clock(v.at))}${live ? `; the ${esc(v.device || "GPU")} line is live.` : "; not live."}</p>
        <button type="button" class="ghost cs-folio-link" data-folio>Open folio (Wake, persona, full marginalia)</button>`.replace(/\n\s+/g, "\n"));
    }

    function select(name, { focus } = {}) {
      selected = name;
      notice = "";
      render(v);
      if (opts.onSelect) opts.onSelect(name);
      if (focus && name) buttons.get(name)?.focus({ preventScroll: true });
    }

    function render(next) {
      if (!next) return;
      v = next;
      const listed = (name) => v.agents.some((a) => a.name === name);
      if (selected && !listed(selected)) {
        notice = selected;
        selected = null;
      }
      if (notice && listed(notice)) notice = ""; // it came back, so the notice is no longer true
      drawScene();
      drawTags();
      drawNote();
      drawInspector();
      moveLamp(lampTarget(v));
      const line = H.summary(v, clock);
      if (readout.textContent !== line) readout.textContent = line;
    }

    tags.addEventListener("click", (e) => {
      const b = e.target.closest(".cs-tag");
      if (b) select(selected === b.dataset.agent ? null : b.dataset.agent);
    });
    svg.addEventListener("click", (e) => {
      const g2 = e.target.closest(".cs-bench");
      if (g2) select(selected === g2.dataset.agent ? null : g2.dataset.agent, { focus: true });
    });
    tags.addEventListener("keydown", (e) => {
      const b = e.target.closest(".cs-tag");
      if (!b) return;
      const names = v.agents.map((a) => a.name);
      let to = null;
      if (e.key === "ArrowRight" || e.key === "ArrowDown") to = H.neighbour(v.agents, b.dataset.agent, 1);
      else if (e.key === "ArrowLeft" || e.key === "ArrowUp") to = H.neighbour(v.agents, b.dataset.agent, -1);
      else if (e.key === "Home") to = names[0];
      else if (e.key === "End") to = names[names.length - 1];
      else if (e.key === "Escape" && selected) {
        e.preventDefault();
        return select(null, { focus: false });
      } else return;
      e.preventDefault();
      if (selected) select(to);
      buttons.get(to)?.focus();
    });
    inspector.addEventListener("click", (e) => {
      const t = e.target.closest("button");
      if (!t) return;
      if (t.dataset.step) {
        select(H.neighbour(v.agents, selected, Number(t.dataset.step)));
        inspector.querySelector(`[data-step="${t.dataset.step}"]`)?.focus();
      } else if ("close" in t.dataset) {
        const was = selected;
        select(null);
        (buttons.get(was) || title).focus();
      } else if ("folio" in t.dataset && opts.onFolio) opts.onFolio(selected);
    });
    inspector.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || !(selected || notice)) return;
      const was = selected;
      select(null);
      (buttons.get(was) || title).focus();
    });
    new ResizeObserver(() => g && v && placeTags()).observe(svg);

    return { render, selected: () => selected };
  }

  window.Conservatory = { mount };
})();
