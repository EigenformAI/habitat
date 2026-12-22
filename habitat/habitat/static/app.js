const feed = document.getElementById("feed");
const form = document.getElementById("chat-form");
const input = document.getElementById("chat-input");
const gpuPill = document.getElementById("gpu-pill");
const gpuText = document.getElementById("gpu-text");
const modelLabel = document.getElementById("model-label");
const vramLabel = document.getElementById("vram-label");
const runtimeInfo = document.getElementById("runtime-info");
const agentsList = document.getElementById("agents-list");
const themeToggle = document.getElementById("theme-toggle");
const Stations = window.HabitatStations;

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("habitat-theme", theme);
  themeToggle.textContent = theme === "vellum" ? "Phthalo" : "Vellum";
}

applyTheme(localStorage.getItem("habitat-theme") || "phthalo");
themeToggle.addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme === "vellum" ? "phthalo" : "vellum");
});

function esc(s) {
  const d = document.createElement("div");
  d.textContent = String(s ?? "");
  return d.innerHTML;
}

function appendMsg(m) {
  if (!m || m.id == null || document.getElementById("msg-" + m.id)) return;
  const el = document.createElement("article");
  el.id = "msg-" + m.id;
  el.className = "ledger-entry " + (m.kind || "");
  const dt = new Date(m.time);
  const t = dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  el.innerHTML = `
    <div class="ledger-margin">
      <div>${esc(t)}</div>
      <div>#${esc(m.id)}</div>
    </div>
    <div>
      <div class="ledger-author">${esc(m.author)}</div>
      <div class="ledger-body">${esc(m.content)}</div>
    </div>`;
  // In id order: after a reconnect a pushed message can arrive before the fetched history.
  const later = [...feed.children].find((x) => Number(x.id.slice(4)) > Number(m.id));
  feed.insertBefore(el, later || null);
  feed.scrollTop = feed.scrollHeight;
}

const plate = window.Conservatory.mount(document.getElementById("plate"), {
  onFolio(name) {
    const card = document.getElementById("folio-" + name);
    if (!card) return;
    card.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    card.querySelector(".folio-title").focus({ preventScroll: true });
  },
  onSelect: markSelectedFolio,
});

let store = Stations.initial();
let lastSnapshot = null;

function dispatch(event) {
  store = Stations.reduce(store, event);
  const view = Stations.view(store);
  plate.render(view);
  updatePill(view);
  if (store.snapshot !== lastSnapshot) {
    lastSnapshot = store.snapshot;
    renderSnapshot(store.snapshot, view);
  }
  markSelectedFolio();
}

function updatePill(view) {
  const live = view.conn === "live";
  const words = { connecting: "connecting…", unreachable: "offline", held: "offline", resyncing: "resyncing…" };
  gpuText.textContent = live ? view.gpu.label : words[view.conn];
  gpuPill.className = "brass-pill" + (live && Stations.busy(view.gpu) ? " busy" : "") + (live ? "" : " stale");
}

function renderSnapshot(s, view) {
  const model = s.model && typeof s.model === "object" ? s.model : {};
  const cpuOnly = s.vram_gb === 0 || model.device_map === "cpu";
  modelLabel.textContent = `${model.name ?? "model not reported"} (${model.dtype ?? "?"})`;
  vramLabel.textContent = cpuOnly ? "CPU-only" : (Number.isFinite(s.vram_gb) ? `${s.vram_gb} GB VRAM` : "");
  gpuPill.title = `${cpuOnly ? "CPU" : "GPU"} state as reported by the server`;
  const commons = s.commons && typeof s.commons === "object" ? s.commons : {};
  runtimeInfo.textContent = `Commons: ${
    commons.enabled
      ? `${commons.autopost ? "automatic public posts" : "hold drafts locally"}${commons.allow_read ? "" : " · reads off"}`
      : "off"
  }${s.last_error ? ` · Error: ${s.last_error}` : ""}`;
  (Array.isArray(s.messages) ? s.messages : []).forEach(appendMsg);
  renderFolios(view.agents.map((a) => a.raw));
}

function markSelectedFolio() {
  const name = plate.selected();
  for (const card of agentsList.children) card.classList.toggle("is-selected", card.dataset.agent === name);
}

function renderFolios(agents) {
  // Rebuilt on every snapshot: keep keyboard focus and open marginalia with their agent.
  const active = agentsList.contains(document.activeElement) ? document.activeElement : null;
  const focusAgent = active?.closest(".folio-card")?.dataset.agent;
  const focusSelector = active?.hasAttribute("data-wake") ? "[data-wake]"
    : active?.matches(".marginalia summary") ? ".marginalia summary" : ".folio-title";
  const open = new Set([...agentsList.querySelectorAll("details[open]")].map((d) => d.closest(".folio-card").dataset.agent));
  agentsList.innerHTML = "";

  agents.forEach((a) => {
    const card = document.createElement("div");
    card.className = "folio-card";
    card.id = "folio-" + a.name;
    card.dataset.agent = a.name;

    const steerEntries = Object.entries(a.steering && typeof a.steering === "object" ? a.steering : {});
    const steerHtml = steerEntries.length
      ? steerEntries
          .map(([k, v]) => {
            const pct = Math.min(100, Math.round((Math.abs(Number(v)) / 15) * 100));
            return `
              <div class="dial-row">
                <div>
                  <div>${esc(k)}</div>
                  <div class="dial-bar"><div class="dial-fill" style="width:${pct}%"></div></div>
                </div>
                <div style="text-align:right;">${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(1)}</div>
              </div>`;
          })
          .join("")
      : `<div class="meta-line">${Stations.emptySteering(a.wake)}</div>`;

    const compassHtml = (Array.isArray(a.created_vectors) ? a.created_vectors : [])
      .map(
        (v) => `
        <div class="compass">
          <div><strong>${esc(v.name)}</strong>${typeof v.consistency === "number" ? ` · r=${v.consistency.toFixed(2)}` : ""}</div>
          <div class="compass-poles"><span>− ${esc(v.less || "less")}</span><span>+ ${esc(v.more || "more")}</span></div>
        </div>`
      )
      .join("");

    const calls = Array.isArray(a.recent_calls) ? a.recent_calls : [];
    const ws = a.working_state && typeof a.working_state === "object" ? a.working_state : {};
    const wsBits = ["goal", "hypothesis", "next_step"]
      .filter((k) => ws[k])
      .map((k) => `<div class="call-item"><strong>${esc(k.replace("_", " "))}:</strong> ${esc(ws[k])}</div>`)
      .join("");
    const benches = Array.isArray(a.recent_bench) ? a.recent_bench : [];
    const benchBits = benches
      .slice()
      .reverse()
      .map((b) => {
        const mark = b.outcome === "hit" ? "✓" : b.outcome === "tie" ? "tie" : b.outcome === "none" ? "?" : "✗";
        const str = b.strength != null ? ` @ ${b.strength}` : "";
        return `<div class="call-item"><strong>w${esc(b.wake)} · bench:</strong> ${esc(b.concept)}${esc(str)} → ${esc(b.outcome)} ${mark}</div>`;
      })
      .join("");
    const wakeMeta = [
      a.block_mode ? `mode: ${a.block_mode}` : "",
      a.turn && a.budget ? `turn ${a.turn}/${a.budget}` : "",
      a.wake_reason ? `wake: ${a.wake_reason}` : "",
      a.starred_count ? `★ ${a.starred_count} starred` : "",
    ].filter(Boolean);
    const pt = a.pending_trial && typeof a.pending_trial === "object" ? a.pending_trial : null;
    const pendingHtml = pt && pt.trial_id
      ? `<div class="call-item"><strong>pending bench:</strong> ${esc(pt.concept || "trial")}${pt.strength != null ? ` @ ${esc(pt.strength)}` : ""} (${esc(String(pt.trial_id).slice(0, 8))}…)</div>`
      : "";
    const digests = Array.isArray(a.block_digests) ? a.block_digests : [];
    const digestHtml = digests.length
      ? digests.slice().reverse().map((d) => `<div class="call-item">${esc(d)}</div>`).join("")
      : "";
    const hasMarginalia = calls.length || wsBits || benchBits || wakeMeta.length || a.last_report || pendingHtml || digestHtml;
    const marginaliaHtml = hasMarginalia
      ? `<details class="marginalia">
          <summary>Marginalia (${calls.length} recent calls${a.starred_count ? ` · ★${a.starred_count}` : ""})</summary>
          ${wakeMeta.length ? `<div class="call-item">${esc(wakeMeta.join(" · "))}</div>` : ""}
          ${pendingHtml}
          ${a.last_report ? `<div class="call-item"><strong>report:</strong> ${esc(a.last_report)}</div>` : ""}
          ${benchBits}
          ${wsBits}
          ${digestHtml}
          ${calls
            .slice()
            .reverse()
            .map(
              (c) =>
                `<div class="call-item"><strong>w${esc(c.wake)} · ${esc(c.name)}</strong> (${
                  c.ok ? "ok" : "err"
                }): ${esc(c.message || JSON.stringify(c.arguments))}</div>`
            )
            .join("")}
        </details>`
      : "";

    card.innerHTML = `
      <h3 class="folio-title" tabindex="-1">
        <span>${esc(a.name)}</span>
        <button class="ghost" type="button" data-wake="${esc(a.name)}">Wake</button>
      </h3>
      <div class="meta-line">Edition: ${esc(a.adapter)} · ${a.wake > 0 ? `Wake #${esc(a.wake)}` : "No wake reported"}${
      a.due_training ? " · training due" : ""
    }</div>
      ${steerHtml}
      ${compassHtml}
      <div class="persona-quote">${
        a.instructions
          ? esc(a.instructions)
          : a.persona
          ? esc(a.persona)
          : "No self-instructions inscribed yet."
      }</div>
      ${marginaliaHtml}
    `;
    card.querySelector("[data-wake]").addEventListener("click", () => wakeAgent(a.name));
    if (open.has(a.name)) card.querySelector("details")?.setAttribute("open", "");
    agentsList.appendChild(card);
    if (a.name === focusAgent) (card.querySelector(focusSelector) || card.querySelector(".folio-title")).focus({ preventScroll: true });
  });
}

async function wakeAgent(name) {
  await fetch("/api/wake/" + encodeURIComponent(name), { method: "POST" });
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const content = input.value.trim();
  if (!content) return;
  input.value = "";
  await fetch("/api/message", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ content }),
  });
});

function parse(e) {
  try {
    return JSON.parse(e.data);
  } catch {
    return null;
  }
}

// Every (re)opened stream asks for a fresh snapshot; Stations decides whether it still counts.
async function fetchSnapshot(gen) {
  for (let wait = 500; store.stream === "open" && store.gen === gen; wait = Math.min(wait * 2, 8000)) {
    let snapshot = null;
    try {
      const r = await fetch("/api/state", { cache: "no-store" });
      if (r.ok) snapshot = await r.json();
    } catch {}
    if (snapshot) return dispatch({ type: "fetched", gen, snapshot, at: Date.now() });
    await new Promise((done) => setTimeout(done, wait));
  }
}

function connect() {
  const es = new EventSource("/api/events");
  es.addEventListener("open", () => {
    dispatch({ type: "open" });
    fetchSnapshot(store.gen);
  });
  es.addEventListener("error", () => {
    dispatch({ type: "error" });
    // A non-200 reply closes an EventSource for good; anything else retries on its own.
    if (es.readyState === EventSource.CLOSED) setTimeout(connect, 3000);
  });
  es.addEventListener("message", (e) => appendMsg(parse(e)));
  es.addEventListener("gpu", (e) => {
    const d = parse(e);
    if (d) dispatch({ type: "gpu", state: d.state });
  });
  es.addEventListener("state", (e) => dispatch({ type: "state", snapshot: parse(e), at: Date.now() }));
}

dispatch({ type: "init" });
connect();
