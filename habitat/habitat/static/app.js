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
  if (document.getElementById("msg-" + m.id)) return;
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
  feed.appendChild(el);
  feed.scrollTop = feed.scrollHeight;
}

function updateGpuAndDiorama(gpuState, agents) {
  gpuText.textContent = gpuState || "idle";
  gpuPill.className = "brass-pill" + (gpuState && gpuState !== "idle" ? " busy" : "");

  const alembic = document.getElementById("alembic");
  if (alembic) {
    alembic.classList.toggle("is-training", String(gpuState).startsWith("training:"));
  }

  const list = (agents || []).slice(0, 3);
  for (let idx = 0; idx < 3; idx++) {
    const alcove = document.getElementById(`alcove-${idx}`);
    const label = document.getElementById(`alcove-label-${idx}`);
    const a = list[idx];
    if (!alcove) continue;
    alcove.style.display = a ? "" : "none";
    if (!a) continue;
    if (label) label.textContent = a.name.toUpperCase();
    alcove.classList.toggle("is-thinking", gpuState === `thinking:${a.name}`);
    alcove.classList.toggle("is-steered", Object.keys(a.steering || {}).length > 0);
  }
}

let lastAgents = [];

function renderState(s) {
  lastAgents = s.agents || [];
  updateGpuAndDiorama(s.gpu_state, lastAgents);
  modelLabel.textContent = `${s.model.name} (${s.model.dtype})`;
  vramLabel.textContent = `${s.vram_gb} GB VRAM`;
  runtimeInfo.textContent = `Commons: ${
    s.commons.enabled ? `connected (${s.commons.autopost ? "autopost" : "review"})` : "local-only"
  }${s.last_error ? ` · Error: ${s.last_error}` : ""}`;

  (s.messages || []).forEach(appendMsg);
  agentsList.innerHTML = "";

  lastAgents.forEach((a) => {
    const card = document.createElement("div");
    card.className = "folio-card";

    const steerEntries = Object.entries(a.steering || {});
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
      : '<div class="meta-line">unsteered (baseline)</div>';

    const compassHtml = (a.created_vectors || [])
      .map(
        (v) => `
        <div class="compass">
          <div><strong>${esc(v.name)}</strong>${v.consistency != null ? ` · r=${v.consistency.toFixed(2)}` : ""}</div>
          <div class="compass-poles"><span>− ${esc(v.less || "less")}</span><span>+ ${esc(v.more || "more")}</span></div>
        </div>`
      )
      .join("");

    const calls = a.recent_calls || [];
    const marginaliaHtml = calls.length
      ? `<details class="marginalia">
          <summary>Marginalia (${calls.length} recent calls)</summary>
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
      <h3 class="folio-title">
        <span>${esc(a.name)}</span>
        <button class="ghost" type="button" data-wake="${esc(a.name)}">Wake</button>
      </h3>
      <div class="meta-line">Edition: ${esc(a.adapter)} · Wake #${esc(a.wake)}${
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
    agentsList.appendChild(card);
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

fetch("/api/state")
  .then((r) => r.json())
  .then(renderState);

const es = new EventSource("/api/events");
es.addEventListener("message", (e) => appendMsg(JSON.parse(e.data)));
es.addEventListener("gpu", (e) => {
  const d = JSON.parse(e.data);
  updateGpuAndDiorama(d.state, lastAgents);
});
es.addEventListener("state", (e) => renderState(JSON.parse(e.data)));
