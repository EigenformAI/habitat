/* The pure half of the conservatory plate: wire data in, what the plate may claim out.
 *
 * Nothing here touches the DOM, so the truth rules also run under Node
 * (habitat/tests/stations.test.js). The page gets it as window.HabitatStations.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.HabitatStations = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const MAX_STRENGTH = 15; // Modulo's steering ceiling; bars are drawn against it.

  // GPU broker labels. The web runner says research:<agent>; the Discord and
  // mailbox runners say thinking:<agent>. A bare "training" is a training cycle
  // starting (the model unloading) before any agent's run begins.
  function readGpu(label, names) {
    if (typeof label !== "string" || label === "") return { kind: "unreported", label: "not reported" };
    if (label === "idle") return { kind: "idle", label };
    if (label === "training") return { kind: "preparing", label };
    const cut = label.indexOf(":");
    const verb = label.slice(0, cut);
    const holder = label.slice(cut + 1);
    if (cut > 0 && holder && (verb === "research" || verb === "thinking" || verb === "training")) {
      const kind = verb === "training" ? "training" : "inference";
      return { kind, verb, holder, onRoster: names.has(holder), label };
    }
    return { kind: "unknown", label };
  }

  const text = (v) => (typeof v === "string" ? v : null);
  const count = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);

  function readAgents(raw) {
    const out = [];
    const seen = new Set();
    for (const a of Array.isArray(raw) ? raw : []) {
      if (!a || typeof a !== "object" || !text(a.name) || seen.has(a.name)) continue;
      seen.add(a.name);
      const steer = a.steering && typeof a.steering === "object" && !Array.isArray(a.steering) ? a.steering : {};
      out.push({
        name: a.name,
        wake: count(a.wake),
        adapter: text(a.adapter),
        due: typeof a.due_training === "boolean" ? a.due_training : null,
        steering: Object.entries(steer).filter(([, v]) => count(v) !== null),
        calls: (Array.isArray(a.recent_calls) ? a.recent_calls : [])
          .filter((c) => c && typeof c === "object" && text(c.name))
          .map((c) => ({ name: c.name, wake: count(c.wake), ok: c.ok === true, message: text(c.message) || "" })),
        raw: a,
      });
    }
    return out;
  }

  // Connection statechart. `gen` counts stream opens; a fetched snapshot only
  // counts as current if it was requested on the open stream that is still up.
  function initial() {
    return { stream: "connecting", gen: 0, fresh: false, snapshot: null, at: null, gpu: null, pushedGpu: null, pushedState: false };
  }

  function reduce(s, ev) {
    switch (ev.type) {
      case "open":
        return { ...s, stream: "open", gen: s.gen + 1, fresh: false, pushedGpu: null, pushedState: false };
      case "error":
        return s.stream === "down" ? s : { ...s, stream: "down", fresh: false };
      case "gpu":
        if (s.stream !== "open") return s;
        // Keep the held display intact until this connection has a roster.
        return { ...s, gpu: s.fresh ? ev.state : s.gpu, pushedGpu: ev.state };
      case "state":
        if (s.stream !== "open" || !isObject(ev.snapshot)) return s;
        return { ...s, snapshot: ev.snapshot, at: ev.at, gpu: ev.snapshot.gpu_state, fresh: true, pushedState: true, pushedGpu: null };
      case "fetched":
        // A pushed state already beat this response; a pushed gpu label may be newer than it.
        if (s.stream !== "open" || ev.gen !== s.gen || s.pushedState || !isObject(ev.snapshot)) return s;
        return { ...s, snapshot: ev.snapshot, at: ev.at, gpu: s.pushedGpu ?? ev.snapshot.gpu_state, fresh: true };
      default:
        return s;
    }
  }

  const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);

  function view(s) {
    const agents = s.snapshot ? readAgents(s.snapshot.agents) : [];
    const gpu = readGpu(s.gpu, new Set(agents.map((a) => a.name)));
    for (const a of agents) {
      const holds = (gpu.kind === "inference" || gpu.kind === "training") && gpu.holder === a.name;
      a.activity = holds ? gpu.kind : null;
      a.verb = holds ? gpu.verb : null;
    }
    let conn;
    if (!s.snapshot) conn = s.stream === "down" ? "unreachable" : "connecting";
    else if (s.stream !== "open") conn = "held";
    else conn = s.fresh ? "live" : "resyncing";
    const device = (s.snapshot && (s.snapshot.vram_gb === 0 || s.snapshot.model?.device_map === "cpu")) ? "CPU" : "GPU";
    return { conn, agents, gpu, device, at: s.at, hasSnapshot: Boolean(s.snapshot) };
  }

  // Short words for a station's tag. Off the device we only know what is reported:
  // no "idle", "waiting" or queue position is claimed.
  function statusWord(a, gpu, device = "GPU") {
    if (a.activity === "training") return "training";
    if (a.activity === "inference") return a.verb === "thinking" ? "thinking" : "researching";
    if (a.due === true) return "training due";
    if (gpu?.kind === "unknown" || gpu?.kind === "unreported") return `${device} unknown`;
    return `off ${device}`;
  }

  function steered(a) {
    return a.steering.some(([, v]) => v !== 0);
  }

  function emptySteering(wake) {
    return wake > 0 ? "No vectors reported." : "No steering report yet.";
  }

  function gpuSentence(gpu, device = "GPU") {
    switch (gpu.kind) {
      case "idle": return `${device} idle.`;
      case "unreported": return `${device} state not reported.`;
      case "preparing": return `${device} starting a training cycle; no agent named yet.`;
      case "inference":
      case "training": {
        const doing = gpu.kind === "training" ? "training" : gpu.verb === "thinking" ? "thinking" : "researching";
        return gpu.onRoster ? `${gpu.holder} is ${doing} on the ${device}.` : `${device} ${doing} for ${gpu.holder}, who is not on this roster.`;
      }
      default: return `${device} reports “${gpu.label}”, not a known activity.`;
    }
  }

  // One line under the scene; the page writes it into a role=status region only when it changes.
  function summary(v, clock) {
    if (v.conn === "connecting") return "Connecting to Habitat… no state received yet.";
    if (v.conn === "unreachable") return "Can’t reach Habitat; retrying. No state received yet.";
    if (v.conn === "held") return `Disconnected. Showing the snapshot from ${clock(v.at)}; live state unknown.`;
    if (v.conn === "resyncing") return `Reconnected. Waiting for a fresh snapshot (holding ${clock(v.at)}).`;
    const parts = [gpuSentence(v.gpu, v.device)];
    if (!v.agents.length) parts.push("No agents reported.");
    const due = v.agents.filter((a) => a.due === true && a.activity !== "training").map((a) => a.name);
    if (due.length) parts.push(`Training due: ${due.join(", ")}.`);
    const steer = v.agents.filter(steered).map((a) => a.name);
    if (steer.length) parts.push(`Last reported steering: ${steer.join(", ")}.`);
    return parts.join(" ");
  }

  // Where this agent stands relative to the compute device, for the inspector.
  function gpuRelation(a, gpu, device = "GPU") {
    if (a.activity === "training") return `Training: holds the ${device}.`;
    if (a.activity === "inference") return `${a.verb === "thinking" ? "Thinking" : "Researching"}: holds the ${device}.`;
    switch (gpu.kind) {
      case "idle": return `Not on the ${device}. ${device} idle.`;
      case "unreported": return `${device} state not reported.`;
      case "preparing": return `Not on the ${device}. A training cycle is starting.`;
      case "inference":
      case "training": {
        const doing = gpu.kind === "training" ? "training" : gpu.verb === "thinking" ? "thinking" : "researching";
        return `Not on the ${device}. ${gpu.holder}${gpu.onRoster ? "" : " (not on this roster)"} holds it, ${doing}.`;
      }
      default: return `${device} activity unknown.`;
    }
  }

  function neighbour(agents, name, delta) {
    if (!agents.length) return null;
    const i = agents.findIndex((a) => a.name === name);
    if (i < 0) return agents[delta > 0 ? 0 : agents.length - 1].name;
    return agents[(i + delta + agents.length) % agents.length].name;
  }

  // Whether the GPU is known to be doing something (lights the lantern and the header pill).
  const busy = (gpu) => gpu.kind === "inference" || gpu.kind === "training" || gpu.kind === "preparing";

  return { MAX_STRENGTH, busy, readGpu, readAgents, initial, reduce, view, statusWord, steered, emptySteering, summary, gpuRelation, neighbour };
});
