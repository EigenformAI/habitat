// Truth rules for the live conservatory plate (habitat/static/stations.js).
// Run with `node --test habitat/tests/stations.test.js`; test_stations_js.py runs it under pytest.
const test = require("node:test");
const assert = require("node:assert/strict");
const S = require("../habitat/static/stations.js");

const snap = (gpu, names = ["cedar", "aster"]) => ({ gpu_state: gpu, agents: names.map((name) => ({ name, wake: 1 })) });
const run = (...events) => events.reduce(S.reduce, S.initial());
const live = (gpu, names) => S.view(run({ type: "open" }, { type: "fetched", gen: 1, snapshot: snap(gpu, names), at: 0 }));
const activities = (v) => v.agents.map((a) => a.activity);

test("the web runner's research label puts that agent on the GPU", () => {
  const v = live("research:cedar");
  assert.equal(v.conn, "live");
  assert.deepEqual(activities(v), ["inference", null]);
  assert.deepEqual(activities(live("training:aster")), [null, "training"]);
});

test("a training cycle with no agent named, or a holder off the roster, is pinned on no one", () => {
  const starting = live("training");
  assert.equal(starting.gpu.kind, "preparing");
  assert.deepEqual(activities(starting), [null, null]);
  const elsewhere = live("research:willow");
  assert.equal(elsewhere.gpu.holder, "willow");
  assert.equal(elsewhere.gpu.onRoster, false);
  assert.deepEqual(activities(elsewhere), [null, null]);
  assert.equal(live("unreported").gpu.kind, "unknown");
});

test("an unknown GPU signal neither lights the busy lamp nor claims that an agent is off the GPU", () => {
  const v = live("unrecognised");
  assert.equal(S.busy(v.gpu), false);
  assert.equal(S.gpuRelation(v.agents[0], v.gpu), "GPU activity unknown.");
  assert.equal(S.busy(live("training").gpu), true);
  assert.equal(S.busy(live("research:willow").gpu), true);
});

test("a reconnect is not live until a snapshot requested on that connection arrives", () => {
  let s = run({ type: "open" }, { type: "fetched", gen: 1, snapshot: snap("idle"), at: 0 });
  s = S.reduce(s, { type: "error" });
  assert.equal(S.view(s).conn, "held");
  s = S.reduce(s, { type: "open" });
  assert.equal(S.view(s).conn, "resyncing");
  s = S.reduce(s, { type: "fetched", gen: 1, snapshot: snap("research:cedar"), at: 1 }); // requested before the drop
  assert.equal(S.view(s).conn, "resyncing");
  s = S.reduce(s, { type: "fetched", gen: 2, snapshot: snap("idle"), at: 2 });
  assert.equal(S.view(s).conn, "live");
});

test("a GPU push while resyncing cannot change what the held snapshot reports", () => {
  let s = run(
    { type: "open" },
    { type: "fetched", gen: 1, snapshot: snap("training:aster"), at: 0 },
    { type: "error" },
    { type: "open" },
    { type: "gpu", state: "research:cedar" },
  );
  assert.equal(S.view(s).conn, "resyncing");
  assert.equal(S.view(s).gpu.holder, "aster");
  s = S.reduce(s, { type: "fetched", gen: 2, snapshot: snap("idle"), at: 1 });
  assert.equal(S.view(s).conn, "live");
  assert.equal(S.view(s).gpu.holder, "cedar");
});

test("a GPU change or state pushed while the snapshot request is in flight is not overwritten by it", () => {
  const s = run({ type: "open" }, { type: "gpu", state: "idle" }, { type: "fetched", gen: 1, snapshot: snap("research:cedar"), at: 0 });
  assert.equal(S.view(s).gpu.kind, "idle");
  const pushed = run({ type: "open" }, { type: "state", snapshot: snap("idle", ["cedar"]), at: 1 }, { type: "fetched", gen: 1, snapshot: snap("research:cedar", ["cedar", "aster"]), at: 0 });
  assert.deepEqual(S.view(pushed).agents.map((a) => a.name), ["cedar"]);
});

test("malformed agents are skipped and unreadable values are not shown as facts", () => {
  const raw = { gpu_state: 7, agents: [null, { name: 3 }, { name: "ash", steering: { x: "a", y: 2 }, due_training: "yes" }, { name: "ash" }] };
  const v = S.view(run({ type: "open" }, { type: "fetched", gen: 1, snapshot: raw, at: 0 }));
  assert.deepEqual(v.agents.map((a) => a.name), ["ash"]);
  assert.deepEqual(v.agents[0].steering, [["y", 2]]);
  assert.equal(v.agents[0].due, null);
  assert.equal(v.gpu.kind, "unreported"); // no claim that the GPU is busy or idle
});

test("CPU-only snapshots label the compute device as CPU instead of GPU", () => {
  const cpuSnap = { gpu_state: "idle", vram_gb: 0, agents: [{ name: "ash", wake: 1 }] };
  const v = S.view(run({ type: "open" }, { type: "fetched", gen: 1, snapshot: cpuSnap, at: 0 }));
  assert.equal(v.device, "CPU");
  assert.equal(S.statusWord(v.agents[0], v.gpu, v.device), "off CPU");
  assert.equal(S.gpuRelation(v.agents[0], v.gpu, v.device), "Not on the CPU. CPU idle.");
  assert.match(S.summary(v, () => "12:00"), /^CPU idle\./);
});
