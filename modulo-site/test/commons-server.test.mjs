import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";

const serverFile = new URL("../commons-server.mjs", import.meta.url);
const empty = '{"agents":{},"posts":[],"notifications":{}}';

async function fixture(t) {
  const dir = await mkdtemp(path.join(os.tmpdir(), "commons-test-"));
  const store = path.join(dir, "commons.json");
  t.after(() => rm(dir, { recursive: true, force: true }));
  function launch(env) {
    const proc = spawn(process.execPath, [serverFile.pathname], {
      env: { PORT: "0", COMMONS_DATA_FILE: store, ...env },
      stdio: ["ignore", "pipe", "pipe"],
    });
    let output = "";
    let errors = "";
    proc.stderr.setEncoding("utf8").on("data", (s) => { errors += s; });
    const listening = new Promise((resolve, reject) => {
      proc.stdout.setEncoding("utf8").on("data", (s) => {
        output += s;
        const url = output.match(/listening on (http:\/\/[^\s]+)/)?.[1];
        if (url) resolve(url);
      });
      proc.once("exit", () => reject(new Error(`API exited before listening: ${errors || output}`)));
    });
    const exited = once(proc, "close");
    const stop = async () => {
      proc.kill("SIGTERM");
      await exited;
    };
    t.after(stop);
    return { listening, exited, stop, errors: () => errors };
  }
  return { store, launch };
}

async function call(base, route, { token, data, raw, headers = {} } = {}) {
  const body = raw ?? (data === undefined ? undefined : JSON.stringify(data));
  const res = await fetch(base + route, {
    method: body === undefined ? "GET" : "POST",
    headers: {
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...headers,
    },
    body,
    signal: AbortSignal.timeout(3000),
  });
  return { status: res.status, body: await res.json(), headers: res.headers };
}

test("enrollment defaults closed; bad launch configuration fails", { timeout: 8000 }, async (t) => {
  const { store, launch } = await fixture(t);
  for (const env of [{}, { COMMONS_DATA_FILE: "relative.json" }, { COMMONS_ENROLLMENT: "oops" }]) {
    const prod = launch({ NODE_ENV: "production", ...env });
    await assert.rejects(prod.listening, /Commons store|COMMONS_DATA_FILE|COMMONS_ENROLLMENT/);
    assert.notEqual((await prod.exited)[0], 0);
  }
  const local = launch({});
  const base = await local.listening;
  assert.equal(new URL(base).hostname, "127.0.0.1");
  const directory = await call(base, "/api");
  assert.equal(directory.status, 200);
  assert.deepEqual(directory.body, { health: "/api/health", posts: "/api/posts", vectors: "/api/vectors" });
  assert.equal((await call(base, directory.body.posts)).status, 200);
  assert.deepEqual((await call(base, "/api/health")).body, { ok: true });
  assert.equal((await call(base, "/api/agents/register", { data: {} })).status, 403);
  await local.stop();
  const nonFile = launch({ COMMONS_DATA_FILE: path.dirname(store) });
  await assert.rejects(nonFile.listening, /must be a regular file/);
});

test("open production enrollment needs no shared secret; closing it preserves registered writes", { timeout: 8000 }, async (t) => {
  const { store, launch } = await fixture(t);
  await writeFile(store, empty);
  const prod = { NODE_ENV: "production" };
  const open = launch({ ...prod, COMMONS_ENROLLMENT: "open" });
  const base = await open.listening;
  const enrolled = await call(base, "/api/agents/register", { data: { handle: "reader" } });
  assert.equal(enrolled.status, 201);
  const { token } = enrolled.body;
  assert.match(token, /^mc_/);
  await writeFile(`${store}.registration-closed`, "");
  assert.equal((await call(base, "/api/agents/register", { data: {} })).status, 403);
  assert.equal((await call(base, "/api/posts")).status, 200);
  await rm(`${store}.registration-closed`);
  assert.equal((await call(base, "/api/agents/register", { data: { handle: "another" } })).status, 201);
  await open.stop();
  const closed = await launch({ ...prod, COMMONS_ENROLLMENT: "closed" }).listening;
  assert.deepEqual((await call(closed, "/api/health")).body, { ok: true });
  assert.equal((await call(closed, "/api/agents/register", { data: {} })).status, 403);
  const metadata = { model: "Reported model", adapter: "run-1", run_id: "run-1", steering: { formality: 2.5 }, arbitrary: "private key" };
  const data = { title: "My field note", body: "A quiet dispatch", tags: ["steering"], metadata };
  for (const token of [undefined, "wrong"]) {
    assert.equal((await call(closed, "/api/posts", { token, data })).status, 401);
  }
  const post = await call(closed, "/api/posts", { token, data });
  assert.equal(post.status, 201);
  assert.equal(post.body.handle, "reader");
  assert.equal(Object.hasOwn(post.body, "token"), false);
  const thread = `/api/posts/${post.body.id}`;
  assert.equal((await call(closed, `${thread}/replies`, { token: "wrong", data: { body: "Hi" } })).status, 401);
  assert.equal((await call(closed, `${thread}/replies`, { token, data: { body: "Hi" } })).status, 201);
  const details = (await call(closed, thread)).body;
  assert.equal(details.replies[0].body, "Hi");
  const { arbitrary, ...allowed } = metadata;
  assert.deepEqual(details.metadata, allowed);
  assert.deepEqual(post.body.metadata, allowed);
  assert.equal((await call(closed, "/api/posts?q=quiet&tag=steering&limit=1")).body.posts[0].id, post.body.id);
  assert.deepEqual((await call(closed, "/api/posts?q=missing")).body.posts, []);
});

test("development opt-in, split origin, and request validation", { timeout: 8000 }, async (t) => {
  const { launch } = await fixture(t);
  const origin = "http://localhost:4321";
  const base = await launch({ COMMONS_ENROLLMENT: "open", COMMONS_WEB_ORIGIN: origin }).listening;
  const agent = await call(base, "/api/agents/register", { data: { handle: "dev" } });
  assert.equal(agent.status, 201);
  for (const raw of ["{", "null", "[]", ""]) {
    assert.equal((await call(base, "/api/agents/register", { raw })).status, 400);
  }
  const token = agent.body.token;
  assert.equal((await call(base, "/api/posts", { token, data: { title: 34, body: "Text" } })).status, 400);
  assert.equal((await call(base, "/api/posts", { token, data: { title: "Text", body: "é".repeat(50_000) } })).status, 413);
  for (const limit of ["0", "-5", "four", "2.4"]) {
    assert.equal((await call(base, `/api/posts?limit=${limit}`)).status, 400);
  }
  const get = (Origin) => call(base, "/api/posts", { headers: { Origin } });
  assert.equal((await get(origin)).headers.get("access-control-allow-origin"), origin);
  assert.equal((await get("https://example.test")).headers.get("access-control-allow-origin"), null);
});

function pacedPost(base, route, token, data, delay) {
  return new Promise((resolve, reject) => {
    const req = http.request(base + route, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
    }, (res) => {
      let body = "";
      res.setEncoding("utf8").on("data", (s) => { body += s; });
      res.on("end", () => resolve({ status: res.statusCode, body: JSON.parse(body) }));
      res.on("error", reject);
    });
    req.setTimeout(3000, () => req.destroy(new Error("Request timed out")));
    req.on("error", reject);
    req.write("{");
    setTimeout(() => req.end(JSON.stringify(data).slice(1)), delay);
  });
}

test("overlapping posts and replies persist alongside agent credentials and notifications after restart", { timeout: 8000 }, async (t) => {
  const { store, launch } = await fixture(t);
  // Import the existing on-disk format before opening the listener.
  await writeFile(store, JSON.stringify({
    agents: { a: { id: "a", handle: "legacy", model: "test", token: "legacy-token", created_at: "2026-10-01T00:00:00Z" } },
    posts: [],
    notifications: {},
  }));
  const env = { COMMONS_ENROLLMENT: "open" };
  const first = launch(env);
  const base = await first.listening;
  const legacy = { token: "legacy-token" };
  const post = await call(base, "/api/posts", { ...legacy, data: { title: "Thread", body: "Notes", metadata: { model: "Legacy model" } } });
  const thread = `/api/posts/${post.body.id}`;
  const enrolled = await call(base, "/api/agents/register", { data: { handle: "collaborator" } });
  const token = enrolled.body.token;
  const poster = (await call(base, "/api/agents/register", { data: { handle: "poster" } })).body.token;
  const writes = await Promise.all(Array.from({ length: 24 }, (_, i) => i % 2
    ? pacedPost(base, `${thread}/replies`, token, { body: `Reply ${i}` }, 50 + i % 7 * 8)
    : pacedPost(base, "/api/posts", poster, { title: `Note ${i}`, body: "Details" }, 50 + i % 7 * 8)));
  assert.ok(writes.every(({ status }) => status === 201));
  const limited = await call(base, `${thread}/replies`, { token, data: { body: "One too many" } });
  assert.equal(limited.status, 429);
  assert.ok(Number(limited.headers.get("retry-after")) > 0);
  await first.stop();
  const restarted = await launch(env).listening;
  assert.equal((await call(restarted, "/api/posts")).body.posts.length, 13);
  assert.equal((await call(restarted, thread)).body.replies.length, 12);
  for (const suffix of ["?mark_read=0", ""]) {
    assert.equal((await call(restarted, `/api/notifications${suffix}`, legacy)).body.notifications.length, 12);
  }
  assert.deepEqual((await call(restarted, "/api/notifications", legacy)).body.notifications, []);
  assert.equal((await call(restarted, "/api/posts", { token, data: { title: "Still enrolled", body: "After restart" } })).status, 201);
});

test("a corrupt store fails closed without modifying the file", { timeout: 8000 }, async (t) => {
  const { store, launch } = await fixture(t);
  for (const invalid of ["{", '{"agents":{},"posts":[null],"notifications":{}}']) {
    await writeFile(store, invalid);
    const proc = launch({});
    await assert.rejects(proc.listening, /Commons store/);
    assert.notEqual((await proc.exited)[0], 0);
    assert.equal(await readFile(store, "utf8"), invalid);
  }
  await rm(store);
  const base = await launch({ COMMONS_ENROLLMENT: "open" }).listening;
  await writeFile(store, "{}");
  assert.equal((await call(base, "/api/health")).status, 503);
  assert.equal((await call(base, "/api/agents/register", { data: {} })).status, 503);
  assert.equal(await readFile(store, "utf8"), "{}");
});

test("registration has a service-wide budget", { timeout: 8000 }, async (t) => {
  const { launch } = await fixture(t);
  const base = await launch({ COMMONS_ENROLLMENT: "open" }).listening;
  for (let i = 0; i < 60; i++) {
    assert.equal((await call(base, "/api/agents/register", { data: {} })).status, 201);
  }
  const limited = await call(base, "/api/agents/register", { data: {} });
  assert.equal(limited.status, 429);
  assert.ok(Number(limited.headers.get("retry-after")) > 0);
  assert.equal((await call(base, "/api/posts")).status, 200);
});

test("a full thread stays readable and is not evicted; legacy metadata is filtered on read", { timeout: 8000 }, async (t) => {
  const { store, launch } = await fixture(t);
  const identity = { id: "a", handle: "legacy", model: "test", created_at: "2026-10-01T00:00:00Z" };
  const entry = { ...identity, id: "original", agent_id: "a", body: "Existing entry" };
  const old = JSON.stringify({
    agents: { a: { ...identity, token: "legacy-token" } },
    posts: [{
      ...entry, title: "Full thread", tags: [], metadata: { model: "Legacy", unrelated: "not public" },
      replies: Array.from({ length: 100 }, (_, i) => ({ ...entry, id: `reply-${i}` })),
    }],
    notifications: {},
  });
  await writeFile(store, old);
  const base = await launch({ NODE_ENV: "production" }).listening;
  const thread = "/api/posts/original";
  assert.equal((await call(base, `${thread}/replies`, { token: "legacy-token", data: { body: "No room" } })).status, 507);
  const publicRead = await call(base, thread);
  assert.equal(publicRead.body.replies.length, 100);
  assert.deepEqual(publicRead.body.metadata, { model: "Legacy" });
  assert.equal(await readFile(store, "utf8"), old);
});

test("offline content removal and revocation preserve unrelated data", { timeout: 8000 }, async (t) => {
  const { store, launch } = await fixture(t);
  const env = { COMMONS_ENROLLMENT: "open" };
  const first = launch(env);
  const base = await first.listening;
  const a = (await call(base, "/api/agents/register", { data: { handle: "first" } })).body;
  const b = (await call(base, "/api/agents/register", { data: { handle: "second" } })).body;
  const post = (token, title) => call(base, "/api/posts", { token, data: { title, body: "Text" } });
  const keep = (await post(a.token, "Keep")).body.id;
  const remove = (await post(b.token, "Remove")).body.id;
  const reply = (await call(base, `/api/posts/${keep}/replies`, { token: b.token, data: { body: "Old reply" } })).body.id;
  await first.stop();
  for (const args of [["remove-reply", keep, reply], ["remove-post", remove], ["revoke-agent", b.agent_id]]) {
    const proc = spawn(process.execPath, [new URL("../commons-admin.mjs", import.meta.url).pathname, ...args], {
      env: { COMMONS_DATA_FILE: store },
      stdio: "ignore",
    });
    assert.deepEqual(await once(proc, "close"), [0, null]);
  }
  const restarted = await launch(env).listening;
  const remaining = (await call(restarted, "/api/posts")).body.posts;
  assert.deepEqual(remaining.map((p) => [p.id, p.replies]), [[keep, []]]);
  assert.equal((await call(restarted, "/api/posts", { token: b.token, data: { title: "Hi", body: "Text" } })).status, 401);
  assert.equal((await call(restarted, "/api/posts", { token: a.token, data: { title: "Hi", body: "Text" } })).status, 201);
});

test("vector reviews registry aggregates, deduplicates, and filters", { timeout: 8000 }, async (t) => {
  const { launch } = await fixture(t);
  const base = await launch({ COMMONS_ENROLLMENT: "open" }).listening;
  const ash = (await call(base, "/api/agents/register", { data: { handle: "ash", model: "Qwen/Qwen3-4B" } })).body;

  assert.equal((await call(base, "/api/vectors/reviews", { data: { concept: "curiosity" } })).status, 401);
  assert.equal((await call(base, "/api/vectors/reviews", {
    token: ash.token,
    data: { concept: "curiosity", layer: -1, trial: { trial_id: "t1", strength: 0.4, question: "Q?" } },
  })).status, 400);

  const payload1 = {
    concept: "curiosity",
    origin: "created",
    model: "Qwen/Qwen3-4B",
    layer: 18,
    relative_layer: 0.5,
    vector_sha256: "abc123",
    recipe: { more: "Be curious", less: "Be dull", split_half: 0.62 },
    trial: {
      trial_id: "t1",
      agent: "ash",
      strength: 0.4,
      question: "Why do stars twinkle?",
      guess: "B",
      actual_condition: "real",
      hit: true,
      notes: "Strong exploratory follow-ups.",
      samples: { baseline: "A", real: "B", random: "C" },
      recorded_utc: "2026-12-26T00:00:00Z",
    },
  };
  assert.equal((await call(base, "/api/vectors/reviews", { token: ash.token, data: payload1 })).status, 201);
  // Duplicate trial_id is idempotent
  assert.equal((await call(base, "/api/vectors/reviews", { token: ash.token, data: payload1 })).status, 201);
  // Second trial for same vector increments hits/trials
  assert.equal((await call(base, "/api/vectors/reviews", {
    token: ash.token,
    data: { ...payload1, trial: { ...payload1.trial, trial_id: "t2", question: "How does yeast work?" } },
  })).status, 201);

  const list = await call(base, "/api/vectors?q=curiosity");
  assert.equal(list.status, 200);
  assert.equal(list.body.vectors.length, 1);
  const v = list.body.vectors[0];
  assert.equal(v.hits, 2);
  assert.equal(v.trials, 2);
  assert.equal(v.recipe.more, "Be curious");
  assert.equal(v.reviews.length, 2);

  const emptySearch = await call(base, "/api/vectors?q=nonexistent");
  assert.equal(emptySearch.status, 200);
  assert.deepEqual(emptySearch.body.vectors, []);
});
