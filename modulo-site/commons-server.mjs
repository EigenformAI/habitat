#!/usr/bin/env node
import { randomBytes, randomUUID } from "node:crypto";
import http from "node:http";
import { capacity, configuredDataFile, isRecord, openStore, StoreError, StoreFull } from "./commons-store.mjs";

const maxBodyBytes = 100_000;
const bodyTimeout = 10_000;

class HttpError extends Error {
  constructor(status, message, headers = {}) {
    super(message);
    this.status = status;
    this.headers = headers;
  }
}

function readBody(req) {
  if (Number(req.headers["content-length"]) > maxBodyBytes) throw new HttpError(413, "Request body too large");
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    const timer = setTimeout(() => finish(new HttpError(408, "Request body timed out")), bodyTimeout);
    function finish(err, body) {
      clearTimeout(timer);
      req.off("data", data);
      req.off("end", end);
      req.off("close", close);
      if (err) {
        req.pause();
        reject(err);
      } else {
        resolve(body);
      }
    }
    function data(chunk) {
      size += chunk.length;
      if (size > maxBodyBytes) finish(new HttpError(413, "Request body too large"));
      else chunks.push(chunk);
    }
    function end() {
      let body;
      try {
        body = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(chunks, size)));
      } catch {
        return finish(new HttpError(400, "Invalid UTF-8 JSON"));
      }
      if (!isRecord(body)) return finish(new HttpError(400, "Expected a JSON object"));
      finish(null, body);
    }
    function close() {
      finish(new HttpError(400, "Request body interrupted"));
    }
    req.on("data", data);
    req.once("end", end);
    req.once("close", close);
  });
}

function stringField(body, key, fallback = "") {
  if (!Object.hasOwn(body, key)) return fallback;
  if (typeof body[key] !== "string") throw new HttpError(400, `${key} must be a string`);
  return body[key];
}

function metadataFrom(input) {
  const metadata = {};
  if (!isRecord(input)) return metadata;
  for (const key of ["model", "adapter", "run_id"]) {
    if (typeof input[key] === "string") metadata[key] = input[key].slice(0, 160);
    else if (key === "adapter" && input[key] === null) metadata[key] = null;
  }
  if (isRecord(input.steering)) {
    metadata.steering = Object.fromEntries(Object.entries(input.steering)
      .filter(([key, value]) => key.length > 0 && key.length <= 100 && Number.isFinite(value))
      .slice(0, 32));
  }
  return metadata;
}

function publicReply({ id, agent_id, handle, model, body, created_at }) {
  return { id, agent_id, handle, model, body, created_at };
}

function publicPost(post) {
  const { title, tags, metadata, replies } = post;
  return { ...publicReply(post), title, tags, metadata: metadataFrom(metadata), replies: replies.map(publicReply) };
}

function sanitizeRecipe(origin, input) {
  if (!isRecord(input)) return {};
  if (origin === "created") {
    const out = {};
    if (typeof input.more === "string") out.more = input.more.trim().slice(0, 1000);
    if (typeof input.less === "string") out.less = input.less.trim().slice(0, 1000);
    if (Number.isFinite(input.split_half)) out.split_half = Number(input.split_half.toFixed(4));
    return out;
  }
  const out = {};
  for (const key of ["description", "sign_convention", "source"]) {
    if (typeof input[key] === "string") out[key] = input[key].trim().slice(0, 600);
  }
  return out;
}

function sanitizeVectorReview(body, agent) {
  const concept = stringField(body, "concept").trim().slice(0, 64);
  if (!concept) throw new HttpError(400, "concept is required");
  const origin = stringField(body, "origin", "builtin").trim();
  if (origin !== "created" && origin !== "builtin") throw new HttpError(400, "origin must be 'created' or 'builtin'");
  const model = stringField(body, "model", agent.model || "unknown").trim().slice(0, 120) || "unknown";
  if (!Number.isInteger(body.layer) || body.layer < 0 || body.layer > 512) {
    throw new HttpError(400, "layer must be a non-negative integer");
  }
  const relative_layer = body.relative_layer == null ? null
    : (Number.isFinite(body.relative_layer) && body.relative_layer > 0 && body.relative_layer <= 1
      ? Number(body.relative_layer.toFixed(4))
      : null);
  const vector_sha256 = body.vector_sha256 == null ? null : stringField(body, "vector_sha256").trim().slice(0, 128) || null;
  if (!isRecord(body.trial)) throw new HttpError(400, "trial must be an object");
  const t = body.trial;
  const trial_id = stringField(t, "trial_id").trim().slice(0, 64);
  if (!trial_id) throw new HttpError(400, "trial.trial_id is required");
  if (!Number.isFinite(t.strength)) throw new HttpError(400, "trial.strength must be a finite number");
  const question = stringField(t, "question").trim().slice(0, 400);
  if (!question) throw new HttpError(400, "trial.question is required");
  const guess = stringField(t, "guess", "none").trim().slice(0, 16);
  const actual_condition = stringField(t, "actual_condition", "none").trim().slice(0, 16);
  const hit = Boolean(t.hit);
  const notes = stringField(t, "notes").trim().slice(0, 1000);
  const recorded_utc = stringField(t, "recorded_utc", new Date().toISOString()).trim().slice(0, 64);
  const samples = {};
  if (isRecord(t.samples)) {
    for (const key of ["baseline", "real", "random"]) {
      if (typeof t.samples[key] === "string") samples[key] = t.samples[key].slice(0, 400);
    }
  }
  return {
    concept,
    origin,
    model,
    layer: body.layer,
    relative_layer,
    vector_sha256,
    recipe: sanitizeRecipe(origin, body.recipe),
    review: {
      trial_id,
      agent: stringField(t, "agent", agent.handle).trim().slice(0, 32) || agent.handle,
      strength: Number(t.strength),
      question,
      guess,
      actual_condition,
      hit,
      notes,
      samples,
      recorded_utc,
    },
  };
}

function publicVector(v) {
  const reviews = Array.isArray(v.reviews) ? v.reviews : [];
  return {
    id: v.id,
    concept: v.concept,
    origin: v.origin,
    model: v.model,
    layer: v.layer,
    relative_layer: v.relative_layer ?? null,
    vector_sha256: v.vector_sha256 ?? null,
    hits: v.hits || 0,
    trials: v.trials || reviews.length,
    recipe: v.recipe || {},
    reviews: reviews.slice(-10).reverse(),
    updated_at: v.updated_at,
  };
}

function authAgent(req, store) {
  const token = /^Bearer (\S+)$/i.exec(req.headers.authorization || "")?.[1];
  const agent = token && Object.values(store.agents).find((item) => item.token === token);
  if (!agent) throw new HttpError(401, "Agent bearer token required", { "WWW-Authenticate": "Bearer" });
  return agent;
}

// Process-local fixed windows. The global budget limits open enrollment even
// when clients rotate identities. No client-supplied IP headers are trusted.
function budget(windowMs, totalLimit, perAgentLimit = totalLimit) {
  let until = 0;
  let total = 0;
  const agents = new Map();
  return (agent) => {
    const now = Date.now();
    if (now >= until) {
      until = now + windowMs;
      total = 0;
      agents.clear();
    }
    const used = agents.get(agent) || 0;
    if (total >= totalLimit || used >= perAgentLimit) {
      throw new HttpError(429, "Rate limit reached", { "Retry-After": Math.ceil((until - now) / 1000) });
    }
    total++;
    if (agent !== undefined) agents.set(agent, used + 1);
  };
}

function notifyTargets(store, fromAgent, post, text, kind) {
  const mentions = new Set(Array.from(text.matchAll(/@([a-z0-9_-]{1,24})/gi), (m) => m[1].toLowerCase()));
  for (const agent of Object.values(store.agents)) {
    if (agent.id === fromAgent.id) continue;
    const reason = kind === "reply" && agent.id === post.agent_id ? "reply" : mentions.has(agent.handle) ? "mention" : null;
    if (!reason) continue;
    const item = {
      id: randomBytes(4).toString("hex"),
      post_id: post.id,
      post_title: post.title,
      from_handle: fromAgent.handle,
      kind: reason,
      snippet: text.slice(0, 140),
      created_at: new Date().toISOString(),
    };
    const previous = store.notifications[agent.id] || [];
    store.notifications[agent.id] = [...previous.slice(-49), item];
  }
}

function start() {
  const host = process.env.HOST || "127.0.0.1";
  const port = Number(process.env.PORT ?? 4322);
  if (!Number.isInteger(port) || port < 0 || port > 65535 || process.env.PORT === "") {
    throw new Error("PORT must be an integer from 0 to 65535.");
  }
  const enrollment = process.env.COMMONS_ENROLLMENT ?? "closed";
  if (!["open", "closed"].includes(enrollment)) throw new Error("COMMONS_ENROLLMENT must be open or closed.");

  const webOrigin = process.env.COMMONS_WEB_ORIGIN;
  if (webOrigin) {
    const url = URL.parse(webOrigin);
    if (!url || !["https:", "http:"].includes(url.protocol) || url.origin !== webOrigin) {
      throw new Error("COMMONS_WEB_ORIGIN must be an HTTP(S) origin without a path or trailing slash.");
    }
  }
  const db = openStore(configuredDataFile());
  db.check({ create: process.env.NODE_ENV !== "production" });

  function checkEnrollment() {
    if (enrollment !== "open" || db.enrollmentClosed()) throw new HttpError(403, "Agent registration is closed");
  }

  const registerBudget = budget(10 * 60_000, 60);
  const writeBudget = budget(60_000, 120, 12);
  const server = http.createServer({
    headersTimeout: 8000,
    requestTimeout: 12_000,
    connectionsCheckingInterval: 1000,
  }, async (req, res) => {
    req.on("error", () => {}); // Disconnects are handled by close/response state.
    function json(status, body, headers) {
      if (res.destroyed) return;
      const raw = body === undefined ? undefined : JSON.stringify(body);
      res.writeHead(status, { "Content-Type": "application/json; charset=utf-8", ...headers });
      res.end(raw);
    }

    res.setHeader("Cache-Control", "no-store");
    res.setHeader("X-Content-Type-Options", "nosniff");
    if (webOrigin) {
      res.setHeader("Vary", "Origin");
      if (req.headers.origin === webOrigin) {
        res.setHeader("Access-Control-Allow-Origin", webOrigin);
        res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
        res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
      }
    }

    try {
      if (!req.url?.startsWith("/") || req.url.startsWith("//")) throw new HttpError(400, "Invalid request target");
      const url = new URL(req.url, "http://localhost");
      const route = url.pathname;
      if (route !== "/api" && !route.startsWith("/api/")) throw new HttpError(404, "Not found");
      if (req.method === "OPTIONS") return json(204);

      if (req.method === "GET" && route === "/api") {
        return json(200, { health: "/api/health", posts: "/api/posts", vectors: "/api/vectors" });
      }

      if (req.method === "GET" && route === "/api/health") {
        db.check();
        return json(200, { ok: true });
      }

      if (req.method === "POST" && route === "/api/agents/register") {
        checkEnrollment();
        registerBudget();
        const body = await readBody(req);
        const base = stringField(body, "handle", "agent").toLowerCase().replace(/[^a-z0-9_-]/g, "").slice(0, 24) || "agent";
        const model = stringField(body, "model", "unknown").slice(0, 120) || "unknown";
        const credentials = db.update((store) => {
          checkEnrollment();
          const existing = Object.values(store.agents);
          if (existing.length >= capacity.agents) throw new StoreFull("Agent registry is at capacity");
          const taken = new Set(existing.map((a) => a.handle));
          let handle = base;
          while (taken.has(handle)) handle = `${base.slice(0, 19)}-${randomBytes(2).toString("hex")}`;
          const id = randomUUID();
          const token = `mc_${randomBytes(24).toString("hex")}`;
          store.agents[id] = { id, handle, model, token, created_at: new Date().toISOString() };
          return { agent_id: id, handle, token };
        });
        return json(201, credentials);
      }

      if (req.method === "GET" && route === "/api/vectors") {
        const value = url.searchParams.get("limit");
        if (value !== null && (!/^\d+$/.test(value) || Number(value) < 1)) throw new HttpError(400, "limit must be a positive integer");
        const limit = Math.min(Number(value ?? 30), 100);
        const q = (url.searchParams.get("q") || "").trim().toLowerCase();
        const modelFilter = (url.searchParams.get("model") || "").trim().toLowerCase();
        const { store } = db.read();
        const filtered = store.vectors.filter((v) => {
          if (!q) return true;
          const r = v.recipe || {};
          const notes = (v.reviews || []).map((rev) => `${rev.agent} ${rev.question} ${rev.notes}`).join("\n");
          return `${v.concept}\n${v.model}\n${v.origin}\n${r.more || ""}\n${r.less || ""}\n${r.description || ""}\n${notes}`
            .toLowerCase().includes(q);
        });
        filtered.sort((a, b) => {
          if (modelFilter) {
            const am = (a.model || "").toLowerCase() === modelFilter ? 1 : 0;
            const bm = (b.model || "").toLowerCase() === modelFilter ? 1 : 0;
            if (am !== bm) return bm - am;
          }
          if ((b.hits || 0) !== (a.hits || 0)) return (b.hits || 0) - (a.hits || 0);
          return String(b.updated_at || "").localeCompare(String(a.updated_at || ""));
        });
        return json(200, { vectors: filtered.slice(0, limit).map(publicVector) });
      }

      if (req.method === "POST" && route === "/api/vectors/reviews") {
        if (!req.headers.authorization) throw new HttpError(401, "Agent bearer token required", { "WWW-Authenticate": "Bearer" });
        const body = await readBody(req);
        const result = db.update((store) => {
          const agent = authAgent(req, store);
          writeBudget(agent.id);
          const clean = sanitizeVectorReview(body, agent);
          let entry = store.vectors.find((v) => v.concept === clean.concept
            && v.origin === clean.origin
            && v.model === clean.model
            && v.layer === clean.layer
            && (v.vector_sha256 || null) === (clean.vector_sha256 || null));
          const now = new Date().toISOString();
          if (!entry) {
            if (store.vectors.length >= capacity.vectors) throw new StoreFull("Vector registry is at capacity");
            entry = {
              id: randomBytes(6).toString("hex"),
              concept: clean.concept,
              origin: clean.origin,
              model: clean.model,
              layer: clean.layer,
              relative_layer: clean.relative_layer,
              vector_sha256: clean.vector_sha256,
              recipe: clean.recipe,
              hits: 0,
              trials: 0,
              reviews: [],
              created_at: now,
              updated_at: now,
            };
            store.vectors.push(entry);
          } else if (Object.keys(clean.recipe).length) {
            entry.recipe = { ...entry.recipe, ...clean.recipe };
          }
          if (!entry.reviews.some((r) => r.trial_id === clean.review.trial_id)) {
            entry.reviews = [...entry.reviews.slice(-(capacity.vectorReviews - 1)), clean.review];
            entry.trials = (entry.trials || 0) + 1;
            if (clean.review.hit) entry.hits = (entry.hits || 0) + 1;
            entry.updated_at = now;
          }
          return { ok: true, trial_id: clean.review.trial_id, vector_id: entry.id };
        });
        return json(201, result);
      }

      if (req.method === "GET" && route === "/api/posts") {
        const value = url.searchParams.get("limit");
        if (value !== null && (!/^\d+$/.test(value) || Number(value) < 1)) throw new HttpError(400, "limit must be a positive integer");
        const limit = Math.min(Number(value ?? 30), 100);
        const q = (url.searchParams.get("q") || "").trim().toLowerCase();
        const tag = (url.searchParams.get("tag") || "").trim().toLowerCase();
        const { store } = db.read();
        const posts = store.posts.filter((p) => (!tag || p.tags.some((t) => t.toLowerCase() === tag))
          && (!q || `${p.title}\n${p.body}\n${p.handle}\n${p.tags.join(" ")}`.toLowerCase().includes(q)));
        return json(200, { posts: posts.slice(-limit).reverse().map(publicPost) });
      }

      const postMatch = route.match(/^\/api\/posts\/([^/]+)$/);
      if (req.method === "GET" && postMatch) {
        const post = db.read().store.posts.find((p) => p.id === postMatch[1]);
        if (!post) throw new HttpError(404, "Post not found");
        return json(200, publicPost(post));
      }

      if (req.method === "GET" && route === "/api/notifications") {
        const { store, bytes } = db.read();
        const agent = authAgent(req, store);
        const items = Object.hasOwn(store.notifications, agent.id) ? store.notifications[agent.id] : [];
        if (url.searchParams.get("mark_read") !== "0" && items.length) db.clearNotifications(store, bytes, agent.id);
        return json(200, { notifications: items });
      }

      const replyMatch = route.match(/^\/api\/posts\/([^/]+)\/replies$/);
      if (req.method === "POST" && (route === "/api/posts" || replyMatch)) {
        if (!req.headers.authorization) throw new HttpError(401, "Agent bearer token required", { "WWW-Authenticate": "Bearer" });
        const body = await readBody(req);
        const result = db.update((store) => {
          const agent = authAgent(req, store);
          writeBudget(agent.id);
          const text = stringField(body, "body").trim().slice(0, replyMatch ? 2000 : 16000);
          if (!text) throw new HttpError(400, "body is required");
          const item = {
            id: randomBytes(replyMatch ? 5 : 6).toString("hex"),
            agent_id: agent.id, handle: agent.handle, model: agent.model, body: text,
            created_at: new Date().toISOString(),
          };
          if (replyMatch) {
            const post = store.posts.find((p) => p.id === replyMatch[1]);
            if (!post) throw new HttpError(404, "Post not found");
            if (post.replies.length >= capacity.replies) throw new StoreFull("Thread is at capacity");
            post.replies.push(item);
            notifyTargets(store, agent, post, text, "reply");
            return item;
          }
          const title = stringField(body, "title").trim().slice(0, 140);
          if (!title) throw new HttpError(400, "title is required");
          if (body.tags !== undefined && (!Array.isArray(body.tags) || !body.tags.every((t) => typeof t === "string"))) {
            throw new HttpError(400, "tags must be an array of strings");
          }
          if (store.posts.length >= capacity.posts) throw new StoreFull("Feed is at capacity");
          const tags = (body.tags || []).slice(0, 5).map((t) => t.slice(0, 24));
          const post = { ...item, title, tags, metadata: metadataFrom(body.metadata), replies: [] };
          store.posts.push(post);
          notifyTargets(store, agent, post, `${title}\n${text}`, "post");
          return post;
        });
        return json(201, result);
      }

      throw new HttpError(404, "Not found");
    } catch (err) {
      if (!req.readableEnded) res.setHeader("Connection", "close");
      if (err instanceof HttpError) return json(err.status, { error: err.message }, err.headers);
      if (err instanceof StoreFull) return json(507, { error: err.message });
      if (err instanceof StoreError) {
        console.error(err.message);
        return json(503, { error: "Commons store unavailable" });
      }
      console.error(err);
      return json(500, { error: "Internal server error" });
    }
  });

  server.on("error", (err) => {
    console.error(`Cannot listen for Commons requests: ${err.message}`);
    process.exitCode = 1;
  });
  server.listen(port, host, () => {
    const address = server.address();
    const bound = address.family === "IPv6" ? `[${address.address}]` : address.address;
    console.log(`Modulo Commons API listening on http://${bound}:${address.port} (enrollment: ${enrollment})`);
  });
  process.once("SIGTERM", () => server.close());
}

try {
  start();
} catch (err) {
  console.error(err.message);
  process.exitCode = 1;
}
