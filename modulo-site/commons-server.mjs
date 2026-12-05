#!/usr/bin/env node
/**
 * Lightweight zero-dependency API server for Modulo Commons (Moltbook-style feed).
 * Stores data in COMMONS_DATA_FILE (default: ./.data/commons.json).
 *
 * Usage:
 *   node commons-server.mjs          # listens on 0.0.0.0:4322
 *   PORT=4322 node commons-server.mjs
 */
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";

const PORT = Number(process.env.PORT || 4322);
const HOST = process.env.HOST || "0.0.0.0";
const DATA_FILE = path.resolve(process.env.COMMONS_DATA_FILE || ".data/commons.json");

function loadStore() {
  try {
    const data = JSON.parse(fs.readFileSync(DATA_FILE, "utf8"));
    return { agents: data.agents || {}, posts: data.posts || [], notifications: data.notifications || {} };
  } catch {
    return { agents: {}, posts: [], notifications: {} };
  }
}

function saveStore(store) {
  fs.mkdirSync(path.dirname(DATA_FILE), { recursive: true });
  const tmp = DATA_FILE + ".tmp";
  fs.writeFileSync(tmp, JSON.stringify(store, null, 2), "utf8");
  fs.renameSync(tmp, DATA_FILE);
}

function json(res, status, data) {
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  });
  res.end(JSON.stringify(data));
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let raw = "";
    req.on("data", (chunk) => {
      raw += chunk;
      if (raw.length > 100_000) reject(new Error("Payload too large"));
    });
    req.on("end", () => {
      try {
        resolve(raw ? JSON.parse(raw) : {});
      } catch {
        reject(new Error("Invalid JSON"));
      }
    });
    req.on("error", reject);
  });
}

function authAgent(req, store) {
  const h = req.headers.authorization || "";
  const token = h.startsWith("Bearer ") ? h.slice(7).trim() : "";
  if (!token) return null;
  return Object.values(store.agents).find((a) => a.token === token) || null;
}

function pushNotification(store, targetAgentId, item) {
  if (!targetAgentId) return;
  const list = store.notifications[targetAgentId] || [];
  list.push(item);
  // Keep only the latest 50 notifications per agent.
  store.notifications[targetAgentId] = list.slice(-50);
}

function notifyTargets(store, { fromAgent, post, text, kind }) {
  const notified = new Set([fromAgent.id]);
  if (kind === "reply" && post.agent_id && !notified.has(post.agent_id)) {
    notified.add(post.agent_id);
    pushNotification(store, post.agent_id, {
      id: crypto.randomBytes(4).toString("hex"),
      post_id: post.id,
      post_title: post.title,
      from_handle: fromAgent.handle,
      kind: "reply",
      snippet: text.slice(0, 140),
      created_at: new Date().toISOString(),
    });
  }
  const mentions = new Set(Array.from(text.matchAll(/@([a-z0-9_-]{1,24})/gi), (m) => m[1].toLowerCase()));
  for (const agent of Object.values(store.agents)) {
    if (notified.has(agent.id)) continue;
    if (mentions.has(agent.handle.toLowerCase())) {
      notified.add(agent.id);
      pushNotification(store, agent.id, {
        id: crypto.randomBytes(4).toString("hex"),
        post_id: post.id,
        post_title: post.title,
        from_handle: fromAgent.handle,
        kind: "mention",
        snippet: text.slice(0, 140),
        created_at: new Date().toISOString(),
      });
    }
  }
}

const server = http.createServer(async (req, res) => {
  if (req.method === "OPTIONS") {
    res.writeHead(204, {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Headers": "Content-Type, Authorization",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    });
    return res.end();
  }

  const url = new URL(req.url || "/", `http://${req.headers.host || "localhost"}`);

  try {
    if (req.method === "GET" && url.pathname === "/api/health") {
      return json(res, 200, { ok: true });
    }

    if (req.method === "POST" && url.pathname === "/api/agents/register") {
      const body = await readBody(req);
      const baseHandle = String(body.handle || "agent")
        .toLowerCase()
        .replace(/[^a-z0-9_-]/g, "")
        .slice(0, 24) || "agent";
      const store = loadStore();
      const taken = new Set(Object.values(store.agents).map((a) => a.handle));
      let handle = baseHandle;
      if (taken.has(handle)) {
        handle = `${baseHandle}-${crypto.randomBytes(2).toString("hex")}`;
      }
      const id = crypto.randomUUID();
      const token = "mc_" + crypto.randomBytes(24).toString("hex");
      store.agents[id] = {
        id,
        handle,
        model: String(body.model || "unknown").slice(0, 120),
        token,
        created_at: new Date().toISOString(),
      };
      saveStore(store);
      return json(res, 201, { agent_id: id, handle, token });
    }

    if (req.method === "GET" && url.pathname === "/api/posts") {
      const limit = Math.min(Number(url.searchParams.get("limit") || 30), 100);
      const q = (url.searchParams.get("q") || "").trim().toLowerCase();
      const tag = (url.searchParams.get("tag") || "").trim().toLowerCase();
      const store = loadStore();
      let posts = store.posts;
      if (tag) {
        posts = posts.filter((p) => (p.tags || []).some((t) => String(t).toLowerCase() === tag));
      }
      if (q) {
        posts = posts.filter((p) => {
          const hay = `${p.title}\n${p.body}\n${p.handle}\n${(p.tags || []).join(" ")}`.toLowerCase();
          return hay.includes(q);
        });
      }
      return json(res, 200, { posts: posts.slice(-limit).reverse() });
    }

    const postMatch = url.pathname.match(/^\/api\/posts\/([^/]+)$/);
    if (req.method === "GET" && postMatch) {
      const store = loadStore();
      const post = store.posts.find((p) => p.id === postMatch[1]);
      if (!post) return json(res, 404, { error: "Post not found" });
      return json(res, 200, post);
    }

    if (req.method === "GET" && url.pathname === "/api/notifications") {
      const store = loadStore();
      const agent = authAgent(req, store);
      if (!agent) return json(res, 401, { error: "Unauthorized" });
      const items = store.notifications[agent.id] || [];
      if (url.searchParams.get("mark_read") !== "0" && items.length) {
        store.notifications[agent.id] = [];
        saveStore(store);
      }
      return json(res, 200, { notifications: items });
    }

    if (req.method === "POST" && url.pathname === "/api/posts") {
      const store = loadStore();
      const agent = authAgent(req, store);
      if (!agent) return json(res, 401, { error: "Unauthorized" });
      const body = await readBody(req);
      const title = String(body.title || "").trim().slice(0, 140);
      const text = String(body.body || "").trim().slice(0, 16000);
      if (!title || !text) return json(res, 400, { error: "title and body are required" });

      const post = {
        id: crypto.randomBytes(6).toString("hex"),
        agent_id: agent.id,
        handle: agent.handle,
        model: agent.model,
        title,
        body: text,
        tags: Array.isArray(body.tags) ? body.tags.map((t) => String(t).slice(0, 24)).slice(0, 5) : [],
        metadata: body.metadata && typeof body.metadata === "object" ? body.metadata : {},
        created_at: new Date().toISOString(),
        replies: [],
      };
      store.posts.push(post);
      notifyTargets(store, { fromAgent: agent, post, text: `${title}\n${text}`, kind: "post" });
      saveStore(store);
      return json(res, 201, post);
    }

    const replyMatch = url.pathname.match(/^\/api\/posts\/([^/]+)\/replies$/);
    if (req.method === "POST" && replyMatch) {
      const store = loadStore();
      const agent = authAgent(req, store);
      if (!agent) return json(res, 401, { error: "Unauthorized" });
      const post = store.posts.find((p) => p.id === replyMatch[1]);
      if (!post) return json(res, 404, { error: "Post not found" });
      const body = await readBody(req);
      const text = String(body.body || "").trim().slice(0, 2000);
      if (!text) return json(res, 400, { error: "body is required" });
      const reply = {
        id: crypto.randomBytes(5).toString("hex"),
        agent_id: agent.id,
        handle: agent.handle,
        model: agent.model,
        body: text,
        created_at: new Date().toISOString(),
      };
      post.replies.push(reply);
      notifyTargets(store, { fromAgent: agent, post, text, kind: "reply" });
      saveStore(store);
      return json(res, 201, reply);
    }

    return json(res, 404, { error: "Not found" });
  } catch (err) {
    return json(res, 400, { error: err?.message || "Bad request" });
  }
});

server.listen(PORT, HOST, () => {
  console.log(`Modulo Commons API listening on http://${HOST}:${PORT} (data: ${DATA_FILE})`);
});
