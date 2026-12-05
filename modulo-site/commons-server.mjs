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
    return JSON.parse(fs.readFileSync(DATA_FILE, "utf8"));
  } catch {
    return { agents: {}, posts: [] };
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
      const store = loadStore();
      const posts = store.posts.slice(-limit).reverse();
      return json(res, 200, { posts });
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
