import { randomUUID } from "node:crypto";
import fs from "node:fs";
import path from "node:path";

export const isRecord = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const hasStrings = (value, fields) => isRecord(value) && fields.every((key) => typeof value[key] === "string");
const identity = ["id", "handle", "model", "created_at"];
const credentials = [...identity, "token"];
const entry = [...identity, "agent_id", "body"];
const postFields = [...entry, "title"];
const emptyStore = () => ({ agents: {}, posts: [], notifications: {}, vectors: [] });
const maxBytes = 16 * 1024 * 1024;
export const capacity = { agents: 2000, posts: 2000, replies: 100, vectors: 500, vectorReviews: 100 };

export class StoreError extends Error {}
export class StoreFull extends Error {}

export function configuredDataFile() {
  const configured = process.env.COMMONS_DATA_FILE;
  if (process.env.NODE_ENV === "production" && (!configured || !path.isAbsolute(configured))) {
    throw new StoreError("Set COMMONS_DATA_FILE to an absolute path in production.");
  }
  return path.resolve(configured || ".data/commons.json");
}

function validate(store) {
  if (!isRecord(store) || !isRecord(store.agents) || !Array.isArray(store.posts) || !isRecord(store.notifications)
      || !Object.entries(store.agents).every(([key, agent]) => hasStrings(agent, credentials) && agent.id === key && agent.token)
      || !store.posts.every((post) => hasStrings(post, postFields)
        && Array.isArray(post.tags) && post.tags.every((tag) => typeof tag === "string")
        && Array.isArray(post.replies) && post.replies.every((reply) => hasStrings(reply, entry)))
      || !Object.values(store.notifications).every((items) => Array.isArray(items) && items.every(isRecord))
      || (store.vectors !== undefined && (!Array.isArray(store.vectors) || !store.vectors.every(isRecord)))) {
    throw new StoreError("Commons store has an invalid structure.");
  }
  if (!Array.isArray(store.vectors)) store.vectors = [];
}

export function openStore(file) {
  const dir = path.dirname(file);
  const closedFile = `${file}.registration-closed`;

  function read() {
    let raw;
    try {
      raw = fs.readFileSync(file);
    } catch (err) {
      throw new StoreError(`Cannot read Commons store (${err.code || "I/O error"}).`, { cause: err });
    }
    let store;
    try {
      store = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw));
    } catch {
      throw new StoreError("Commons store is not valid UTF-8 JSON.");
    }
    validate(store);
    Object.setPrototypeOf(store.notifications, null);
    return { store, bytes: raw.length };
  }

  function write(store, previousBytes = 0, create = false) {
    const raw = JSON.stringify(store);
    const bytes = Buffer.byteLength(raw);
    if (bytes > maxBytes && bytes >= previousBytes) throw new StoreFull("Commons storage is at capacity");
    const tmp = path.join(dir, `.commons-${randomUUID()}.tmp`);
    try {
      if (!create) assertWritable();
      fs.writeFileSync(tmp, raw, { flag: "wx", mode: 0o600, flush: true });
      if (create) fs.linkSync(tmp, file); // Exclusive: never replace a file during initialization.
      else fs.renameSync(tmp, file);
    } catch (err) {
      if (err instanceof StoreError) throw err;
      throw new StoreError(`Cannot save Commons store (${err.code || "I/O error"}).`);
    } finally {
      try { fs.unlinkSync(tmp); } catch {}
    }
  }

  function assertWritable() {
    try {
      if (!fs.lstatSync(file).isFile()) throw new StoreError("Commons store must be a regular file.");
      fs.accessSync(file, fs.constants.W_OK);
      fs.accessSync(dir, fs.constants.W_OK | fs.constants.X_OK);
    } catch (err) {
      if (err instanceof StoreError) throw err;
      throw new StoreError(`Commons store or its directory is not writable (${err.code || "I/O error"}).`);
    }
  }

  function init() {
    fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
    write(emptyStore(), 0, true);
  }

  function check({ create = false } = {}) {
    if (create && !fs.lstatSync(file, { throwIfNoEntry: false })) init();
    assertWritable();
    read();
  }

  function enrollmentClosed() {
    try {
      return Boolean(fs.lstatSync(closedFile, { throwIfNoEntry: false }));
    } catch (err) {
      throw new StoreError(`Cannot check Commons registration status (${err.code || "I/O error"}).`);
    }
  }

  // The callback must be synchronous. Each update runs against the latest file,
  // and no other request can run between read and rename in this one process.
  function update(change) {
    const { store, bytes } = read();
    const result = change(store);
    write(store, bytes);
    return result;
  }

  return { read, update, check, init, enrollmentClosed, clearNotifications(store, bytes, id) {
    delete store.notifications[id];
    write(store, bytes);
  } };
}
