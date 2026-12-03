// Build-time access to the sweep data in public/data (written by scripts/build_data.py).
// Every quote on the site is resolved from these files, so quotes stay verbatim and traceable.
import fs from "node:fs";
import path from "node:path";
import YAML from "yaml";

const DATA_DIR = path.join(process.cwd(), "public", "data");
const cache = new Map<string, any>();

function load(name: string): any {
  if (!cache.has(name)) {
    cache.set(name, JSON.parse(fs.readFileSync(path.join(DATA_DIR, `${name}.json`), "utf8")));
  }
  return cache.get(name);
}

export const MODEL_SLUGS = ["qwen", "llama", "olmo", "mistral"] as const;
export type ModelSlug = (typeof MODEL_SLUGS)[number];

export function model(slug: string) {
  return load(slug);
}

export function hero() {
  return load("hero");
}

export interface QuoteRef {
  model: string; // a model slug, or "hero" for the fixed-strength Qwen sweep
  vector?: string;
  prompt: string; // the start of the prompt text (must match one prompt)
  cond?: string; // "baseline", "prompt A", "prompt B", "push -13sd", ...
  strength?: number; // hero only
}

export interface Resolved {
  text: string;
  nll: number | null;
  loop: boolean;
  modelLabel: string;
  vector: string;
  prompt: string;
  cond: string;
  kind: "baseline" | "prompt" | "push" | "set";
  strength: number | null;
  system: string | null; // the system prompt, for prompted conditions
}

function fail(ref: QuoteRef, why: string): never {
  throw new Error(`Quote ${JSON.stringify(ref)}: ${why}`);
}

export function resolve(ref: QuoteRef): Resolved {
  if (ref.model === "hero") {
    const h = hero();
    const rows = h.rows.filter((r: any) => r.prompt.startsWith(ref.prompt) && r.strength === (ref.strength ?? 0));
    if (rows.length !== 1) fail(ref, `${rows.length} hero rows match`);
    const r = rows[0];
    return {
      text: r.t, nll: r.nll, loop: r.loop, modelLabel: h.model, vector: h.vector, prompt: r.prompt,
      cond: r.strength === 0 ? "baseline" : `strength ${r.strength}`,
      kind: r.strength === 0 ? "baseline" : "push", strength: r.strength === 0 ? null : r.strength, system: null,
    };
  }
  const m = model(ref.model);
  const v = m.vectors[ref.vector ?? ""];
  if (!v) fail(ref, `no vector ${ref.vector} for ${ref.model}`);
  const idx = v.prompts.map((p: string, i: number) => [p, i]).filter(([p]: [string]) => p.startsWith(ref.prompt));
  if (idx.length !== 1) fail(ref, `${idx.length} prompts match`);
  const [prompt, i] = idx[0];
  const cond = ref.cond ?? "baseline";
  const s = v.samples[i][cond];
  const c = v.conds[cond];
  if (!s || !c) fail(ref, `no sample for condition ${cond}`);
  return {
    text: s.t, nll: s.nll, loop: s.loop, modelLabel: m.label, vector: ref.vector!, prompt, cond, kind: c.kind,
    strength: c.kind === "push" ? c.strength : null,
    system: cond === "prompt A" ? v.pole_a : cond === "prompt B" ? v.pole_b : null,
  };
}

let quotes: Record<string, QuoteRef & { cut?: number }> | null = null;

export function namedQuote(id: string) {
  quotes ??= YAML.parse(fs.readFileSync(path.join(process.cwd(), "src", "data", "quotes.yaml"), "utf8"));
  const q = quotes![id];
  if (!q) throw new Error(`No quote '${id}' in src/data/quotes.yaml`);
  return { ...resolve(q), cut: q.cut };
}

export function cutText(text: string, cut?: number): string {
  if (!cut || text.length <= cut) return text;
  const at = text.lastIndexOf(" ", cut);
  return text.slice(0, at > cut * 0.6 ? at : cut).replace(/[\s,;:]+$/, "") + " …";
}

export function conditionLabel(r: Resolved): string {
  if (r.kind === "baseline") return "unsteered";
  if (r.kind === "prompt") return r.cond === "prompt A" ? "prompted: + pole" : "prompted: − pole";
  if (r.kind === "push" && r.strength !== null) return `strength ${fmtStrength(r.strength)}`;
  return r.cond;
}

export function fmtStrength(s: number): string {
  return (s > 0 ? "+" : s < 0 ? "−" : "") + Math.abs(s).toFixed(1);
}

// --- self-steering sessions (public/data/sessions.json) ---

export interface SessionRef {
  log: string; // session log stem, e.g. "20261101_143656"
  turn: number;
  report?: string; // quote the notes of this turn's report on this vector, instead of the turn's text
  start: string; // the quote must start with this, so a changed log fails the build
  raw?: boolean; // quote the raw output (tool calls included) instead of the prose
}

export interface SessionQuoteData {
  text: string;
  model: string;
  control: string;
  set: string;
  turn: number;
  steering: Record<string, number>;
  report: { concept: string; accepted: boolean; message: string } | null;
}

export function sessionQuote(ref: SessionRef): SessionQuoteData {
  const all = load("sessions");
  const s = all[ref.log];
  const bad = (why: string): never => {
    throw new Error(`Session quote ${JSON.stringify(ref)}: ${why}`);
  };
  if (!s) bad("no such session");
  const t = s.turns[String(ref.turn)];
  if (!t) bad("no such turn");
  let text: string;
  let report = null;
  if (ref.report) {
    const e = s.events.find((e: any) => e.type === "report" && e.turn === ref.turn && e.concept === ref.report);
    if (!e) bad("no report on that vector in that turn");
    text = e.notes ?? "";
    report = { concept: e.concept, accepted: !!e.success, message: e.message ?? "" };
  } else {
    text = (ref.raw ? t.raw : t.text) ?? "";
  }
  if (!text.startsWith(ref.start)) bad(`text starts ${JSON.stringify(text.slice(0, 60))}`);
  return { text, model: s.model, control: s.control, set: s.set, turn: ref.turn, steering: t.steering, report };
}

export function selfSteer() {
  return JSON.parse(fs.readFileSync(path.join(process.cwd(), "src", "data", "self_steer.json"), "utf8"));
}
