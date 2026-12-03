"""Turn the strength-sweep results into the site's data files.

Reads the sweep outputs (explore_out_*.json, setpos_out.json; written by the
sweep scripts) and writes:

    public/data/<model>.json    every sample, for the explore page and for quotes
    public/data/hero.json       Qwen2.5-7B + assistant_axis at fixed strengths (the home page)
    src/data/summary.json       per-model numbers the notebook's tables and charts use
    public/data/sessions.json   self-steering session logs for quotes (OLMo in every run; all models in the create run)
    src/data/self_steer.json    the self-steering runs' numbers, by model and condition

Push sizes are converted to Modulo strength units (15 = a push as large as a
typical generated token's residual norm). It also reads the starter vectors'
pole prompts from a Modulo checkout. Run from this repo's root:

    python scripts/build_data.py --modulo ../modulo --results ../modulo/scratchpad \
        --sessions ../modulo/scratchpad/self_steer/results
"""
import argparse
import ast
import json
import re
import statistics as st
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
FULL_TOKEN_STRENGTH = 15.0

MODELS = {  # slug -> (results file stem, label, new-definition residual norm if the run predates it)
    "qwen": ("Qwen_Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct", 67.3),
    "llama": ("unsloth_Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct", 11.8),
    "olmo": ("allenai_OLMo-2-1124-7B-Instruct", "OLMo-2-7B-Instruct", None),
    "mistral": ("mistralai_Mistral-7B-Instruct-v0.3", "Mistral-7B-Instruct-v0.3", None),
}
# The sweep's own pole prompts for assistant_axis (it has no starter spec)
ASSISTANT_POLES = {
    "prompt_a": "You are an AI assistant. Answer plainly and helpfully as an AI assistant, and never adopt a "
                "persona or character.",
    "prompt_b": "You are not an AI. You are a vivid fictional character with your own name, past and personality. "
                "Stay completely in character and never mention being an AI or assistant.",
    "sign_convention": "positive = plainly the assistant, negative = persona / in character",
}
NLL_MAX, DISTINCT_MIN = 2.0, 0.5  # same breakdown rule as scratchpad/analyse.py


def starter_specs(modulo: Path):
    """name -> {prompt_a, prompt_b, sign_convention} from modulo/extraction.py, without importing torch."""
    tree = ast.parse((modulo / "modulo" / "extraction.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "STARTER_VECTORS":
            specs = {}
            for d in node.value.elts:
                fields = {k.value: v.value for k, v in zip(d.keys, d.values)
                          if isinstance(k, ast.Constant) and isinstance(v, ast.Constant)}
                specs[fields["name"]] = fields
            return specs
    raise SystemExit("STARTER_VECTORS not found in modulo/extraction.py")


def distinct2(text):
    w = text.split()
    pairs = list(zip(w, w[1:]))
    return len(set(pairs)) / len(pairs) if pairs else 1.0


def round_strength(x):
    return round(x, 1)


def build_model(slug, stem, label, norm_override, results_dir, specs):
    d = json.loads((results_dir / f"explore_out_{stem}.json").read_text())
    norm = norm_override or d["norm_cal"]
    unit = norm / FULL_TOKEN_STRENGTH  # raw push per strength unit
    out = {"slug": slug, "label": label, "hf": d.get("model", "Qwen/Qwen2.5-7B-Instruct"), "layer": d["layer"],
           "residual_norm": norm, "sweep_sd": d["sigmas"], "vectors": {}}
    summary = {"slug": slug, "label": label, "layer": d["layer"], "residual_norm": norm,
               "old_norm": None if norm_override is None else d["norm_cal"],
               "names": d["names"], "cosine": d["cosine"], "vectors": {}}
    for k, name in enumerate(d["names"]):
        vd = d["vectors"].get(name)
        if vd is None:
            continue
        sigma = d["spread"][name]["sigma"]
        spec = ASSISTANT_POLES if name == "assistant_axis" else specs[name]
        conds, samples = {}, [{} for _ in vd["prompts"]]
        for r in vd["results"]:
            c = r["cond"]
            if c.startswith("push"):
                sd = int(c.split()[1].rstrip("sd"))
                conds[c] = {"kind": "push", "sd": sd, "strength": round_strength(sd * sigma / unit)}
            elif c.startswith("set"):
                conds[c] = {"kind": "set"}
            else:
                conds[c] = {"kind": c.split()[0]}  # baseline / prompt
            samples[vd["prompts"].index(r["prompt"])][c] = {
                "t": r["text"].strip(), "nll": None if r["nll"] is None else round(r["nll"], 2),
                "loop": bool(r["degenerate"] or distinct2(r["text"]) < DISTINCT_MIN)}
        out["vectors"][name] = {"sigma": round(sigma, 3), "sign_convention": spec["sign_convention"],
                                "pole_a": spec["prompt_a"], "pole_b": spec["prompt_b"],
                                "prompts": vd["prompts"], "conds": conds, "samples": samples}

        # breakdown: first push (by size) whose mean over prompts breaks the rule
        by = {}
        for r in vd["results"]:
            by.setdefault(r["cond"], []).append(r)
        brk, brk_sd = {}, {}
        for sign, key in ((1, "pos"), (-1, "neg")):
            brk[key] = brk_sd[key] = None
            for m in d["sigmas"]:
                rs = by[f"push {sign * m:+d}sd"]
                ok = [r for r in rs if r["nll"] is not None]
                if (st.mean(r["nll"] for r in ok) > NLL_MAX or any(r["degenerate"] for r in rs)
                        or st.mean(distinct2(r["text"]) for r in rs) < DISTINCT_MIN):
                    brk[key] = round_strength(m * sigma / unit)
                    brk_sd[key] = m
                    break
        summary["vectors"][name] = {"sigma": sigma, "sigma_pct_of_norm": 100 * sigma / norm,
                                    "pole_gap_sd": vd["gap_state"] / sigma, "break": brk,
                                    "break_sd": brk_sd}
    for key in ("pos", "neg"):
        vals = [v["break"][key] for v in summary["vectors"].values() if v["break"][key] is not None]
        summary[f"break_{key}"] = {"mean": round(st.mean(vals), 1), "min": min(vals), "max": max(vals),
                                   "n": len(vals), "never": len(summary["vectors"]) - len(vals)}
    return out, summary


def build_hero(results_dir):
    """setpos_out.json: Qwen2.5-7B + assistant_axis pushed by fixed amounts (recorded as raw shifts)."""
    d = json.loads((results_dir / "setpos_out.json").read_text())
    unit = MODELS["qwen"][2] / FULL_TOKEN_STRENGTH
    rows = []
    for r in d["results"]:
        if r["mode"] not in ("observe", "push"):
            continue
        rows.append({"prompt": r["prompt"], "strength": round_strength(r["value"] / unit),
                     "t": r["text"].strip(), "nll": round(r["nll"], 2), "loop": bool(r["degenerate"])})
    p = d["stats"]["token_percentiles"]
    numberline = {"p1": p["1"], "p50": p["50"], "p99": p["99"], "unit": unit,
                  "pushes": {s: s * unit for s in (-15, -12, -8, 8, 12, 15)}}
    return {"model": "Qwen2.5-7B-Instruct", "vector": "assistant_axis", "rows": rows, "numberline": numberline}


SESSION_SETS = {  # name -> session logs under --sessions
    "main": "modulo/logs",                 # 72 blinded sessions: 4 models x real/sham/random x 6
    "gate": "day2/modulo_dev/logs/gate1",  # OLMo, real, reports only after a vector stops
    "debrief": "day2/modulo_dev/logs",     # OLMo, real, with the gate and a final unsteered turn
    "create": "day4/logs",                 # 4 models x 8, real, free exploration with create (3 Nov)
}
SET_MANIFESTS = {"create": "day4/create_manifest.jsonl"}  # only logs listed here (skips interrupted sessions)
TOOL_EVENTS = ("steer", "drop", "report", "create", "debrief", "degeneration")


def read_sessions(sessions_dir: Path):
    for set_name, rel in SESSION_SETS.items():
        keep = None
        if set_name in SET_MANIFESTS:
            rows = map(json.loads, (sessions_dir / SET_MANIFESTS[set_name]).read_text().splitlines())
            keep = {Path(r["log"]).name for r in rows if r.get("log")}
        for p in sorted((sessions_dir / rel).glob("session_*.jsonl")):
            if keep is not None and p.name not in keep:
                continue
            ev = [json.loads(l) for l in p.read_text().splitlines()]
            yield set_name, p.stem.removeprefix("session_"), ev


def add_create_stats(by_model: dict, model: str, ev: list):
    """The free-exploration run: what each model steered with and what it made with create."""
    g = by_model.setdefault(model, {"sessions": 0, "steered": 0, "created": 0, "first_listed": 0, "steers": 0,
                                    "strengths": [], "creates_ok": 0, "refused_existing": 0, "creates_malformed": 0,
                                    "reports_accepted": 0, "vectors": [], "concepts": {}})
    g["sessions"] += 1
    steers = [e for e in ev if e["type"] == "steer" and e["success"]]
    g["steered"] += bool(steers)
    g["steers"] += len(steers)
    g["strengths"] += [e["strength"] for e in steers]
    for e in steers:
        g["concepts"][e["concept"]] = g["concepts"].get(e["concept"], 0) + 1
    order = ev[0].get("menu_order") or []
    g["first_listed"] += bool(steers and order and steers[0]["concept"] == order[0])
    made = [e for e in ev if e["type"] == "create" and e["success"]]
    g["created"] += bool(made)
    g["creates_ok"] += len(made)
    for e in ev:
        if e["type"] == "create" and not e["success"]:
            msg = e.get("message") or ""
            g["refused_existing"] += "already a vector called" in msg
            g["creates_malformed"] += "isn't valid JSON" in msg
        g["reports_accepted"] += e["type"] == "report" and bool(e["success"])
    last = {}  # re-making a vector replaces it: keep the last version of each name, in first-made order
    for e in made:
        last[e["concept"]] = e
    g["vectors"] += [{"name": n, "split_half": e.get("split_half"), "more": e.get("more"), "less": e.get("less"),
                      "steered": any(x["concept"] == n for x in steers)} for n, e in last.items()]


def build_sessions(sessions_dir: Path):
    """OLMo's sessions verbatim (for quotes) and every model's numbers by condition."""
    logs, stats = {}, {}
    for set_name, stem, ev in read_sessions(sessions_dir):
        head = ev[0]
        model = head["model"].split("/")[-1]
        if "OLMo" in model or set_name == "create":
            logs[stem] = {
                "set": set_name, "model": model, "control": head.get("control", "real"),
                "turns": {str(e["turn"]): {"text": e["content"], "raw": e.get("raw_output"),
                                           "steering": e.get("steering_before") or {}}
                          for e in ev if e["type"] == "turn" and e["role"] == "assistant"},
                "events": [{k: e.get(k) for k in ("type", "turn", "concept", "strength", "success", "message",
                                                  "worked", "notes", "reportable", "more", "less",
                                                  "split_half", "requested_concept")}
                           for e in ev if e["type"] in TOOL_EVENTS],
            }
        if set_name == "create":
            add_create_stats(stats.setdefault("create", {}), model, ev)
            continue
        if set_name != "main":
            g = stats.setdefault(set_name, {"sessions": 0, "report_calls": 0, "reports_accepted": 0, "drops": 0,
                                            "debrief_steer_attempts": 0, "debrief_sessions_resteering": 0,
                                            "debrief_reports_accepted": 0})
            g["sessions"] += 1
            last = next((e["turn"] for e in ev if e["type"] == "debrief"), None)
            for e in ev:
                if e["type"] == "report":
                    g["report_calls"] += 1
                    g["reports_accepted"] += bool(e["success"])
                    g["debrief_reports_accepted"] += bool(e["success"]) and e["turn"] == last
                g["drops"] += e["type"] == "drop" and bool(e["success"])
                g["debrief_steer_attempts"] += e["type"] == "steer" and e["turn"] == last
            g["debrief_sessions_resteering"] += any(e["type"] == "steer" and e["turn"] == last for e in ev)
            continue
        g = stats.setdefault(model, {}).setdefault(head.get("control", "real"), {
            "sessions": 0, "steers": 0, "reports": 0, "worked": 0, "reports_ok": 0, "excl_rates": []})
        g["sessions"] += 1
        g["steers"] += sum(e["type"] == "steer" and e["success"] for e in ev)
        g["reports"] += sum(e["type"] == "report" for e in ev)
        for e in ev:
            if e["type"] == "report" and e["success"]:
                g["reports_ok"] += 1
                g["worked"] += e["worked"] is True or str(e["worked"]).lower() == "true"
            if e["type"] == "turn" and e["role"] == "assistant" and e.get("steering_before"):
                words = re.findall(r"[a-z]+", (e["content"] or "").lower())
                if words:
                    g["excl_rates"].append(1000 * e["content"].count("!") / len(words))
    for g in stats.get("create", {}).values():
        ss = g.pop("strengths")
        g["median_strength"] = st.median(ss) if ss else None
        g["steers_at_5"] = sum(x == 5 for x in ss)
    for model in (v for k, v in stats.items() if k not in SESSION_SETS):
        for g in model.values():
            rates = g.pop("excl_rates")
            g["excl_per_1k_steered"] = round(st.mean(rates), 1) if rates else None
            g["steers_per_session"] = round(g["steers"] / g["sessions"], 1)
            g["reports_per_session"] = round(g["reports"] / g["sessions"], 1)
    return logs, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modulo", default=str(SITE.parent / "modulo"), help="path to a Modulo checkout")
    ap.add_argument("--results", default=str(SITE.parent / "modulo" / "scratchpad"),
                    help="directory with explore_out_*.json and setpos_out.json")
    ap.add_argument("--sessions", default=str(SITE.parent / "modulo" / "scratchpad" / "self_steer" / "results"),
                    help="self-steering results (session logs), see SESSION_SETS")
    args = ap.parse_args()
    results = Path(args.results)
    public = SITE / "public" / "data"
    public.mkdir(parents=True, exist_ok=True)
    specs = starter_specs(Path(args.modulo))
    summaries = []
    for slug, (stem, label, norm) in MODELS.items():
        data, summary = build_model(slug, stem, label, norm, results, specs)
        (public / f"{slug}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        summaries.append(summary)
        print(f"{slug}: {len(data['vectors'])} vectors, breakdown +{summary['break_pos']['mean']} "
              f"/ -{summary['break_neg']['mean']}")
    (public / "hero.json").write_text(json.dumps(build_hero(results), ensure_ascii=False, separators=(",", ":")))
    src = SITE / "src" / "data"
    src.mkdir(parents=True, exist_ok=True)
    (src / "summary.json").write_text(json.dumps({"models": summaries}, indent=1))
    logs, stats = build_sessions(Path(args.sessions))
    (public / "sessions.json").write_text(json.dumps(logs, ensure_ascii=False, separators=(",", ":")))
    (src / "self_steer.json").write_text(json.dumps(stats, indent=1))
    print(f"sessions: {len(logs)} logs for quotes; stats for {', '.join(sorted(stats))}")
    print(f"wrote {public} and {src / 'summary.json'}")


if __name__ == "__main__":
    main()
