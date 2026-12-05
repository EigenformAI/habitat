"""Two-gate evaluation and non-destructive LoRA promotion.

Gate 1 (Fixed Regression / "Do No Harm"):
  Checks that the candidate LoRA does not collapse on fixed regression probes
  or spike held-out/neutral regression loss.

Gate 2 (Dynamic Transfer / Held-Out + Distillation):
  Checks that the candidate LoRA lowers loss on the dynamically split 20%
  held-out sibling traces (and training memories), and optionally verifies
  that unsteered candidate scores move toward steered-base scores on bench probes.

Candidate adapters are NEVER activated unless both gates pass.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class GateDecision:
    passed: bool
    gate1_passed: bool
    gate2_passed: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> str:
        status = "PROMOTED" if self.passed else "REJECTED"
        detail = "; ".join(self.reasons) if self.reasons else "all checks passed"
        return f"{status} (gate1={self.gate1_passed}, gate2={self.gate2_passed}): {detail}"


def _is_collapsed(answer: str) -> bool:
    text = (answer or "").strip()
    if not text:
        return True
    words = text.split()
    if len(words) >= 12 and len(set(words)) / len(words) < 0.25:
        return True
    return False


def _mean_loss(block: dict[str, Any], variant: str) -> Optional[float]:
    if not isinstance(block, dict):
        return None
    val = block.get(variant)
    return float(val) if isinstance(val, (int, float)) else None


def evaluate_candidate(
    run_report: dict[str, Any],
    *,
    baseline_variant: str = "base",
    candidate_variant: str = "candidate",
    max_regression_loss_delta: float = 0.15,
    max_heldout_loss_delta: float = 0.0,
    min_distillation_gain: float = 0.0,
    bench_results: Optional[dict[str, float]] = None,
) -> GateDecision:
    """Evaluate a candidate LoRA report against Gate 1 (regression) and Gate 2 (transfer)."""
    reasons: list[str] = []
    metrics: dict[str, Any] = {}

    # -- Gate 1: Fixed Regression ("Do No Harm") ------------------------------
    gate1 = True
    probes = run_report.get("probes") or []
    reg_probes = [p for p in probes if p.get("source", "regression") == "regression"]
    collapsed = []
    for p in reg_probes:
        answers = p.get("answers") or {}
        if candidate_variant in answers and _is_collapsed(answers[candidate_variant]):
            collapsed.append(p.get("id", "?"))
    if collapsed:
        gate1 = False
        reasons.append(f"Gate 1 failed: collapsed on regression probes {collapsed[:5]}")
    metrics["regression_probes_checked"] = len(reg_probes)
    metrics["regression_collapsed"] = collapsed

    reg_loss = run_report.get("regression_loss") or {}
    base_reg = _mean_loss(reg_loss, baseline_variant)
    cand_reg = _mean_loss(reg_loss, candidate_variant)
    if base_reg is not None and cand_reg is not None:
        delta_reg = cand_reg - base_reg
        metrics["regression_loss_delta"] = round(delta_reg, 4)
        if delta_reg > max_regression_loss_delta:
            gate1 = False
            reasons.append(
                f"Gate 1 failed: regression loss increased by {delta_reg:.4f} (> {max_regression_loss_delta})"
            )

    # -- Gate 2: Dynamic Transfer (Held-Out Siblings + Distillation) ----------
    gate2 = True
    held_out = run_report.get("held_out") or run_report.get("held_out_loss") or {}
    base_ho = _mean_loss(held_out, baseline_variant)
    cand_ho = _mean_loss(held_out, candidate_variant)
    if base_ho is not None and cand_ho is not None:
        delta_ho = cand_ho - base_ho
        metrics["held_out_loss_delta"] = round(delta_ho, 4)
        if delta_ho > max_heldout_loss_delta:
            gate2 = False
            reasons.append(
                f"Gate 2 failed: held-out loss did not improve (delta={delta_ho:+.4f}, limit={max_heldout_loss_delta:+.4f})"
            )
    else:
        gate2 = False
        reasons.append("Gate 2 failed: missing held-out loss comparison")

    memories = run_report.get("memories") or {}
    base_mem = _mean_loss(memories, baseline_variant)
    cand_mem = _mean_loss(memories, candidate_variant)
    if base_mem is not None and cand_mem is not None:
        delta_mem = cand_mem - base_mem
        metrics["memories_loss_delta"] = round(delta_mem, 4)
        if delta_mem >= 0.0:
            gate2 = False
            reasons.append(f"Gate 2 failed: training memory loss did not decrease ({delta_mem:+.4f})")

    if bench_results is not None:
        b_unsteered = bench_results.get("base_unsteered")
        b_steered = bench_results.get("base_steered")
        c_unsteered = bench_results.get("candidate_unsteered")
        if b_unsteered is not None and c_unsteered is not None:
            gain = c_unsteered - b_unsteered
            metrics["distillation_gain"] = round(gain, 4)
            if gain < min_distillation_gain:
                gate2 = False
                reasons.append(f"Gate 2 failed: distillation gain {gain:+.4f} < {min_distillation_gain:+.4f}")
            if b_steered is not None:
                metrics["steered_target"] = b_steered

    passed = gate1 and gate2
    return GateDecision(passed=passed, gate1_passed=gate1, gate2_passed=gate2, reasons=reasons, metrics=metrics)


def promote_if_passed(store_root: Path, run_id: str, decision: GateDecision) -> bool:
    """Activate `run_id` in the Afterlife store ONLY if both gates passed."""
    from afterlife.store import Store, utc_now

    store = Store(store_root)
    run_dir = store.run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    gate_record = {
        "run_id": run_id,
        "passed": decision.passed,
        "gate1_passed": decision.gate1_passed,
        "gate2_passed": decision.gate2_passed,
        "reasons": decision.reasons,
        "metrics": decision.metrics,
        "evaluated_at": utc_now(),
    }
    store.write_json(run_dir / "gate_decision.json", gate_record)
    if not decision.passed:
        return False
    store.write_json(store.active_path, {"run_id": run_id, "activated_at": utc_now(), "gated": True})
    store.sync_active_link()
    return True

