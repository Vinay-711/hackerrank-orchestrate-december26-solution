"""Reconcile saved Phase 5B payloads and compare the two offline replays."""

import argparse
import json
from pathlib import Path

from .phase5c import replay

RUN_PATH = Path("../.venv/pilot/phase5b01")
PRIOR_PATH = Path("reports/phase5c_replay.json")


def classification(term, source, checked):
    """Forensic labels scoped to the failure modes observed in the prior report."""
    if checked["status"] != "PASS":
        return (
            "D",
            "Per-arm enrollment for a proposed test, separate from a rollout minimum.",
            True,
            True,
            False,
            True,
            False,
        )
    if term["field"] == "guardrail" and not term["unit"]:
        return (
            "A",
            "Use the superseding audit to select evidence. This is not a threshold.",
            False,
            True,
            True,
            True,
            True,
        )
    if term["field"] == "refund":
        return (
            "C",
            "Return and credit treatment of the immediately preceding dated signed amounts.",
            False,
            True,
            True,
            False,
            True,
        )
    if term["excerpt"] in ("true", "false") and isinstance(
        source.get("eligible"), bool
    ):
        return (
            "B",
            "Structured scope eligibility flag.",
            False,
            True,
            True,
            True,
            True,
        )
    if term["field"] == "rollout":
        return (
            "C",
            "Structured eligibility for exactly the selected scope.",
            False,
            True,
            True,
            True,
            True,
        )
    if term["field"] == "financial":
        return (
            "C",
            "Scope spend ceiling from the scope record.",
            False,
            True,
            True,
            True,
            True,
        )
    return (
        "C",
        "Exact typed secondary threshold with the same metric and direction.",
        False,
        True,
        False,
        True,
        True,
    )


def inventory(state, prior, current):
    base = {r["stream"]: r for r in prior["text"]}
    inventory = []
    for job in state["jobs"]:
        if "metrics" not in job:
            continue
        case, model = job["case"], job["model"]
        stream = f"{case}.{model}.interpret"
        old = base[stream]
        new = next(x for x in current["text"] if x["stream"] == stream)
        saved = next(
            event["output"]
            for event in job["trace"]
            if event.get("stage") == "interpret"
        )
        facts = next(
            event["result"] for event in job["trace"] if event.get("tool") == "context"
        )
        for entry in old["terms"]:
            if entry["status"] == "PASS":
                continue
            i = entry["index"]
            t = saved["terms"][i]
            raw = facts[t["source"]]
            checked = new["terms"][i]
            label, meaning, wrong, representation, validator, prompt, safe = (
                classification(
                    t,
                    raw if isinstance(raw, dict) else {},
                    checked,
                )
            )
            inventory.append(
                {
                    "case": case,
                    "model": model,
                    "term_index": i,
                    "original_term": t,
                    "original_source_evidence": raw,
                    "exact_error": entry["reason"],
                    "intended_meaning": meaning,
                    "model_semantically_wrong": wrong,
                    "representation_wrong": representation,
                    "validator_mismatch": validator,
                    "prompt_ambiguous": prompt,
                    "deterministic_recovery_safe": safe,
                    "fresh_inference_for_this_term": not safe,
                    "classification": label,
                    "replay": checked,
                }
            )
    return inventory


def results():
    prior = json.loads(PRIOR_PATH.read_text())
    state = json.loads((RUN_PATH / "recovery.json").read_text())
    current = replay(RUN_PATH)
    if current["run_hashes"] != prior["run_hashes"]:
        raise ValueError("original pilot changed")
    for entry in current["text"]:
        previous = next(x for x in prior["text"] if x["stream"] == entry["stream"])
        entry["phase5c"] = {
            label: previous[label]
            for label in (
                "parser",
                "evidence",
                "semantic",
                "reconstruction",
                "optimization",
                "independent_verification",
                "recommendation",
                "remaining_blocker",
            )
        }
        entry["phase5b"] = {
            "parser": "PASS",
            "result": entry["original_semantic"],
            "tool_dispatch": "NOT_EXECUTED",
            "decision": "REVIEW",
            "complete_plan": False,
        }
        entry["semantic_accuracy"] = "REVIEW"
        if entry["semantic"]["status"] != "PASS":
            entry["remaining_inference"] = [
                "interpretation correction",
                "assessment",
                "recommendation",
            ]
        else:
            entry["remaining_inference"] = ["assessment", "recommendation"]
    tool = []
    for job in state["jobs"]:
        if "metrics" not in job:
            continue
        stream = f"{job['case']}.{job['model']}.interpret"
        previous = next(x for x in prior["text"] if x["stream"] == stream)
        revised = next(x for x in current["text"] if x["stream"] == stream)
        if previous["remaining_blocker"] in (["tool budget"], ["unauthorized tool ID"]):
            event = next(e for e in job["trace"] if e.get("stage") == "interpret")
            tool.append(
                {
                    "stream": stream,
                    "original_arguments": event["output"]["requests"],
                    "original_error": previous["remaining_blocker"],
                    "revised": revised["tool_dispatch"],
                }
            )
    findings = inventory(state, prior, current)
    if len(findings) != 15:
        raise ValueError("unexpected Phase 5C term baseline")
    return {**current, "tool_failure_replay": tool}, findings


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inventory", action="store_true")
    args = ap.parse_args()
    comparison, findings = results()
    print(
        json.dumps(findings if args.inventory else comparison, sort_keys=True, indent=2)
    )


if __name__ == "__main__":
    main()
