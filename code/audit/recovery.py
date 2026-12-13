"""Replay the settled production run and stage one bounded next dispatch per case."""

import argparse
import csv
import fcntl
import json
import re
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from campaign import batch
from campaign.ai.output import serialize
from campaign.ai.provider import (
    SOL,
    VERSION,
    Provider,
    ProviderFailure,
    estimate,
    fingerprint,
    request_data,
)
from campaign.evidence import Store
from campaign.ledger import Ledger, Policy, Stop

from .samples import evaluate_batch, run

VERSION_ID = "phase8-v1"
PREFIX = VERSION_ID + "."
STATE = batch.STATE.parent / "production-500"
ORIGINAL = STATE / "phase6" / "production-500"
BASELINE = batch.ROOT / "reports" / VERSION_ID / "candidates.csv"
RESULTS = batch.ROOT / "reports" / "phase8b-v1"
CONTINUATION = STATE / VERSION_ID
STAGES = ("interpret", "assess0", "vision0", "recommend")
FLAGS = (
    "allocation",
    "budget",
    "metrics",
    "source_integrity",
    "archived_comparison_coverage",
)
WORDING = {
    "allocation belongs to solver",
    "unsupported numerical claim",
    "unsupported causal wording",
}
ENGINEERING = {
    "evidence gap outside the relevant scope",
    "measurement gap needs only a delivery and field",
    "semantic gap lacks a source span",
    "unknown or duplicate assessment reference",
}
RECOMMEND_REJECTION = WORDING | {
    "missing region-specific explanation",
    "unretrieved citation",
    "numerical reference lacks its exact evidence",
    "unsupported guardrail claim",
    "missing cited on-time pending alternative",
    "unresolved numerical reference",
    "comparison not in archived tests",
    "comparison identity",
    "missing trial",
    "creative required",
    "missing test",
    "contradictory funded choices",
}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return {row["case_id"]: row for row in csv.DictReader(stream)}


def bind_policy():
    uri = (STATE / "usage.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        row = db.execute(
            "select policy from runs where run=?", ("production-500",)
        ).fetchone()
    if row is None:
        raise Stop("production ledger missing")
    policy = Policy.model_validate_json(row[0])
    if policy.run != "production-500" or Fraction(policy.cap) != 25:
        raise Stop("original production policy required")
    return policy


def history(policy, store, *, hook=None, only=None):
    return batch.group_b_history(
        STATE,
        {False: store},
        production_policy=policy,
        recover=True,
        on_dispatch=hook,
        only=only,
        preserve=rows(BASELINE),
    )


def checks(decision):
    model = {
        t["stage"]: t
        for t in decision.trace
        if t.get("stage") in STAGES and "input_hash" in t
    }
    structural = {t.get("stage"): t for t in decision.trace}
    return (
        model,
        structural,
        structural.get("independent_verification", {}).get("checks", []),
    )


def label(decision):
    if (
        decision.outcome == "VERIFIED_POSITIVE_ALLOCATION"
        and decision.calculated["unallocated"]
    ):
        return "VERIFIED_PARTIAL_ALLOCATION"
    return decision.outcome


def classify(case, d, archive, dispatches):
    model, structural, verifier = checks(d)
    checks_pass = bool(verifier and all(v["status"] == "PASS" for v in verifier))
    blockers = set(d.reasons)
    known = archive["decision"]["reasons"]
    events = {event["stage"]: event for event in archive["events"]}
    first_failed = next(
        (s for s in STAGES if s in model and model[s].get("validation") != "accepted"),
        None,
    )
    # A continuation may have supplied a stage absent from the original run.
    # Use the replay trace's actual reply availability for next-stage selection.
    missing = next((s for s in STAGES if s in model and "output" not in model[s]), None)
    accepted = {s for s, step in model.items() if step.get("validation") == "accepted"}
    semantic_issue = next(
        (
            r
            for r in d.reasons
            if r.startswith(("term ", "missing restriction", "missing obligations"))
        ),
        None,
    )
    math = d.calculated
    unresolved_visual = case.visual and (d.status != "PASS")
    categories = []
    if (blockers | set(known)) & WORDING:
        categories.append("A")
    if (
        checks_pass
        and "recommend" in model
        and "output" in model["recommend"]
        and "recommend" not in accepted
    ):
        categories.append("B")
    if checks_pass and ("recommend" not in model or "output" not in model["recommend"]):
        categories.append("C")
    if "interpret" in accepted and math is None:
        categories.append("D")
    if "interpret" not in accepted:
        categories.append("E")
    trials_required = any(
        t.get("tool") in {"arms", "trial"} or t.get("stage") in {"arms", "trial"}
        for t in d.trace
    )
    experiment_needed = (
        trials_required and not (math and math["trials"] and "recommend" in accepted)
    ) or any("trial" in r or "experiment" in r for r in blockers)
    if experiment_needed:
        categories.append("F")
    if unresolved_visual:
        categories.append("G")
    if any(e["status"] == "incomplete" for e in events.values()):
        categories.append("H")
    model_reasons = {step.get("validation") for step in model.values()}
    explicit_ambiguity = [
        r
        for r in d.reasons
        if r not in model_reasons
        and any(
            token in r
            for token in (
                "unresolved",
                "unanswered",
                "approval",
                "visual",
                "conflict",
                "check ",
            )
        )
    ]
    if explicit_ambiguity:
        categories.append("I")
    if (blockers | set(known)) & ENGINEERING:
        categories.append("J")

    target = None
    stage = first_failed
    if (
        d.status != "PASS"
        and stage in dispatches
        and not (stage in {"interpret", "assess0"} and blockers & ENGINEERING)
    ):
        reason = model[stage].get("validation") or next(
            (r for r in d.reasons if r.startswith(stage)), ""
        )
        incomplete = "incomplete" in reason
        absent = stage == missing
        if (
            stage == "interpret"
            and (semantic_issue or incomplete or absent or blockers)
            or stage == "assess0"
            and not explicit_ambiguity
            or stage == "vision0"
            and not explicit_ambiguity
            or (
                stage == "recommend"
                and not explicit_ambiguity
                and checks_pass
                and (absent or incomplete or reason in RECOMMEND_REJECTION)
                and all(r == reason or r.startswith(stage) for r in d.reasons)
            )
        ):
            target = (stage, reason)
    verdict = (
        label(d)
        if d.status == "PASS"
        else "REQUIRES_TARGETED_INFERENCE"
        if target
        else "REQUIRES_ENGINEERING_FIX"
        if blockers & ENGINEERING
        else "REVIEW_REQUIRED"
    )
    return {
        "case_id": case.key,
        "outcome": verdict,
        "original_reasons": known,
        "original_dispatches": {
            stage: event["status"] for stage, event in events.items()
        },
        "remaining_reasons": list(d.reasons),
        "categories": categories,
        "earliest_failed_stage": first_failed
        or (
            "independent_verification"
            if verifier and not checks_pass
            else "release_review"
            if d.status != "PASS"
            else None
        ),
        "first_absent_or_incomplete_dispatch": missing,
        "earliest_missing_model_stage": missing
        or (
            "interpret"
            if "interpret" not in accepted
            else "recommend"
            if "recommend" not in model and math is not None
            else None
        ),
        "interpretation_valid": "interpret" in accepted,
        "required_evidence": "checked"
        if math is not None and not explicit_ambiguity
        else "incomplete_or_unconfirmed",
        "constraints_recomputed": "reconciliation" in structural,
        "metrics_recomputed": math is not None,
        "feasible_candidate": checks_pass and math is not None,
        "solver_independently_verified": checks_pass,
        "completed_experiment_analysis": (
            not trials_required
            or bool(math and math["trials"] and "recommend" in accepted)
        ),
        "visual_status": (
            "not_required"
            if not case.visual
            else "model_observation_requires_independent_review"
            if "vision0" in accepted
            else "no_verified_observation"
        ),
        "archived_visual_views": [
            frame
            for step in archive["decision"]["trace"]
            if step.get("tool") == "inspect"
            for frame in step.get("result", [])
            if isinstance(frame, dict) and "rendered" in frame
        ],
        "assessment": "accepted"
        if "assess0" in accepted
        else (
            "not_required_at_replay"
            if "assessment_gate" in structural
            else "unavailable_or_unvalidated"
        ),
        "recommendation_available": "output" in model.get("recommend", {}),
        "recommendation_semantically_validated": "recommend" in accepted,
        "wording_only_proven": d.status == "PASS"
        and "offline_rationale" not in structural
        and bool(set(known) & WORDING),
        "verifier_checks": verifier,
        "output_limited_at": [
            stage for stage, event in events.items() if event["status"] == "incomplete"
        ],
        "next_dispatch": target,
        "recovery": "fact_rendering"
        if "offline_rationale" in structural
        else "saved_recommendation"
        if d.status == "PASS"
        else None,
    }


def continuation_payload(stage, payload, profile):
    if profile == "phase8b" and stage == "recommend":
        optional = {"assignment", "creative", "pending_secondary", "timing_conditions"}
        return {k: v for k, v in payload.items() if k not in optional or v}
    return payload


def continuation_request(
    stage, cfg, prompt, payload, schema, images, reason, policy, *, profile=None
):
    """Bind the minimum missing stage to its case-specific source payload."""
    focus = {
        "interpret": "Return the shortest complete semantic delta. Use verbatim source spans. Separate historical benchmarks from rollout eligibility. Keep request-wide ambiguity distinct from delivery measurements.",
        "assess0": "Select only unique reference IDs from the supplied catalog. Separate decision-changing evidence gaps from optional background. Use typed measurement gaps and exact source spans.",
        "vision0": "Describe only visible features on the supplied views. Copy the exact identity, crop and timestamp for every requested view.",
        "recommend": "Keep the verified allocation and budget. Avoid restating amounts outside references. Use only supplied numeric references and explain the relevant alternatives and guardrails concisely. Include all required client deliverables.",
    }[stage]
    if reason == "incomplete":
        cfg = cfg.model_copy(
            update={"max_output": min(policy.max_output, cfg.max_output + 800)}
        )
    # Measure the final wire, including schema overhead, before setting the envelope.
    cfg = cfg.model_copy(update={"input_limit": 100000, "retries": 0, "effort": "low"})
    prompt += "\n" + focus
    if profile == "phase8b" and stage == "recommend":
        prompt += (
            " Keep the rationale focused on choice, verified conditions and relevant alternatives. "
            "Use exact raw arm IDs in structured comparison fields. Omit unsupported optional speculation."
        )
    args, bound = request_data(
        cfg, prompt, continuation_payload(stage, payload, profile), schema, images
    )
    cfg = cfg.model_copy(update={"input_limit": bound})
    return cfg, prompt, bound, fingerprint([VERSION, cfg.stable(), args])


def continuation_archive(db, policy):
    prior = {}
    if CONTINUATION.is_dir():
        for path in sorted(CONTINUATION.glob("case_*.json")):
            item = read(path)
            t = item["target"]
            identity = (t["case_id"], t["stage"])
            if identity in prior or path.name != f"{identity[0]}.{identity[1]}.json":
                raise Stop("invalid continuation checkpoint identity")
            prior[identity] = item

    def reuse(case, stage, cfg, prompt, payload, schema, images):
        item = prior.get((case.key, stage))
        if item is None:
            return None
        target = item["target"]
        if item["input_hash"] != case.input_hash:
            raise Stop("continuation case input changed")
        _, _, _, digest = continuation_request(
            stage,
            cfg,
            prompt,
            payload,
            schema,
            images,
            target["reason"],
            policy,
            profile=target.get("wire_profile"),
        )
        stream = f"{PREFIX}{case.key}.{stage}"
        if digest != target["wire_hash"]:
            raise Stop("continuation dispatch changed")
        row = db.execute(
            "select hash,result from responses where run=? and stream=?",
            (policy.run, stream),
        ).fetchone()
        if row and row[0] == digest:
            return schema.model_validate_json(row[1], strict=True)
        matching = [
            event
            for event in item["events"]
            if event.get("stream") == stream and event.get("request") == digest
        ]
        if (
            not row
            and matching
            and matching[-1]["status"]
            in {
                "incomplete",
                "refusal",
                "failed_response",
                "malformed_output",
            }
        ):
            raise ProviderFailure(matching[-1]["status"])
        raise Stop("continuation response missing or incompatible")

    return reuse, prior


def read_only_db():
    uri = (STATE / "usage.sqlite").resolve().as_uri() + "?mode=ro"
    return closing(sqlite3.connect(uri, uri=True))


def verify_candidates(history_data, baseline, original, directory):
    passed = {c.key: d for c, d, _, _ in history_data if d.status == "PASS"}
    if not baseline.keys() <= passed.keys() or any(
        passed[k].row != v for k, v in baseline.items()
    ):
        raise Stop("previous candidate rows changed")
    with TemporaryDirectory() as tmp:
        target = Path(tmp)
        for name in ("manifest.json", "usage.json"):
            (target / name).symlink_to(ORIGINAL / name)
        with (target / "verified_rows.csv").open("w", newline="") as stream:
            serialize(stream, passed.values())
        for key, d in passed.items():
            path = target / f"{key}.r0.json"
            if key in original:
                path.symlink_to(ORIGINAL / path.name)
            else:
                batch.save(path, {"decision": asdict(d)})
        independent = evaluate_batch(target)["independent_checks"]
        if any(
            independent[k]["numeric_verification"] != "PASS"
            or not all(independent[k][flag] for flag in FLAGS)
            for k in passed
        ):
            raise Stop("candidate failed independent evaluation")
        data = (target / "verified_rows.csv").read_bytes()
        (directory / "candidates.csv").write_bytes(data)
    return passed, independent


def materialize_complete(
    data, passed, original, account, responses, prior, provenance, *, diagnostic=False
):
    """Materialize verified rows and keep partial diagnostics out of the release path."""
    if len(data) != 500 or (len(passed) != 500 and not diagnostic):
        return
    directory = STATE.parent / (
        VERSION_ID + ("-diagnostic" if diagnostic else "-release")
    )
    directory.mkdir(exist_ok=True)
    manifest = read(ORIGINAL / "manifest.json")
    batch.save(directory / "manifest.json", manifest)
    for case, decision, _, _ in data:
        old_path = ORIGINAL / f"{case.key}.r0.json"
        batch.save(directory / old_path.name, read(old_path))
        if case.key in original:
            continue
        events = [
            event
            for (key, _), item in prior.items()
            if key == case.key
            for event in item["events"]
        ]
        supplemental = provenance.get("supplemental_benchmark_usage", {})
        if case.key in supplemental:
            source = batch.STATE / "phase6" / "benchmark-B" / f"{case.key}.r0.json"
            events = [*events, *read(source)["events"]]
        batch.save(
            directory / f"{case.key}.r1.json",
            {
                "key": case.key,
                "input_hash": case.input_hash,
                "revision": 1,
                "decision": asdict(decision),
                "events": events,
            },
        )
    tokens = Counter()
    stages = {}
    for stream, (counts, cost) in account.items():
        stage = stream.rsplit(".", 1)[1]
        group = stages.setdefault(stage, Counter())
        group.update(counts)
        group["calls"] += 1
        group["settled_usd"] += cost
        tokens.update(counts)
    for group in stages.values():
        group["settled_usd"] = float(group["settled_usd"])
    spend = batch.accounting(account)
    usage = {
        "provider": "OpenAI",
        "model": SOL,
        "attempted": 500,
        "complete_live_predictions": len(original),
        "tokens": tokens,
        "provider_calls": len(account),
        "successful_provider_calls": len(responses),
        "outstanding_shared_reservations_usd": 0,
        "usd": float(spend),
        "by_stage": stages,
        "average_usd_per_attempt": float(spend / 500),
        "average_tokens_per_attempt": sum(tokens.values()) / 500,
        "verified_recovery_predictions": len(passed) - len(original),
        "independently_verified_complete": len(passed),
        "release_status": "diagnostic" if diagnostic else "complete",
        "reused_prior_benchmark_calls": provenance.get(
            "supplemental_benchmark_usage", {}
        ),
        "cases": [
            {"case_id": case.key, "outcome": label(d), "reasons": d.reasons}
            for case, d, _, _ in data
        ],
        "outcomes": Counter(label(d) for _, d, _, _ in data),
    }
    batch.save(directory / "usage.json", usage)
    with (directory / "verified_rows.csv").open("w", newline="") as stream:
        serialize(stream, passed.values())
    content = (directory / "verified_rows.csv").read_bytes()
    batch.save(
        directory / "recovery_provenance.json",
        {**provenance, "verified_csv_sha256": sha256(content).hexdigest()},
    )
    (directory / "output.csv").write_bytes(content)


def add_inventory_details(item, decision, archive, metadata, replies):
    _, stages, _ = checks(decision)
    successful = [
        step["stage"] for step in decision.trace if step.get("validation") == "accepted"
    ]
    last = (
        "release"
        if decision.status == "PASS"
        else "calculation"
        if decision.calculated
        else "reconciliation"
        if "reconciliation" in stages
        else successful[-1]
        if successful
        else "required_evidence"
    )
    requirements = stages.get("request_obligations", {}).get("checklist", {})
    if decision.status == "PASS":
        missing = []
    else:
        missing = list(
            dict.fromkeys(
                [
                    *item["remaining_reasons"],
                    *(
                        "required creative inspection"
                        for _ in [0]
                        if metadata["creative_requirements"]
                        and item["visual_status"] == "no_verified_observation"
                    ),
                    *(
                        "required completed comparison"
                        for _ in [0]
                        if metadata["comparison_ids"]
                        and not item["completed_experiment_analysis"]
                    ),
                ]
            )
        )
    item.update(
        decision_family=metadata["primary_task"],
        decision_tags=metadata["decision_families"],
        last_successful_stage=last,
        saved_model_responses={
            e["stage"]: {
                "stream": e["stream"],
                "provider_status": e["status"],
            }
            for e in archive["events"]
        },
        replayed_provider_stages=sorted(replies),
        accepted_model_stages=successful,
        verified_evidence=sorted(decision.manifest),
        computed_metrics=(decision.calculated or {}).get("metrics"),
        computed_allocation=(decision.calculated or {}).get("allocations"),
        computed_comparisons=(decision.calculated or {}).get("trials"),
        interpreted_obligations=requirements,
        open_obligations=missing,
        minimum_remaining_work=(
            item["next_dispatch"][0]
            if item["next_dispatch"]
            else ("none" if decision.status == "PASS" else item["outcome"])
        ),
    )


def audit_settled_recommendation(item, checkpoint):
    decision = checkpoint["decision"]
    trace = next(
        t for t in decision["trace"] if t.get("stage") == "recommend" and "output" in t
    )
    reply = trace["output"]
    expected = set((decision.get("calculated") or {}).get("funded", {}))
    used = {
        ref
        for key in ("rationale", "alternatives", "change_condition")
        for ref in reply[key]["sources"]
    }
    return {
        "case_id": item["case_id"],
        "recorded_rejection": trace.get("validation"),
        "verified_funded_options": sorted(expected),
        "model_funded_options": reply["funded"],
        "funded_identity_matches": sorted(expected) == sorted(reply["funded"]),
        "unretrieved_prose_source_ids": sorted(used - decision["manifest"].keys()),
        "model_compares_archived_trial": bool(reply["comparisons"]),
        "model_proposes_new_test": reply["proposed"] is not None,
        "offline_outcome": item["outcome"],
        "offline_method": item["recovery"],
        "original_text_proven_valid": item["recovery"] == "saved_recommendation",
        "remaining_validation": item["remaining_reasons"],
        "original_financial_claims": {
            key: [
                line
                for line in reply[key]["text"].splitlines()
                if "[[" in line or "$" in line or "%" in line
            ]
            for key in ("rationale", "alternatives", "change_condition")
        },
    }


def root_blocker(reason):
    reason = re.sub(r"^term \d+: ", "", reason)
    return re.sub(
        r"^(unresolved source interpretation for) \S+.*$",
        r"\1 a case-local source",
        reason,
    )


def prepare(policy, store, *, export, diagnostic=False):
    captures = {}

    def capture(case, stage, cfg, prompt, payload, schema, images):
        options = {}
        for reason in ("incomplete", ""):
            settings, _, bound, digest = continuation_request(
                stage,
                cfg,
                prompt,
                payload,
                schema,
                images,
                reason,
                policy,
                profile="phase8b",
            )
            options[reason] = (settings, bound, digest)
        captures.setdefault(case.key, {})[stage] = options

    with read_only_db() as db:
        reuse, previous = continuation_archive(db, policy)

        def observe(case, stage, cfg, prompt, payload, schema, images):
            args = (case, stage, cfg, prompt, payload, schema, images)
            capture(*args)
            return reuse(*args)

        data = history(policy, store, hook=observe)
    supplemental = {}
    supplemental_usage = {}
    if diagnostic:
        with Store(sample=True) as samples:
            stores = {False: store, True: samples}
            _, _, _, verified = batch.group_b_continuation(batch.STATE, stores)
        original_cases = {c.key: c for c, _, _, _ in data}
        for old in read(batch.STATE / "phase6" / "benchmark-B" / "manifest.json")[
            "cases"
        ]:
            key = old["key"]
            if (
                key in verified
                and not old["sample"]
                and key in original_cases
                and old["input_hash"] == original_cases[key].input_hash
            ):
                supplemental[key] = verified[key]
        supplemental = {
            c.key: supplemental[c.key]
            for c, d, _, _ in data
            if d.status != "PASS" and c.key in supplemental
        }
        if supplemental:
            previous_account, _, _ = batch.read_account(batch.STATE)
            for key in supplemental:
                prefix = f"phase6-benchmark.B.{key}."
                supplemental_usage[key] = {
                    stream: {"tokens": tokens, "settled_usd": float(cost)}
                    for stream, (tokens, cost) in previous_account.items()
                    if stream.startswith(prefix)
                }
        data = [
            (c, supplemental[c.key], r, payloads)
            if d.status != "PASS" and c.key in supplemental
            else (c, d, r, payloads)
            for c, d, r, payloads in data
        ]
    prior = rows(BASELINE)
    live = rows(ORIGINAL / "verified_rows.csv")
    baseline = prior | live
    account, responses, _ = batch.read_account(STATE, policy=policy)
    by_stage = {}
    for stream, (usage, price) in account.items():
        if stream.startswith("phase6-production-500."):
            by_stage.setdefault(stream.rsplit(".", 1)[1], []).append(price)
    originals = {c.key: read(ORIGINAL / f"{c.key}.r0.json") for c, _, _, _ in data}
    latencies = {}
    for archive in originals.values():
        for event in archive["events"]:
            if "latency_ms" in event:
                latencies.setdefault(event["stage"], []).append(event["latency_ms"])
    taxonomy = {
        i["case_id"]: i
        for i in read(batch.ROOT / "research" / "request_inventory.json")
    }
    queue, inventory, tranche_review = [], [], []
    for case, decision, replies, _ in data:
        archive = originals[case.key]
        captured = captures.get(case.key, {})
        item = classify(case, decision, archive, captured)
        if case.key in supplemental and decision is supplemental[case.key]:
            item["recovery"] = "authenticated_benchmark_replay"
        paid_recommendation = previous.get((case.key, "recommend"))
        if paid_recommendation:
            paid_status = paid_recommendation["decision"]["status"]
            item["continuation_recommendation_status"] = paid_status
            if decision.status == "PASS":
                item["recovery"] = (
                    "continuation_live"
                    if paid_status == "PASS"
                    else "continuation_offline"
                )
        target = item["next_dispatch"]
        if target and (case.key, target[0]) in previous:
            item["next_dispatch"] = None
            item["outcome"] = "REVIEW_REQUIRED"
            item["remaining_reasons"].append("targeted attempt already settled")
            target = None
        if target:
            stage, reason = target
            cfg, bound, digest = captured[stage][
                "incomplete" if reason == "incomplete" else ""
            ]
            limit = estimate(SOL, bound, cfg.max_output, write=True)
            queue.append(
                {
                    "case_id": case.key,
                    "stage": stage,
                    "reason": reason,
                    "wire_hash": digest,
                    "wire_profile": "phase8b",
                    "input_bound": bound,
                    "output_bound": cfg.max_output,
                    "expected_usd": float(mean(by_stage[stage])),
                    "maximum_usd": str(limit),
                    "mean_latency_seconds": mean(latencies[stage]) / 1000,
                }
            )
        add_inventory_details(item, decision, archive, taxonomy[case.key], replies)
        inventory.append(item)
        if (
            paid_recommendation
            and case.key not in baseline
            and paid_recommendation["decision"]["status"] != "PASS"
        ):
            tranche_review.append(
                audit_settled_recommendation(item, paid_recommendation)
            )

    order = {"recommend": 0, "assess0": 1, "interpret": 2, "vision0": 3}
    queue.sort(
        key=lambda item: (
            order[item["stage"]],
            Fraction(item["maximum_usd"]),
            item["case_id"],
        )
    )
    recovered = {
        item["case_id"]: item["recovery"]
        for item in inventory
        if item["recovery"] and item["case_id"] not in baseline
    }
    review = [i for i in inventory if i["recovery"] is None]
    former = [i for i in inventory if i["case_id"] not in baseline]
    no_recommendation = [
        i for i in inventory if "recommend" not in i["original_dispatches"]
    ]
    original_wording = [
        i for i in former if "allocation belongs to solver" in i["original_reasons"]
    ]
    summary = {
        "original_rows": len(live),
        "baseline_candidates": len(baseline),
        "unique_baseline_unresolved": len(former),
        "unresolved_by_family": Counter(i["decision_family"] for i in review),
        "unresolved_blocker_counts": Counter(
            r for i in review for r in set(i["remaining_reasons"])
        ),
        "grouped_root_blocker_counts": Counter(
            r
            for i in review
            for r in {root_blocker(reason) for reason in i["remaining_reasons"]}
        ),
        "recovered_by_family": Counter(
            i["decision_family"] for i in inventory if i["case_id"] in recovered
        ),
        "taxonomy_family_count": len({i["primary_task"] for i in taxonomy.values()}),
        "unique_requests_with_blockers": sum(
            bool(i["remaining_reasons"]) for i in review
        ),
        "original_without_recommendation": len(no_recommendation),
        "original_without_recommendation_recomputed": sum(
            i["metrics_recomputed"] for i in no_recommendation
        ),
        "original_without_recommendation_verified_solver": sum(
            i["solver_independently_verified"] for i in no_recommendation
        ),
        "original_without_recommendation_recovered": sum(
            i["recovery"] is not None for i in no_recommendation
        ),
        "original_allocation_wording_failures": len(original_wording),
        "original_allocation_wording_recovered": Counter(
            i["recovery"] for i in original_wording if i["recovery"] is not None
        ),
        "prior_additional_rows": len(prior.keys() - live.keys()),
        "new_recovered": Counter(recovered.values()),
        "new_case_ids": sorted(recovered),
        "outcomes": Counter(i["outcome"] for i in inventory),
        "remaining_review": len(review),
        "remaining_failed_stages": Counter(
            i["earliest_failed_stage"] or "unavailable" for i in review
        ),
        "remaining_missing_stages": Counter(
            i["earliest_missing_model_stage"] or "no_missing_wire_proven"
            for i in review
        ),
        "prior_unresolved_category_counts": Counter(
            c for i in former for c in i["categories"]
        ),
        "prior_unresolved_category_combinations": Counter(
            "".join(i["categories"]) or "unclassified" for i in former
        ),
        "prior_unresolved_unique": len(former),
        "remaining_visual": Counter(
            i["visual_status"] for i in review if i["visual_status"] != "not_required"
        ),
        "first_target_stage_counts": Counter(t["stage"] for t in queue),
        "queued_cases": len(queue),
        "observed_cost_forecast_usd": sum(t["expected_usd"] for t in queue),
        "maximum_all_queued_usd": float(sum(Fraction(t["maximum_usd"]) for t in queue)),
        "serial_provider_seconds": sum(t["mean_latency_seconds"] for t in queue),
        "settled_usd": float(batch.accounting(account)),
        "remaining_run_budget_usd": float(
            Fraction(policy.cap) - batch.accounting(account)
        ),
    }
    if export:
        RESULTS.mkdir(parents=True, exist_ok=True)
        passed, independent = verify_candidates(data, baseline, live, RESULTS)
        summary["independently_checked_rows"] = len(passed)
        for item in inventory:
            item["independent_release_checks"] = independent[item["case_id"]]
        batch.save(RESULTS / "inventory.json", inventory)
        batch.save(RESULTS / "independent_verification.json", independent)
        batch.save(RESULTS / "remaining_inventory.json", review)
        batch.save(RESULTS / "tranche_review.json", tranche_review)
        batch.save(RESULTS / "next_stages.json", queue)
        provenance = {
            "version": VERSION_ID,
            "production_manifest": fingerprint(read(ORIGINAL / "manifest.json")),
            "recovery_by_case": recovered,
            "supplemental_benchmark_usage": supplemental_usage,
            "all_recovered_release_lineage": {
                i["case_id"]: i["recovery"]
                for i in inventory
                if i["recovery"] and i["case_id"] not in live
            },
            "summary": summary,
        }
        batch.save(RESULTS / "provenance.json", provenance)
        materialize_complete(
            data, passed, live, account, responses, previous, provenance
        )
        if diagnostic:
            materialize_complete(
                data,
                passed,
                live,
                account,
                responses,
                previous,
                provenance,
                diagnostic=True,
            )
    return queue, summary


class TargetDeferred(Exception):
    """An earlier case-local blocker prevented reaching the planned stage."""


class TargetProbed(Exception):
    """The read-only preflight reached and verified the exact provider request."""


def restore_interrupted_checkpoints(policy, store):
    """Replay settled replies whose case journal was interrupted after settlement."""
    account, responses, _ = batch.read_account(STATE, policy=policy)
    outstanding = []
    for stream in account:
        if not stream.startswith(PREFIX):
            continue
        key, stage = stream.removeprefix(PREFIX).split(".")
        if not (CONTINUATION / f"{key}.{stage}.json").exists():
            if stream not in responses:
                raise Stop("prior settled continuation lacks a replay-safe response")
            outstanding.append((key, stage))
    if not outstanding:
        return []
    frozen = RESULTS / "next_stages.json"
    legacy = (
        {(t["case_id"], t["stage"]): t for t in read(frozen)}
        if frozen.is_file()
        else {}
    )

    class LedgerReply:
        events = ()

        def ask(self, stream, stage, config, instruction, payload, schema, images):
            args, _ = request_data(config, instruction, payload, schema, images)
            digest = fingerprint([VERSION, config.stable(), args])
            with read_only_db() as db:
                row = db.execute(
                    "select hash,result from responses where run=? and stream=?",
                    (policy.run, f"{stream}.{stage}"),
                ).fetchone()
            if row is None or row[0] != digest:
                raise Stop("interrupted continuation response hash mismatch")
            return schema.model_validate_json(row[1], strict=True)

    restored = []
    for key, stage in outstanding:
        intent = CONTINUATION / f"{key}.{stage}.pending"
        target = read(intent) if intent.exists() else legacy.get((key, stage))
        if not target or (target["case_id"], target["stage"]) != (key, stage):
            raise Stop("settled continuation lacks its original dispatch plan")
        try:
            execute_target(policy, store, LedgerReply(), target, restored=True)
        except TargetDeferred as exc:
            raise Stop("settled continuation stage cannot be replayed") from exc
        restored.append((key, stage))
    return restored


def continue_work(queue, policy, store, options, stack):
    account, responses, _ = batch.read_account(STATE, policy=policy)
    pending = [
        item
        for item in queue
        if (options.stage is None or item["stage"] == options.stage)
        and not (CONTINUATION / f"{item['case_id']}.{item['stage']}.json").exists()
    ]
    total = batch.accounting(account)
    spent = batch.accounting(account, PREFIX)
    ceiling = min(Fraction(options.max_incremental_usd), Fraction(policy.cap))
    if getattr(options, "all_fitting", False):
        room = min(Fraction(policy.cap) - total, ceiling - spent)
        chosen = []
        for item in pending:
            stream = f"{PREFIX}{item['case_id']}.{item['stage']}"
            reservation = Fraction(item["maximum_usd"]) if stream not in account else 0
            if reservation > room:
                break
            chosen.append(item)
            room -= reservation
    else:
        chosen = pending[: options.limit]
    outstanding = sum(
        Fraction(t["maximum_usd"])
        for t in chosen
        if f"{PREFIX}{t['case_id']}.{t['stage']}" not in account
    )
    preview = {
        "cases": len(chosen),
        "queued_cases": len(pending),
        "expected_usd": sum(t["expected_usd"] for t in chosen),
        "maximum_reservation_usd": float(outstanding),
        "serial_seconds": sum(t["mean_latency_seconds"] for t in chosen),
        "continuation_spent_usd": float(spent),
        "within_ledger_caps": total + outstanding <= Fraction(policy.cap)
        and spent + outstanding <= ceiling,
        "targets": [(t["case_id"], t["stage"]) for t in chosen],
    }
    if getattr(options, "verify_queue", False):
        verified, deferred = 0, {}
        for target in chosen:
            try:
                execute_target(policy, store, None, target, probe=True)
            except TargetProbed:
                verified += 1
            except TargetDeferred as exc:
                deferred[target["case_id"]] = str(exc)
        preview.update(verified_requests=verified, deferred_requests=deferred)
    if not options.execute or not chosen:
        return preview
    if not preview["within_ledger_caps"]:
        raise Stop(
            "stage selection exceeds explicit incremental or original production cap"
        )
    for target in chosen:
        key = f"{PREFIX}{target['case_id']}.{target['stage']}"
        if key in account and key not in responses:
            raise Stop("prior settled continuation lacks a replay-safe response")
    from .recover import checked_client

    client = stack.enter_context(checked_client(True))
    CONTINUATION.mkdir(parents=True, exist_ok=True)
    provider = Provider(
        Ledger(STATE / "usage.sqlite", policy), enabled=True, client=client
    )
    outcomes = Counter()
    deferred = {}

    for target in chosen:
        try:
            decision = execute_target(policy, store, provider, target)
        except TargetDeferred as exc:
            deferred[target["case_id"]] = str(exc)
            continue
        outcomes[label(decision)] += 1
        # Stop immediately if the provider left any charge uncertain.
        batch.read_account(STATE, policy=policy)
    settled, _, holds = batch.read_account(STATE, policy=policy, settled_only=True)
    continuation_spent = batch.accounting(settled, PREFIX)
    return {
        **preview,
        "continuation_spent_usd": float(continuation_spent),
        "incremental_settled_usd": float(continuation_spent - spent),
        "production_settled_usd": float(batch.accounting(settled)),
        "outstanding_reserved_usd": float(holds),
        "outcomes": outcomes,
        "deferred_requests": deferred,
    }


def execute_target(policy, store, provider, target, *, probe=False, restored=False):
    key, needed = target["case_id"], target["stage"]
    stream = f"{PREFIX}{key}"
    prior_events = len(provider.events) if provider is not None else 0
    intent = CONTINUATION / f"{key}.{needed}.pending"
    checkpoint = CONTINUATION / f"{key}.{needed}.json"
    if checkpoint.exists():
        raise Stop("target checkpoint already exists")
    dispatched = False
    with read_only_db() as db:
        reuse, _ = continuation_archive(db, policy)

        def replace_stage(case, stage, cfg, prompt, payload, schema, images):
            nonlocal dispatched
            if case.key != key or stage != needed:
                return reuse(case, stage, cfg, prompt, payload, schema, images)
            profile = target.get("wire_profile")
            cfg, prompt, bound, digest = continuation_request(
                stage,
                cfg,
                prompt,
                payload,
                schema,
                images,
                target["reason"],
                policy,
                profile=profile,
            )
            if digest != target["wire_hash"] or bound != target["input_bound"]:
                raise Stop("target stage dispatch drift")
            if probe:
                raise TargetProbed()
            if intent.is_file() and read(intent) != target:
                raise Stop("pending continuation plan changed")
            if not restored and not intent.exists():
                batch.save(intent, target)
            dispatched = True
            return provider.ask(
                stream,
                stage,
                cfg,
                prompt,
                continuation_payload(stage, payload, profile),
                schema,
                images,
            )

        ((case, decision, _, _),) = history(
            policy, store, hook=replace_stage, only={key}
        )
    if not dispatched:
        raise TargetDeferred(
            "; ".join(decision.reasons) or "target stage no longer needed"
        )
    batch.save(
        checkpoint,
        {
            "input_hash": case.input_hash,
            "target": target,
            "decision": asdict(decision),
            "events": list(provider.events[prior_events:]),
            **(
                {"restored_from_settled_ledger": f"{stream}.{needed}"}
                if restored
                else {}
            ),
        },
    )
    if intent.exists():
        intent.unlink()
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue", dest="continue_", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--diagnostic-artifacts", action="store_true")
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--verify-queue", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, default=10)
    selection.add_argument("--all-fitting", action="store_true")
    parser.add_argument("--max-incremental-usd", type=Decimal)
    args = parser.parse_args()
    cap = args.max_incremental_usd
    if (
        args.diagnostic_artifacts
        and (args.execute or args.continue_)
        or args.execute
        and not args.continue_
        or args.verify_queue
        and (args.execute or not args.continue_)
        or args.continue_
        and (cap is None or not cap.is_finite() or cap <= 0 or args.limit < 1)
    ):
        parser.error("continuation requires a positive incremental cap and case limit")
    with ExitStack() as stack:
        lock = stack.enter_context((batch.STATE / "lock").open("r"))
        fcntl.flock(
            lock, fcntl.LOCK_EX if args.execute or not args.continue_ else fcntl.LOCK_SH
        )
        policy = bind_policy()
        store = stack.enter_context(Store())
        if args.execute or not args.continue_:
            restore_interrupted_checkpoints(policy, store)
        queue, summary = prepare(
            policy,
            store,
            export=not args.continue_,
            diagnostic=args.diagnostic_artifacts,
        )
        if args.continue_:
            summary = continue_work(queue, policy, store, args, stack)
        else:
            sample_counts, misses = run()
            summary["worked_example_checks"] = sample_counts
            summary["worked_example_mismatch_count"] = len(misses)
            provenance = read(RESULTS / "provenance.json")
            provenance["summary"] = summary
            batch.save(RESULTS / "provenance.json", provenance)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
