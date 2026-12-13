"""Evaluation boundary. Freeze every projection before reading worked answers."""

import argparse
import ast
import csv
import json
import re
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path

from campaign import verify
from campaign.constraints import compile_problem, economic, interpret
from campaign.evidence import Store, eligible_ads
from campaign.experiments import comparisons
from campaign.metrics import measure
from campaign.optimize import solve


def pair(item):
    return (item["scope"]["scope_id"], item["ad_variant_id"])


def run(*, detail=None):
    frozen = {}
    with Store(sample=True) as db:
        for case in db.requests:
            b = db.bundle(case)
            q = b.request
            spec = interpret(b)
            problem = compile_problem(b, spec)
            plan = solve(problem)
            by_key = {o.key: o.pair for o in b.observations}

            def amounts(x, problem=problem, by_key=by_key):
                result = Counter()
                for a, opt in zip(x.amounts, problem.options):
                    for leg in opt.legs:
                        if a:
                            result[by_key[leg.delivery]] += a * leg.fraction
                return result

            metrics = {
                o.pair: measure(q, o, economic(q, o, spec.constraints))
                for o in eligible_ads(b)
            }
            frozen[case] = (
                b,
                metrics,
                amounts(plan.best),
                plan.best.unallocated,
                [amounts(x) for x in plan.candidates if x.feasible],
                verify.plan(b, spec, plan, release=False),
                verify.plan(b, spec, plan),
            )
        path = db.root / "sample_output.csv"
    stats = Counter()
    misses = []
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            case = row["case_id"]
            b, metrics, actual, balance, feasible, math, release = frozen.pop(case)
            q = b.request

            def read(field, row=row):
                return json.loads(row[field + "_json"], parse_float=Decimal)

            expected = Counter()
            for item in read("allocations"):
                expected[pair(item)] += F(item["allocation_usd"])
            cited = {r["source_id"] for r in read("evidence_refs")}
            prior = len(misses)
            stats.update(
                cases=1,
                feasible_plans=len(feasible),
                feasible_match=int(expected in feasible),
                allocation=int(expected == actual),
                balance=int(balance == Decimal(row["unallocated_budget_usd"])),
                arithmetic=int(math.status == "PASS"),
                release_review=int(release.status == "REVIEW"),
            )
            if actual != expected or math.failures:
                misses.append((case, "allocation or arithmetic"))
            rows = read("decision_metrics")
            stats["metric_coverage"] += Counter(map(pair, rows)) == Counter(
                metrics.keys()
            )
            for o in eligible_ads(b):
                for r in (o.primary, o.guardrail):
                    stats["sources"] += 1
                    stats["cited"] += r.selected.report_id in cited
            for i in rows:
                m = metrics[pair(i)]
                stats["pairs"] += 1
                for k, a in [("primary", m.primary), ("secondary", m.secondary)]:
                    e = i[k]
                    stats[k + "_value"] += a.display == e["value"]
                    stats[k + "_status"] += a.output_status == e["status"]
                    if (a.name, a.unit, a.output_status, a.display) == (
                        e["name"],
                        e["unit"],
                        e["status"],
                        e["value"],
                    ):
                        stats[k] += 1
                    else:
                        misses.append((case, k))
                s = i["secondary"]
                stats["guard"] += (
                    m.meets,
                    q.secondary_limit_pct,
                    q.secondary_operator,
                ) == (s["meets_limit"], s["limit"], s["operator"])
                if "numerator" in s:
                    stats["count_pairs"] += 1
                    stats["counts"] += (
                        m.secondary.numerator,
                        m.secondary.denominator,
                    ) == (s["numerator"], s["denominator"])
            if detail is not None:
                selected_reports = {
                    r.selected.report_id
                    for o in eligible_ads(b)
                    for r in (o.primary, o.guardrail)
                    if r.selected
                }
                published = read("comparisons")
                archives = {
                    t.comparison_id: {arm.arm_id for arm in t.arms}
                    for t in comparisons(b)
                }
                submitted = {
                    t["comparison_id"]: set(t["arms"])
                    for t in published
                    if t["status"] == "analyzed"
                }
                detail.append(
                    {
                        "case": case,
                        "allocation_and_balance": (
                            actual == expected
                            and balance == Decimal(row["unallocated_budget_usd"])
                            and sum(expected.values())
                            + F(row["unallocated_budget_usd"])
                            == q.budget_usd
                        ),
                        "reference_feasible": expected in feasible,
                        "independent_numeric_verification": math.status,
                        "release_with_no_model_interpretation": list(release.reviews),
                        "unmatched_metrics": [name for _, name in misses[prior:]],
                        "metric_coverage": Counter(map(pair, rows))
                        == Counter(metrics.keys()),
                        "missing_report_references": sorted(selected_reports - cited),
                        "unknown_record_references": sorted(cited - b.ids),
                        "comparison_ids_and_arms_match": archives == submitted,
                        "comparison_analysis_count": len(submitted),
                        "proposed_comparisons": sum(
                            t["status"] == "proposed" for t in published
                        ),
                        "creative_rows": len(read("creative_recommendations")),
                    }
                )
    if frozen:
        raise ValueError("missing worked cases")
    return stats, misses


def replay():
    """Re-adjudicate only the preserved responses. Stop at any absent model stage."""
    from audit.phase5e import CONFIRMATION_VERSION, VERSION, wave
    from campaign.ai.assessment import decision_coverage
    from campaign.ai.contracts import CompactAssessment, ScopedInterpretation
    from campaign.ai.output import calculation
    from campaign.ai.semantic import Invalid, reconcile, validate_term
    from campaign.ai.tools import Evidence

    result = []
    files = [
        path
        for version in (VERSION, CONFIRMATION_VERSION)
        for path in sorted((wave.STATE / version).glob("*.result.json"))
    ]
    with Store(sample=True) as store:
        for file in files:
            old = json.loads(file.read_text())
            e = Evidence(store.bundle(old["case"]))
            trace = {v["stage"]: v for v in old["trace"] if "stage" in v}
            saved = trace.get("interpret", {}).get("output")
            if saved is None:
                continue
            parsed = ScopedInterpretation.model_validate(saved)
            errors = []
            for i, term in enumerate(parsed.terms, 1):
                try:
                    validate_term(e, term)
                except Invalid as exc:
                    errors.append([i, str(exc)])
            e.required()
            lookups, dispositions = e.decision_queries(
                parsed.requests, include_visual=False
            )
            for lookup in lookups:
                e.fetch(lookup)
            item = {
                "checkpoint": file.parent.name,
                "case": old["case"],
                "citation_errors": errors,
                "interpretation": "invalid" if errors else "valid",
                "requests": dict(Counter(status for _, _, status in dispositions)),
                "new_actions": dispositions if lookups else [],
                "missing_required_snapshot_evidence": e.missing(),
                "assessment": "absent",
                "recommendation": "absent",
            }
            if "assess0" in trace:
                assessment = CompactAssessment.model_validate(
                    trace["assess0"]["output"]
                )
                item["assessment"] = {
                    "contract": "archived compact schema valid",
                    "observed_gap_claims": assessment.unresolved,
                    "current_coverage": decision_coverage(e),
                }
            if not errors:
                spec = reconcile(e, parsed, [], decision_policy=True)
                plan = solve(compile_problem(e.b, spec))
                checked = verify.plan(e.b, spec, plan)
                calc = calculation(e.b, spec, plan)
                item.update(
                    allocation=calc["allocations"],
                    balance=calc["unallocated"],
                    verification=checked.model_dump(),
                    timing_conditions=spec.constraints.timing_conditions,
                )
            result.append(item)
    return result


def recommendation_fact_audit():
    """Compare published prose with the guard and exercise source-only rendering."""
    from campaign.ai.claims import prose
    from campaign.ai.contracts import Advice, Claim
    from campaign.ai.facts import catalog, resolve
    from campaign.ai.output import calculation
    from campaign.ai.tools import Evidence, Invalid

    frozen = {}
    with Store(sample=True) as db:
        for key in db.requests:
            b = db.bundle(key)
            evidence = Evidence(b)
            evidence.required()
            spec = interpret(b)
            plan = solve(compile_problem(b, spec))
            facts = catalog(evidence, spec, plan, calculation(b, spec, plan))
            sources = sorted({source for f in facts.values() for source in f.sources})
            filler = Claim(text="Use the cited case evidence.", sources=[key])
            advice = Advice(
                funded=[],
                rationale=filler,
                alternatives=filler,
                change_condition=filler,
                creative=[],
                comparisons=[],
                proposed=None,
                limitations=[],
            )
            canonical = " ".join(f.text for f in facts.values())
            for text in (canonical, "\n".join(f"[[{key}]]" for key in facts)):
                advice.rationale = Claim(text=text, sources=sources)
                _, rendered, edits = resolve(evidence, advice, facts)
                if len(edits) != len(facts) or rendered.rationale.text != canonical:
                    raise ValueError(f"recommendation representation failed for {key}")
            frozen[key] = (len(facts), {o.ad.cta for o in b.observations if o.ad.cta})
        path = db.root / "sample_output.csv"

    details = []
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key, text = row["case_id"], row["rationale"]
            count, ctas = frozen.pop(key)
            sources = [r["source_id"] for r in json.loads(row["evidence_refs_json"])]
            reason = ""
            try:
                prose(text, identifiers=sources)
            except Invalid as exc:
                reason = str(exc)
            details.append(
                {
                    "case": key,
                    "verified_representations": count,
                    "raw_prose_guard": reason or "pass",
                    "currency": "$" in text,
                    "percentage": "%" in text,
                    "reporting_date": bool(
                        re.search(
                            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}\b",
                            text,
                            re.IGNORECASE,
                        )
                    ),
                    "archived_cta_text": sorted(
                        cta
                        for cta in ctas
                        if re.search(
                            rf"(?<!\w){re.escape(cta)}(?!\w)", text, re.IGNORECASE
                        )
                    ),
                }
            )
    if frozen:
        raise ValueError("missing worked cases")
    return {
        "cases": len(details),
        "verified_representations": sum(d["verified_representations"] for d in details),
        "raw_prose_guard": dict(Counter(d["raw_prose_guard"] for d in details)),
        "currency_rows": sum(d["currency"] for d in details),
        "percentage_rows": sum(d["percentage"] for d in details),
        "reporting_date_rows": sum(d["reporting_date"] for d in details),
        "archived_cta_text_rows": sum(bool(d["archived_cta_text"]) for d in details),
        "details": details,
    }


def reconstruct_confirmation():
    """Rebuild a sample CSV from the stored calls, with no provider client."""
    from audit import phase5e as pilot
    from campaign.ai.agent import Agent
    from campaign.ai.contracts import Advice, DecisionAssessment
    from campaign.ai.provider import Routing, fingerprint

    state = pilot.wave.STATE
    version = pilot.CONTINUATION_VERSION
    anchor = json.loads(pilot.CONTINUATION_ANCHOR.read_text())
    ((case, _),) = pilot.CONFIRMATION_CASES
    replies, _, _, dispatched = pilot.read_state(
        state,
        anchor,
        version=version,
        cases=((case, True),),
        archived_through=f"{version}.{case}.recommend",
    )
    directory = state / version
    started = json.loads((directory / (case + ".started.json")).read_text())
    terminal = json.loads((directory / (case + ".result.json")).read_text())
    if (
        dispatched != {case}
        or started["signature"] != terminal["signature"]
        or terminal["case"] != started["case"]
        or terminal["case"] != case
        or terminal["status"] != "REVIEW"
        or terminal["halted"]
        or terminal["reasons"] != ["allocation belongs to solver"]
        or [event["stage"] for event in terminal["provider_events"]]
        != ["assess0", "recommend"]
    ):
        raise ValueError("unexpected confirmation lineage")
    trace = {step["stage"]: step for step in terminal["trace"] if "stage" in step}
    answers = {}
    uri = (state / "usage.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for event, schema in zip(
            terminal["provider_events"], (DecisionAssessment, Advice), strict=True
        ):
            stage = event["stage"]
            stream = f"{version}.{case}.{stage}"
            saved = db.execute(
                "select hash,result from responses where run=? and stream=?",
                (pilot.wave.RUN, stream),
            ).fetchone()
            if (
                event["stream"] != stream
                or event["status"] != "completed"
                or not saved
                or saved[0] != event["request"]
            ):
                raise ValueError("saved response does not match the dispatch")
            value = schema.model_validate_json(saved[1])
            if value.model_dump(mode="json") != trace[stage]["output"]:
                raise ValueError("saved response does not match the terminal trace")
            answers[stage] = value

    with Store(sample=True) as store:
        bundle = store.bundle(case)
        if fingerprint(bundle.stable()) != anchor["inputs"][case]:
            raise ValueError("confirmation source data changed")
        saved = pilot.saved_confirmation(state, bundle, replies)

        class Archived:
            def ask(
                self, stream, stage, settings, instruction, payload, schema, images
            ):
                if stage == "interpret":
                    return saved
                if fingerprint(payload) != trace[stage]["input_hash"]:
                    raise ValueError("replay inputs differ from the saved request")
                return answers[stage]

        cfg = pilot.settings("interpret", confirmation=True)
        route = Routing(
            routine=cfg,
            complex=cfg,
            rounds=1,
            repairs=0,
            max_escalations=0,
            max_visual=0,
        )
        result = Agent(Archived(), store, route, decision_policy=True).decide(bundle)
        if result.status != "PASS":
            raise ValueError(
                "offline reconstruction failed: " + ", ".join(result.reasons)
            )
        return pilot.checked_csv(bundle, result)


def replay_group_a():
    """Replay only the settled recommendation requests through the regular Agent."""
    from campaign.ai.provider import VERSION, fingerprint, request_data
    from campaign.batch import POLICY, STATE, Boundary, Case, group_a_carry, plan_case

    directory = STATE / "phase6" / "benchmark-A-recommendations"
    manifest = json.loads((directory / "manifest.json").read_text())
    prefix = "phase6-benchmark.A-recommendations."
    decisions = []
    with ExitStack() as stack:
        lock = stack.enter_context((STATE / "lock").open("r"))
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_SH)
        uri = (STATE / "usage.sqlite").resolve().as_uri() + "?mode=ro"
        db = stack.enter_context(closing(sqlite3.connect(uri, uri=True)))
        stores = {
            sample: stack.enter_context(Store(sample=sample))
            for sample in (False, True)
        }
        cases, carry = group_a_carry(STATE, stores)
        if (
            manifest["prefix"] != prefix
            or [Case(**c) for c in manifest["cases"]] != cases
        ):
            raise ValueError("Group A continuation inputs differ from its manifest")
        for case in cases:
            saved = json.loads((directory / f"{case.key}.r0.json").read_text())
            traces = [
                t for t in saved["decision"]["trace"] if t.get("stage") == "recommend"
            ]
            if (
                saved["input_hash"] != case.input_hash
                or saved["fatal"]
                or len(traces) != 1
            ):
                raise ValueError("saved recommendation identity changed")
            (step,) = traces
            (event,) = saved["events"]

            class Archive:
                def ask(
                    self,
                    stream,
                    stage,
                    cfg,
                    prompt,
                    payload,
                    schema,
                    images,
                    event=event,
                    step=step,
                ):
                    args, _ = request_data(cfg, prompt, payload, schema, images)
                    if (
                        stage != "recommend"
                        or event["stage"] != stage
                        or event["status"] != "completed"
                        or stream + "." + stage != event["stream"]
                        or fingerprint(payload) != step["input_hash"]
                        or fingerprint([VERSION, cfg.stable(), args])
                        != event["request"]
                    ):
                        raise ValueError("replay differs from the settled dispatch")
                    archived = db.execute(
                        "select hash,result from responses where run=? and stream=?",
                        (POLICY.run, event["stream"]),
                    ).fetchone()
                    if not archived or archived[0] != event["request"]:
                        raise ValueError("saved recommendation missing from the ledger")
                    reply = schema.model_validate_json(archived[1])
                    if reply.model_dump(mode="json") != step["output"]:
                        raise ValueError("recommendation differs from its saved trace")
                    return reply

            boundary = Boundary(Archive(), case, prefix, carry=carry[case.key])
            decisions.append(
                (case.key, plan_case(case, stores[case.sample], boundary, {}))
            )
    return decisions


def replay_group_b(*, semantic=False, name="B"):
    """Replay exactly the available Group B responses and stop at an absent stage."""
    import fcntl

    from campaign.batch import STATE, group_b_continuation, group_b_history

    with ExitStack() as stack:
        lock = stack.enter_context((STATE / "lock").open("r"))
        fcntl.flock(lock, fcntl.LOCK_SH)
        stores = {
            sample: stack.enter_context(Store(sample=sample))
            for sample in (False, True)
        }
        if semantic:
            _, _, _, preserved = group_b_continuation(STATE, stores)
            return list(preserved.items())
        return [
            (case.key, decision)
            for case, decision, _, _ in group_b_history(STATE, stores, name)
        ]


def replay_production(*, recover=False):
    """Run the original production requests with a read-only archived transport."""
    import fcntl

    from campaign.batch import STATE, Policy, Stop, group_b_history

    state = STATE.parent / "production-500"
    uri = (state / "usage.sqlite").resolve().as_uri() + "?mode=ro"
    with (STATE / "lock").open("r") as lock, Store() as store:
        fcntl.flock(lock, fcntl.LOCK_SH)
        with closing(sqlite3.connect(uri, uri=True)) as db:
            row = db.execute(
                "select policy from runs where run = ?", ("production-500",)
            ).fetchone()
        if row is None:
            raise Stop("production ledger is missing")
        policy = Policy.model_validate_json(row[0])
        return group_b_history(
            state, {False: store}, production_policy=policy, recover=recover
        )


def semantic_coverage():
    """Count exposed request structures and summarize benchmark receipts."""
    from campaign.ai.agent import PARSE_DECISION, PARSE_DELTA
    from campaign.ai.contracts import ScopedInterpretation, SemanticDelta
    from campaign.ai.obligations import checklist, output_limit
    from campaign.ai.provider import encode
    from campaign.ai.semantic import signals
    from campaign.batch import ROOT, STATE

    inventory = json.loads((ROOT / "research" / "request_inventory.json").read_text())
    families = {r["case_id"]: r["primary_task"] for r in inventory}
    totals = Counter()
    groups = {}
    with Store() as store:
        if set(store.requests) != set(families):
            raise ValueError("request inventory does not match the scored dataset")
        for key in store.requests:
            b = store.bundle(key)
            tasks = checklist(b)
            rules = interpret(b).constraints
            eligible = [o for o in b.observations if o.scope.eligible]
            categories = {
                "requests": True,
                "five_or_more_deliverables": len(tasks) >= 5,
                "above_old_interpretation_cap": output_limit(b, tasks) > 1800,
                "completed_comparison": "completed_arms" in tasks,
                "requested_visual_inspection": "creative_inspection" in tasks,
                "other_visual_signal": "visual" in signals(b)
                and "creative_inspection" not in tasks,
                "financial_override_or_cap": bool(
                    rules.economics or rules.shared or rules.quotes
                ),
                "overlapping_production_rules": (
                    sum(
                        map(
                            bool,
                            (
                                rules.minimum_count,
                                rules.shared,
                                rules.fixed,
                                rules.quotes,
                                rules.restrictions,
                                rules.economics,
                                rules.bounds,
                                "production_restriction" in tasks,
                            ),
                        )
                    )
                    >= 2
                ),
                "pending_selected_evidence": any(
                    r.status == "pending"
                    for o in eligible
                    for r in (o.primary, o.guardrail)
                ),
                "has_scope_specific_approval": any(
                    o.clearance.selected for o in eligible
                ),
                "explicit_timing_deliverable": "timing" in tasks,
                "structured_approval_gap": any(
                    o.clearance.selected is None for o in eligible
                ),
            }
            count = {name: int(value) for name, value in categories.items()}
            totals.update(count)
            groups.setdefault(families[key], Counter()).update(count)
    benchmark = {}
    for name in ("benchmark-A", "benchmark-A-recommendations", "benchmark-B"):
        path = STATE / "phase6" / name
        benchmark[name] = {}
        for file in sorted(path.glob("*.r0.json")):
            item = json.loads(file.read_text())
            benchmark[name][item["key"]] = {
                "stages": {
                    t["stage"]: t["validation"]
                    for t in item["decision"]["trace"]
                    if "validation" in t
                },
                "reasons": item["decision"]["reasons"],
                "provider_errors": [
                    {
                        "stage": e["stage"],
                        "reason": e.get("incomplete_reason", e["status"]),
                        "output": e.get("usage", {}).get("output"),
                    }
                    for e in item["events"]
                    if e["status"] == "incomplete"
                ],
            }
    return {
        "scored": totals,
        "by_family": groups,
        "wire_bytes": {
            "previous_schema": len(
                encode(ScopedInterpretation.model_json_schema()).encode()
            ),
            "compact_schema": len(encode(SemanticDelta.model_json_schema()).encode()),
            "previous_instructions": len(PARSE_DECISION.encode()),
            "compact_instructions": len(PARSE_DELTA.encode()),
        },
        "benchmark": benchmark,
    }


def production_forecast():
    """Family-weighted spend and serial latency scenarios, using observed calls."""
    from statistics import mean

    from campaign.ai.obligations import checklist, output_limit
    from campaign.ai.provider import SOL, estimate
    from campaign.ai.semantic import signals
    from campaign.batch import ROOT, STATE

    measurements = {s: [] for s in ("interpret", "assess0", "recommend")}
    phase = STATE / "phase6"
    for name in ("benchmark-A", "benchmark-A-recommendations", "benchmark-B"):
        for path in (phase / name).glob("*.r0.json"):
            for event in json.loads(path.read_text())["events"]:
                if event.get("model") == SOL and event.get("cost") is not None:
                    measurements[event["stage"]].append(event)
    means = {
        stage: {
            "calls": len(events),
            "usd": mean(float(F(e["cost"])) for e in events),
            "seconds": mean(e["latency_ms"] for e in events) / 1000,
            "input_usd": mean(
                float(F(e["cost"])) - float(estimate(SOL, 0, e["usage"]["output"]))
                for e in events
            ),
        }
        for stage, events in measurements.items()
    }
    families = {
        item["case_id"]: item["primary_task"]
        for item in json.loads(
            (ROOT / "research" / "request_inventory.json").read_text()
        )
    }
    scenarios = {}
    with Store() as store:
        for label, compression, assess, upper, rework, vision_sec in (
            ("efficient", 0.65, 0.40, False, 0.10, 20),
            ("conservative", 0.95, 0.85, True, 0.20, 45),
        ):
            spend, seconds = Counter(), Counter()
            for key in store.requests:
                b = store.bundle(key)
                obligations = checklist(b)
                cap = output_limit(b, obligations)
                visual = (
                    ("visual" in signals(b))
                    if upper
                    else ("creative_inspection" in obligations)
                )
                complex_case = cap > 1800
                scale = 1.2 if upper and (complex_case or visual) else 1
                assessment_rate = (
                    max(assess, 0.75) if complex_case or visual else assess
                )
                family = families[key]
                spend[family] += (1 + rework) * (
                    means["interpret"]["input_usd"]
                    + float(estimate(SOL, 0, round(cap * compression)))
                    + means["recommend"]["usd"] * scale
                    + means["assess0"]["usd"] * assessment_rate
                    + (
                        float(
                            estimate(
                                SOL,
                                10500 if upper else 6300,
                                840 if upper else 495,
                                write=True,
                            )
                        )
                        if visual
                        else 0
                    )
                )
                seconds[family] += (1 + rework) * (
                    means["interpret"]["seconds"]
                    + means["recommend"]["seconds"] * scale
                    + means["assess0"]["seconds"] * assessment_rate
                    + (vision_sec if visual else 0)
                )
            scenarios[label] = {
                "usd": sum(spend.values()),
                "serial_hours": sum(seconds.values()) / 3600,
                "family_usd": spend,
            }
    forecast = {"observed_stage_means": means, "scenarios": scenarios}
    fresh = stage_path = STATE / "phase6" / "benchmark-fresh15"
    if (fresh / "usage.json").is_file():
        used = json.loads((fresh / "usage.json").read_text())["by_stage"]
        seconds, calls = Counter(), Counter()
        for path in stage_path.glob("case*.r0.json"):
            for event in json.loads(path.read_text())["events"]:
                seconds[event["stage"]] += event["latency_ms"] / 1000
                calls[event["stage"]] += 1
        calibrated = {}
        with Store() as store:
            cohort = [
                (
                    families[key],
                    output_limit(b, checklist(b)) > 1800,
                    "visual" in signals(b),
                )
                for key in store.requests
                if (b := store.bundle(key))
            ]
        for label, a, i, r in (
            ("optimistic", 0.4, 0.05, 0.20),
            ("expected", 0.65, 0.15, 0.65),
            ("conservative", 0.9, 0.30, 1.20),
        ):
            money = Counter()
            duration = 0
            for family, complex_case, visual in cohort:
                quantities = {
                    "interpret": (1 + i) * (1.2 if complex_case else 1),
                    "assess0": max(a, 0.8 if complex_case or visual else a),
                    "recommend": (1 + r) * (1.15 if complex_case else 1),
                    "vision0": (1.25 if label == "conservative" else 1) * visual,
                }
                for name, count in quantities.items():
                    money[family] += count * used[name]["usd"] / used[name]["calls"]
                    duration += count * seconds[name] / calls[name]
            calibrated[label] = {
                "usd": sum(money.values()),
                "serial_hours": duration / 3600,
                "family_usd": money,
            }
        forecast["fresh_scenarios"] = calibrated
    return forecast


def evaluate_batch(directory):
    """Read finished artifacts and source evidence before comparing worked answers."""
    from campaign.ai.output import HEADER, calculation
    from campaign.constraints import RequestSpec

    manifest = json.loads((directory / "manifest.json").read_text())
    run = json.loads((directory / "usage.json").read_text())
    generated = run.get("release_status") == "generated"
    with (directory / ("output.csv" if generated else "verified_rows.csv")).open(
        newline=""
    ) as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != HEADER:
            raise ValueError("wrong batch CSV header")
        output = {}
        for row in reader:
            if row["case_id"] in output:
                raise ValueError("duplicate batch CSV row")
            output[row["case_id"]] = row
    checks = {}
    with Store(sample=True) as examples, Store() as scored:
        for case in manifest["cases"]:
            key = case["key"]
            row = output.get(key)
            if row is None:
                checks[key] = {"release": "no candidate row"}
                continue
            b = (examples if case["sample"] else scored).bundle(key)
            revision = directory / f"{key}.r1.json"
            path = revision if revision.is_file() else directory / f"{key}.r0.json"
            saved = json.loads(path.read_text())["decision"]
            if saved["row"] != row or (not generated and saved["status"] != "PASS"):
                raise ValueError("released row differs from its verified checkpoint")
            spec = RequestSpec.model_validate(
                next(
                    t["spec"]
                    for t in reversed(saved["trace"])
                    if t.get("stage") == "reconciliation"
                )
            )
            plan = solve(compile_problem(b, spec))
            expected = calculation(b, spec, plan)
            verdict = verify.plan(b, spec, plan)
            ids = {x["source_id"] for x in json.loads(row["evidence_refs_json"])}
            checked = {
                "allocation": json.loads(row["allocations_json"])
                == expected["allocations"],
                "budget": Decimal(row["unallocated_budget_usd"])
                == Decimal(str(expected["unallocated"])),
                "metrics": json.loads(row["decision_metrics_json"])
                == expected["metrics"],
                "source_integrity": verify.sources(b).status == "PASS"
                and ids <= saved["manifest"].keys(),
                "numeric_verification": verdict.status,
                "evidence_grounding_review": "pending qualitative review",
                "requested_explanation": "pending qualitative review",
                "archived_comparison_coverage": (
                    {
                        c["comparison_id"]
                        for c in json.loads(row["comparisons_json"])
                        if c["status"] == "analyzed"
                    }
                    == {t.comparison_id for t in comparisons(b)}
                ),
            }
            if generated:
                # Re-evaluate from source records, independent of the generator's status.
                failures = list(verdict.failures)
                reviews = list(verdict.reviews)
                if not all(
                    checked[k]
                    for k in (
                        "allocation",
                        "budget",
                        "metrics",
                        "source_integrity",
                        "archived_comparison_coverage",
                    )
                ):
                    failures.extend(k for k, v in checked.items() if v is False)
                sources = {
                    s
                    for t in saved["trace"]
                    if t.get("tool")
                    for s in t.get("sources", [])
                }
                if not {key, b.request.campaign_id} <= sources or not ids <= sources:
                    failures.append("citations outside retrieval trace")
                for o in b.observations:
                    if not (o.scope.eligible or o.experiments):
                        continue
                    required = {o.key, o.scope.scope_id}
                    required.update(
                        r.selected.report_id
                        for r in (o.primary, o.guardrail)
                        if r.selected
                    )
                    if o.clearance.selected:
                        required.add(o.clearance.selected.limit_id)
                    if not required <= ids:
                        failures.append("missing rollout evidence")
                trials = json.loads(row["comparisons_json"])
                for trial in comparisons(b):
                    assessment = verify.comparison(b, spec, trial)
                    failures.extend(assessment.failures)
                    reviews.extend(assessment.reviews)
                    match = next(
                        (
                            t
                            for t in trials
                            if t.get("comparison_id") == trial.comparison_id
                        ),
                        None,
                    )
                    if (
                        not match
                        or match["arms"] != [a.arm_id for a in trial.arms]
                        or trial.comparison_id not in ids
                    ):
                        failures.append("assignment or trial citation")
                    elif not set(trial.variation) <= set(match["varied"]):
                        reviews.append("trial variation wording")
                for trial in trials:
                    if trial["status"] == "proposed":
                        if any(
                            trial.get(k) != v for k, v in expected["future"].items()
                        ):
                            failures.append("test quote reconciliation")
                        if not trial.get("decision_rule") or not trial.get(
                            "held_fixed"
                        ):
                            reviews.append("test design incomplete")
                if expected["future"] and not any(
                    t["status"] == "proposed" for t in trials
                ):
                    reviews.append("priced experiment missing")
                for item in json.loads(row["creative_recommendations_json"]):
                    if item.get("ad_variant_id") and item["ad_variant_id"] not in ids:
                        failures.append("uncited creative")
                    if not item.get("reference"):
                        reviews.append("creative grounding")
                from hashlib import sha256

                from campaign.ai.media import inspected_details
                from campaign.evidence import served

                inspected = 0
                for step in saved["trace"]:
                    if step.get("tool") != "inspected_frames":
                        continue
                    obs = next(
                        o
                        for o in (*b.observations, *b.peers)
                        if o.key == step["delivery"]
                    )
                    for frame in step["result"]:
                        view = frame["view"]
                        time = view["timestamp_us"]
                        span = served(obs)
                        pos = view["position"]
                        raw = scored.media(obs.ad.ad_id)[pos - 1]
                        digest = sha256(raw.read_bytes()).hexdigest()
                        candidates = inspected_details().get(digest, {})
                        if (
                            view["ad"] != obs.ad.ad_id
                            or view["delivery"] != obs.key
                            or digest != view["media_id"]
                            or tuple(view["window"] or ()) != tuple(span or ())
                            or (
                                span
                                and (
                                    time is None
                                    or not span[0] * 1000 <= time < span[1] * 1000
                                )
                            )
                            or not any(
                                key.split("@")[0] == view["rendered"]
                                and item["feature"] == frame["feature"]
                                and all(
                                    item[k] == view[k]
                                    for k in ("timestamp_us", "position", "crop")
                                )
                                for key, item in candidates.items()
                            )
                        ):
                            failures.append("asset, timestamp or crop mismatch")
                        inspected += 1
                checked["local_views"] = inspected
                if saved["status"] == "FAIL":
                    failures.extend(saved["reasons"] or ["agent check failed"])
                if saved["status"] == "REVIEW":
                    reviews.extend(saved["reasons"] or ["agent flagged for review"])
                if any(t.get("stage") == "placement_screen" for t in saved["trace"]):
                    reviews.append("check actual asset against placement conditions")
                checked["verdict"] = (
                    "FAIL" if failures else "REVIEW" if reviews else "PASS"
                )
                checked["reasons"] = list(dict.fromkeys(failures + reviews))
                checked["steps"] = (
                    f"Checked {len(ids)} sources through {b.request.as_of}, {len(expected['metrics'])} metric pairs, {len(trials)} comparisons and {len(expected['allocations'])} allocations. Recomputed {b.request.objective} and {b.request.secondary_metric} against the limit. USD {row['unallocated_budget_usd']} remaining."
                )
            checks[key] = checked
        if set(output) - set(checks):
            raise ValueError("unexpected case in exported CSV")
        if any(c["sample"] for c in manifest["cases"]):
            with (examples.root / "sample_output.csv").open(newline="") as source:
                worked = {r["case_id"]: r for r in csv.DictReader(source)}
            for key in set(output).intersection(worked):
                row, reference = output[key], worked[key]
                actual_metrics = {
                    pair(m): m for m in json.loads(row["decision_metrics_json"])
                }
                reference_metrics = {
                    pair(m): m for m in json.loads(reference["decision_metrics_json"])
                }
                checks[key]["worked_reference"] = {
                    "allocation": {
                        pair(a): a["allocation_usd"]
                        for a in json.loads(row["allocations_json"])
                    }
                    == {
                        pair(a): a["allocation_usd"]
                        for a in json.loads(reference["allocations_json"])
                    },
                    "budget": Decimal(row["unallocated_budget_usd"])
                    == Decimal(reference["unallocated_budget_usd"]),
                    **{
                        f"{metric}_agreement": {
                            "matching": sum(
                                all(
                                    actual_metrics.get(k, {}).get(metric, {}).get(field)
                                    == m[metric][field]
                                    for field in ("name", "unit", "status", "value")
                                )
                                for k, m in reference_metrics.items()
                            ),
                            "reference_rows": len(reference_metrics),
                        }
                        for metric in ("primary", "secondary")
                    },
                }
    return {"batch": run, "independent_checks": checks}


def blocker_sites():
    """Emit static guard sites with their local predicates for source-level audit."""
    root = Path(__file__).resolve().parents[1]
    campaign = root / "campaign"
    files = [
        campaign / n
        for n in ("constraints.py", "verify.py", "ledger.py", "optimize.py")
    ]
    files.extend((campaign / "ai").glob("*.py"))
    files.append(root / "audit" / "phase5e.py")
    for path in sorted(files):
        tree = ast.parse(path.read_text())
        parents = {
            sub: node for node in ast.walk(tree) for sub in ast.iter_child_nodes(node)
        }
        for node in sorted(ast.walk(tree), key=lambda n: getattr(n, "lineno", 0)):
            reason = None
            if isinstance(node, ast.Raise) and node.exc:
                reason = ast.unparse(node.exc)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                receiver = ast.unparse(node.func.value)
                if receiver in {
                    "errors",
                    "failures",
                    "issues",
                    "review",
                    "reviews",
                    "blocked",
                    "reasons",
                } and node.func.attr in {"append", "extend"}:
                    reason = ast.unparse(node)
            if isinstance(node, ast.Return) and node.value:
                expression = ast.unparse(node.value)
                if expression.startswith(("Decision(", "verdict(")):
                    reason = expression
            if reason is None:
                continue
            owner, triggers = "", []
            child = node
            while (parent := parents.get(child)) is not None:
                if isinstance(parent, ast.If):
                    predicate = ast.unparse(parent.test)
                    triggers.append(
                        predicate if child in parent.body else f"else of {predicate}"
                    )
                if isinstance(parent, ast.FunctionDef):
                    owner = parent.name
                    break
                child = parent
            relative = path.relative_to(root)
            if reason.startswith(("Decision(", "verdict(")):
                category, gate = (
                    "INFORMATIONAL",
                    "propagates an upstream verification verdict",
                )
            elif any(
                s in reason
                for s in (
                    "unspecified ceiling",
                    "confirm request, campaign terms and creative suitability",
                )
            ):
                category, gate = "UNSUPPORTED_INTERNAL_RULE", "legacy provisional gate"
            elif path.name in (
                "ledger.py",
                "provider.py",
                "phase5e.py",
            ) or reason.startswith(("review.", "reviews.", "issues.")):
                category, gate = (
                    "MATERIAL_UNRESOLVED",
                    "requires accounting, evidence or semantic resolution",
                )
            elif reason.startswith(("reasons.", "blocked.")):
                category, gate = (
                    "HARD_INVALID",
                    "excludes the affected option when binding",
                )
            else:
                category, gate = (
                    "HARD_INVALID",
                    "rejects the affected artifact or claim",
                )
            yield {
                "site": f"{relative}:{node.lineno}",
                "function": owner,
                "trigger": list(reversed(triggers)),
                "effect": reason,
                "classification": category,
                "treatment": gate,
                "requirement_area": {
                    "claims.py": "Reasoning, Required Output, A/B and creative provisions",
                    "verify.py": "Historical cutoff, eligibility, budget, secondary metric",
                    "constraints.py": "Client terms, scope eligibility and spend limits",
                    "ledger.py": "Participant authorization and token/cost accounting",
                    "provider.py": "Provider integrity and token/cost accounting",
                    "phase5e.py": "Participant authorization and checkpoint integrity",
                    "output.py": "Official CSV and JSON contract",
                }.get(path.name, "Evidence provenance or decision feasibility"),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--decision-audit", action="store_true")
    mode.add_argument("--audit-recommendation-facts", action="store_true")
    mode.add_argument("--replay-group-a", action="store_true")
    mode.add_argument("--replay-group-b", action="store_true")
    mode.add_argument("--replay-fresh15", action="store_true")
    mode.add_argument("--recovered-fresh15-csv", action="store_true")
    mode.add_argument("--semantic-coverage", action="store_true")
    mode.add_argument("--production-forecast", action="store_true")
    mode.add_argument("--recovered-group-b-csv", action="store_true")
    mode.add_argument("--semantic-recovered-csv", action="store_true")
    mode.add_argument("--reconstruct-confirmation", action="store_true")
    mode.add_argument("--evaluate-batch", type=Path)
    mode.add_argument("--replay-production", action="store_true")
    mode.add_argument("--replay-production-csv", action="store_true")
    args = parser.parse_args()
    if args.reconstruct_confirmation:
        print(reconstruct_confirmation(), end="")
    elif args.evaluate_batch is not None:
        print(json.dumps(evaluate_batch(args.evaluate_batch), indent=2))
    elif args.replay_production or args.replay_production_csv:
        import sys

        from campaign.ai.output import serialize

        history = replay_production()
        if args.replay_production_csv:
            serialize(sys.stdout, [d for _, d, _, _ in history if d.status == "PASS"])
        else:
            print(
                json.dumps(
                    {
                        c.key: {"outcome": d.outcome, "reasons": d.reasons}
                        for c, d, _, _ in history
                    },
                    indent=2,
                )
            )
    elif args.audit_recommendation_facts:
        print(json.dumps(recommendation_fact_audit(), indent=2))
    elif args.replay_group_a:
        import sys

        from campaign.ai.output import serialize

        replayed = replay_group_a()
        reviews = {key: d.reasons for key, d in replayed if d.status != "PASS"}
        if reviews:
            raise SystemExit(json.dumps(reviews))
        serialize(sys.stdout, [d for _, d in replayed])
    elif (
        args.replay_group_b
        or args.replay_fresh15
        or args.recovered_fresh15_csv
        or args.recovered_group_b_csv
        or args.semantic_recovered_csv
    ):
        import sys

        from campaign.ai.output import serialize

        replayed = replay_group_b(
            semantic=args.semantic_recovered_csv,
            name="fresh15"
            if args.replay_fresh15 or args.recovered_fresh15_csv
            else "B",
        )
        if (
            args.recovered_group_b_csv
            or args.semantic_recovered_csv
            or args.recovered_fresh15_csv
        ):
            serialize(sys.stdout, [d for _, d in replayed if d.status == "PASS"])
        else:
            print(
                json.dumps(
                    {
                        key: {"outcome": d.outcome, "reasons": d.reasons}
                        for key, d in replayed
                    },
                    indent=2,
                )
            )
    elif args.semantic_coverage:
        print(json.dumps(semantic_coverage(), indent=2, sort_keys=True))
    elif args.production_forecast:
        print(json.dumps(production_forecast(), indent=2, sort_keys=True))
    elif args.decision_audit:
        cases = []
        stats, misses = run(detail=cases)
        print(
            json.dumps(
                {
                    "metrics": stats,
                    "misses": misses,
                    "cases": cases,
                    "replay": replay(),
                    "blocker_sites": list(blocker_sites()),
                }
            )
        )
    else:
        print(run())
