"""Read-only pilot replay and optional local visual contact sheets."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw
from pydantic import ValidationError

from campaign import verify
from campaign.ai.agent import Agent
from campaign.ai.claims import check_visual
from campaign.ai.contracts import Inspection, Interpretation
from campaign.ai.provider import Routing, estimate, fingerprint
from campaign.ai.semantic import (
    canonical,
    normalize_term,
    reconcile,
    term_operator,
    validate_interpretation,
    validate_term,
)
from campaign.ai.tools import Evidence, Invalid
from campaign.constraints import compile_problem
from campaign.evidence import Store
from campaign.experiments import comparisons
from campaign.ledger import Stop
from campaign.optimize import solve

from . import pilot


def hashes(paths):
    return {str(p): sha256(p.read_bytes()).hexdigest() for p in paths}


def ledger(run):
    uri = (run / "usage.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("pragma query_only=on")
        if db.execute("pragma integrity_check").fetchall() != [("ok",)]:
            raise ValueError("ledger integrity")
        policy, frozen = db.execute("select policy,stopped from runs").fetchone()
        calls = db.execute("select request,reserved,usage,cost from calls").fetchall()
        cached = dict(db.execute("select stream,result from responses"))
    tokens = Counter()
    for _, _, usage, _ in calls:
        if usage is not None:
            tokens.update(json.loads(usage))
    spent = sum(Fraction(c) for _, _, _, c in calls if c is not None)
    holds = {s: r for s, r, _, c in calls if c is None}

    def usd(value):
        return f"{Decimal(value.numerator) / value.denominator:.8f}"

    cap = Fraction(json.loads(policy)["cap"])
    return {
        "calls": len(calls),
        "settled": len(calls) - len(holds),
        "tokens": dict(tokens),
        "spent_usd": usd(spent),
        "held_usd": {s: usd(Fraction(v)) for s, v in holds.items()},
        "available_usd": usd(cap - spent - sum(map(Fraction, holds.values()))),
        "frozen": bool(frozen),
    }, cached


def validate(operation):
    try:
        return {"status": "PASS"}, operation()
    except ValidationError as exc:
        return {
            "status": "FAIL",
            "reason": exc.errors(include_input=False)[0]["type"],
        }, None
    except (Invalid, ValueError, Stop) as exc:
        return {"status": "REVIEW", "reason": str(exc)}, None


class SavedInterpretation:
    def __init__(self, response):
        self.response = response
        self.missing_stage = None

    def ask(self, case, stage, settings, instruction, data, schema, images=()):
        if stage == "interpret" and schema is Interpretation:
            return self.response.model_copy(deep=True)
        self.missing_stage = stage
        raise Stop("saved response unavailable for " + stage)


def text_result(job, event, cached, bundle, store, paired):
    case, model, stage = job["case"], job["model"], event["stage"]
    name = f"{case}.{model}.{stage}"
    raw = json.loads(cached[name])
    if raw != event["output"]:
        raise ValueError("trace response differs from ledger checkpoint")
    original = event.get("merged_output", raw)
    evidence = Evidence(bundle)
    schema, parsed = validate(lambda: Interpretation.model_validate(original))
    result = {
        "stream": name,
        "original_semantic": event["validation"],
        "parser": schema,
        "evidence": {"status": "NOT_EXECUTED"},
        "reconstruction": {"status": "NOT_EXECUTED"},
        "optimization": {"status": "NOT_EXECUTED"},
        "independent_verification": {"status": "NOT_EXECUTED"},
        "recommendation": {"status": "NOT_EXECUTED"},
    }
    if parsed is None:
        result["semantic"] = {"status": "NOT_EXECUTED"}
        return result
    expected = canonical(bundle.request)
    result["header_differences"] = [
        f
        for f in type(expected).model_fields
        if (
            Decimal(getattr(expected, f)) != Decimal(getattr(parsed.header, f))
            if f in ("budget_usd", "secondary_limit_pct")
            and numeric(getattr(parsed.header, f))
            else getattr(expected, f) != getattr(parsed.header, f)
        )
    ]
    rows = []
    for index, term in enumerate(parsed.terms):
        checked, _ = validate(lambda t=term: validate_term(evidence, t))
        normalized = normalize_term(evidence, term)
        rows.append(
            {
                "index": index,
                "field": term.field,
                "unit": term.unit,
                "operator": term.operator,
                "normalized_unit": normalized.unit or None,
                "normalization": normalized.model_dump(mode="json")
                if normalized != term
                else None,
                "normalized_operator": term_operator(normalized),
                "source": term.source,
                "scope_count": len(term.scope),
                "legacy_blank": not term.unit or not term.operator,
                **checked,
            }
        )
    result["terms"] = rows
    result["required_obligations"] = sorted(set(parsed.required))
    result["request_count"] = len(parsed.requests)
    result["semantic"], _ = validate(lambda: validate_interpretation(evidence, parsed))
    grounding_faults = [
        r["reason"]
        for r in rows
        if r.get("reason")
        in (
            "invalid source reference",
            "invalid source excerpt",
            "unknown scope",
            "unsupported target",
            "uncited activation",
        )
    ]
    result["evidence"] = {
        "status": "REVIEW" if grounding_faults else "PASS",
        "grounding_faults": grounding_faults,
        "scope": "cited terms only",
    }
    result["remaining_blocker"] = result["semantic"].get("reason")
    reply = SavedInterpretation(parsed)
    decision = Agent(
        reply, store, Routing(repairs=0, max_escalations=0), paired=paired
    ).decide(bundle)
    result["workflow_status"] = decision.status
    result["tool_dispatch"] = {
        "status": "PASS"
        if reply.missing_stage
        else "REVIEW"
        if result["semantic"]["status"] == "PASS"
        else "NOT_EXECUTED",
        "retrievals": sum(
            "tool" in entry and entry["tool"] != "context" for entry in decision.trace
        ),
    }
    if reply.missing_stage:
        result["remaining_blocker"] = reply.missing_stage
        result["recommendation"] = {"status": "REQUIRES_NEW_INFERENCE"}
    elif result["semantic"]["status"] == "PASS":
        result["remaining_blocker"] = decision.reasons
    # Independently check an interpretation-only reconstruction. The live
    # workflow requires assessment before compilation and may change the spec.
    if result["semantic"]["status"] == "PASS" and reply.missing_stage:

        def reconstruct():
            evidence.required()
            for query in evidence.plan_queries(parsed.requests):
                evidence.fetch(query)
            return reconcile(evidence, parsed, [])

        result["reconstruction"], spec = validate(reconstruct)
        if spec is not None:
            result["reconstruction"]["mode"] = "interpretation-only diagnostic"
            result["reconstruction"]["unresolved"] = list(spec.constraints.unresolved)
            result["optimization"], plan = validate(
                lambda: solve(compile_problem(bundle, spec))
            )
            if plan is not None:
                plan_check = verify.plan(bundle, spec, plan)
                trial_checks = [
                    verify.comparison(bundle, spec, t) for t in comparisons(bundle)
                ]
                checked = verify.verdict(
                    [
                        reason
                        for check in [plan_check, *trial_checks]
                        for reason in check.failures
                    ],
                    [
                        reason
                        for check in [plan_check, *trial_checks]
                        for reason in check.reviews
                    ],
                )
                result["independent_verification"] = {
                    "status": checked.status,
                    "failures": checked.failures,
                    "reviews": checked.reviews,
                    "trial_checks": len(trial_checks),
                }
    return result


def numeric(value):
    try:
        return Decimal(value).is_finite()
    except ArithmeticError:
        return False


def visual_result(job, stream, cached, bundle, store, sheet):
    saved = json.loads(cached[stream])
    if saved != job["observations"]:
        raise ValueError("visual response differs from ledger checkpoint")
    parsed = Inspection.model_validate(saved)
    views = pilot.check_visual_job(store, bundle, job["visual"])
    provenance, _ = validate(lambda: check_visual(parsed, [v.view for v in views]))
    if sheet:
        sheet.mkdir(parents=True, exist_ok=True)
        canvas = Image.new("RGB", (570 * len(views), 465), "white")
        draw = ImageDraw.Draw(canvas)
        for i, v in enumerate(views):
            with Image.open(BytesIO(v.data)) as im:
                im.thumbnail((562, 427))
                canvas.paste(im, (i * 570, 30))
            draw.text(
                (i * 570 + 5, 8), f"{stream}  {v.view.timestamp_us} us", fill="black"
            )
        canvas.save(sheet / (stream + ".jpg"))
    return {
        "stream": stream,
        "original": job["provenance"],
        "parser": {"status": "PASS"},
        "provenance": provenance,
        "observations": [
            {
                "feature": o.feature,
                "visible_copy": o.visible_copy,
                "offer": o.offer,
                "cta": o.cta,
                "language": o.language,
                "limitations": o.limitations,
                "timestamp_us": o.timestamp_us,
                "window_ms": o.window_ms,
            }
            for o in parsed.observations
        ],
    }


def baseline_sources():
    """Hashes recorded immediately before the Phase 5C edits."""
    return {
        "campaign/ai/agent.py": "87b86538d542a44bc6b2989dcfd6dd182e20d8e31bd0c613c9ba2b2427548f2b",
        "campaign/ai/semantic.py": "b427ccc022279d1bb69c200a81c382d89b81b20aa09ea430995b940cf3fa3d41",
        "campaign/ai/contracts.py": "2070a8525878068d99981cf9918a3c754c1b9544fa6cd562b97dd5a1e872b9f9",
        "campaign/ai/provider.py": "874714f8544b6138c8fbef874aee2b28385ac927038e86d443e194dd94824ad3",
        "audit/pilot.py": "b0856c761115ed1fc1f8e30e9fe0a9f05120f1de77425eeb9f092e5ba0836433",
    }


def replay(run, sheet=None):
    manifest = json.loads(pilot.MANIFEST.read_text())
    original = json.loads((run / "recovery.json").read_text())
    attempts = json.loads((run / "recovery-attempts.json").read_text())
    if original["attempts"] != attempts:
        raise ValueError("inconsistent pilot traces")
    usage, cached = ledger(run)
    text, visual = [], []
    with Store() as real, Store(sample=True) as sample:
        for job in original["jobs"]:
            b, store = pilot.bundle_for(job["case"], manifest, real, sample)
            if "metrics" in job:
                for event in job["trace"]:
                    if event.get("stage", "").startswith("interpret"):
                        text.append(
                            text_result(
                                job,
                                event,
                                cached,
                                b,
                                store,
                                job["case"] in manifest["paired"],
                            )
                        )
            else:
                stream = f"{job['case']}.spot{len(visual)}"
                visual.append(visual_result(job, stream, cached, b, store, sheet))
    if set(cached) != {x["stream"] for x in text + visual}:
        raise ValueError("incomplete response coverage")
    code = [
        *sorted(Path("campaign").rglob("*.py")),
        Path("audit/pilot.py"),
        Path("audit/counterfactuals.py"),
        Path(__file__).resolve().relative_to(pilot.ROOT),
    ]
    return {
        "text": text,
        "visual": visual,
        "ledger": usage,
        "jobs": len(original["jobs"]),
        "baseline": {
            "original_rows": sum(x.get("row") is not None for x in original["jobs"]),
            "original_text_verdicts": dict(
                Counter(
                    x["metrics"]["verdict"] for x in original["jobs"] if "metrics" in x
                )
            ),
            "original_term_count": sum(
                len(x["terms"]) for x in text if x["stream"].endswith(".interpret")
            ),
            "original_missing_units": sum(
                not t["unit"]
                for x in text
                if x["stream"].endswith(".interpret")
                for t in x["terms"]
            ),
            "original_missing_both": sum(
                not t["unit"] and not t["operator"]
                for x in text
                if x["stream"].endswith(".interpret")
                for t in x["terms"]
            ),
        },
        "run_hashes": hashes(sorted(run.iterdir())),
        "revised_hashes": hashes(code),
        "original_source_hashes": baseline_sources(),
        "original_locked_fingerprint": (run / "fingerprint").read_text().strip(),
        "response_trace_hash": fingerprint(attempts),
    }


def phase5d_plan():
    """Plan only. Token assumptions are independent of the incomplete 5B workflow."""
    batches = [
        ("first", "case_293", pilot.SOL, 3),
        ("first", "case_38", pilot.TERRA, 3),
        ("second", "case_219", pilot.TERRA, 3),
        ("second", "case_219", pilot.SOL, 3),
        ("second", "case_107", pilot.SOL, 3),
        ("second", "case_36", pilot.SOL, 3),
    ]
    stages = [
        (batch, case, model, count, 12000, 2000, 30000, 2800)
        for batch, case, model, count in batches
    ]
    stages.extend(
        [
            ("second", "case_126 visual", pilot.SOL, 1, 10500, 700, 18000, 1400),
            ("second", "case_71 visual", pilot.SOL, 1, 10500, 700, 18000, 1400),
            ("first", "one repair or retry", pilot.SOL, 1, 12000, 2000, 30000, 2800),
        ]
    )
    with Store() as store:
        for _, case, _, _ in batches:
            store.bundle(case)
        for case in ("case_126", "case_71"):
            store.bundle(case)
    summary = {}
    for name, case, model, n, input_est, output_est, input_cap, output_cap in stages:
        batch = summary.setdefault(
            name,
            {
                "calls": 0,
                "expected_input_tokens": 0,
                "expected_output_tokens": 0,
                "maximum_output_tokens": 0,
                "expected_usd": Fraction(0),
                "maximum_usd": Fraction(0),
                "jobs": [],
            },
        )
        batch["calls"] += n
        batch["expected_input_tokens"] += n * input_est
        batch["expected_output_tokens"] += n * output_est
        batch["maximum_output_tokens"] += n * output_cap
        batch["expected_usd"] += n * estimate(model, input_est, output_est, write=True)
        batch["maximum_usd"] += n * estimate(model, input_cap, output_cap, write=True)
        batch["jobs"].append(
            {
                "case": case,
                "model": model,
                "calls": n,
                "input_cap": input_cap,
                "output_cap": output_cap,
            }
        )
    worst = sum(row["maximum_usd"] for row in summary.values())
    if worst > 2:
        raise ValueError("dry plan exceeds $2 ceiling")
    for row in summary.values():
        for field in ("expected_usd", "maximum_usd"):
            row[field] = float(row[field])
    return {
        "run_id": "phase5d01",
        "authorized_usd": 0,
        "maximum_usd": float(worst),
        "batches": summary,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=Path("../.venv/pilot/phase5b01"))
    ap.add_argument("--sheet-dir", type=Path)
    ap.add_argument("--plan-5d", action="store_true")
    args = ap.parse_args()
    result = phase5d_plan() if args.plan_5d else replay(args.run, args.sheet_dir)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
