"""Phase 5B entry point. Running without explicit authorization is a local dry run."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

from campaign.ai.agent import VISION, Agent
from campaign.ai.claims import check_visual, source_check
from campaign.ai.contracts import Inspection, Review
from campaign.ai.media import digest, prepare
from campaign.ai.provider import (
    ASTRA,
    PRICES,
    SOL,
    TERRA,
    VERSION,
    Provider,
    ProviderFailure,
    Routing,
    Settings,
    encode,
    fingerprint,
)
from campaign.ai.semantic import validate_term
from campaign.ai.tools import Evidence, Invalid
from campaign.constraints import interpret
from campaign.evidence import Store
from campaign.ledger import Ledger, Policy, Stop

from .benchmark import (
    CAP,
    LIMIT,
    MANIFEST,
    OUTPUT,
    ROOT,
    VISUAL_LIMIT,
    VISUAL_OUTPUT,
    estimate_run,
)
from .counterfactuals import build, oracle


class LimitedProvider(Provider):
    """Only the first solo job may take one repair and supplementary round.
    An extra retry is available on its first parse only. No hidden per-call retries."""

    def __init__(self, ledger, solo, **kw):
        super().__init__(ledger, **kw)
        self.solo = solo
        self.repair_stream = None

    def ask(self, case, stage, settings, instruction, payload, schema, images=()):
        if "_fix" in stage:
            if case != self.solo or self.repair_stream not in (None, stage):
                raise ProviderFailure("repair quota")
            self.repair_stream = stage
        if stage == "assess1" and case != self.solo:
            raise ProviderFailure("supplement quota")
        retries = int(case == self.solo and stage == "interpret")
        return super().ask(
            case,
            stage,
            settings.model_copy(update={"retries": retries}),
            instruction,
            payload,
            schema,
            images,
        )


def configuration():
    if not all(shutil.which(k) for k in ("ffmpeg", "ffprobe")):
        raise Stop("media tools unavailable")
    return {
        "sdk": version("openai"),
        "pillow": version("Pillow"),
        "prompt": VERSION,
        "models": [p.model for p in PRICES],
        "ledger_default": False,
        "account_access": "unchecked",
        "network_default": False,
    }


def check_manifest(m):
    config = configuration()
    if m["version"] != VERSION or m["authorized_usd"] != 0 or m["network_enabled"]:
        raise Stop("manifest configuration")
    if len(set(m["paired"])) != 6 or len(set(m["solo"])) != 2 or len(m["visual"]) != 8:
        raise Stop("unexpected schedule")
    if (
        set(m["paired"]) & set(m["solo"])
        or m["priority"]["agent_cases"] != m["paired"] + m["solo"]
    ):
        raise Stop("overlapping schedule")
    if set(m["astra_candidates"]) - set(m["paired"]):
        raise Stop("adjudication scope")
    if estimate_run(m)["maximum_reserved_usd"] > CAP:
        raise Stop("schedule exceeds ceiling")
    return config


def bundle_for(k, m, real, sample):
    if k in m["synthetic"]:
        return build(k.removeprefix("mock-")), None
    store = sample if k in m["sample"] else real
    if k not in m["sample"] + m["scored"]:
        raise Stop("outside benchmark")
    b = store.bundle(k)
    if fingerprint(b.stable()) != m["fingerprints"][k]:
        raise Stop("changed dataset")
    return b, store


def check_visual_job(store, b, job):
    o = next(o for o in b.observations + b.peers if o.key == job["delivery"])
    path = store.media(o.ad.ad_id)[job["position"] - 1]
    views = prepare(path, o, job["position"], job["crop"])
    if any(
        v.view.media_id != job["sha256"]
        or v.view.model_dump(mode="json")["window"] != job["window"]
        for v in views
    ):
        raise Stop("view changed")
    return views


def comparison_metrics(decision, b):
    events = decision.trace
    modeled = [x for x in events if "validation" in x]
    rejected = [x["validation"] for x in modeled if x["validation"] != "accepted"]
    terms = [
        x.get("merged_output", x["output"])["terms"]
        for x in modeled
        if x["stage"].startswith("interpret")
        and x.get("output")
        and x["validation"] == "accepted"
    ]
    adjudicate = any(
        "conflict" in r or "attribution" in r or "assignment" in r for r in rejected
    )
    trials = decision.calculated.get("trials", []) if decision.calculated else []
    c = interpret(b).constraints
    explicit = {
        name
        for name, value in [
            ("minimum_count", c.minimum_count),
            ("shared", c.shared),
            ("fixed", c.fixed),
            ("uncertainty", c.bounds),
            ("contribution", c.economics),
            ("overlap", c.quotes),
        ]
        if value
    }
    fields = {t["field"] for t in terms[-1]} if terms else set()
    accepted = next(
        (
            x.get("merged_output", x.get("output"))
            for x in reversed(modeled)
            if x["stage"].startswith("interpret") and x["validation"] == "accepted"
        ),
        None,
    )
    required_ids = {
        r.selected.report_id
        for o in b.observations
        if o.scope.eligible
        for r in (o.primary, o.guardrail)
        if r.selected
    }
    return {
        "typed_header_verified": bool(accepted),
        "explicit_clause_hits": len(explicit & fields),
        "explicit_clause_count": len(explicit),
        "missing_reports": sorted(required_ids - decision.manifest.keys()),
        "numeric_claim_flags": sum("numerical" in x for x in rejected),
        "verdict": decision.status,
        "reasons": decision.reasons,
        "invalid_claim_signals": rejected,
        "validated_excerpts": len(terms[-1]) if terms else None,
        "material_interpretation": terms[-1] if terms else None,
        "evidence_count": len(decision.manifest),
        "evidence_ids": sorted(decision.manifest),
        "verifier": [
            x["checks"] for x in events if x.get("stage") == "independent_verification"
        ],
        "trial_checks": len(trials),
        "adjudicate": adjudicate,
        "funded": decision.calculated["funded"] if decision.calculated else None,
        "input_hashes": {x["stage"]: x["input_hash"] for x in modeled},
        "financial_terms": [
            t
            for t in terms[-1]
            if t["field"] in ("incentive", "shared", "refund", "contribution")
        ]
        if terms
        else None,
        "comparison_interpretation": next(
            (
                x.get("merged_output", x["output"])["comparisons"]
                for x in reversed(modeled)
                if x["stage"].startswith("recommend")
                and x.get("output")
                and x["validation"] == "accepted"
            ),
            None,
        ),
        "objective_checks": "mechanical only",
        "semantic_accuracy": None,
        "visual_accuracy": None,
    }


def paired_difference(left, right):
    def material(x):
        terms = x["material_interpretation"]
        return (
            None
            if terms is None
            else sorted(
                (
                    t["field"],
                    t["value"],
                    t["operator"],
                    t["disposition"],
                    tuple(sorted(t["scope"])),
                )
                for t in terms
            )
        )

    return (
        material(left) != material(right)
        or left["funded"] != right["funded"]
        or any(x["adjudicate"] for x in (left, right))
    )


def sample_matches(results, sample_path):
    # Evaluation only, after freezing all agent data. No provider calls after this point.
    with sample_path.open(newline="", encoding="utf8") as stream:
        keys = {row["case_id"]: row for row in csv.DictReader(stream)}
    for task in results:
        if task["case"] not in keys:
            continue
        row = keys[task["case"]]
        actual = task.get("row")

        def amounts(v):
            return sorted(
                (
                    r["scope"]["scope_id"],
                    r["ad_variant_id"],
                    Decimal(str(r["allocation_usd"])),
                )
                for r in json.loads(v["allocations_json"])
            )

        task["worked_agreement"] = (
            None
            if not actual
            else amounts(row) == amounts(actual)
            and Decimal(row["unallocated_budget_usd"])
            == Decimal(actual["unallocated_budget_usd"])
        )


def run_jobs(provider, m, checkpoint):
    results = []
    reviews = []
    pairs = {}

    def save():
        paired_checks = {
            key: {
                "matched_stages": [
                    stage
                    for stage, h in pair[0]["input_hashes"].items()
                    if pair[1]["input_hashes"].get(stage) == h
                ],
                "material_difference": paired_difference(*pair),
                "shared_citations": len(
                    set(pair[0]["evidence_ids"]) & set(pair[1]["evidence_ids"])
                ),
            }
            for key, pair in pairs.items()
            if len(pair) == 2
        }
        snapshot = {
            "jobs": results,
            "external_reviews": reviews,
            "attempts": provider.events,
            "paired_checks": paired_checks,
        }
        tmp = checkpoint.with_suffix(".tmp")
        tmp.write_text(encode(snapshot) + "\n")
        tmp.replace(checkpoint)

    with Store() as real, Store(sample=True) as sample:
        for k in m["paired"] + m["solo"]:
            b, store = bundle_for(k, m, real, sample)
            for model in [TERRA, SOL] if k in m["paired"] else [SOL]:
                cfg = Settings(
                    model=model, max_output=OUTPUT, input_limit=LIMIT, retries=0
                )
                first = k == m["solo"][0]
                route = Routing(
                    routine=cfg,
                    complex=cfg,
                    rounds=2 if first else 1,
                    repairs=int(first),
                    max_escalations=0,
                    max_visual=0,
                )
                case = k + "." + model
                agent = Agent(
                    provider, store, route, run_case=case, paired=k in m["paired"]
                )
                d = agent.decide(b)
                metrics = comparison_metrics(d, b)
                if k in m["synthetic"]:
                    metrics["counterfactual_property"] = oracle(
                        k.removeprefix("mock-"), d
                    )
                results.append(
                    {
                        "case": k,
                        "model": model,
                        "metrics": metrics,
                        "row": d.row,
                        "manifest": d.manifest,
                        "trace": d.trace,
                    }
                )
                pairs.setdefault(k, []).append(metrics)
                save()
                if any(
                    reason in d.reasons
                    for reason in (
                        "authentication",
                        "permission",
                        "model_unavailable",
                        "credential unavailable",
                        "insufficient authorized budget",
                        "run frozen for accounting review",
                        "price mismatch",
                        "attempt already exists",
                        "checkpoint input changed",
                        "usage_missing",
                        "unexpected_cache_tier",
                        "invalid_usage",
                        "recorded overrun and froze run",
                    )
                ):
                    raise Stop("pilot stopped for dispatch review")
        for i, job in enumerate(m["visual"]):
            k = job["case"]
            b, store = bundle_for(k, m, real, sample)
            views = check_visual_job(store, b, job)
            setting = Settings(
                model=SOL, input_limit=VISUAL_LIMIT, max_output=VISUAL_OUTPUT, retries=0
            )
            try:
                reply = provider.ask(
                    k,
                    "spot" + str(i),
                    setting,
                    VISION,
                    {"views": [v.view.model_dump(mode="json") for v in views]},
                    Inspection,
                    [v.data for v in views],
                )
                check_visual(reply, [v.view for v in views])
                entry = {
                    "observations": reply.model_dump(),
                    "provenance": "checked",
                    "human_truth": None,
                }
            except (ProviderFailure, Invalid) as exc:
                if str(exc) in (
                    "authentication",
                    "permission",
                    "model_unavailable",
                    "usage_missing",
                    "unexpected_cache_tier",
                ):
                    raise Stop("provider review required") from None
                entry = {"error": str(exc)}
            results.append(dict(case=k, model=SOL, visual=job, **entry))
            save()
        for k in m["astra_candidates"]:
            left, right = pairs[k]
            if not paired_difference(left, right):
                continue
            b, _ = bundle_for(k, m, real, sample)
            e = Evidence(b)
            e.required()
            try:
                result = provider.ask(
                    k,
                    "adjudicate",
                    Settings(
                        model=ASTRA, retries=0, input_limit=LIMIT, max_output=OUTPUT
                    ),
                    "Review only the conflicting interpretations against supplied evidence. Quote exact supporting clauses. Return unresolved items. Do not pick an allocation.",
                    {
                        "sources": e.facts,
                        "interpretations": [
                            x["material_interpretation"] for x in (left, right)
                        ],
                    },
                    Review,
                    (),
                )
                source_check(e, result.reason.sources)
                for term in result.material_terms:
                    validate_term(e, term)
                reviews.append({"case": k, "advisory_only": result.model_dump()})
            except (ProviderFailure, Invalid) as exc:
                reviews.append({"case": k, "error": str(exc)})
            save()
            break
        sample_matches(results, sample.root / "sample_output.csv")
        save()
    return results


def execute(m, cap, run_id):
    if cap <= 0 or cap > Decimal(5):
        raise Stop("explicit positive cap up to five required")
    config = check_manifest(m)
    if not run_id or not run_id.isalnum() or len(run_id) > 32:
        raise Stop("use a stable alphanumeric run ID")
    state = ROOT.parent / ".venv" / "pilot" / run_id
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Bind the run to inputs, prompts, capability/pricing settings and implementation.
    signature = fingerprint(
        [
            m,
            config,
            str(cap),
            [digest(p.read_bytes()) for p in sorted((ROOT / "campaign").rglob("*.py"))],
            digest(Path(__file__).read_bytes()),
            digest((ROOT / "audit/counterfactuals.py").read_bytes()),
        ]
    )
    locked = state / "fingerprint"
    if locked.exists() and locked.read_text() != signature:
        raise Stop("run inputs changed")
    if not locked.exists():
        locked.write_text(signature)
    policy = Policy(
        run=run_id,
        enabled=True,
        prices=PRICES,
        cap=cap,
        max_output=OUTPUT,
        retries=1,
        escalations=0,
    )
    ledger = Ledger(state / "usage.sqlite", policy)
    provider = LimitedProvider(ledger, m["solo"][0] + "." + SOL, enabled=True)
    results = run_jobs(provider, m, state / "evaluations.json")
    print(encode({"tasks": len(results), "usage": ledger_summary(ledger)}))


def ledger_summary(ledger):
    summary = {}
    for stage, row in ledger.totals().items():
        key = stage.split(".")[0]
        totals = summary.setdefault(key, {k: 0 for k in row})
        for name, v in row.items():
            totals[name] += v
    return {k: {a: float(x) for a, x in row.items()} for k, row in summary.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--authorized-usd", type=Decimal, default=Decimal(0))
    ap.add_argument("--run-id")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    m = json.loads(MANIFEST.read_text())
    if args.execute:
        if args.validate:
            raise Stop("validation is offline only")
        execute(m, args.authorized_usd, args.run_id)
    else:
        if args.authorized_usd:
            raise Stop("dry run cannot authorize funds")
        config = check_manifest(m)
        if args.validate:
            with Store() as db, Store(sample=True) as samples:
                for k in m["sample"] + m["scored"] + m["synthetic"]:
                    bundle_for(k, m, db, samples)
                for j in m["visual"]:
                    check_visual_job(db, db.bundle(j["case"]), j)
            print(encode(config))
        print(json.dumps(estimate_run(m), indent=2))


if __name__ == "__main__":
    try:
        main()
    except Stop as exc:
        raise SystemExit(str(exc)) from None
