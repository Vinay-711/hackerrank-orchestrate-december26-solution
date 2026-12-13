"""Bounded three-case confirmation pilot on the existing Phase 5D ledger."""

import argparse
import csv
import fcntl
import json
import sqlite3
from contextlib import closing
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from pathlib import Path

from pydantic import ValidationError

from campaign import verify
from campaign.ai.agent import Agent
from campaign.ai.contracts import (
    Advice,
    CompactAssessment,
    DecisionAssessment,
    ScopedInterpretation,
)
from campaign.ai.output import HEADER, serialize
from campaign.ai.provider import (
    SOL,
    Provider,
    ProviderFailure,
    Routing,
    Settings,
    estimate,
    fingerprint,
    request_data,
)
from campaign.ai.tools import Evidence, Invalid
from campaign.evidence import Store
from campaign.ledger import Ledger, Stop

from . import phase5d as wave
from . import phase5d_recover as original

VERSION = "phase5e-v1"
ANCHOR = Path(__file__).with_name("phase5e_anchor.json")
INCREMENT = Decimal("0.60")
CASES = (("case_35", False), ("case_13", False), ("case_12", True))
# Input/output caps and planning input/output token counts.
STAGES = {
    "interpret": (24000, 2600, 5000, 1800),
    "assess0": (17000, 1100, 3600, 350),
    "recommend": (26000, 2200, 9000, 900),
}
SCHEMAS = {
    "interpret": ScopedInterpretation,
    "assess0": CompactAssessment,
    "recommend": Advice,
}
CONFIRMATION_VERSION = "phase5f-v1"
CONFIRMATION_ANCHOR = Path(__file__).with_name("phase5f_anchor.json")
CONTINUATION_VERSION = "phase5f-continuation-v1"
CONTINUATION_ANCHOR = Path(__file__).with_name("phase5f_continuation_anchor.json")
CONFIRMATION_CASES = (("case_35", False),)
CONFIRMATION_LIMIT = Decimal("0.20")
CONFIRMATION_STAGES = {
    "interpret": (15000, 2500, 3500, 1350),
    "assess0": (15000, 900, 2700, 250),
    "recommend": (26000, 2100, 6500, 900),
}


def settings(stage, *, confirmation=False):
    i, o, *_ = (CONFIRMATION_STAGES if confirmation else STAGES)[stage]
    return Settings(
        model=SOL, input_limit=i, max_output=o, effort="low", retries=0, images=False
    )


def cost(stages, *, worst, confirmation=False):
    offset = 0 if worst else 2
    limits = CONFIRMATION_STAGES if confirmation else STAGES
    return sum(
        (estimate(SOL, *limits[s][offset : offset + 2], write=True) for s in stages),
        Fraction(),
    )


def planned_stages(cached):
    return ("assess0", "recommend") if cached else tuple(STAGES)


def read_state(state, anchor, *, version=VERSION, cases=CASES, archived_through=None):
    for name, digest in anchor["terminal_files"].items():
        if sha256((state / name).read_bytes()).hexdigest() != digest:
            raise Stop("previous terminal checkpoint changed")
    uri = (state / "usage.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("pragma query_only=on")
        db.execute("begin")
        if db.execute("select run,policy,stopped from runs").fetchall() != [
            (wave.RUN, original.policy().stable(), 0)
        ]:
            raise Stop("prior authorization changed or ledger frozen")
        if archived_through is None:
            calls = db.execute(
                "select request,id,attempt,reserved,usage,cost from calls where run=? order by request",
                (wave.RUN,),
            ).fetchall()
        else:
            # Historical audit only. Later paid runs remain in the shared ledger.
            limits = db.execute(
                "select rowid from calls where run=? and request=?",
                (wave.RUN, archived_through),
            ).fetchall()
            if len(limits) != 1 or not archived_through.startswith(version + "."):
                raise Stop("missing unique archived dispatch boundary")
            calls = db.execute(
                "select request,id,attempt,reserved,usage,cost from calls where run=? and rowid<=? order by request",
                (wave.RUN, limits[0][0]),
            ).fetchall()
        replies = db.execute(
            "select stream,hash,result from responses where run=? order by stream",
            (wave.RUN,),
        ).fetchall()
        if archived_through is not None:
            streams = {r[0] for r in calls}
            replies = [r for r in replies if r[0] in streams]

    def previous(name):
        return not name.startswith(version + ".")

    if (
        fingerprint([r for r in calls if previous(r[0])]) != anchor["calls_hash"]
        or fingerprint([r for r in replies if previous(r[0])])
        != anchor["responses_hash"]
    ):
        raise Stop("prior checkpoint or accounting changed")
    if any(r[-1] is None or r[-2] is None for r in calls):
        raise Stop("uncertain charge requires reconciliation")
    if version == CONTINUATION_VERSION:
        prior = [r for r in calls if r[0].startswith(CONFIRMATION_VERSION + ".")]
        if (
            len(prior) != 1
            or not prior[0][0].endswith(".interpret")
            or Fraction(prior[0][-1]) != Fraction(anchor["confirmation_spend"])
        ):
            raise Stop("prior confirmation spending changed")
    pilot_calls = [r[0] for r in calls if not previous(r[0])]
    pilot_replies = {r[0] for r in replies if not previous(r[0])}
    allowed = {
        f"{version}.{case}.{stage}"
        for case, cached in cases
        for stage in planned_stages(cached)
    }
    if (
        len(set(pilot_calls)) != len(pilot_calls)
        or set(pilot_calls) - allowed
        or pilot_replies - set(pilot_calls)
    ):
        raise Stop("unexpected pilot dispatch")
    paid = sum((Fraction(r[-1]) for r in calls), Fraction())
    incremental = sum(
        (Fraction(r[-1]) for r in calls if not previous(r[0])), Fraction()
    )
    return (
        {name: raw for name, _, raw in replies if previous(name)},
        paid,
        incremental,
        {name.split(".")[1] for name in pilot_calls},
    )


class PilotProvider:
    def __init__(self, case, saved=None, delegate=None, *, confirmation=False):
        self.case, self.saved, self.delegate = case, saved, delegate
        self.sent = []
        self.bound = None
        self.halted = False
        self.confirmation = confirmation

    def ask(self, case, stage, cfg, instruction, payload, schema, images=()):
        expected = (
            DecisionAssessment
            if stage == "assess0" and self.confirmation
            else SCHEMAS.get(stage)
        )
        if case != self.case or stage not in SCHEMAS or schema != expected or images:
            self.halted = True
            raise Stop("case, stage or contract outside pilot")
        if stage == "interpret" and self.saved is not None:
            return self.saved.model_copy(deep=True)
        if stage == "recommend" and payload["uncertain"]:
            raise Stop("material review conditions block recommendation")
        try:
            cfg = settings(stage, confirmation=self.confirmation)
            _, bound = request_data(cfg, instruction, payload, schema, images)
            if self.delegate is None:
                self.bound = (stage, bound)
                raise Stop("offline pilot boundary")
            stages = planned_stages(self.saved is not None)
            if (
                self.confirmation
                and stage == "recommend"
                and self.sent == ["interpret"]
            ):
                # The agent can skip assessment only when the local gate clears it.
                stages = ("interpret", "recommend")
            if (
                self.confirmation
                and self.saved is not None
                and stage == "recommend"
                and not self.sent
            ):
                stages = ("recommend",)
            if len(self.sent) == len(stages) or stage != stages[len(self.sent)]:
                raise Stop("duplicate or unauthorized pilot stage")
            self.sent.append(stage)
            version = VERSION
            if self.confirmation:
                version = (
                    CONTINUATION_VERSION
                    if self.saved is not None
                    else CONFIRMATION_VERSION
                )
            return self.delegate.ask(
                version + "." + case,
                stage,
                cfg,
                instruction,
                payload,
                schema,
                images,
            )
        except (Stop, ProviderFailure):
            self.halted = True
            raise


def run_case(store, bundle, provider):
    cfg = settings("interpret", confirmation=provider.confirmation)
    route = Routing(
        routine=cfg, complex=cfg, rounds=1, repairs=0, max_escalations=0, max_visual=0
    )
    return Agent(
        provider,
        store,
        route,
        run_case=bundle.request.case_id,
        stabilized=True,
        compact_assessment=True,
        decision_policy=provider.confirmation,
    ).decide(bundle)


def saved_confirmation(state, bundle, replies):
    key = bundle.request.case_id
    stream = f"{CONFIRMATION_VERSION}.{key}.interpret"
    old = json.loads(
        (state / CONFIRMATION_VERSION / (key + ".result.json")).read_text()
    )
    if (
        old["case"] != key
        or old["status"] != "REVIEW"
        or old["halted"]
        or [e["stream"] for e in old["provider_events"]] != [stream]
        or old["provider_events"][0]["status"] != "completed"
        or "pilot_csv" in old
    ):
        raise Stop("previous confirmation does not support continuation")
    value = ScopedInterpretation.model_validate_json(replies[stream])
    evidence = Evidence(bundle)
    context = next(item for item in old["trace"] if item.get("tool") == "context")
    trace = next(item for item in old["trace"] if item.get("stage") == "interpret")
    initial = evidence.initial()
    if context["result"] != initial["sources"] or trace["output"] != value.model_dump(
        mode="json"
    ):
        raise Stop("saved confirmation or evidence changed")
    # Recover the original input shape before the new coverage field was added.
    evidence.required()
    initial.pop("tools")
    initial["additional_actions"] = [
        query.model_dump()
        for query in evidence.availability(include_visual=False, include_peer=False)[
            "available"
        ]
    ]
    if trace["input_hash"] != fingerprint(initial):
        raise Stop("saved confirmation input changed")
    return value


def describe(state, store, bundles, replies, *, cases=CASES, confirmation=False):
    saved = {}
    plan = []
    for key, cached in cases:
        bundle = bundles[key]
        if cached and confirmation:
            saved[key] = saved_confirmation(state, bundle, replies)
        elif cached:
            stream = f"w1.{key}.{SOL}.interpret"
            value = ScopedInterpretation.model_validate_json(replies[stream])
            old = json.loads((state / "wave1.json").read_text())["jobs"][0]
            context = next(
                item for item in old["trace"] if item.get("tool") == "context"
            )
            trace = next(
                item for item in old["trace"] if item.get("stage") == "interpret"
            )
            e = Evidence(bundle)
            if (
                trace["input_hash"] != fingerprint(e.initial())
                or context["result"] != e.facts
                or trace["output"] != value.model_dump(mode="json")
            ):
                raise Stop("saved interpretation or evidence changed")
            saved[key] = value
        probe = PilotProvider(key, saved.get(key), confirmation=confirmation)
        dry = run_case(store, bundle, probe)
        if probe.bound is None or dry.reasons != ["offline pilot boundary"]:
            raise Stop(f"offline production path blocked for {key}")
        stages = planned_stages(cached)
        plan.append(
            {
                "case": key,
                "reuse_interpretation": cached,
                "first_input_bound": probe.bound,
                "stages": list(stages),
                "expected_usd": float(
                    cost(stages, worst=False, confirmation=confirmation)
                ),
                "max_usd": float(cost(stages, worst=True, confirmation=confirmation)),
            }
        )
    return plan, saved


def read_checkpoints(directory, stamp, *, cases=CASES):
    completed = set()
    for key, _ in cases:
        start = directory / (key + ".started.json")
        result = directory / (key + ".result.json")
        if start.exists() and not result.exists():
            raise Stop("interrupted pilot case needs review")
        if result.exists():
            if not start.exists():
                raise Stop("pilot checkpoint lineage missing")
            if json.loads(start.read_text()) != {
                "signature": stamp,
                "case": key,
                "status": "STARTED",
            }:
                raise Stop("pilot checkpoint lineage changed")
            entry = json.loads(result.read_text())
            if entry["signature"] != stamp or entry["case"] != key:
                raise Stop("pilot checkpoint inputs changed")
            if entry["halted"]:
                raise Stop("previous pilot case hit a systemic stop")
            completed.add(key)
    return completed


def stage_status(decision, events, bundle, cached):
    records = {t["stage"]: t for t in decision.trace if "stage" in t}

    def stage(name):
        event = next((e for e in events if e.get("stage") == name), None)
        trace = records.get(name, {})
        return {
            "provider": "cached"
            if name == "interpret" and cached
            else event.get("provider_status", event["status"])
            if event
            else "not_executed",
            "schema": "pass" if "output" in trace else "not_validated",
            "semantics": trace.get("validation", "not_validated"),
        }

    verification = records.get("independent_verification", {}).get("checks", [])
    source = verify.sources(bundle)
    return {
        "stages": {name: stage(name) for name in STAGES},
        "math_verification": verification[0]["status"]
        if verification
        else "not_reached",
        "experiment_verification": [x["status"] for x in verification[1:]],
        "source_integrity": source.status,
        "campaign_plan": decision.outcome,
        "independent_live_review": "pending"
        if decision.status == "PASS"
        else "not_reached",
    }


def checked_csv(bundle, decision):
    stream = StringIO()
    serialize(stream, [decision])
    reader = csv.DictReader(StringIO(stream.getvalue()))
    (row,) = list(reader)
    if tuple(reader.fieldnames) != HEADER or row != decision.row:
        raise Invalid("pilot CSV round trip")
    allocations = json.loads(row["allocations_json"], parse_float=Decimal)
    balance = Decimal(row["unallocated_budget_usd"])
    eligible = {
        (o.ad.ad_id, o.scope.scope_id) for o in bundle.observations if o.scope.eligible
    }
    ids = [ref["source_id"] for ref in json.loads(row["evidence_refs_json"])]
    if (
        row["case_id"] != bundle.request.case_id
        or balance + sum(x["allocation_usd"] for x in allocations)
        != bundle.request.budget_usd
        or any(
            (x["ad_variant_id"], x["scope"]["scope_id"]) not in eligible
            for x in allocations
        )
        or not ids
        or len(set(ids)) != len(ids)
        or not set(ids) <= decision.manifest.keys()
        or not json.loads(row["decision_metrics_json"])
        or not row["rationale"].strip()
    ):
        raise Invalid("pilot CSV reconciliation or evidence")
    return stream.getvalue()


def run(
    state,
    anchor,
    *,
    execute=False,
    approved=None,
    confirmation=False,
    continuation=False,
):
    confirmation = confirmation or continuation
    version = CONFIRMATION_VERSION if confirmation else VERSION
    cases = CONFIRMATION_CASES if confirmation else CASES
    if continuation:
        version = CONTINUATION_VERSION
        cases = tuple((key, True) for key, _ in CONFIRMATION_CASES)
    cap = CONFIRMATION_LIMIT if confirmation else INCREMENT
    if execute and approved != cap:
        raise Stop(f"confirm this pilot with --approved-usd {cap}")
    if not execute and approved is not None:
        raise Stop("dry run accepts no spending approval")
    with (state / "lock").open("r") as lock, Store(sample=True) as store:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replies, paid, incremental, dispatched = read_state(
            state, anchor, version=version, cases=cases
        )
        bundles = {key: store.bundle(key) for key, _ in cases}
        if {k: fingerprint(b.stable()) for k, b in bundles.items()} != anchor["inputs"]:
            raise Stop("pilot request or evidence changed")
        plan, saved = describe(
            state, store, bundles, replies, cases=cases, confirmation=confirmation
        )
        version_hash = fingerprint(
            [
                version,
                anchor,
                plan,
                sha256(Path(__file__).read_bytes()).hexdigest(),
                [
                    (str(f.relative_to(wave.ROOT)), sha256(f.read_bytes()).hexdigest())
                    for f in sorted((wave.ROOT / "campaign").rglob("*.py"))
                ],
            ]
        )
        directory = state / version
        completed = read_checkpoints(directory, version_hash, cases=cases)
        if dispatched - completed:
            raise Stop("prior dispatch has no terminal checkpoint")
        pending = [(key, cached) for key, cached in cases if key not in completed]
        maximum = sum(
            (
                cost(planned_stages(c), worst=True, confirmation=confirmation)
                for _, c in pending
            ),
            Fraction(),
        )
        expected = sum(
            (
                cost(planned_stages(c), worst=False, confirmation=confirmation)
                for _, c in pending
            ),
            Fraction(),
        )
        confirmation_prior = (
            Fraction(anchor["confirmation_spend"]) if continuation else Fraction()
        )
        if (
            confirmation_prior + incremental + maximum > cap
            or paid + maximum > wave.CAP
        ):
            raise Stop("remaining budget does not cover all planned reservations")
        summary = {
            "run": wave.RUN,
            "version": version,
            "model": SOL,
            "reasoning": "low",
            "stage_caps_and_estimates": CONFIRMATION_STAGES if confirmation else STAGES,
            "cases": plan,
            "pending": [k for k, _ in pending],
            "reserved_retry_usd": 0,
            "expected_additional_usd": float(expected),
            "maximum_additional_usd": float(maximum),
            "ledger_available_usd": float(Fraction(wave.CAP) - paid),
        }
        if continuation:
            summary["confirmation_already_spent_usd"] = float(
                confirmation_prior + incremental
            )
        if not execute or not pending:
            print(json.dumps(summary, sort_keys=True))
            return
        with original.checked_client(True) as client:
            ledger = Ledger(state / "usage.sqlite", original.policy())
            directory.mkdir(exist_ok=True, mode=0o700)
            for key, cached in pending:
                path = directory / (key + ".result.json")
                wave.check_accounting(ledger)
                wave.write_checkpoint(
                    directory / (key + ".started.json"),
                    {
                        "signature": version_hash,
                        "case": key,
                        "status": "STARTED",
                    },
                )
                provider = Provider(ledger, enabled=True, client=client)
                boundary = PilotProvider(
                    key, saved.get(key), provider, confirmation=confirmation
                )
                decision = run_case(store, bundles[key], boundary)
                # Semantic review is case-local. Uncertain dispatch, unusable provider
                # output and ledger/configuration errors need attention before continuing.
                systemic = boundary.halted or any(
                    event["status"] != "completed" for event in provider.events
                )
                item = {
                    "signature": version_hash,
                    "case": key,
                    "status": decision.status,
                    "reasons": decision.reasons,
                    "halted": systemic,
                    "trace": decision.trace,
                    "outcomes": stage_status(
                        decision, provider.events, bundles[key], cached
                    ),
                    "provider_events": provider.events,
                }
                if decision.status == "PASS":
                    try:
                        item["pilot_csv"] = checked_csv(bundles[key], decision)
                        item["outcomes"]["serialization"] = "pass"
                    except (Invalid, KeyError, ValueError):
                        item.update(
                            status="REVIEW",
                            reasons=["pilot CSV check failed"],
                            halted=True,
                        )
                        item["outcomes"].update(
                            serialization="failed",
                            campaign_plan="REVIEW_REQUIRED",
                            independent_live_review="not_reached",
                        )
                else:
                    item["outcomes"]["serialization"] = "not_reached"
                wave.write_checkpoint(path, item)
                print(
                    json.dumps(
                        {k: item[k] for k in ("case", "status", "reasons", "halted")}
                    )
                )
                if item["halted"]:
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approved-usd", type=Decimal)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument(
        "--confirmation", action="store_true", help="Phase 5F single control"
    )
    profile.add_argument(
        "--continue-confirmation",
        action="store_true",
        help="Reuse the verified Phase 5F interpretation",
    )
    args = parser.parse_args()
    try:
        path = ANCHOR
        if args.confirmation:
            path = CONFIRMATION_ANCHOR
        if args.continue_confirmation:
            path = CONTINUATION_ANCHOR
        run(
            wave.STATE,
            json.loads(path.read_text()),
            execute=args.execute,
            approved=args.approved_usd,
            confirmation=args.confirmation,
            continuation=args.continue_confirmation,
        )
    except Stop as exc:
        raise SystemExit(str(exc)) from None
    except (Invalid, OSError, ValidationError, ValueError, KeyError, sqlite3.Error):
        raise SystemExit("Pilot inputs or local state require review.") from None


if __name__ == "__main__":
    main()
