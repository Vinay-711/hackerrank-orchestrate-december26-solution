"""Recover the first Phase 5D Wave 1 job under its original ledger."""

import argparse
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

from campaign.ai.agent import Agent
from campaign.ai.contracts import Interpretation
from campaign.ai.output import serialize
from campaign.ai.provider import Routing, Settings, estimate, fingerprint, request_data
from campaign.ai.tools import Evidence, Invalid
from campaign.domain import ModelUsage
from campaign.evidence import Store
from campaign.ledger import Attempt, Ledger, Policy, Stop

from . import phase5d
from .recover import checked_client

ANCHOR = Path(__file__).with_name("phase5d_recovery_anchor.json")
VERSION = "wave1-recovery-v1"


def policy():
    return Policy(
        run=phase5d.RUN,
        enabled=True,
        prices=phase5d.PRICES,
        cap=phase5d.CAP,
        max_output=phase5d.TEXT_OUT,
        retries=0,
        escalations=0,
    )


def inspect(state, anchor, real, sample, *, extra_stages=()):
    """Validate the saved transition using read-only checkpoint and usage data."""
    original = (state / "wave1.json").read_bytes()
    if sha256(original).hexdigest() != anchor["checkpoint_sha256"]:
        raise Stop("original checkpoint changed")
    wave = json.loads(original)
    if (
        wave["status"] != "REVIEW"
        or len(wave["jobs"]) != 1
        or wave["signature"] != anchor["original_signature"]
    ):
        raise Stop("original checkpoint is not the reviewed transition")
    if any((state / f"wave{w}.json").exists() for w in (2, 3)):
        raise Stop("another wave already started")
    job = wave["jobs"][0]
    case, model = phase5d.WAVES[1][0]
    if job["status"] != "REVIEW" or (job["case"], job["model"]) != (case, model):
        raise Stop("original job mismatch")
    current_inputs = {
        k: fingerprint(phase5d.source_store(real, sample, k).bundle(k).stable())
        for jobs in phase5d.WAVES.values()
        for k, _ in jobs
    }
    if current_inputs != anchor["inputs"]:
        raise Stop("saved request or evidence changed")
    store = phase5d.source_store(real, sample, case)
    bundle = store.bundle(case)
    evidence = Evidence(bundle)
    context = next(x for x in job["trace"] if x.get("tool") == "context")
    traced = next(x for x in job["trace"] if x.get("stage") == "interpret")
    if (
        context["result"] != evidence.facts
        or traced["input_hash"] != fingerprint(evidence.initial())
        or traced["model"] != model
    ):
        raise Stop("saved interpretation input changed")
    stream = f"w1.{case}.{model}"
    stages = ("interpret", "assess0", *extra_stages, "recommend")
    permitted = {f"{stream}.{stage}" for stage in stages}
    db_path = (state / "usage.sqlite").resolve()
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("pragma query_only=on")
        db.execute("begin")
        if db.execute("select run,policy,stopped from runs").fetchall() != [
            (phase5d.RUN, policy().stable(), 0)
        ]:
            raise Stop("original spending policy changed or ledger is frozen")
        calls = db.execute(
            "select request,id,attempt,reserved,usage,cost from calls where run=?",
            (phase5d.RUN,),
        ).fetchall()
        replies = db.execute(
            "select stream,hash,result from responses where run=?", (phase5d.RUN,)
        ).fetchall()
    indexed = {row[0]: row[1:] for row in calls}
    cached = {name: (key, result) for name, key, result in replies}
    if (
        len(indexed) != len(calls)
        or set(indexed) - permitted
        or set(cached) - permitted
    ):
        raise Stop("unexpected or repeated dispatch")
    if any(row[-1] is None or row[-2] is None for row in indexed.values()):
        raise Stop("uncertain provider charge. Reconcile before resuming")
    if set(indexed) != set(cached):
        raise Stop(
            "settled call missing a usable response. Recovery cannot redispatch it"
        )
    for name, (ident, payload, reserve, usage, cost) in indexed.items():
        attempt = Attempt.model_validate_json(payload)
        if (
            ident != fingerprint([phase5d.RUN, name, cached[name][0], 0])
            or (attempt.call, attempt.case, attempt.model, attempt.kind)
            != (ident, name, model, "initial")
            or not 0 < attempt.input_bound <= phase5d.TEXT_IN
            or attempt.output_bound != phase5d.TEXT_OUT
            or Fraction(reserve)
            != estimate(model, attempt.input_bound, attempt.output_bound, write=True)
            or Fraction(cost)
            != next(price for price in phase5d.PRICES if price.model == model).cost(
                ModelUsage.model_validate_json(usage)
            )
            or Fraction(cost) > Fraction(reserve)
        ):
            raise Stop("saved call identity or accounting invalid")
    initial = f"{stream}.interpret"
    if (
        list(indexed.get(initial, ())) != anchor["initial_attempt"]
        or cached.get(initial, (None,))[0] != anchor["request_hash"]
    ):
        raise Stop("original response or usage binding changed")
    parsed = Interpretation.model_validate_json(cached[initial][1])
    if parsed.model_dump(mode="json") != traced["output"]:
        raise Stop("interpretation differs from original checkpoint")
    completed = [stage for stage in stages if f"{stream}.{stage}" in cached]
    if completed != list(stages[: len(completed)]):
        raise Stop("invalid stage order")
    spent = sum(Fraction(row[-1]) for row in indexed.values())
    remaining = Fraction(phase5d.CAP) - spent
    per_call = estimate(model, phase5d.TEXT_IN, phase5d.TEXT_OUT, write=True)
    if remaining < per_call * (len(stages) - len(completed)):
        raise Stop("insufficient original authorization for the remaining stages")
    return store, bundle, model, stream, parsed, completed, remaining


class ReplayInterpretation:
    def __init__(self, stream, parsed, delegate=None):
        self.stream, self.parsed, self.delegate = stream, parsed, delegate
        self.reached = None

    def ask(self, case, stage, settings, instruction, payload, schema, images=()):
        if case != self.stream:
            raise Stop("recovery is limited to the interrupted job")
        if stage == "interpret" and schema is Interpretation and not images:
            return self.parsed.model_copy(deep=True)
        self.reached = stage
        if self.delegate is None:
            cfg = settings.model_copy(
                update={
                    "input_limit": phase5d.TEXT_IN,
                    "max_output": phase5d.TEXT_OUT,
                    "retries": 0,
                }
            )
            request_data(cfg, instruction, payload, schema, images)
            raise Stop("offline recovery boundary")
        if stage not in ("assess0", "recommend"):
            raise Stop("stage absent from the authorized recovery")
        if stage == "recommend" and payload["uncertain"]:
            raise Stop("resolve verification review before recommendation")
        return self.delegate.ask(
            case, stage, settings, instruction, payload, schema, images
        )


def drive(prepared, provider):
    store, bundle, model, stream, *_ = prepared
    cfg = Settings(model=model, retries=0)
    route = Routing(
        routine=cfg, complex=cfg, rounds=1, repairs=0, max_escalations=0, max_visual=0
    )
    return Agent(provider, store, route, run_case=stream).decide(bundle)


def prove_next_stage(prepared):
    _, _, _, stream, parsed, _, _ = prepared
    offline = ReplayInterpretation(stream, parsed)
    decision = drive(prepared, offline)
    if offline.reached != "assess0" or decision.reasons != [
        "offline recovery boundary"
    ]:
        raise Stop("saved interpretation cannot safely reach assessment")
    return sum("tool" in t and t["tool"] != "context" for t in decision.trace)


def event_stamp(real, sample, anchor):
    return fingerprint(
        [
            VERSION,
            phase5d.signature(real, sample),
            sha256(Path(__file__).read_bytes()).hexdigest(),
            anchor,
        ]
    )


def check_transition(state, stamp, completed):
    events = sorted(state.glob("wave1-recovery-*.json"))
    for i, path in enumerate(events, 1):
        if path.name != f"wave1-recovery-{i:03}.json":
            raise Stop("recovery event sequence changed")
        last = json.loads(path.read_text())
        if (
            last["version"] != VERSION
            or last["signature"] != stamp
            or last["status"] != "STARTED"
        ):
            raise Stop(
                "existing recovery result or incompatible change requires review"
            )
    if len(completed) != 1 and not events:
        raise Stop("later-stage cache has no recovery event")
    return len(events) + 1


def append_event(state, i, data):
    path = state / f"wave1-recovery-{i:03}.json"
    if path.exists():
        raise Stop("recovery event already exists")
    phase5d.write_checkpoint(path, {"version": VERSION, **data})


def operate(state, anchor, *, resume):
    with (
        (state / "lock").open("r") as lock,
        Store() as real,
        Store(sample=True) as sample,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepared = inspect(state, anchor, real, sample)
        retrievals = prove_next_stage(prepared)
        stamp = event_stamp(real, sample, anchor)
        _, bundle, _, stream, parsed, completed, remaining = prepared
        i = check_transition(state, stamp, completed)
        summary = {
            "case": bundle.request.case_id,
            "checkpoint": "REVIEW",
            "cached_stages": completed,
            "next_stage": next(
                (stage for stage in ("assess0", "recommend") if stage not in completed),
                None,
            ),
            "remaining_usd": str(Decimal(remaining.numerator) / remaining.denominator),
            "offline_retrievals": retrievals,
        }
        if not resume:
            return summary
        with checked_client(True) as client:
            ledger = Ledger(state / "usage.sqlite", policy())
            phase5d.check_accounting(ledger)
            provider = phase5d.WaveProvider(ledger, enabled=True, client=client, wave=1)
            append_event(state, i, {"signature": stamp, "status": "STARTED", **summary})
            replay = ReplayInterpretation(stream, parsed, provider)
            decision = drive(prepared, replay)
            result = {
                "signature": stamp,
                "case": bundle.request.case_id,
                "cached_interpretation": True,
                "status": decision.status,
                "reasons": decision.reasons,
                "trace": decision.trace,
                "provider_events": provider.events,
            }
            if decision.status == "PASS":
                csv = StringIO()
                serialize(csv, [decision])
                result["serialized"] = csv.getvalue()
                result["status"] = "PENDING_INDEPENDENT_AUDIT"
            append_event(state, i + 1, result)
            if "serialized" in result:
                with (state / "wave1-recovery-first-plan.csv").open("x") as f:
                    f.write(result["serialized"])
            return {
                "case": result["case"],
                "status": result["status"],
                "reasons": result["reasons"],
                "provider_events": len(provider.events),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume using the same project's key at a hidden prompt",
    )
    args = parser.parse_args()
    try:
        anchor = json.loads(ANCHOR.read_text())
        print(
            json.dumps(
                operate(phase5d.STATE, anchor, resume=args.resume), sort_keys=True
            )
        )
    except (
        Stop,
        Invalid,
        ValidationError,
        sqlite3.Error,
        OSError,
        ValueError,
        KeyError,
        StopIteration,
    ) as exc:
        if type(exc) is Stop:
            raise SystemExit(str(exc)) from None
        raise SystemExit(
            "Recovery state or validation requires local review."
        ) from None


if __name__ == "__main__":
    main()
