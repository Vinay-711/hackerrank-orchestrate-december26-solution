"""One versioned, reference-based assessment attempt under the original ledger."""

import argparse
import fcntl
import json
import sqlite3
from contextlib import closing
from decimal import Decimal
from hashlib import sha256
from io import StringIO
from pathlib import Path

from pydantic import ValidationError

from campaign.ai.agent import Agent
from campaign.ai.contracts import (
    Advice,
    ReferenceAssessment,
    ScopedInterpretation,
    StabilizedAssessment,
)
from campaign.ai.output import serialize
from campaign.ai.provider import Provider, Routing, Settings, estimate, request_data
from campaign.ai.tools import Invalid
from campaign.evidence import Store
from campaign.ledger import Ledger, Stop

from . import phase5d as wave
from . import phase5d_recover as recovery

ANCHOR = Path(__file__).with_name("phase5d_followup_anchor.json")
VERSION = "wave1-reference-v2"
STABILIZED_ANCHOR = Path(__file__).with_name("phase5d_stabilized_anchor.json")
STABILIZED_VERSION = "wave1-stabilized-v3"
LIMIT = Decimal("0.25")
ASSESS_EXPECTED = (5000, 1600)
RECOMMEND_EXPECTED = (12000, 1800)


def inspect_terminal(state, anchor):
    for file, digest in anchor["terminal_checkpoints"].items():
        if sha256((state / file).read_bytes()).hexdigest() != digest:
            raise Stop("previous terminal recovery record changed")
    with closing(
        sqlite3.connect(
            (state / "usage.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        stream = anchor["assessment"][0]
        row = db.execute(
            "select request,id,attempt,reserved,usage,cost from calls where run=? and request=?",
            (wave.RUN, stream),
        ).fetchone()
        reply = db.execute(
            "select hash,result from responses where run=? and stream=?",
            (wave.RUN, stream),
        ).fetchone()
    if (
        row is None
        or list(row) != anchor["assessment"]
        or reply is None
        or reply[0] != anchor["request_hash"]
        or sha256(reply[1].encode()).hexdigest() != anchor["raw_result_sha256"]
    ):
        raise Stop("previous assessment or accounting changed")


def planned_cost(model, bound):
    # One fresh assessment, at most one recommendation and zero automated repairs.
    expected = sum(
        estimate(model, *tokens, write=True)
        for tokens in (ASSESS_EXPECTED, RECOMMEND_EXPECTED)
    )
    maximum = estimate(model, bound, wave.TEXT_OUT, write=True) + estimate(
        model,
        wave.TEXT_IN,
        wave.TEXT_OUT,
        write=True,
    )
    return expected, maximum


class FollowupProvider(recovery.ReplayInterpretation):
    def __init__(self, stream, parsed, delegate=None, *, stabilized=False):
        super().__init__(stream, parsed, delegate)
        self.stabilized = stabilized
        self.bound = None
        self.dispatched = set()

    def ask(self, case, stage, settings, instruction, payload, schema, images=()):
        if case != self.stream or images:
            raise Stop("follow-up scope or media mismatch")
        if stage == "interpret":
            if self.stabilized and schema is ScopedInterpretation:
                return schema.model_validate(self.parsed.model_dump(mode="json"))
            return super().ask(
                case, stage, settings, instruction, payload, schema, images
            )
        if (stage, schema) not in (
            (
                "assess0",
                StabilizedAssessment if self.stabilized else ReferenceAssessment,
            ),
            ("recommend", Advice),
        ):
            raise Stop("follow-up stage or contract mismatch")
        self.reached = stage
        if stage == "recommend" and payload["uncertain"]:
            raise Stop("resolve verification review before recommendation")
        cfg = settings.model_copy(
            update={
                "model": wave.SOL,
                "input_limit": wave.TEXT_IN,
                "max_output": wave.TEXT_OUT,
                "retries": 0,
            }
        )
        _, bound = request_data(cfg, instruction, payload, schema, images)
        if stage == "assess0":
            self.bound = bound
        if self.delegate is None:
            raise Stop("offline follow-up boundary")
        if stage in self.dispatched or (
            stage == "recommend" and "assess0" not in self.dispatched
        ):
            raise Stop("duplicate or out-of-order follow-up stage")
        self.dispatched.add(stage)
        return self.delegate.ask(
            case,
            f"{stage}_stabilized_v3" if self.stabilized else f"{stage}_reference_v2",
            cfg,
            instruction,
            payload,
            schema,
            images,
        )


def drive(prepared, provider):
    store, bundle, model, stream, *_ = prepared
    cfg = Settings(model=model, retries=0)
    route = Routing(
        routine=cfg, complex=cfg, rounds=1, repairs=0, max_escalations=0, max_visual=0
    )
    return Agent(
        provider,
        store,
        route,
        run_case=stream,
        reference_assessment=True,
        stabilized=provider.stabilized,
    ).decide(bundle)


def operate(state, original, anchor, *, execute, stabilized=False):
    version = STABILIZED_VERSION if stabilized else VERSION
    prefix = "wave1-followup-v3" if stabilized else "wave1-followup-v2"
    start = state / f"{prefix}-started.json"
    result = state / f"{prefix}-result.json"
    with (
        (state / "lock").open("r") as lock,
        Store() as real,
        Store(sample=True) as sample,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if start.exists() or result.exists():
            raise Stop(
                "follow-up already started. Review its records before any further dispatch"
            )
        inspect_terminal(state, anchor)
        extra = ("assess0_reference_v2",) if stabilized else ()
        prepared = recovery.inspect(state, original, real, sample, extra_stages=extra)
        _, bundle, model, stream, parsed, completed, remaining = prepared
        if completed != ["interpret", "assess0", *extra] or model != wave.SOL:
            raise Stop("unexpected Wave 1 stage history")
        probe = FollowupProvider(stream, parsed, stabilized=stabilized)
        dry = drive(prepared, probe)
        if (
            probe.reached != "assess0"
            or not probe.bound
            or dry.reasons != ["offline follow-up boundary"]
        ):
            raise Stop("saved interpretation cannot reach reference assessment")
        expected, maximum = planned_cost(model, probe.bound)
        if maximum > LIMIT or maximum > remaining:
            raise Stop(
                f"follow-up needs USD {float(maximum):.6f} of remaining reservation capacity"
            )
        summary = {
            "version": version,
            "case": bundle.request.case_id,
            "cached": ["interpret"],
            "next": "assess0_stabilized_v3" if stabilized else "assess0_reference_v2",
            "input_bound": probe.bound,
            "estimated_usd": float(expected),
            "max_reservation_usd": float(maximum),
            "additional_repairs": 0,
            "remaining_original_usd": float(remaining),
        }
        if not execute:
            print(json.dumps(summary, sort_keys=True))
            return
        with recovery.checked_client(True) as client:
            ledger = Ledger(state / "usage.sqlite", recovery.policy())
            wave.check_accounting(ledger)
            provider = Provider(ledger, enabled=True, client=client)
            wave.write_checkpoint(
                start,
                {
                    **summary,
                    "status": "STARTED",
                    "signature": recovery.event_stamp(real, sample, original),
                    "prior_assessment_request": anchor["request_hash"],
                },
            )
            decision = drive(
                prepared,
                FollowupProvider(stream, parsed, provider, stabilized=stabilized),
            )
            item = {
                **summary,
                "status": decision.status,
                "reasons": decision.reasons,
                "trace": decision.trace,
                "provider_events": provider.events,
            }
            if decision.status == "PASS":
                output = StringIO()
                serialize(output, [decision])
                item["serialized"] = output.getvalue()
                item["status"] = "PENDING_INDEPENDENT_AUDIT"
            wave.write_checkpoint(result, item)
            if "serialized" in item:
                with (state / f"{prefix}-plan.csv").open("x") as f:
                    f.write(item["serialized"])
            print(
                json.dumps(
                    {
                        "case": item["case"],
                        "status": item["status"],
                        "reasons": item["reasons"],
                    }
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run this one follow-up with the same project's key at a hidden prompt",
    )
    parser.add_argument(
        "--stabilized", action="store_true", help="select the audited v3 follow-up"
    )
    args = parser.parse_args()
    try:
        operate(
            wave.STATE,
            json.loads(recovery.ANCHOR.read_text()),
            json.loads((STABILIZED_ANCHOR if args.stabilized else ANCHOR).read_text()),
            execute=args.execute,
            stabilized=args.stabilized,
        )
    except Stop as exc:
        raise SystemExit(str(exc)) from None
    except (Invalid, ValidationError, OSError, ValueError, KeyError, sqlite3.Error):
        raise SystemExit("Follow-up state requires local review.") from None


if __name__ == "__main__":
    main()
