"""Inspect an initial pilot 401 offline, or explicitly retry it once in the same run.

The original pilot pins its own files. Leave that code, its lock, the rejected
reservation and evaluations.json intact. No recovery from ambiguous outcomes.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sqlite3
import sys
import warnings
from contextlib import closing, contextmanager
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import httpx2
import openai

from campaign.ai.agent import PARSE
from campaign.ai.contracts import Interpretation
from campaign.ai.provider import (
    ProviderFailure,
    Settings,
    classify,
    encode,
    estimate,
    fingerprint,
    request_data,
)
from campaign.ai.tools import Evidence
from campaign.evidence import Store
from campaign.ledger import Attempt, Ledger, Policy, Stop

from . import pilot
from .check_key import input_problem


@dataclass(frozen=True)
class Review:
    state: Path
    policy: Policy
    initial: Attempt
    retry: Attempt
    held: Fraction

    def summary(self):
        reserved = Decimal(self.held.numerator) / self.held.denominator
        return {
            "run": self.policy.run,
            "stream": self.initial.case,
            "stop": "authentication (HTTP 401)",
            "attempts": 1,
            "responses": 0,
            "settled_usd": "0",
            "reserved_usd": str(reserved),
            "available_usd": str(self.policy.cap - reserved),
            "cap_usd": str(self.policy.cap),
            "credential_present": bool(os.getenv("OPENAI_API_KEY", "").strip()),
        }


def lock_signature(manifest, config, cap):
    # Match pilot.execute byte for byte. Never create or migrate a lock.
    return fingerprint(
        [
            manifest,
            config,
            str(cap),
            [
                pilot.digest(p.read_bytes())
                for p in sorted((pilot.ROOT / "campaign").rglob("*.py"))
            ],
            pilot.digest(Path(pilot.__file__).read_bytes()),
            pilot.digest((pilot.ROOT / "audit/counterfactuals.py").read_bytes()),
        ]
    )


def review(manifest, run_id, cap=None):
    if not run_id or not run_id.isalnum() or len(run_id) > 32:
        raise Stop("invalid run ID")
    config = pilot.check_manifest(manifest)
    state = pilot.ROOT.parent / ".venv" / "pilot" / run_id
    if not state.is_dir():
        raise Stop("existing pilot required")
    if any(state.glob("recovery*")):
        raise Stop("recovery already started, inspect recovery records")
    path = state / "usage.sqlite"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("pragma query_only=on")
        db.execute("begin")
        if db.execute("pragma integrity_check").fetchall() != [("ok",)]:
            raise Stop("ledger integrity failure")
        runs = db.execute("select run,policy,stopped from runs").fetchall()
        if len(runs) != 1 or runs[0][0] != run_id or runs[0][2] != 0:
            raise Stop("run missing, mismatched or frozen")
        calls = db.execute(
            "select run,id,request,attempt,reserved,usage,cost from calls"
        ).fetchall()
        if len(calls) != 1 or db.execute("select 1 from responses limit 1").fetchone():
            raise Stop("expected only the original rejected attempt")
    if cap is None:
        cap = Policy.model_validate_json(runs[0][1]).cap
    if not cap.is_finite() or not 0 < cap <= pilot.CAP:
        raise Stop("explicit positive cap up to five required")
    policy = Policy(
        run=run_id,
        enabled=True,
        prices=pilot.PRICES,
        cap=cap,
        max_output=pilot.OUTPUT,
        retries=1,
        escalations=0,
    )
    if runs[0][1] != policy.stable():
        raise Stop("run policy changed")
    if (state / "fingerprint").read_text() != lock_signature(manifest, config, cap):
        raise Stop("run inputs changed")

    # Rebuild exactly the first scheduled interpretation, including prompt and schema.
    case = manifest["paired"][0]
    with Store() as real, Store(sample=True) as sample:
        bundle, _ = pilot.bundle_for(case, manifest, real, sample)
        payload = Evidence(bundle).initial()
    cfg = Settings(
        model=pilot.TERRA, max_output=pilot.OUTPUT, input_limit=pilot.LIMIT, retries=0
    )
    args, bound = request_data(cfg, PARSE, payload, Interpretation, ())
    key = fingerprint([pilot.VERSION, cfg.stable(), args])
    stream = f"{case}.{cfg.model}.interpret"
    initial = Attempt(
        case=stream,
        call=fingerprint([run_id, stream, key, 0]),
        model=cfg.model,
        input_bound=bound,
        output_bound=cfg.max_output,
    )
    held = estimate(cfg.model, bound, cfg.max_output, write=True)
    if calls != [
        (run_id, initial.call, stream, initial.stable(), str(held), None, None)
    ]:
        raise Stop("initial reservation mismatch or usage already present")
    snapshot = json.loads((state / "evaluations.json").read_text())
    expected = {
        "stream": stream,
        "stage": "interpret",
        "model": cfg.model,
        "attempt": 0,
        "request": key,
        "reserved": str(held),
        "status": "authentication",
    }
    if (
        len(snapshot["attempts"]) != 1
        or len(snapshot["jobs"]) != 1
        or snapshot["paired_checks"]
        or snapshot["external_reviews"]
    ):
        raise Stop("unexpected checkpoint history")
    event = snapshot["attempts"][0]
    job = snapshot["jobs"][0]
    if (
        {k: v for k, v in event.items() if k != "latency_ms"} != expected
        or job["case"] != case
        or job["model"] != cfg.model
        or job["row"] is not None
        or job["metrics"]["verdict"] != "REVIEW"
        or job["metrics"]["reasons"] != ["authentication"]
        or [t for t in job["trace"] if "stage" in t]
        != [
            {
                "stage": "interpret",
                "model": cfg.model,
                "prompt": pilot.VERSION,
                "input_hash": fingerprint(payload),
                "validation": "authentication",
            },
            {"stage": "verification", "status": "REVIEW", "reason": "authentication"},
        ]
    ):
        raise Stop("no matching authentication rejection, do not replay")
    retry = initial.model_copy(
        update={"kind": "retry", "call": fingerprint([run_id, stream, key, 1])}
    )
    return Review(state, policy, initial, retry, held)


class RecoveryLedger(Ledger):
    """Bind the provider's first local attempt to durable ordinal 1.

    The pinned Provider numbers from zero each invocation. Only a byte-matched
    rejected initial may be translated. The normal ledger still enforces every
    policy, hold, duplicate and settlement check, including across processes.
    """

    def __init__(self, checked):
        self.checked = checked
        self.retry_reserved = False
        super().__init__(checked.state / "usage.sqlite", checked.policy)

    def reserve(self, attempt):
        if not self.retry_reserved:
            if attempt != self.checked.initial:
                raise Stop("recovery request changed")
            held = super().reserve(self.checked.retry)
            self.retry_reserved = True
            return held
        # The manual recovery consumes the pilot's one scheduled retry slot.
        if attempt.kind != "initial" or attempt.case == self.checked.initial.case:
            raise Stop("pilot retry already consumed")
        return super().reserve(attempt)

    def settle(self, call, usage):
        if call == self.checked.initial.call:
            if not self.retry_reserved:
                raise Stop("no recovery reservation")
            call = self.checked.retry.call
        return super().settle(call, usage)


class DispatchHalt(Exception):
    """Escape the per-case REVIEW handler on an unresolved dispatch."""


class RecoveryProvider(pilot.LimitedProvider):
    def ask(self, *args, **kwargs):
        start = len(self.events)
        try:
            result = super().ask(*args, **kwargs)
            if not self.ledger.retry_reserved:
                raise DispatchHalt("another recovery already owns this request")
            return result
        except Stop as exc:
            raise DispatchHalt(str(exc)) from None
        except ProviderFailure as exc:
            # Keep normal, settled model-output validation and repair behavior.
            if not start or any("cost" not in e for e in self.events[start:]):
                raise DispatchHalt(str(exc)) from None
            raise
        finally:
            if not start and self.events and self.ledger.retry_reserved:
                self.events[0]["attempt"] = 1


def preflight(client):
    try:
        available = {model.id for model in client.models.list(timeout=15)}
    except (openai.OpenAIError, ConnectionError, TimeoutError) as exc:
        reason = classify(exc)
        if (
            reason == "authentication"
            and getattr(exc, "code", None) == "invalid_api_key"
        ):
            reason = "invalid_api_key"
        raise Stop(
            f"model listing failed ({reason}), no inference dispatched"
        ) from None
    missing = [price.model for price in pilot.PRICES if price.model not in available]
    if missing:
        raise Stop("required models missing from listing: " + ", ".join(missing))


def read_key(prompt):
    # Never fall back to echoed input, a command-line argument or a stale key.
    if not prompt:
        return os.getenv("OPENAI_API_KEY", "")
    if not sys.stdin.isatty():
        raise Stop("hidden key entry requires an interactive terminal")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            return getpass.getpass("Paste full OpenAI project key (hidden) > ")
        except (EOFError, getpass.GetPassWarning, KeyboardInterrupt):
            raise Stop("secure key entry unavailable or cancelled") from None


@contextmanager
def checked_client(prompt):
    if any(
        line.partition(":")[0].strip().lower() == "authorization"
        for line in os.getenv("OPENAI_CUSTOM_HEADERS", "").splitlines()
    ):
        raise Stop("remove the Authorization override in OPENAI_CUSTOM_HEADERS")
    key = read_key(prompt)
    if problem := input_problem(key):
        raise Stop(f"Invalid credential input. {problem} No request sent.")
    if prompt and os.getenv("OPENAI_API_KEY"):
        match = "matches" if key == os.environ["OPENAI_API_KEY"] else "differs from"
        print(f"Entered key {match} the exported key. Using the entered key only.")
    with openai.OpenAI(
        api_key=key, base_url="https://api.openai.com/v1", max_retries=0
    ) as client:
        preflight(client)
        yield client


def execute(manifest, run_id, cap, *, prompt=False):
    if cap is None:
        raise Stop("explicit authorized USD cap required")
    checked = review(manifest, run_id, cap)
    if checked.held * 2 > cap:
        raise Stop("insufficient authorized budget")
    with checked_client(prompt) as client:
        if review(manifest, run_id, cap) != checked:
            raise Stop("pilot changed during preflight")
        ledger = RecoveryLedger(checked)
        provider = RecoveryProvider(
            ledger, manifest["solo"][0] + "." + pilot.SOL, enabled=True, client=client
        )
        try:
            results = pilot.run_jobs(
                provider, manifest, checked.state / "recovery.json"
            )
        except DispatchHalt as exc:
            raise Stop(f"pilot stopped for dispatch review ({exc})") from None
        finally:
            # Even when a provider error interrupts a job before its checkpoint.
            if ledger.retry_reserved and provider.events:
                with (checked.state / "recovery-attempts.json").open("x") as trace:
                    trace.write(encode(provider.events) + "\n")
        print(encode({"tasks": len(results), "usage": pilot.ledger_summary(ledger)}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-id", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--execute",
        action="store_true",
        help="retry a verified initial 401 and continue the paid priority pilot",
    )
    mode.add_argument(
        "--check-auth",
        action="store_true",
        help="check the model listing only, without reserving funds or running inference",
    )
    parser.add_argument(
        "--prompt-key",
        action="store_true",
        help="read a key privately for this process instead of using OPENAI_API_KEY",
    )
    parser.add_argument("--authorized-usd", type=Decimal)
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(pilot.MANIFEST.read_text())
        if args.execute:
            execute(manifest, args.run_id, args.authorized_usd, prompt=args.prompt_key)
        elif args.authorized_usd is not None:
            raise Stop("only --execute accepts a budget")
        elif args.check_auth:
            review(manifest, args.run_id)
            with checked_client(args.prompt_key):
                print(
                    "Authentication passed. All pilot models listed. No inference dispatched."
                )
        else:
            if args.prompt_key:
                raise Stop("--prompt-key requires --check-auth or --execute")
            print(encode(review(manifest, args.run_id).summary()))
    except Stop as exc:
        raise SystemExit(str(exc)) from None
    except (
        OSError,
        sqlite3.Error,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        httpx2.HTTPError,
        openai.OpenAIError,
        ProviderFailure,
    ):
        # Do not print raw SDK, HTTP headers, local paths or checkpoint contents.
        raise SystemExit(
            "recovery interrupted, inspect local pilot records before retrying"
        ) from None


if __name__ == "__main__":
    main()
