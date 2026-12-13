"""Bounded case execution, durable replay and reporting on the shared ledger."""

import argparse
import fcntl
import json
import re
import sqlite3
import time
from collections import Counter
from contextlib import ExitStack, closing
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .ai.agent import Agent, Decision
from .ai.contracts import DecisionAssessment, ScopedInspection, ScopedInterpretation
from .ai.obligations import audit_fallback_verified, checklist, output_limit
from .ai.output import serialize
from .ai.provider import (
    PRICES,
    SOL,
    Provider,
    ProviderFailure,
    Routing,
    Settings,
    estimate,
    fingerprint,
    request_data,
)
from .ai.semantic import signals, validate_interpretation
from .ai.tools import Evidence, Invalid
from .constraints import compile_problem, interpret
from .domain import ModelUsage
from .evidence import Store, served
from .experiments import comparisons
from .ledger import Attempt, Ledger, Policy, Stop
from .optimize import solve

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT.parent / ".venv" / "pilot" / "phase5d01"
POLICY = Policy(
    run="phase5d01", enabled=True, prices=PRICES, cap=Decimal("2.00"), max_output=2600
)
BENCHMARK_CAP = Fraction("1.50")
GROUP_A_CONTINUATION_CAP = Fraction("0.25")
GROUP_B_CEILING = Fraction("1.10")
GROUP_B_CONTINUATION_CAP = Fraction("0.90")
GROUP_B_CASES = (
    "case_12",
    "case_43",
    "case_62",
    "case_82",
    "case_71",
    "case_639",
    "case_189",
)
# Conservative wire bounds/output caps, followed by planning input/output usage.
LIMITS = {
    "interpret": (26000, 1800, 2600, 1150),
    "assess0": (11500, 750, 2900, 270),
    "recommend": (17000, 1500, 4100, 950),
    "vision0": (13000, 750, 6300, 425),
}
ROUTE = Settings(model=SOL, effort="low", retries=0)
IDENTIFIER = re.compile(r"[a-zA-Z0-9_-]{1,28}\Z")


@dataclass(frozen=True)
class Case:
    key: str
    sample: bool
    family: str
    visual: bool
    input_hash: str
    interpretation_bound: int = 0
    archived_interpretation: str | None = None
    recommendation_only: bool = False
    recommendation_bound: int = 0
    archived_stages: str | None = None
    structured: bool = False
    visual_bound: int = 0
    visual_images: int = 0
    semantic_policy: bool = False
    semantic_output: int = 0
    archived_assessment: bool = False
    assessment_skipped: bool = False
    retry_output: bool = False
    dynamic_visual: bool = False


def describe_case(store, key, sample, family="explicit"):
    b = store.bundle(key)
    visual = "visual" in signals(b)
    assets = (
        {
            str(path.relative_to(store.root)): sha256(path.read_bytes()).hexdigest()
            for o in (*b.observations, *b.peers)
            for path in store.media(o.ad.ad_id)
        }
        if visual
        else {}
    )
    case = Case(key, sample, family, visual, fingerprint([b.stable(), assets]))
    measured = preflight((case,), {sample: store})[key]
    return (
        replace(case, interpretation_bound=measured)
        if isinstance(measured, int)
        else case
    )


def benchmark(real, samples):
    """Freeze coverage from request metadata and source feasibility before model output."""
    inventory = json.loads((ROOT / "research" / "request_inventory.json").read_text())
    families = {row["case_id"]: row["primary_task"] for row in inventory}
    chosen = []

    def pick(store, sample, family, predicate):
        used = {c.key for c in chosen}
        for key in store.requests:
            if key in used or (not sample and families.get(key) != family):
                continue
            b = store.bundle(key)
            if predicate(b):
                chosen.append(describe_case(store, key, sample, family))
                return
        raise Stop(f"no eligible benchmark fixture for {family}")

    def has_pending(b):
        return any(
            o.scope.eligible and o.guardrail.status == "pending" for o in b.observations
        )

    def fully_held(b):
        return (
            solve(compile_problem(b, interpret(b))).best.unallocated
            == b.request.budget_usd
        )

    def straightforward(b):
        return (
            b.request.objective == "cost_per_outcome"
            and len(b.observations) <= 16
            and not (
                has_pending(b)
                or comparisons(b)
                or "visual" in signals(b)
                or bool(set(signals(b)) & {"test", "peer", "authority"})
                or fully_held(b)
            )
            and "reopen" not in b.request.question.lower()
        )

    pick(real, False, "variant efficiency", straightforward)
    pick(
        samples,
        True,
        "complete abstention and maturity",
        lambda b: (
            b.request.objective == "cost_per_outcome"
            and has_pending(b)
            and fully_held(b)
            and {"Northeast", "West Coast"}
            <= {o.scope.region for o in b.observations if o.scope.eligible}
        ),
    )
    pick(real, False, "signed unit terms", lambda b: b.request.objective == "net_value")
    pick(
        samples,
        True,
        "net value and pending alternative",
        lambda b: (
            b.request.objective == "net_value" and has_pending(b) and not fully_held(b)
        ),
    )
    pick(real, False, "minimum evidence", lambda b: not comparisons(b))
    pick(
        real,
        False,
        "local capacity",
        lambda b: any(o.clearance.selected for o in b.observations),
    )
    pick(
        real,
        False,
        "shared cap and draft",
        lambda b: bool(interpret(b).constraints.shared),
    )
    pick(
        real,
        False,
        "served trial and retest",
        lambda b: (
            "visual" in signals(b)
            and bool(comparisons(b))
            and any(served(o) for o in b.observations)
        ),
    )
    pick(
        real,
        False,
        "render authorization",
        lambda b: "visual" in signals(b) and "locked" in b.request.question.lower(),
    )
    pick(
        real,
        False,
        "audit floor",
        lambda b: has_pending(b) and "visual" not in signals(b),
    )
    return chosen


def prior_interpretations(state, cases, store):
    """Select reusable saved interpretations after benchmark membership is frozen."""
    from audit.phase5e import ANCHOR, CONFIRMATION_ANCHOR, VERSION

    original = json.loads(ANCHOR.read_text())
    preserved = json.loads(CONFIRMATION_ANCHOR.read_text())["terminal_files"]
    results = {}
    for case in cases:
        name = f"{VERSION}/{case.key}.result.json"
        if not case.sample or name not in preserved:
            continue
        raw = (state / name).read_bytes()
        if sha256(raw).hexdigest() != preserved[name]:
            raise Stop("archived benchmark checkpoint changed")
        terminal = json.loads(raw)
        if terminal["case"] != case.key or terminal.get("pilot_csv"):
            continue
        b = store.bundle(case.key)
        evidence = Evidence(b)
        initial = next(
            step for step in terminal["trace"] if step.get("tool") == "context"
        )
        event = next(
            step for step in terminal["trace"] if step.get("stage") == "interpret"
        )
        if (
            fingerprint(b.stable()) != original["inputs"][case.key]
            or initial["result"] != evidence.facts
            or event["input_hash"] != fingerprint(evidence.initial())
        ):
            raise Stop("archived benchmark inputs changed")
        parsed = ScopedInterpretation.model_validate(event["output"])
        validate_interpretation(evidence, parsed)
        results[case.key] = parsed
    return results


def stages(case):
    if case.recommendation_only:
        return ("recommend",)
    names = (
        ("assess0", "vision0", "recommend") if case.visual else ("assess0", "recommend")
    )
    if case.archived_assessment or case.assessment_skipped:
        names = tuple(n for n in names if n != "assess0")
    if case.archived_interpretation:
        return names
    return (
        ("interpret", "interpret_retry", *names)
        if case.retry_output
        else ("interpret", *names)
    )


def stage_limits(case, stage):
    if stage == "interpret_retry":
        bound, _, _, _ = stage_limits(case, "interpret")
        return bound + 128, POLICY.max_output, 0, 0
    bound, out, i, o = LIMITS[stage]
    if stage == "interpret" and case.interpretation_bound:
        bound = case.interpretation_bound
    if stage == "interpret" and case.semantic_output:
        out, o = case.semantic_output, case.semantic_output // 2
    if case.archived_interpretation and stage in {"assess0", "recommend"}:
        bound = 18000 if stage == "assess0" else 23000
    if case.recommendation_only and stage == "recommend":
        return case.recommendation_bound or 32000, 1700, 7500, 900
    if case.structured:
        if stage == "recommend":
            bound = (
                30000
                if case.archived_interpretation
                else 26000
                if case.visual
                else 20000
            )
            return bound, 1700, 6800, 900
        if stage == "vision0":
            images = case.visual_images or 6
            return (
                case.visual_bound or 25500,
                1900 if images > 3 else 1100,
                2100 + 1400 * images,
                150 + 115 * images,
            )
        if stage == "assess0":
            bound = (
                18000
                if case.archived_interpretation
                else 15000
                if case.visual
                else 12500
            )
            return bound, 1000, 3800, 400
    return bound, out, i, o


def estimate_cases(cases):
    budget = expected = Fraction()
    tokens = [0, 0]
    for case in cases:
        for stage in stages(case):
            bound, out, i, o = stage_limits(case, stage)
            budget += estimate(SOL, bound, out, write=True)
            expected += estimate(SOL, i, o, write=True)
            tokens[0] += i
            tokens[1] += o
    return {
        "maximum": budget,
        "expected": expected,
        "input": tokens[0],
        "output": tokens[1],
    }


def budget_prefix(cases, available):
    """Conservatively plan a funded prefix of the fixed case order."""
    ready = []
    for case in cases:
        maximum = estimate_cases((case,))["maximum"]
        if maximum > available:
            break
        ready.append(case.key)
        available -= maximum
    return ready


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def read_account(state, *, settled_only=False, policy=None):
    policy = POLICY if policy is None else policy
    uri = (state / "usage.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("begin")
        if db.execute("pragma quick_check").fetchall() != [("ok",)]:
            raise Stop("broken execution ledger")
        runs = db.execute("select run,policy,stopped from runs").fetchall()
        if (
            len(runs) != 1
            or runs[0][:2] != (policy.run, policy.stable())
            or (runs[0][2] and not settled_only)
        ):
            raise Stop("shared ledger policy changed or is frozen")
        rows, outstanding = {}, Fraction()
        for key, raw, held, usage, cost in db.execute(
            "select request, attempt, reserved, usage, cost from calls where run=?",
            (policy.run,),
        ):
            if usage is None and cost is None and settled_only:
                outstanding += Fraction(held)
                continue
            if usage is None or cost is None:
                raise Stop("outstanding reservation requires reconciliation")
            attempt = Attempt.model_validate_json(raw)
            counts = ModelUsage.model_validate_json(usage)
            price = next((p for p in policy.prices if p.model == attempt.model), None)
            if (
                price is None
                or attempt.case != key
                or price.cost(counts) != Fraction(cost)
                or Fraction(cost) > Fraction(held)
            ):
                raise Stop("ledger cost mismatch")
            if key in rows:
                raise Stop("duplicate call stream in shared ledger")
            rows[key] = (counts.model_dump(), Fraction(cost))
        checkpoints = {
            row[0]
            for row in db.execute(
                "select stream from responses where run=?", (policy.run,)
            )
        }
    if not checkpoints <= rows.keys():
        raise Stop("response without a ledger call")
    return rows, checkpoints, outstanding


def accounting(rows, prefix=""):
    return sum(
        (cost for key, (_, cost) in rows.items() if key.startswith(prefix)), Fraction()
    )


class HistoricalStageUnavailable(Stop):
    """The archive cannot answer this case stage with the current inputs."""


class Boundary:
    def __init__(
        self, provider, case, prefix, revision=0, accepted=(), cached=None, carry=None
    ):
        self.provider, self.case, self.prefix = provider, case, prefix
        self.revision, self.accepted, self.fatal = revision, set(accepted), None
        self.cached = cached
        self.carry = carry or {}
        self.stages = set()
        self.history_unavailable = False
        self.image_counts = {}

    def ask(self, key, stage, config, instruction, payload, schema, images=()):
        if key == self.case.key and stage in self.carry:
            answer, previous_input, *proof = self.carry[stage]
            compatible = fingerprint(payload) == previous_input
            if proof and stage == "recommend" and self.case.semantic_policy:
                (previous,) = proof
                comparable = {
                    k: v for k, v in payload.items() if k != "client_obligations"
                }
                if not comparable.get("uncertain"):
                    comparable["uncertain"] = previous["uncertain"]
                    compatible = fingerprint(comparable) == previous_input
            if not isinstance(answer, schema) or not compatible:
                self.fatal = "archived stage no longer matches the verified inputs"
                raise Stop(self.fatal)
            return answer.model_copy(deep=True)
        if key == self.case.key and stage == "interpret" and self.cached is not None:
            if fingerprint(self.cached.stable()) != self.case.archived_interpretation:
                self.fatal = "archived interpretation no longer matches"
                raise Stop(self.fatal)
            return self.cached
        if (
            key != self.case.key
            or stage not in stages(self.case)
            or stage in self.stages
        ):
            self.fatal = "unplanned stage"
            raise Stop(self.fatal)
        self.stages.add(stage)
        self.image_counts[stage] = len(images)
        if self.case.recommendation_only and payload["uncertain"]:
            self.fatal = "recommendation has unresolved prerequisites"
            raise Stop(self.fatal)
        i, o, *_ = stage_limits(self.case, stage)
        config = ROUTE.model_copy(
            update={"input_limit": i, "max_output": o, "images": stage == "vision0"}
        )
        revision = 0 if stage in self.accepted else self.revision
        try:
            stream = f"{self.prefix}{self.case.key}.r{revision}"
            try:
                return self.provider.ask(
                    stream, stage, config, instruction, payload, schema, images
                )
            except ProviderFailure as exc:
                events = getattr(self.provider, "events", [])
                event = events[-1] if isinstance(events, list) and events else {}
                if not (
                    stage == "interpret"
                    and self.case.retry_output
                    and str(exc) == "incomplete"
                    and event.get("stream") == f"{stream}.{stage}"
                    and event.get("incomplete_reason") == "max_output_tokens"
                    and "cost" in event
                ):
                    raise
                retry_bound, limit, *_ = stage_limits(self.case, "interpret_retry")
                self.stages.add("interpret_retry")
                self.image_counts["interpret_retry"] = 0
                return self.provider.ask(
                    stream,
                    "interpret_retry",
                    config.model_copy(
                        update={"input_limit": retry_bound, "max_output": limit}
                    ),
                    instruction
                    + " Keep only the decision-changing semantic additions.",
                    payload,
                    schema,
                    (),
                )
        except HistoricalStageUnavailable as exc:
            self.history_unavailable = True
            self.fatal = str(exc)
            raise
        except Stop as exc:
            self.fatal = str(exc)
            raise
        except ProviderFailure as exc:
            # No usage on a transport error means an outstanding reservation.
            # Systemic request/schema faults must stop before another paid call.
            if str(exc) not in {
                "input_envelope",
                "incomplete",
                "refusal",
                "failed_response",
                "malformed_output",
            }:
                self.fatal = str(exc)
            raise


def mandatory_inspections(bundle):
    question = bundle.request.question.lower()
    eligible = [o for o in bundle.observations if o.scope.eligible]
    if "must run in full" in question:
        rows = eligible
    elif "served" in signals(bundle):
        trial_deliveries = {
            delivery
            for trial in comparisons(bundle)
            for arm in trial.arms
            for delivery in arm.deliveries
        }
        rows = [o for o in eligible if o.key in trial_deliveries and served(o)]
        if len(rows) != len(trial_deliveries):
            raise Stop("a required trial delivery lacks an eligible served window")
    else:
        rows = []
    if not 1 <= len(rows) <= 3 or any(len(o.ad.assets) != 1 for o in rows):
        raise Stop("visual benchmark needs a bounded, unambiguous asset plan")
    return tuple(
        ScopedInspection(delivery=o.key, position=1, target_ms=None, crop=None)
        for o in rows
    )


def case_agent(
    case, store, boundary, cache, bundle, *, recover=False, recovery_extension=False
):
    route = Routing(
        routine=ROUTE,
        complex=ROUTE,
        rounds=1,
        repairs=0,
        max_escalations=0,
        max_visual=int(case.visual),
    )
    return Agent(
        boundary,
        store,
        route,
        cache=cache,
        decision_policy=True,
        structured_recommendation=case.recommendation_only or case.structured,
        semantic_policy=case.semantic_policy,
        compact_interpretation=bool(case.semantic_output),
        keep_assessment=case.archived_assessment,
        recover=recover,
        recovery_extension=recovery_extension,
        required_inspections=(
            mandatory_inspections(bundle)
            if case.structured and case.visual and not case.dynamic_visual
            else ()
        ),
    )


def plan_case(case, store, boundary, cache, *, recover=False, recovery_extension=False):
    bundle = store.bundle(case.key)
    return case_agent(
        case,
        store,
        boundary,
        cache,
        bundle,
        recover=recover,
        recovery_extension=recovery_extension,
    ).decide(bundle)


def visual_preflight(case, store):
    """Prepare the exact charged images and verify the normal vision wire without dispatch."""

    class Dry:
        def ask(self, stream, stage, config, instruction, payload, schema, images):
            if stage != "vision0":
                raise Stop("unexpected visual preflight stage")
            _, output, *_ = stage_limits(
                replace(case, visual_images=len(images)), stage
            )
            config = config.model_copy(update={"max_output": output})
            _, self.bound = request_data(config, instruction, payload, schema, images)
            self.views = payload["views"]
            raise Stop("offline visual request captured")

    bundle = store.bundle(case.key)
    dry = Dry()
    agent = case_agent(case, store, Boundary(dry, case, "dry."), {}, bundle)
    agent.e = Evidence(bundle)
    try:
        agent.inspect_many(agent.required_inspections, 0)
    except Stop as exc:
        if str(exc) != "offline visual request captured":
            raise
    return {"input_bound": dry.bound, "views": dry.views}


def preflight(cases, stores, cached=None, carry=None, *, with_stage=False):
    class Dry:
        bound = None
        stage = None

        def ask(self, stream, stage, config, instruction, payload, schema, images):
            _, self.bound = request_data(config, instruction, payload, schema, images)
            self.stage = stage
            raise Stop("offline preflight boundary")

    checks = {}
    for case in cases:
        dry = Dry()
        boundary = Boundary(
            dry,
            case,
            "dry.",
            cached=(cached or {}).get(case.key),
            carry=(carry or {}).get(case.key),
        )
        result = plan_case(case, stores[case.sample], boundary, {})
        checks[case.key] = (
            ((dry.stage, dry.bound) if with_stage else dry.bound)
            if dry.bound
            else result.reasons
        )
    return checks


def group_a_carry(state, stores):
    """Load exact prior responses whose request and case inputs can be replayed."""
    directory = state / "phase6" / "benchmark-A"
    manifest = json.loads((directory / "manifest.json").read_text())
    cases = benchmark(stores[False], stores[True])[:3]
    prefix = "phase6-benchmark.A."
    if manifest["prefix"] != prefix or [
        (case["key"], case["input_hash"]) for case in manifest["cases"]
    ] != [(c.key, c.input_hash) for c in cases]:
        raise Stop("Group A original request set or evidence changed")
    prior = prior_interpretations(state, cases, stores[True])
    read_account(state)
    uri = (state / "usage.sqlite").resolve().as_uri() + "?mode=ro"
    carry, continuation = {}, []
    schemas = {"interpret": ScopedInterpretation, "assess0": DecisionAssessment}
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for case in cases:
            file = directory / f"{case.key}.r0.json"
            saved = json.loads(file.read_text())
            if (
                saved["key"] != case.key
                or saved["revision"] != 0
                or saved["input_hash"] != case.input_hash
                or saved["fatal"]
            ):
                raise Stop("Group A original case checkpoint changed")
            if saved["decision"]["status"] == "PASS":
                continue
            steps = {t["stage"]: t for t in saved["decision"]["trace"] if "stage" in t}
            retained = {}
            for stage, schema in schemas.items():
                if stage not in steps or "output" not in steps[stage]:
                    if stage == "interpret":
                        raise Stop("no saved interpretation")
                    continue
                step = steps[stage]
                if stage == "interpret" and case.key in prior:
                    answer = prior[case.key]
                else:
                    events = [e for e in saved["events"] if e.get("stage") == stage]
                    stream = f"{prefix}{case.key}.r0.{stage}"
                    db_row = db.execute(
                        "select hash,result from responses where run=? and stream=?",
                        (POLICY.run, stream),
                    ).fetchone()
                    if (
                        len(events) != 1
                        or events[0]["stream"] != stream
                        or events[0]["status"] != "completed"
                        or not db_row
                        or db_row[0] != events[0]["request"]
                    ):
                        raise Stop("saved Group A stage does not match the ledger")
                    answer = schema.model_validate_json(db_row[1])
                if answer.model_dump(mode="json") != step["output"]:
                    raise Stop("saved Group A response differs from the trace")
                retained[stage] = (answer, step["input_hash"])
            carry[case.key] = retained
            continuation.append(
                replace(
                    case,
                    recommendation_only=True,
                    archived_interpretation=fingerprint(
                        retained["interpret"][0].stable()
                    ),
                    archived_stages=fingerprint(
                        {
                            key: [value.stable(), digest]
                            for key, (value, digest) in retained.items()
                        }
                    ),
                )
            )
    checks = preflight(continuation, stores, carry=carry)
    if any(not isinstance(value, int) for value in checks.values()):
        raise Stop("saved stages cannot reach a recommendation-only continuation")
    return [replace(c, recommendation_bound=checks[c.key]) for c in continuation], carry


def group_b_history(
    state,
    stores,
    name="B",
    *,
    production_policy=None,
    recover=False,
    on_dispatch=None,
    only=None,
    preserve=None,
):
    """Authenticate archived replies by replaying the exact original dispatches."""
    from .ai.provider import VERSION

    production = production_policy is not None
    policy = production_policy if production else POLICY
    directory = (
        state / "phase6" / ("production-500" if production else f"benchmark-{name}")
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    cases = [Case(**c) for c in manifest["cases"]]
    prefix = "phase6-production-500." if production else f"phase6-benchmark.{name}."
    if production:
        keys = [c.key for c in cases]
        valid_cases = (
            len(keys) == len(set(keys)) == 500
            and set(keys) == set(stores[False].requests)
            and not any(
                c.sample or c.archived_interpretation or c.retry_output for c in cases
            )
        )
    elif name == "B":
        valid_cases = tuple(c.key for c in cases) == GROUP_B_CASES
    else:
        valid_cases = (
            name == "fresh15"
            and len({c.key for c in cases}) == 15
            and not any(c.sample for c in cases)
        )
    if manifest["prefix"] != prefix or not valid_cases:
        raise Stop("unexpected replay identity")
    ledger, _, _ = read_account(state, policy=policy)
    cached = {} if production else prior_interpretations(state, cases, stores[True])
    history = []
    uri = (state / "usage.sqlite").resolve().as_uri() + "?mode=ro"

    class Archive:
        def __init__(self, db, saved, case):
            self.db, self.case = db, case
            self.events = {event["stage"]: event for event in saved["events"]}
            self.traces = {
                t["stage"]: t for t in saved["decision"]["trace"] if "validation" in t
            }
            self.replies = {}
            self.payloads = {}
            if len(self.events) != len(saved["events"]):
                raise Stop("duplicate archived Group B stage")

        def ask(self, stream, stage, cfg, prompt, payload, schema, images):
            event = self.events.get(stage)
            step = self.traces.get(stage)
            args, _ = request_data(cfg, prompt, payload, schema, images)
            identity = fingerprint([VERSION, cfg.stable(), args])
            if event and (
                step is None
                or stream + "." + stage != event["stream"]
                or event["stream"] not in ledger
            ):
                raise Stop("archive dispatch ledger mismatch")
            compatible = event is not None and (
                fingerprint(payload) == step["input_hash"]
                and identity == event["request"]
            )
            if event and not compatible and not recover:
                raise Stop("Group B replay differs from its settled dispatch")
            if on_dispatch:
                replacement = on_dispatch(
                    self.case, stage, cfg, prompt, payload, schema, images
                )
                if replacement is not None:
                    return replacement
            if not event:
                raise HistoricalStageUnavailable(f"{stage} has no saved response")
            if not compatible:
                raise HistoricalStageUnavailable(
                    f"{stage} archived response incompatible"
                )
            row = self.db.execute(
                "select hash,result from responses where run=? and stream=?",
                (policy.run, event["stream"]),
            ).fetchone()
            if event["status"] == "incomplete" and row is None:
                raise ProviderFailure("incomplete")
            if event["status"] != "completed" or not row or row[0] != event["request"]:
                raise Stop("Group B response ledger mismatch")
            reply = schema.model_validate_json(row[1])
            if reply.model_dump(mode="json") != step["output"]:
                raise Stop("Group B checkpoint reply differs from its ledger")
            self.replies[stage] = (reply, step["input_hash"])
            self.payloads[stage] = deepcopy(payload)
            return reply

    with closing(sqlite3.connect(uri, uri=True)) as db:
        for case in cases:
            if only is not None and case.key not in only:
                continue
            store = stores[case.sample]
            saved = json.loads((directory / f"{case.key}.r0.json").read_text())
            if (
                saved["key"] != case.key
                or saved["revision"] != 0
                or saved["fatal"]
                or saved["input_hash"] != case.input_hash
                or describe_case(store, case.key, case.sample).input_hash
                != case.input_hash
            ):
                raise Stop("Group B checkpoint or current sources changed")
            archive = Archive(db, saved, case)
            boundary = Boundary(archive, case, prefix, cached=cached.get(case.key))
            decision = plan_case(
                case,
                store,
                boundary,
                {},
                recover=recover,
                recovery_extension=preserve is not None and case.key not in preserve,
            )
            extra = boundary.stages - archive.events.keys()
            absent = (
                len(extra) == 1
                and boundary.fatal == f"{next(iter(extra))} has no saved response"
            )
            # A replaced (or separately restored) stage can advance the case
            # beyond more than one stage absent from the original run.
            recoverable_drift = boundary.history_unavailable or boundary.fatal is None
            if not (recover and recoverable_drift) and (
                not archive.events.keys() <= boundary.stages
                or (not absent and (boundary.fatal or extra))
            ):
                raise Stop(
                    f"{case.key} historical replay: {boundary.fatal or 'dispatch set changed'}"
                )
            history.append((case, decision, archive.replies, archive.payloads))
    return history


def group_b_continuation(state, stores, retry_output=False):
    class Offline:
        def ask(self, *args):
            raise Stop("new inference required")

    cases, cached, carry, preserved = [], {}, {}, {}
    for original, decision, replies, payloads in group_b_history(state, stores):
        if decision.status == "PASS":
            preserved[original.key] = decision
            continue
        store = stores[original.sample]
        bundle = store.bundle(original.key)
        case = replace(
            original, semantic_policy=True, archived_assessment="assess0" in replies
        )
        if (archived := replies.get("interpret")) is not None:
            parsed = archived[0]
            cached[case.key] = parsed
            case = replace(case, archived_interpretation=fingerprint(parsed.stable()))
        else:
            case = replace(
                case,
                archived_interpretation=None,
                interpretation_bound=0,
                semantic_output=output_limit(bundle, checklist(bundle)),
                retry_output=retry_output,
            )
        retained = {
            stage: value for stage, value in replies.items() if stage == "assess0"
        }
        carry[case.key] = retained
        case = replace(
            case,
            archived_stages=fingerprint(
                {
                    stage: [answer.stable(), digest]
                    for stage, (answer, digest) in retained.items()
                }
            ),
        )
        first = preflight([case], stores, cached, carry, with_stage=True)[case.key]
        if not isinstance(first, tuple) and case.archived_assessment:
            carry[case.key] = {}
            case = replace(case, archived_assessment=False, archived_stages=None)
            first = preflight([case], stores, cached, carry, with_stage=True)[case.key]
        if not isinstance(first, tuple):
            if not case.archived_interpretation:
                raise Stop("compact preflight failed")
            # The reply was genuine but cannot satisfy the validated semantics.
            cached.pop(case.key)
            carry[case.key] = {}
            case = replace(
                case,
                archived_interpretation=None,
                interpretation_bound=0,
                archived_assessment=False,
                archived_stages=None,
                semantic_output=output_limit(bundle, checklist(bundle)),
                retry_output=retry_output,
            )
            first = preflight([case], stores, cached, carry, with_stage=True)[case.key]
            if not isinstance(first, tuple):
                raise Stop("compact preflight failed after incompatible archive")
        if case.semantic_output:
            case = replace(case, interpretation_bound=first[1])
        if first[0] == "recommend" and not case.archived_assessment:
            case = replace(case, assessment_skipped=True)
        if (
            first[0] == "recommend"
            and "recommend" in replies
            and audit_fallback_verified(bundle)
            and payloads["recommend"].get("uncertain")
            == [
                "confirm evidence_selection",
                "applicable approval unresolved",
                "check rollout",
            ]
        ):
            retained_recommendation = {
                **carry[case.key],
                "recommend": (*replies["recommend"], payloads["recommend"]),
            }
            boundary = Boundary(
                Offline(),
                case,
                "offline.",
                cached=cached.get(case.key),
                carry=retained_recommendation,
            )
            recovered = plan_case(case, store, boundary, {})
            if recovered.status == "PASS":
                preserved[case.key] = recovered
                cached.pop(case.key, None)
                carry.pop(case.key)
                continue
        cases.append(case)
    cases.sort(key=lambda c: (len(stages(c)), estimate_cases([c])["maximum"]))
    return cases, cached, carry, preserved


FRESH_FAMILIES = (
    ("variant efficiency",) * 3,
    ("minimum evidence", "local capacity", "audit floor"),
    ("signed unit terms", "fixed economics", "shared cap and draft"),
    ("element attribution", "trial transfer", "assignment audit"),
    ("served trial and retest",) * 3,
)


def fresh_benchmark(state, store):
    """Select an outcome-blind cohort, excluding both pilots' prior dispatches."""
    manifest = state / "phase6" / "benchmark-fresh15" / "manifest.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text())
        cases = [Case(**item) for item in data["cases"]]
        if (
            data["prefix"] != "phase6-benchmark.fresh15."
            or len({c.key for c in cases}) != len(cases)
            or len(cases) != 15
            or any(
                c.sample
                or c.key not in store.requests
                or describe_case(store, c.key, False).input_hash != c.input_hash
                for c in cases
            )
        ):
            raise Stop("fresh benchmark manifest or evidence changed")
        return cases
    inventory = json.loads((ROOT / "research" / "request_inventory.json").read_text())
    seen = set()
    for path in state.parent.glob("*/usage.sqlite"):
        uri = path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            for (stream,) in db.execute("select request from calls"):
                if not stream.startswith("phase6-benchmark.fresh15."):
                    seen.update(re.findall(r"\bcase_\d+\b", stream))
    cases = []
    for group in FRESH_FAMILIES:
        for family in group:
            for row in inventory:
                key = row["case_id"]
                if row["primary_task"] != family or key in seen:
                    continue
                bundle = store.bundle(key)
                visual = "visual" in signals(bundle)
                if visual != (
                    family in {"served trial and retest", "render authorization"}
                ):
                    continue
                if visual:
                    try:
                        mandatory_inspections(bundle)
                    except Stop:
                        continue
                case = replace(
                    describe_case(store, key, False, family),
                    structured=True,
                    semantic_policy=True,
                    interpretation_bound=0,
                    semantic_output=output_limit(bundle, checklist(bundle)),
                )
                bound = preflight([case], {False: store})[key]
                if not isinstance(bound, int):
                    raise Stop(
                        f"fresh case {key} failed compact interpretation preflight"
                    )
                cases.append(replace(case, interpretation_bound=bound))
                seen.add(key)
                break
            else:
                raise Stop(f"no unused eligible request in {family}")
    # Interleave families so a budget pause retains diverse coverage.
    return [cases[group * 3 + position] for position in range(3) for group in range(5)]


def attempts(directory, cases):
    results = {}
    for case in cases:
        for revision in (0, 1):
            path = directory / f"{case.key}.r{revision}.json"
            if path.is_file():
                item = json.loads(path.read_text())
                if (
                    item["key"] != case.key
                    or item["input_hash"] != case.input_hash
                    or item["revision"] != revision
                ):
                    raise Stop("checkpoint identity changed")
                results[case.key] = item
    return results


def report(
    directory, cases, results, account, prefix, responses, outstanding=Fraction()
):
    usage, costs, outcomes, per_stage, failures = (
        Counter(),
        Fraction(),
        Counter(),
        {},
        Counter(),
    )
    complete = []
    rows = []
    for case in cases:
        item = results.get(case.key)
        if item is None:
            rows.append(
                {
                    "key": case.key,
                    "status": "NOT_ATTEMPTED",
                    "reasons": ["dispatch paused"],
                }
            )
            continue
        decision = Decision(**item["decision"])
        outcomes[decision.outcome] += 1
        failures.update(decision.reasons)
        counts = Counter(
            t["stage"] for t in decision.trace if t.get("validation") == "accepted"
        )
        for stage in counts:
            per_stage[stage] = per_stage.get(stage, 0) + 1
        rows.append(
            {
                "key": case.key,
                "status": decision.outcome,
                "reasons": decision.reasons,
                "latency_ms": item["latency_ms"],
                "accepted_stages": sorted(counts),
                "archived_interpretation_reused": bool(case.archived_interpretation),
                "independent_numeric": next(
                    (
                        all(check["status"] == "PASS" for check in t["checks"])
                        for t in decision.trace
                        if t.get("stage") == "independent_verification"
                    ),
                    None,
                ),
                "independent_failed": any(
                    check["status"] == "FAIL"
                    for t in decision.trace
                    if t.get("stage") == "independent_verification"
                    for check in t["checks"]
                ),
                "independent_review": "pending" if decision.row else "not reached",
            }
        )
        if decision.outcome != "REVIEW_REQUIRED":
            complete.append(decision)
        changes = any(
            t.get("normalized_terms")
            or t.get("stage") == "recommendation_exclusions"
            or (
                t.get("stage") == "recommendation_grounding"
                and any(
                    a["mode"] not in {"reference", "verified literal"}
                    for a in t["adjustments"]
                )
            )
            for t in decision.trace
        )
        rows[-1].update(
            first_pass_accepted=decision.status == "PASS" and item["revision"] == 0,
            deterministic_recovery=decision.status == "PASS" and bool(changes),
            manual_review_pending=decision.outcome == "REVIEW_REQUIRED",
            provider_errors=[
                event["status"]
                for event in item["events"]
                if event["status"] not in {"completed", "resumed", "reserved"}
            ],
        )
    by_stage = {name: Counter() for name in (*LIMITS, "repair")}
    event_usage = {
        e["stream"]: e
        for r in (0, 1)
        for case in cases
        if (path := directory / f"{case.key}.r{r}.json").is_file()
        for e in json.loads(path.read_text())["events"]
        if "usage" in e
    }
    attempted_ids = {row["key"] for row in rows if row["status"] != "NOT_ATTEMPTED"}
    successful = 0
    selected = {c.key for c in cases}
    for stream, (tokens, cost) in account.items():
        if not stream.startswith(prefix) or stream.split(".")[-3] not in selected:
            continue
        successful += stream in responses
        stage = stream.rsplit(".", 1)[1]
        stage_data = by_stage.setdefault(
            "repair" if "_fix" in stage else stage, Counter()
        )
        stage_data.update(tokens)
        stage_data["calls"] += 1
        stage_data["usd"] += cost
        event = event_usage.get(stream, {})
        if event.get("reasoning_tokens") is not None:
            stage_data["reasoning_tokens"] += event["reasoning_tokens"]
            stage_data["reasoning_reported_calls"] += 1
        if "images" in event:
            stage_data["images"] += event["images"]
            stage_data["image_count_reported_calls"] += 1
        usage.update(tokens)
        costs += cost
    for detail in by_stage.values():
        detail["usd"] = float(detail["usd"])
    grounding_reasons = (
        "unsupported",
        "unretrieved citation",
        "incorrect",
        "comparison not in",
        "unresolved numerical",
        "numerical reference",
    )
    visual_failures = sum(
        any(
            reason.startswith(
                (
                    "visual budget",
                    "invalid inspection",
                    "missing visual",
                    "missing frame",
                    "wrong crop",
                    "unauthorized visual",
                    "inspection position",
                )
            )
            for reason in row["reasons"]
        )
        or any(
            t.get("stage", "").startswith("vision")
            and t.get("validation") not in {None, "accepted"}
            for t in results.get(row["key"], {}).get("decision", {}).get("trace", [])
        )
        for row in rows
    )
    duration = sum(row["latency_ms"] for row in rows if "latency_ms" in row)
    stats = {
        "cases": rows,
        "attempted": len(attempted_ids),
        "complete_live_predictions": len(complete),
        "positive_allocations": outcomes["VERIFIED_POSITIVE_ALLOCATION"],
        "supported_abstentions": outcomes["VERIFIED_ABSTENTION"],
        "first_pass_production_acceptance": sum(
            x.get("first_pass_accepted", False) for x in rows
        ),
        "deterministically_recovered_live_predictions": sum(
            x.get("deterministic_recovery", False) for x in rows
        ),
        "manual_review_pending": [
            x["key"] for x in rows if x.get("manual_review_pending")
        ],
        "manual_engineering_interventions": sorted(
            key for key, item in results.items() if item["revision"]
        ),
        "offline_recovery_in_live_totals": 0,
        "independent_verification_failures": sum(
            x.get("independent_failed", False) for x in rows
        ),
        "evidence_grounding_failures": sum(
            any(r.startswith(grounding_reasons) for r in x["reasons"]) for x in rows
        ),
        "visual_reasoning_failures": visual_failures,
        "independent_visual_review_pending": [
            x["key"]
            for x in rows
            if "visual truth and approval need independent inspection" in x["reasons"]
        ],
        "provider_errors": dict(
            Counter(e for row in rows for e in row.get("provider_errors", []))
        ),
        "execution_duration_ms": duration,
        "provider_calls": sum(d["calls"] for d in by_stage.values()),
        "successful_provider_calls": successful,
        "outstanding_shared_reservations_usd": float(outstanding),
        "accepted_stages": per_stage,
        "outcomes": outcomes,
        "review_reasons": failures,
        "unsupported_claim_cases": sum(
            any(
                "unsupported" in r
                or "unretrieved citation" in r
                or "comparison not in" in r
                for r in x["reasons"]
            )
            for x in rows
        ),
        "hard_constraint_failure_cases": sum(
            x["decision"]["status"] == "FAIL" for x in results.values()
        ),
        "independently_verified_complete": 0,
        "independent_numeric_passes": sum(
            x.get("independent_numeric") is True for x in rows
        ),
        "repair_attempts": by_stage["repair"]["calls"],
        "manual_escalation_candidates": [
            row["key"]
            for row in rows
            if row.get("independent_numeric")
            and any(
                r.startswith("unresolved source interpretation") for r in row["reasons"]
            )
        ],
        "tokens": usage,
        "by_stage": by_stage,
        "usd": float(costs),
        "average_usd_per_attempt": float(costs / len(attempted_ids))
        if attempted_ids
        else None,
        "average_usd_per_internal_pass": float(costs / len(complete))
        if complete
        else None,
        "average_usd_per_verified_live_csv": float(costs / len(complete))
        if complete
        else None,
        "average_usd_per_independently_verified_plan": None,
        "average_tokens_per_attempt": (
            sum(usage.values()) / len(attempted_ids) if attempted_ids else None
        ),
        "mean_case_latency_ms": (
            duration / len(attempted_ids) if attempted_ids else None
        ),
    }
    save(directory / "usage.json", stats)
    with (directory / "verified_rows.csv").open("w", newline="") as f:
        serialize(f, complete)
    if len(complete) == len(cases):
        (directory / "output.csv").write_bytes(
            (directory / "verified_rows.csv").read_bytes()
        )
    lines = [
        "# Batch verification",
        "",
        "Internal checks. Independent review remains pending.",
        "",
        "| Case | Status | Reason |",
        "|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['key']} | {row['status']} | {', '.join(row['reasons']).replace('|', '/')} |"
        )
    (directory / "evaluation.md").write_text("\n".join(lines) + "\n")
    return stats


def output_limited(item):
    return any(
        e.get("status") == "incomplete"
        and e.get("incomplete_reason") == "max_output_tokens"
        for e in item["events"]
    )


def execute(
    state,
    directory,
    cases,
    stores,
    *,
    prefix,
    authorized,
    client,
    retry=False,
    benchmark=False,
    cached=None,
    carry=None,
):
    """Execute only with an explicit cap and an already authorized client."""
    if authorized <= 0 or client is None:
        raise Stop("missing execution authorization")
    directory.mkdir(parents=True, exist_ok=True)
    source_hashes = {
        str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
        for path in sorted((ROOT / "campaign").rglob("*.py"))
    }
    manifest = {
        "version": 1,
        "cases": [asdict(c) for c in cases],
        "prefix": prefix,
        "code": source_hashes,
        "limits": {k: list(v) for k, v in LIMITS.items()},
    }
    path = directory / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise Stop("batch manifest drift")
    else:
        save(path, manifest)
    ledger = Ledger(state / "usage.sqlite", POLICY)
    if POLICY.run == "production-500":
        Provider(ledger)
    cache = {}
    results = attempts(directory, cases)
    if any(item.get("fatal") for item in results.values()):
        raise Stop("a saved systemic failure requires reconciliation")
    for case in cases:
        previous = results.get(case.key)
        if previous and (
            not retry
            or previous["decision"]["status"] == "PASS"
            or previous["revision"]
            or POLICY.run == "production-500"
            and not output_limited(previous)
        ):
            continue
        if retry and previous is None:
            continue
        revision = int(previous is not None)
        account, saved, _ = read_account(state)
        needed = estimate_cases([case])["maximum"]
        stream_prefix = prefix + case.key + f".r{revision}."
        complete_cost = sum(
            estimate(SOL, *stage_limits(case, k.rsplit(".", 1)[1])[:2], write=True)
            for k in saved
            if k.startswith(stream_prefix) and k.rsplit(".", 1)[1] in stages(case)
        )
        needed -= complete_cost
        overall = accounting(account)
        if (
            overall + needed > Fraction(POLICY.cap)
            or accounting(account, prefix) + needed > authorized
            or benchmark
            and accounting(account, "phase6-benchmark.") + needed > BENCHMARK_CAP
        ):
            stats = report(directory, cases, results, account, prefix, saved)
            if case.structured:
                return {
                    "status": "BUDGET_PAUSED",
                    "next_case": case.key,
                    "attempted": stats["attempted"],
                    "needed_usd": float(needed),
                }
            return {
                "systemic_stop": "insufficient authorized budget",
                "attempted": stats["attempted"],
            }
        if any(k.startswith(stream_prefix) and k not in saved for k in account):
            raise Stop("settled call lacks replay-safe response")
        accepted = (
            [
                t["stage"]
                for t in previous["decision"]["trace"]
                if t.get("validation") == "accepted"
            ]
            if previous
            else []
        )
        provider = Provider(ledger, enabled=True, client=client)
        boundary = Boundary(
            provider,
            case,
            prefix,
            revision,
            accepted,
            (cached or {}).get(case.key),
            (carry or {}).get(case.key),
        )
        start = time.monotonic()
        try:
            decision = plan_case(case, stores[case.sample], boundary, cache)
        except (RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
            boundary.fatal = (
                str(exc)
                if isinstance(exc, Stop)
                else "dataset changed during execution"
                if str(exc) == "dataset changed, reopen store"
                else "dataset or execution state failed validation"
            )
            decision = Decision("FAIL", [boundary.fatal], [], {})
        item = {
            "key": case.key,
            "input_hash": case.input_hash,
            "revision": revision,
            "decision": asdict(decision),
            "events": [
                {**event, "images": boundary.image_counts[event["stage"]]}
                if event.get("stage") in boundary.image_counts
                else event
                for event in provider.events
            ],
            "latency_ms": round((time.monotonic() - start) * 1000),
            "fatal": boundary.fatal
            or (
                "corrupted evidence bundle"
                if decision.reasons == ["unsafe bundle"]
                else None
            ),
        }
        save(directory / f"{case.key}.r{revision}.json", item)
        results[case.key] = item
        if item["fatal"]:
            # Preserve the case result before checking for an unsettled provider charge.
            save(
                directory / "stopped.json", {"case": case.key, "reason": item["fatal"]}
            )
            finished, responses, outstanding = read_account(state, settled_only=True)
            report(directory, cases, results, finished, prefix, responses, outstanding)
            return {"systemic_stop": item["fatal"], "case": case.key}
    account, responses, _ = read_account(state)
    stats = report(directory, cases, results, account, prefix, responses)
    return {"attempted": stats["attempted"], "outcomes": stats["outcomes"]}


class SavedStages:
    """Read model replies only. Never consume saved allocations or generated rows."""

    def __init__(self, source, case):
        paths = [source / f"{case.key}.r{n}.json" for n in (0, 1)]
        records = [json.loads(p.read_text()) for p in paths if p.is_file()]
        if not records or any(
            r["key"] != case.key or r["input_hash"] != case.input_hash for r in records
        ):
            raise Stop("wrong archived input")
        self.events = [event for r in records for event in r["events"]]
        self.steps = {
            t["stage"]: t for t in records[-1]["decision"]["trace"] if "input_hash" in t
        }
        self.key = case.key

    def ask(self, key, stage, config, instruction, payload, schema, images=()):
        from .ai.provider import VERSION

        step = self.steps.get(stage)
        if not step or "output" not in step:
            if step and step.get("validation") == "incomplete":
                raise ProviderFailure("incomplete")
            raise HistoricalStageUnavailable(f"{stage} has no saved response")
        if (
            key != self.key
            or step["prompt"] != VERSION
            or step["model"] != config.model
            or fingerprint(payload) != step["input_hash"]
        ):
            raise HistoricalStageUnavailable(f"{stage} archived response incompatible")
        return schema.model_validate(step["output"])


def offline_production(source, target):
    """Repeat the actual agent with strictly input-bound cached model responses."""
    manifest = json.loads((source / "manifest.json").read_text())
    previous = json.loads((source / "usage.json").read_text())
    ledger_rows = {}
    responses = set()
    if previous.get("release_status") == "diagnostic":
        from audit.recovery import STATE as original_state
        from audit.recovery import bind_policy

        ledger_rows, responses, _ = read_account(original_state, policy=bind_policy())
        if (
            len(ledger_rows) != previous["provider_calls"]
            or float(accounting(ledger_rows)) != previous["usd"]
        ):
            raise Stop("diagnostic accounting changed")
    events = {}
    cases = [Case(**c) for c in manifest["cases"]]
    decisions = []
    with Store() as store:
        if (
            len(cases) != 500
            or set(store.requests) != {c.key for c in cases}
            or any(c.sample for c in cases)
        ):
            raise Stop("scored inputs required")
        target.mkdir(parents=True)
        save(target / "manifest.json", manifest)
        for case in cases:
            if describe_case(store, case.key, False).input_hash != case.input_hash:
                raise Stop("release evidence changed")
            cache = SavedStages(source, case)
            found = {event["stream"] for event in cache.events}
            for stream, (counts, cost) in ledger_rows.items():
                if stream not in found and case.key in stream.split("."):
                    cache.events.append(
                        {
                            "stream": stream,
                            "stage": stream.rsplit(".", 1)[1],
                            "status": "completed"
                            if stream in responses
                            else "settled without cached response",
                            "usage": counts,
                            "cost": float(cost),
                            "origin": "reconciled from settled ledger",
                        }
                    )
            for event in cache.events:
                if event["stream"] in events:
                    raise Stop("duplicate accounting stream")
                events[event["stream"]] = event
            bundle = store.bundle(case.key)
            if (
                case.key in previous["reused_prior_benchmark_calls"]
                and "header" in cache.steps["interpret"]["output"]
            ):
                case = replace(
                    case,
                    semantic_output=0,
                    archived_assessment="assess0" in cache.steps,
                )
            agent = case_agent(
                case, store, cache, {}, bundle, recover=True, recovery_extension=True
            )
            d = agent.decide(bundle)
            if not d.row:
                d = agent.factual_decision(bundle, d)
            if not d.row or d.row["case_id"] != case.key:
                raise Stop(f"{case.key} incomplete plan")
            decisions.append(d)
            save(
                target / f"{case.key}.r0.json",
                {
                    "key": case.key,
                    "input_hash": case.input_hash,
                    "revision": 0,
                    "decision": asdict(d),
                    "events": cache.events,
                },
            )
    with (target / "output.csv").open("x", encoding="utf-8", newline="") as stream:
        serialize(stream, decisions, predictions=True)
    usage = {
        k: previous[k]
        for k in (
            "provider",
            "model",
            "attempted",
            "tokens",
            "provider_calls",
            "successful_provider_calls",
            "outstanding_shared_reservations_usd",
            "usd",
            "by_stage",
            "reused_prior_benchmark_calls",
        )
    }
    tokens = Counter(usage["tokens"])
    expense = Decimal(str(usage["usd"]))
    calls = usage["provider_calls"]
    for streams in usage["reused_prior_benchmark_calls"].values():
        for item in streams.values():
            expense += Decimal(str(item["settled_usd"]))
            tokens.update(item["tokens"])
            calls += 1
    if len(events) != calls:
        raise Stop("incomplete historical call accounting")
    usage.update(
        historical_status_counts=Counter(event["status"] for event in events.values()),
        continuation_calls=sum(key.startswith("phase8-v1.") for key in events),
        repeated_case_stages=sum(
            n - 1
            for n in Counter(
                (
                    next(x for x in key.split(".") if x.startswith("case_")),
                    event["stage"],
                )
                for key, event in events.items()
            ).values()
        ),
        release_status="generated",
        generated=len(decisions),
        new_calls=0,
        new_usd=0,
        agent_status=Counter(d.status for d in decisions),
        full_history_including_benchmark={
            "calls": calls,
            "input_tokens": sum(tokens.values()) - tokens["output"],
            "output_tokens": tokens["output"],
            "total_tokens": sum(tokens.values()),
            "average_tokens": sum(tokens.values()) / len(cases),
            "estimated_usd": float(expense),
            "average_usd": float(expense / len(cases)),
        },
    )
    save(target / "usage.json", usage)
    return usage["agent_status"]


def main():
    original_state, original_policy = STATE, POLICY
    try:
        run_cli()
    finally:
        globals().update(STATE=original_state, POLICY=original_policy)


def run_cli():
    global STATE, POLICY
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--benchmark", choices=("A", "B", "all"))
    selection.add_argument("--continue-group-a", action="store_true")
    selection.add_argument("--continue-group-b", action="store_true")
    selection.add_argument("--benchmark-fresh15", action="store_true")
    selection.add_argument("--case", action="append")
    selection.add_argument("--samples", action="store_true")
    selection.add_argument("--stratified", action="store_true")
    selection.add_argument("--all-scored", action="store_true")
    selection.add_argument("--offline-production", type=Path)
    parser.add_argument("--destination", type=Path)
    selection.add_argument("--production", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--authorized-usd", type=Decimal)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--group-a-reviewed", action="store_true")
    parser.add_argument("--retry-output-limit", action="store_true")
    args = parser.parse_args()
    if args.offline_production:
        if args.execute or args.authorized_usd or not args.destination:
            parser.error(
                "offline run needs a fresh --destination and no execution flags"
            )
        print(json.dumps(offline_production(args.offline_production, args.destination)))
        return
    production = args.production
    lock_path = STATE / "lock"
    if args.status and (not production or args.execute or args.retry_failed):
        parser.error("--status is read-only and requires --production")
    if production:
        if not lock_path.is_file():
            lock_path = Path(__file__).resolve()
        if args.run_id or (args.execute and args.authorized_usd is None):
            parser.error(
                "production requires its fixed run identity and explicit execution budget"
            )
        limit = args.authorized_usd if args.authorized_usd is not None else Decimal(22)
        if not limit.is_finite() or limit <= 0:
            parser.error("invalid production spending limit")
        STATE = STATE.parent / "production-500"
        POLICY = POLICY.model_copy(update={"run": "production-500", "cap": limit})
        if args.status:
            directory = STATE / "phase6" / "production-500"
            receipt = directory / "usage.json"
            ledger_path = STATE / "usage.sqlite"
            spend, holds, budget = Fraction(), Fraction(), None
            if ledger_path.is_file():
                uri = ledger_path.resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True)) as db:
                    (raw,) = db.execute(
                        "select policy from runs where run = ?", ("production-500",)
                    ).fetchone()
                    POLICY = Policy.model_validate_json(raw)
                account, _, holds = read_account(STATE, settled_only=True)
                spend, budget = accounting(account), str(POLICY.cap)
            latest = {}
            for row in sorted(directory.glob("case_*.r[01].json")):
                item = json.loads(row.read_text())
                latest[item["key"]] = item["decision"]["status"]
            print(
                json.dumps(
                    {
                        "scheduled": 500,
                        "checkpointed": len(latest),
                        "outcomes": dict(Counter(latest.values())),
                        "last_usage_receipt": str(receipt)
                        if receipt.is_file()
                        else None,
                        "ledger_exists": ledger_path.is_file(),
                        "authorized_usd": budget,
                        "settled_usd": float(spend),
                        "held_usd": float(holds),
                    }
                )
            )
            return
    group_b = args.benchmark == "B"
    continued_b = args.continue_group_b
    fresh = args.benchmark_fresh15
    if args.retry_output_limit and not continued_b:
        parser.error("--retry-output-limit requires --continue-group-b")
    try:
        with ExitStack() as stack:
            lock = stack.enter_context(lock_path.open("r"))
            fcntl.flock(lock, fcntl.LOCK_EX if args.execute else fcntl.LOCK_SH)
            stores = {
                False: stack.enter_context(Store()),
                True: stack.enter_context(Store(sample=True)),
            }
            real, sample = stores[False], stores[True]
            carry = {}
            retained_cache, preserved = {}, []
            if args.continue_group_a:
                if args.run_id or args.retry_failed:
                    raise Stop(
                        "Group A continuation has a fixed run identity and no paid retries"
                    )
                cases, carry = group_a_carry(STATE, stores)
            elif continued_b:
                if args.run_id or args.retry_failed:
                    raise Stop(
                        "Group B continuation uses its fixed run and stage identities"
                    )
                cases, retained_cache, carry, preserved = group_b_continuation(
                    STATE,
                    stores,
                    retry_output=args.retry_output_limit,
                )
            elif fresh:
                if args.run_id:
                    raise Stop("fresh benchmark uses a fixed run identity")
                cases = fresh_benchmark(STATE, real)
            elif args.benchmark or args.stratified:
                cases = benchmark(real, sample)
                if args.stratified:
                    cases = [c for c in cases if not c.sample]
                elif args.benchmark != "all":
                    cases = cases[:3] if args.benchmark == "A" else cases[3:]
            elif production:
                cases = []
                for key in real.requests:
                    bundle = real.bundle(key)
                    case = describe_case(real, key, False)
                    dynamic = False
                    if case.visual:
                        try:
                            mandatory_inspections(bundle)
                        except Stop:
                            dynamic = True
                    cases.append(
                        replace(
                            case,
                            structured=True,
                            semantic_policy=True,
                            semantic_output=output_limit(bundle, checklist(bundle)),
                            interpretation_bound=26000,
                            dynamic_visual=dynamic,
                        )
                    )
            else:
                keys = args.case or list((sample if args.samples else real).requests)
                if len(set(keys)) != len(keys) or any(
                    k not in real.requests and k not in sample.requests for k in keys
                ):
                    raise Stop("unknown or duplicate case ID")
                cases = [
                    describe_case(
                        sample if k in sample.requests else real,
                        k,
                        k in sample.requests,
                    )
                    for k in keys
                ]
            existing = (
                {}
                if production and not (STATE / "usage.sqlite").is_file()
                else read_account(STATE)[0]
            )
            prior = accounting(existing)
            bench_spent = accounting(existing, "phase6-benchmark.")
            run = (
                "benchmark-A-recommendations"
                if args.continue_group_a
                else "benchmark-B-continuation"
                if continued_b
                else "benchmark-fresh15"
                if fresh
                else "production-500"
                if production
                else args.run_id
                or (f"benchmark-{args.benchmark}" if args.benchmark else None)
            )
            if run is not None and not IDENTIFIER.fullmatch(run):
                raise Stop("invalid run ID")
            if args.benchmark and args.run_id:
                raise Stop("benchmark run IDs are fixed")
            if args.benchmark == "all" and args.execute:
                raise Stop("execute benchmark groups separately")
            prefix = (
                "phase6-benchmark.A-recommendations."
                if args.continue_group_a
                else f"phase6-benchmark.{args.benchmark}."
                if args.benchmark
                else "phase6-benchmark.B-continuation."
                if continued_b
                else "phase6-benchmark.fresh15."
                if fresh
                else f"phase6-{run}."
            )
            cached = (
                prior_interpretations(STATE, cases, sample)
                if args.benchmark
                else retained_cache
            )
            cases = [
                replace(c, archived_interpretation=fingerprint(cached[c.key].stable()))
                if c.key in cached
                else c
                for c in cases
            ]
            if group_b:
                if tuple(c.key for c in cases) != GROUP_B_CASES:
                    raise Stop("fixed Group B membership changed")
                cases = [replace(c, structured=True) for c in cases]
            visual_checks = (
                {
                    c.key: visual_preflight(c, stores[c.sample])
                    for c in cases
                    if c.visual and not c.dynamic_visual
                }
                if group_b or continued_b or fresh or production
                else {}
            )
            cases = [
                replace(
                    c,
                    visual_bound=visual_checks[c.key]["input_bound"],
                    visual_images=len(visual_checks[c.key]["views"]),
                )
                if c.key in visual_checks
                else c
                for c in cases
            ]
            directory = STATE / "phase6" / run if run else None
            completed = (
                attempts(directory, cases)
                if args.continue_group_a
                or group_b
                or continued_b
                or fresh
                or production
                else {}
            )
            pending = [c for c in cases if c.key not in completed]
            plan = estimate_cases(pending)
            summary = {
                "cases": [asdict(c) for c in cases],
                "planned": {
                    k: float(v) if isinstance(v, Fraction) else v
                    for k, v in plan.items()
                },
                "shared_spent_usd": float(prior),
                "shared_available_usd": float(Fraction(POLICY.cap) - prior),
                "model": SOL,
                "limits": LIMITS,
                "benchmark_spent_usd": float(bench_spent),
                "first_request_preflight": preflight(pending, stores, cached, carry),
            }
            if args.continue_group_a:
                summary["limits"] = {
                    c.key: dict(
                        zip(
                            (
                                "input_ceiling",
                                "output_ceiling",
                                "expected_input",
                                "expected_output",
                            ),
                            stage_limits(c, "recommend"),
                            strict=True,
                        )
                    )
                    for c in pending
                }
                summary["new_calls"] = {c.key: list(stages(c)) for c in pending}
                summary["offline_recovered"] = [
                    c.key for c in benchmark(real, sample)[:3] if c.key not in carry
                ]
                summary["completed"] = {
                    key: result["decision"]["status"]
                    for key, result in completed.items()
                }
            if group_b or continued_b or fresh:
                group_spent = accounting(existing, prefix)
                benchmark_available = BENCHMARK_CAP - bench_spent
                group_ceiling = (
                    Fraction(1)
                    if fresh
                    else GROUP_B_CONTINUATION_CAP
                    if continued_b
                    else GROUP_B_CEILING
                )
                staged = budget_prefix(
                    pending,
                    min(
                        group_ceiling - group_spent,
                        benchmark_available,
                        Fraction(POLICY.cap) - prior,
                    ),
                )
                summary.update(
                    benchmark_available_usd=float(benchmark_available),
                    group_b_spent_usd=float(group_spent),
                    proposed_group_b_ceiling_usd=float(group_ceiling),
                    preserved_offline_rows=list(preserved),
                    archived_stages={
                        k: sorted(
                            set(v) | ({"interpret"} if k in retained_cache else set())
                        )
                        for k, v in carry.items()
                    },
                    conservative_first_stage=staged,
                    later_in_order=[c.key for c in pending if c.key not in staged],
                    visual_preflight=visual_checks,
                    new_calls={c.key: list(stages(c)) for c in pending},
                    limits={
                        c.key: {s: list(stage_limits(c, s)) for s in stages(c)}
                        for c in pending
                    },
                    per_case_plan={
                        c.key: {
                            k: float(v) if isinstance(v, Fraction) else v
                            for k, v in estimate_cases((c,)).items()
                        }
                        for c in pending
                    },
                )
            if not args.execute:
                if (
                    args.authorized_usd is not None
                    and not production
                    or args.retry_failed
                    or args.group_a_reviewed
                ):
                    raise Stop("execution flags require --execute")
                print(json.dumps(summary, indent=2))
                return
            if (
                run is None
                or args.authorized_usd is None
                or not args.authorized_usd.is_finite()
            ):
                raise Stop(
                    "provide a run ID and explicit finite spending authorization"
                )
            cap = Fraction(args.authorized_usd)
            if args.continue_group_a and (
                cap > GROUP_A_CONTINUATION_CAP
                or plan["maximum"] > GROUP_A_CONTINUATION_CAP
            ):
                raise Stop(
                    "Group A recommendation continuation exceeds the proposed ceiling"
                )
            if group_b and cap > GROUP_B_CEILING:
                raise Stop("Group B authorization exceeds the proposed ceiling")
            if fresh and cap > 1:
                raise Stop("fresh benchmark authorization exceeds USD 1.00")
            if continued_b and cap > GROUP_B_CONTINUATION_CAP:
                raise Stop(
                    "Group B continuation authorization exceeds the proposed ceiling"
                )
            cap_available = Fraction(POLICY.cap) - prior + accounting(existing, prefix)
            if (
                cap <= 0
                or cap > cap_available
                or args.benchmark
                and cap > BENCHMARK_CAP
            ):
                raise Stop("authorization exceeds available ledger cap")
            if (args.benchmark or continued_b or fresh or production) and any(
                not isinstance(v, int)
                for v in summary["first_request_preflight"].values()
            ):
                raise Stop("benchmark interpretation preflight failed")
            if args.all_scored and plan["maximum"] > cap:
                raise Stop("full scored run exceeds authorized reservations")
            if (
                not args.continue_group_a
                and not group_b
                and not continued_b
                and not fresh
            ):
                completed = attempts(directory, cases)
            remaining = (
                [c for c in cases if not completed.get(c.key)]
                if not args.retry_failed
                else [
                    c
                    for c in cases
                    if c.key in completed
                    and completed[c.key]["decision"]["status"] != "PASS"
                    and not completed[c.key]["revision"]
                    and (not production or output_limited(completed[c.key]))
                ]
            )
            if group_b or continued_b:
                receipt = STATE / "phase6" / "benchmark-A" / "usage.json"
                if (
                    not args.group_a_reviewed
                    or not receipt.exists()
                    or json.loads(receipt.read_text())["attempted"] != 3
                ):
                    raise Stop(
                        "inspect all Group A attempts before authorizing Group B"
                    )
                if (receipt.parent / "stopped.json").exists():
                    raise Stop("reconcile Group A systemic failure")
            if not remaining:
                print(json.dumps({"pending": 0, "run": run}))
                return
            if (
                (args.benchmark or args.continue_group_a)
                and not group_b
                and not args.retry_failed
                and not completed
                and (
                    plan["maximum"] > cap
                    or prior + plan["maximum"] > Fraction(POLICY.cap)
                    or accounting(existing, "phase6-benchmark.") + plan["maximum"]
                    > BENCHMARK_CAP
                )
            ):
                raise Stop("benchmark batch exceeds authorized reservations")
            from audit.recover import checked_client

            client = stack.enter_context(checked_client(True))
            print(
                json.dumps(
                    execute(
                        STATE,
                        directory,
                        cases,
                        stores,
                        prefix=prefix,
                        authorized=cap,
                        client=client,
                        retry=args.retry_failed,
                        benchmark=bool(
                            args.benchmark
                            or args.continue_group_a
                            or continued_b
                            or fresh
                        ),
                        cached=cached,
                        carry=carry,
                    )
                )
            )
    except (Stop, Invalid, OSError, ValueError, sqlite3.Error) as exc:
        raise SystemExit(
            str(exc)
            if isinstance(exc, (Stop, Invalid))
            else "Batch preflight or state validation failed."
        ) from None


if __name__ == "__main__":
    main()
