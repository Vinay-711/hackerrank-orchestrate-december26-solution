"""Recovery contracts with local evidence and a disabled network."""

from contextlib import ExitStack
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace

import pytest

from audit import recovery
from campaign import batch
from campaign.ai.assessment import adjudicate_gaps
from campaign.ai.contracts import Advice, EvidenceGap
from campaign.ai.facts import catalog, render_verified_funding, resolve
from campaign.ai.output import calculation
from campaign.ai.tools import Evidence, Invalid
from campaign.constraints import compile_problem, interpret
from campaign.evidence import Store
from campaign.ledger import Stop
from campaign.optimize import solve


def test_reference_only_gap_does_not_become_rollout_eligibility():
    with Store() as store:
        evidence = Evidence(store.bundle("case_133"))
        evidence.required()
        delivery = next(
            o for o in evidence.b.observations if o.key in evidence.b.request.question
        )
        gap = EvidenceGap(
            delivery=delivery.key, kind="outcome", source=None, excerpt=None
        )
        with pytest.raises(Invalid, match="outside the relevant scope"):
            adjudicate_gaps(evidence, [gap])
        result = adjudicate_gaps(evidence, [gap], recover=True)
        assert result == [
            (
                "outcome",
                delivery.key,
                "excluded historical reference",
                delivery.key,
                None,
            )
        ]
        assert delivery.scope.eligible is False
        wrong = gap.model_copy(update={"delivery": "delivery_missing"})
        with pytest.raises(Invalid, match="outside the relevant scope"):
            adjudicate_gaps(evidence, [wrong], recover=True)


def test_facts_rendering_keeps_zero_ceiling_context_and_excludes_visual_work():
    with Store() as store:
        bundle = store.bundle("case_117")
        evidence = Evidence(bundle)
        evidence.required()
        spec = interpret(bundle)
        plan = solve(compile_problem(bundle, spec))
        math = calculation(bundle, spec, plan)
        facts = catalog(evidence, spec, plan, math)
        args = (evidence, SimpleNamespace(terms=[]))
        with_visual = render_verified_funding(
            *args, {"creative"}, {}, math, facts, spec
        )
        assert with_visual is None
        candidate = render_verified_funding(
            *args, {"definition"}, {}, math, facts, spec
        )
        assert candidate is not None
        _, rendered, _ = resolve(evidence, candidate, facts)
        assert candidate.funded == list(math["funded"])
        assert "zero" in rendered.alternatives.text
        assert "historical context only" in rendered.alternatives.text
        assert "qualifying rule" in rendered.rationale.text


def test_continuation_binds_exact_wire_and_caps_truncation():
    settings = batch.ROUTE.model_copy(update={"max_output": 1700})
    args = (
        "recommend",
        settings,
        "recommend from source",
        {"case": "case_a"},
        Advice,
        (),
    )
    config, _, bound, digest = recovery.continuation_request(
        *args, "incomplete", batch.POLICY
    )
    assert config.max_output == 2500
    assert config.input_limit == bound
    assert config.effort == "low" and config.retries == 0
    assert (
        recovery.continuation_request(*args, "incomplete", batch.POLICY)[-1] == digest
    )
    assert recovery.continuation_request(*args, "", batch.POLICY)[-1] != digest


def test_continuation_refuses_before_auth_when_incremental_budget_is_short(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(recovery, "CONTINUATION", tmp_path)
    monkeypatch.setattr(batch, "read_account", lambda *a, **k: ({}, set(), Fraction()))
    plan = [
        {
            "case_id": "case_a",
            "stage": "recommend",
            "maximum_usd": "1/2",
            "expected_usd": 0.15,
            "mean_latency_seconds": 12,
        }
    ]
    opts = SimpleNamespace(
        stage="recommend", limit=1, max_incremental_usd=Decimal("0.40"), execute=True
    )
    with (
        ExitStack() as stack,
        pytest.raises(Stop, match="exceeds explicit incremental"),
    ):
        recovery.continue_work(plan, batch.POLICY, None, opts, stack)


def test_continuation_reports_settlement_after_execution(monkeypatch, tmp_path):
    from contextlib import nullcontext

    from audit import recover

    monkeypatch.setattr(recovery, "CONTINUATION", tmp_path)
    monkeypatch.setattr(recovery, "Ledger", lambda *args: None)
    monkeypatch.setattr(recover, "checked_client", lambda *args: nullcontext(None))
    settled = {f"{recovery.PREFIX}case_a.recommend": ({}, Fraction("0.02"))}
    ledgers = iter(
        [
            ({}, set(), Fraction()),
            (settled, set(settled), Fraction()),
            (settled, set(settled), Fraction()),
        ]
    )
    monkeypatch.setattr(batch, "read_account", lambda *a, **k: next(ledgers))
    monkeypatch.setattr(
        recovery,
        "execute_target",
        lambda *args: batch.Decision("REVIEW", ["fixture"], [], {}),
    )
    queue = [
        {
            "case_id": "case_a",
            "stage": "recommend",
            "maximum_usd": "0.10",
            "expected_usd": 0.04,
            "mean_latency_seconds": 10,
        }
    ]
    opts = SimpleNamespace(
        stage="recommend", limit=1, max_incremental_usd=Decimal("1.00"), execute=True
    )
    with ExitStack() as stack:
        receipt = recovery.continue_work(queue, batch.POLICY, None, opts, stack)
    assert receipt["continuation_spent_usd"] == 0.02
    assert receipt["incremental_settled_usd"] == 0.02
    assert receipt["production_settled_usd"] == 0.02
    assert receipt["outstanding_reserved_usd"] == 0.0


def test_signed_ad_limit_explains_partial_plan_without_changing_budget():
    from campaign import verify
    from campaign.ai.claims import check_advice

    with Store() as store:
        bundle = store.bundle("case_225")
        e = Evidence(bundle)
        e.required()
        from campaign.ai.contracts import ScopedInterpretation
        from campaign.ai.obligations import checklist, known_fields
        from campaign.ai.semantic import canonical, reconcile

        supplied = known_fields(bundle, checklist(bundle))
        parsed = ScopedInterpretation(
            header=canonical(bundle.request),
            terms=[],
            required=sorted(supplied),
            requests=[],
            missing=[],
        )
        spec = reconcile(
            e, parsed, [], decision_policy=True, deterministic_fields=supplied
        )
        plan = solve(compile_problem(bundle, spec))
        assert verify.plan(bundle, spec, plan).status == "PASS"
        math = calculation(bundle, spec, plan)
        facts = catalog(e, spec, plan, math)
        advice = render_verified_funding(
            e,
            SimpleNamespace(terms=[]),
            {"definition", "minimum_count"},
            {},
            math,
            facts,
            spec,
            plan=plan,
        )
        assert advice is not None
        checked, rendered, _ = resolve(e, advice, facts)
        check_advice(e, checked, plan, [])
        assert "ad limit of $75.00" in rendered.rationale.text
        assert math["unallocated"] == 75
        bad = advice.model_copy(update={"funded": ["delivery_fabricated"]})
        with pytest.raises(Invalid, match="contradictory funded"):
            check_advice(e, bad, plan, [])


def test_archived_trial_renders_exact_copy_and_keeps_arm_arithmetic():
    from campaign.ai.claims import (
        check_advice,
        check_creative,
        normalize_trial_arm_labels,
    )
    from campaign.ai.facts import render_archived_trial

    with Store() as store:
        e = Evidence(store.bundle("case_41"))
        e.required()
        spec = interpret(e.b)
        plan = solve(compile_problem(e.b, spec))
        math = calculation(e.b, spec, plan)
        facts = catalog(e, spec, plan, math)
        advice = render_archived_trial(
            e, SimpleNamespace(terms=[]), {"definition", "comparison"}, math, facts
        )
        assert advice is not None
        checked, rendered, _ = resolve(e, advice, facts)
        check_advice(e, checked, plan, {"creative", "comparison"})
        assert "Greater London" in rendered.alternatives.text
        assert advice.comparisons[0].attribution == "descriptive"
        finding = checked.comparisons[0]
        from campaign.experiments import comparisons

        control = e.rows[comparisons(e.b)[0].arms[0].deliveries[0]]
        valid = finding.model_copy(
            update={"control": f"{finding.control} — {control.ad.ad_id}, {control.key}"}
        )
        annotated = checked.model_copy(update={"comparisons": [valid]})
        normalized, aliases = normalize_trial_arm_labels(e, annotated)
        assert len(aliases) == 1
        check_advice(e, normalized, plan, {"creative", "comparison"})
        invalid_arm = valid.model_copy(
            update={"control": f"{finding.control} — delivery_999999"}
        )
        normalized, aliases = normalize_trial_arm_labels(
            e, checked.model_copy(update={"comparisons": [invalid_arm]})
        )
        assert not aliases
        with pytest.raises(Invalid, match="comparison identity"):
            check_advice(e, normalized, plan, {"creative", "comparison"})
        invalid = advice.creative[0].model_copy(
            update={"reference": "fabricated caption"}
        )
        with pytest.raises(Invalid, match="uninspected creative"):
            check_creative(e, invalid)


def test_follow_on_recommendation_is_queued_after_restored_assessment():
    c = SimpleNamespace(key="case_fixture", visual=False)
    decision = batch.Decision(
        "REVIEW",
        ["recommend has no saved response"],
        [
            {
                "stage": "interpret",
                "input_hash": "i",
                "validation": "accepted",
                "output": {},
            },
            {
                "stage": "assess0",
                "input_hash": "a",
                "validation": "accepted",
                "output": {},
            },
            {"stage": "independent_verification", "checks": [{"status": "PASS"}]},
            {"stage": "recommend", "input_hash": "r"},
        ],
        {},
        calculated={"trials": []},
    )
    original = {
        "decision": {
            "reasons": ["measurement gap needs only a delivery and field"],
            "trace": [],
        },
        "events": [{"stage": "interpret", "status": "completed"}],
    }
    item = recovery.classify(c, decision, original, {"recommend"})
    assert item["first_absent_or_incomplete_dispatch"] == "recommend"
    assert item["next_dispatch"] == ("recommend", "recommend has no saved response")


def test_local_defer_continues_and_systemic_stop_ends_batch(monkeypatch, tmp_path):
    from contextlib import nullcontext

    from audit import recover

    monkeypatch.setattr(recovery, "CONTINUATION", tmp_path)
    monkeypatch.setattr(recovery, "Ledger", lambda *args: None)
    monkeypatch.setattr(recover, "checked_client", lambda *args: nullcontext(None))
    monkeypatch.setattr(batch, "read_account", lambda *a, **k: ({}, set(), Fraction()))
    visited = []

    def attempt(policy, store, provider, target):
        key = target["case_id"]
        visited.append(key)
        if key == "case_deferred":
            raise recovery.TargetDeferred("assessment has no saved response")
        if key == "case_fatal":
            raise Stop("interrupted continuation response hash mismatch")
        return batch.Decision("REVIEW", ["fixture"], [], {})

    monkeypatch.setattr(recovery, "execute_target", attempt)
    keys = ["case_deferred", "case_unrelated", "case_fatal", "case_after"]
    queue = [
        {
            "case_id": key,
            "stage": "recommend",
            "maximum_usd": "0.10",
            "expected_usd": 0.04,
            "mean_latency_seconds": 10,
        }
        for key in keys
    ]
    opts = SimpleNamespace(
        stage="recommend", limit=4, max_incremental_usd=Decimal("1.00"), execute=True
    )
    with ExitStack() as stack, pytest.raises(Stop, match="hash mismatch"):
        recovery.continue_work(queue, batch.POLICY, None, opts, stack)
    assert visited == keys[:3]
