"""Source-driven regression coverage for the confirmation policy."""

from datetime import timedelta

import pytest
from conftest import approval, change, replace
from test_ai import finding, term
from test_ai_actual_pipeline import SyntheticModel

from audit import phase5e
from campaign import verify
from campaign.ai.assessment import adjudicate_gaps
from campaign.ai.claims import allocation_prose, check_advice, check_requested_reporting
from campaign.ai.contracts import (
    Claim,
    DecisionAssessment,
    EvidenceGap,
    Query,
    ScopedInterpretation,
)
from campaign.ai.provider import request_data
from campaign.ai.semantic import normalize_term, validate_term
from campaign.ai.tools import Evidence, Invalid
from campaign.constraints import compile_problem, interpret
from campaign.evidence import Store
from campaign.optimize import solve


def test_structured_approval_preserves_zero_scope_amount_and_activation():
    with Store(sample=True) as store:
        b = store.bundle("case_35")
        e = Evidence(b)
        closed = next(
            o for o in b.observations if o.clearance.selected.max_spend_usd == 0
        )
        a = closed.clearance.selected
        certified = term(
            field="capacity",
            scope=[closed.key],
            source=a.limit_id,
            value="0",
            unit="USD",
            operator="<=",
            disposition="prohibited",
            excerpt="@max_spend_usd",
            effective_on=str(a.effective_on),
        )
        validate_term(e, certified)
        validate_term(e, certified.model_copy(update={"field": "approval"}))
        for corrupt in (
            {"scope": [closed.scope.scope_id]},
            {"value": "1"},
            {"effective_on": str(a.effective_on + timedelta(days=1))},
        ):
            with pytest.raises(Invalid, match="current record"):
                validate_term(e, certified.model_copy(update=corrupt))
        q = b.request
        decision = term(
            field="financial",
            source=q.case_id,
            value=str(q.budget_usd),
            unit="USD",
            operator="<=",
            disposition="conditional",
            excerpt="place today's $70",
            effective_on=str(q.as_of),
        )
        assert normalize_term(e, decision).effective_on is None
        validate_term(e, decision)
        with pytest.raises(Invalid, match="unambiguous current"):
            validate_term(
                e,
                decision.model_copy(
                    update={"effective_on": str(q.as_of + timedelta(days=1))}
                ),
            )
        typed = decision.model_copy(
            update={"excerpt": "@budget_usd", "effective_on": None}
        )
        validate_term(e, typed)
        with pytest.raises(Invalid, match="field or claimed relation"):
            validate_term(e, typed.model_copy(update={"value": "90"}))


def test_request_markers_accept_only_a_redundant_single_scope(bundle):
    with Store(sample=True) as store:
        b = store.bundle("case_35")
        e = Evidence(b)
        q = b.request
        for field, marker, unit, op, value in (
            ("financial", "@budget_usd", "USD", "<=", q.budget_usd),
            (
                "guardrail",
                "@secondary_limit_pct",
                "%",
                q.secondary_operator,
                q.secondary_limit_pct,
            ),
            ("expiry", "@decision_deadline", None, "<=", q.decision_deadline),
        ):
            marked = term(
                field=field,
                excerpt=marker,
                source=q.case_id,
                unit=unit,
                operator=op,
                value=str(value),
                disposition="conditional",
                scope=[b.scopes[0].scope_id],
            )
            assert normalize_term(e, marked).scope == []
            validate_term(e, marked)
            with pytest.raises(Invalid, match="field or claimed relation"):
                validate_term(e, marked.model_copy(update={"scope": ["foreign-scope"]}))
            with pytest.raises(Invalid, match="field or claimed relation"):
                validate_term(e, marked.model_copy(update={"value": "12345"}))
    multi = Evidence(bundle)
    partial = term(
        field="financial",
        excerpt="@budget_usd",
        source=bundle.request.case_id,
        unit="USD",
        operator="<=",
        value=str(bundle.request.budget_usd),
        disposition="conditional",
        scope=[bundle.scopes[0].scope_id],
    )
    with pytest.raises(Invalid, match="field or claimed relation"):
        validate_term(multi, partial)


def test_optional_approval_unspecified_cap_differ_from_required_signature_and_zero(
    bundle,
):
    def decision(b):
        spec = interpret(b)
        p = solve(compile_problem(b, spec))
        assert verify.plan(b, spec, p, release=False).status == "PASS"
        return p

    optional = decision(bundle)
    assert any(optional.best.amounts)
    first = bundle.observations[0]
    closed = replace(bundle, first, approvals=(approval(first, max_spend_usd=0),))
    assert not dict(
        zip(
            (x.name for x in decision(closed).problem.options),
            decision(closed).best.amounts,
        )
    )[first.key]
    q = change(
        bundle.request,
        question="The client needs a signed booking approval. Compare orders.",
    )
    assert not any(decision(change(bundle, request=q)).best.amounts)
    signed = replace(change(bundle, request=q), first, approvals=(approval(first),))
    assert any(decision(signed).best.amounts)


def test_pending_alternative_does_not_exclude_settled_winners_and_pending_winner_is_ineligible():
    with Store(sample=True) as store:
        b = store.bundle("case_12")
        spec = interpret(b)
        p = solve(compile_problem(b, spec))
        winners = [
            o.name for o, amount in zip(p.problem.options, p.best.amounts) if amount
        ]
        assert winners and any(o.guardrail.status == "pending" for o in b.observations)
        current = next(o for o in b.observations if o.key in winners)
        snapshot = change(
            current.guardrail.selected, settles_on=b.request.as_of + timedelta(days=1)
        )
        from conftest import refresh

        changed = refresh(current, b.request, secondary=(snapshot,))
        observations = tuple(
            changed if o.key == current.key else o for o in b.observations
        )
        altered = change(b, observations=observations)
        rejected = verify.plan(altered, spec, p, release=False)
        assert rejected.status == "FAIL"
        new = compile_problem(altered, spec)
        assert "secondary" in next(
            o.blocked for o in new.options if o.name == current.key
        )


def test_gap_check_distinguishes_source_retrieval_pending_and_optional_approval():
    with Store(sample=True) as store:
        e = Evidence(store.bundle("case_12"))
        o = next(
            o
            for o in e.b.observations
            if o.scope.eligible and o.guardrail.status == "pending"
        )
        gaps = [
            EvidenceGap(kind=k, delivery=o.key, source=None, excerpt=None)
            for k in ("spend", "outcome", "guardrail", "approval", "assignment")
        ]
        assert [x[2] for x in adjudicate_gaps(e, gaps)] == [
            "retrievable",
            "retrievable",
            "retrievable",
            "unavailable",
            "not_applicable",
        ]
        e.required()
        assert [x[2] for x in adjudicate_gaps(e, gaps)] == [
            "available",
            "confirmed",
            "pending",
            "unavailable",
            "not_applicable",
        ]
        with pytest.raises(Invalid, match="source span"):
            adjudicate_gaps(
                e,
                [
                    EvidenceGap(
                        kind="semantic",
                        delivery=None,
                        source=e.b.request.case_id,
                        excerpt="invented",
                    )
                ],
            )


def test_ramp_redundancy_does_not_use_optional_work_budget():
    with Store(sample=True) as store:
        e = Evidence(store.bundle("case_13"), limit=1)
        requests = [Query(tool=k, delivery=None) for k in ("brief", "scopes")]
        requests += [
            Query(tool=k, delivery=o.key)
            for o in e.b.observations
            for k in ("delivery", "outcomes", "secondary", "limits", "copy", "arms")
        ]
        e.required()
        actions, audit = e.decision_queries(
            requests + requests[:1], include_visual=False
        )
        assert not actions and audit[-1][-1] == "redundant duplicate"
        assert {row[2] for row in audit} == {
            "existing evidence",
            "irrelevant lookup",
            "redundant duplicate",
            "unavailable evidence",
        }
        assert e.limit == 1
        with pytest.raises(Invalid, match="invalid decision lookup"):
            e.decision_queries(
                [Query(tool="outcomes", delivery="other-case")], include_visual=False
            )


def test_reopening_report_requires_cost_evidence_and_closure_reference():
    with Store(sample=True) as store:
        b = store.bundle("case_35")
        e = Evidence(b)
        e.required()
        report = term(
            field="reporting",
            source=b.request.case_id,
            scope=[o.key for o in b.observations],
            excerpt="which route you would ask to reopen to absorb the unused money",
        )
        advice = SyntheticModel(b).ask(
            b.request.case_id,
            "recommend",
            None,
            "",
            {"citation_ids": list(e.facts), "math": {"funded": []}},
            phase5e.Advice,
            (),
        )
        with pytest.raises(Invalid, match="scoped comparison"):
            check_requested_reporting(e, advice, [report])
        advice.rationale = Claim(
            text="Both routes have settled historical costs.",
            sources=[o.primary.selected.report_id for o in b.observations],
        )
        with pytest.raises(Invalid, match="reopening condition"):
            check_requested_reporting(e, advice, [report])
        closed = next(
            o for o in b.observations if not o.clearance.selected.max_spend_usd
        )
        advice.change_condition = Claim(
            text="Ask to reopen the cheaper route when eligible appointments resume.",
            sources=[closed.clearance.selected.limit_id],
        )
        check_requested_reporting(e, advice, [report])


def test_cited_cta_label_does_not_authorize_a_booking_instruction():
    with Store(sample=True) as store:
        b = store.bundle("case_35")
        e = Evidence(b)
        e.required()
        current = next(o for o in b.observations if o.ad.cta == "Book Now")
        valid = Claim(
            text='The "Book Now" route has current clearance.',
            sources=[current.clearance.selected.limit_id],
        )
        allocation_prose(e, valid)
        for bad in (
            valid.model_copy(update={"text": "Book now on the eligible route."}),
            valid.model_copy(
                update={"text": "Spend the balance on the Book Now route."}
            ),
            valid.model_copy(update={"sources": [b.request.case_id]}),
        ):
            with pytest.raises(Invalid, match="allocation belongs to solver"):
                allocation_prose(e, bad)


def test_descriptive_benchmark_cannot_be_published_as_an_invented_test():
    with Store(sample=True) as store:
        b = store.bundle("case_35")
        e = Evidence(b)
        e.required()
        plan = solve(compile_problem(b, interpret(b)))
        funded = [o.name for o, v in zip(plan.problem.options, plan.best.amounts) if v]
        advice = SyntheticModel(b).ask(
            b.request.case_id,
            "recommend",
            None,
            "",
            {"citation_ids": list(e.facts), "math": {"funded": funded}},
            phase5e.Advice,
            (),
        )
        check_advice(e, advice, plan, [])
        invented = finding().model_copy(
            update={
                "comparison_id": "delivery_521_vs_delivery_522",
                "attribution": "descriptive",
            }
        )
        with pytest.raises(Invalid, match="comparison not in archived tests"):
            check_advice(
                e, advice.model_copy(update={"comparisons": [invented]}), plan, []
            )


class ConfirmationModel(SyntheticModel):
    def __init__(self, bundle, needs_assessment, arbitrary):
        super().__init__(bundle)
        self.needs_assessment, self.arbitrary = needs_assessment, arbitrary

    def ask(self, key, stage, cfg, instruction, payload, schema, images):
        request_data(cfg, instruction, payload, schema, images)
        if stage == "assess0":
            self.calls.append(stage)
            assert schema is DecisionAssessment
            assert all(
                row["spend"] == "available" for row in payload["coverage"].values()
            )
            return schema(findings=[], requests=[], gaps=[])
        answer = super().ask(key, stage, cfg, instruction, payload, schema, images)
        if stage == "interpret":
            return answer.model_copy(
                update={
                    "missing": ["Check competing evidence."]
                    if self.needs_assessment
                    else []
                }
            )
        if self.arbitrary:
            return answer.model_copy(update={"funded": []})
        return answer


@pytest.mark.parametrize(
    "case,assess,arbitrary,expected",
    [
        ("case_35", False, False, "VERIFIED_POSITIVE_ALLOCATION"),
        ("case_35", True, True, "REVIEW_REQUIRED"),
        ("case_13", True, False, "VERIFIED_ABSTENTION"),
    ],
)
def test_confirmation_gate_and_plan_checks(case, assess, arbitrary, expected):
    with Store(sample=True) as store:
        b = store.bundle(case)
        model = ConfirmationModel(b, assess, arbitrary)
        decision = phase5e.run_case(
            store, b, phase5e.PilotProvider(case, delegate=model, confirmation=True)
        )
        assert decision.outcome == expected, decision.reasons
        assert model.calls == (
            ["interpret", "assess0", "recommend"]
            if assess
            else ["interpret", "recommend"]
        )
        if not arbitrary:
            phase5e.checked_csv(b, decision)
        else:
            assert "contradictory funded choices" in decision.reasons


def test_confirmation_continuation_reuses_interpretation_and_only_dispatches_remaining_stages():
    with Store(sample=True) as store:
        bundle = store.bundle("case_35")
        key = bundle.request.case_id
        cached = SyntheticModel(bundle).ask(
            key, "interpret", None, "", {}, ScopedInterpretation, ()
        )
        cached = cached.model_copy(
            update={"missing": ["Reconcile the historical evidence."]}
        )
        provider = ConfirmationModel(bundle, needs_assessment=True, arbitrary=False)
        boundary = phase5e.PilotProvider(key, cached, provider, confirmation=True)
        result = phase5e.run_case(store, bundle, boundary)
        assert provider.calls == boundary.sent == ["assess0", "recommend"]
        assert result.outcome == "VERIFIED_POSITIVE_ALLOCATION"
