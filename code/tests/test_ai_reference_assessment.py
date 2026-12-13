"""Grounded assessment cases with real retrieval and a scripted provider boundary."""

import json
from datetime import timedelta
from io import StringIO

import pytest
from conftest import approval, change, replace
from test_ai import Script, advice, parse

from campaign.ai.agent import ASSESS_REFERENCES, Agent
from campaign.ai.assessment import catalog, frozen_constraints, ground_assessment
from campaign.ai.contracts import (
    AssessmentConflict,
    AssessmentReference,
    ReferenceAssessment,
)
from campaign.ai.output import serialize
from campaign.ai.provider import Routing, Settings, request_data
from campaign.ai.semantic import validate_term
from campaign.ai.tools import Evidence, Invalid


def assess_ref(**kw):
    return ReferenceAssessment(
        **{"findings": [], "requests": [], "inspect": [], "unresolved": [], **kw}
    )


def pick(facts, *, field=None, role=None):
    return next(
        k
        for k, v in facts.items()
        if (not field or v[3] == field) and (not role or v[4] == role)
    )


def selection(key, role, constraint=None):
    schema = AssessmentConflict if role == "conflict" else AssessmentReference
    return schema(reference=key, relation=role, constraint=constraint)


def test_same_date_has_distinct_roles_and_no_cross_role_upgrade(bundle, o):
    a = approval(o, max_spend_usd=9)
    b = replace(bundle, o, approvals=(a,))
    e = Evidence(b)
    e.required()
    c, _ = catalog(e)
    cutoff, published, effective = (
        pick(c, field=k)
        if k != "reported_on"
        else next(key for key, v in c.items() if v[0] == a.limit_id and v[3] == k)
        for k in ("as_of", "reported_on", "effective_on")
    )
    assert c[cutoff][-1] == c[published][-1] == c[effective][-1]
    assert len({cutoff, published, effective}) == 3
    for key in (cutoff, published):
        with pytest.raises(Invalid, match="field role"):
            ground_assessment(
                assess_ref(findings=[selection(key, "effective_date")]), c, {}
            )
    output, _ = ground_assessment(
        assess_ref(findings=[selection(effective, "effective_date")]), c, {}
    )
    assert (
        output[0]["field"] == "effective_on" and output[0]["scope"] == o.scope.scope_id
    )


def test_missing_definition_date_cannot_be_filled_from_unrelated_document(bundle):
    from test_ai import term

    e = Evidence(bundle)
    e.put("unrelated", f"Effective on {bundle.request.as_of}")
    with pytest.raises(Invalid, match="uncited activation"):
        validate_term(e, term(effective_on=str(bundle.request.as_of)))


def test_missing_and_cross_scope_reference_fail_closed(bundle):
    e = Evidence(bundle)
    c, _ = catalog(e)
    with pytest.raises(Invalid, match="unknown"):
        ground_assessment(
            assess_ref(findings=[selection("foreign", "eligible")]), c, {}
        )
    p = parse(bundle)
    t = p.terms[0]
    t.scope = [bundle.scopes[1].scope_id]
    frozen = frozen_constraints(p)
    key = next(
        k
        for k, row in c.items()
        if row[2] == bundle.scopes[0].scope_id and row[4] == "scope_ceiling"
    )
    with pytest.raises(Invalid, match="different scope"):
        ground_assessment(
            assess_ref(findings=[selection(key, "conflict", next(iter(frozen)))]),
            c,
            frozen,
        )


def test_supported_conflict_cannot_replace_original_constraint(bundle):
    e = Evidence(bundle)
    c, _ = catalog(e)
    p = parse(bundle)
    frozen = frozen_constraints(p)
    key = pick(c, role="scope_ceiling")
    findings, reviews = ground_assessment(
        assess_ref(findings=[selection(key, "conflict", next(iter(frozen)))]),
        c,
        frozen,
    )
    assert reviews and findings[0]["value"] is None
    assert frozen == frozen_constraints(p)
    with pytest.raises(Invalid, match="material conflict"):
        ground_assessment(
            assess_ref(
                findings=[
                    selection(pick(c, role="budget"), "conflict", next(iter(frozen)))
                ]
            ),
            c,
            frozen,
        )


def test_pending_audit_and_later_approval_are_distinct_from_current(bundle, o):
    day = bundle.request.as_of
    audit = change(
        o.secondary[0],
        report_id="late-audit",
        numerator=None,
        settles_on=day + timedelta(days=1),
    )
    later = approval(o, effective_on=day + timedelta(days=1))
    b = replace(
        bundle,
        o,
        secondary=(change(o.secondary[0], reported_on=day - timedelta(days=1)), audit),
        approvals=(later,),
    )
    e = Evidence(b)
    e.required()
    c, _ = catalog(e)
    pending = pick(c, role="pending_measurement")
    future = pick(c, role="later_approval")
    for ref, wrong in (
        (pending, "confirmed_measurement"),
        (future, "current_approval"),
    ):
        with pytest.raises(Invalid, match="field role"):
            ground_assessment(assess_ref(findings=[selection(ref, wrong)]), c, {})
    assert c[pending][0] == audit.report_id


def test_empty_incremental_assessment_runs_through_verified_csv(bundle):
    b = change(
        bundle,
        observations=tuple(
            change(o, scope=change(o.scope, max_spend_usd=10))
            for o in bundle.observations
        ),
    )
    b = change(b, scopes=tuple(o.scope for o in b.observations))
    p = parse(b)
    s = Script(p, assess_ref(), advice())
    d = Agent(
        s,
        None,
        Routing(rounds=1, repairs=0, max_escalations=0),
        reference_assessment=True,
    ).decide(b)
    assert d.status == "PASS", d.reasons
    assert [stage for stage, *_ in s.events] == ["interpret", "assess0", "recommend"]
    out = StringIO()
    serialize(out, [d])
    assert d.calculated["funded"] == {"a": 10} and "allocations_json" in out.getvalue()
    request, _ = request_data(
        Settings(model="gpt-6.2-sol"),
        ASSESS_REFERENCES,
        s.events[1][2],
        ReferenceAssessment,
        (),
    )
    wire = request["text"]["format"]["schema"]
    assert wire["additionalProperties"] is False
    assert set(wire["required"]) == {"findings", "requests", "inspect", "unresolved"}
    assert "effective_on" not in json.dumps(wire)
    assert d.trace and any(t.get("stage") == "assessment_grounded" for t in d.trace)


def test_conflicting_signed_authority_has_no_current_approval(bundle, o):
    a = approval(o, limit_id="approval-one", max_spend_usd=6)
    b = approval(o, limit_id="approval-two", max_spend_usd=8)
    evidence = Evidence(replace(bundle, o, approvals=(a, b)))
    evidence.required()
    c, _ = catalog(evidence)
    assert all(row[4] != "current_approval" for row in c.values())
    assert any(row[0] == o.key and row[4] == "approval_missing" for row in c.values())


@pytest.mark.parametrize("mutation", ["budget", "claim", "objective"])
def test_reference_path_still_rejects_unsupported_recommendation(bundle, mutation):
    b = change(
        bundle,
        observations=tuple(
            change(o, scope=change(o.scope, max_spend_usd=10))
            for o in bundle.observations
        ),
    )
    b = change(b, scopes=tuple(o.scope for o in b.observations))
    p = parse(b)
    a = advice()
    if mutation == "budget":
        a.rationale.text = "The budget is 125."
    elif mutation == "claim":
        a.rationale.text = "The candidate passes the guardrail."
        a.rationale.sources = ["resulta"]
    else:
        p.header.objective = "net_value"
    s = Script(p, assess_ref(), a)
    d = Agent(
        s,
        None,
        Routing(rounds=1, repairs=0, max_escalations=0),
        reference_assessment=True,
    ).decide(b)
    assert d.status == "REVIEW" and d.row is None
    assert (
        d.reasons[0]
        == {
            "budget": "unsupported numerical claim",
            "claim": "unsupported guardrail claim",
            "objective": "structured conflict objective",
        }[mutation]
    )


def test_followup_allows_only_two_ordered_calls_and_no_legacy_assessment(bundle):
    from audit.phase5d_followup import LIMIT, FollowupProvider, planned_cost
    from campaign.ai.contracts import Advice, Assessment
    from campaign.ai.provider import SOL
    from campaign.ledger import Stop

    s = Script(assess_ref(), advice())
    p = parse(bundle)
    call = FollowupProvider("sample", p, s)
    cfg = Settings(model=SOL)
    with pytest.raises(Stop, match="out-of-order"):
        call.ask("sample", "recommend", cfg, "prompt", {"uncertain": []}, Advice)
    with pytest.raises(Stop, match="contract mismatch"):
        call.ask("sample", "assess0", cfg, "prompt", {}, Assessment)
    call.ask("sample", "assess0", cfg, "prompt", {}, ReferenceAssessment)
    with pytest.raises(Stop, match="duplicate"):
        call.ask("sample", "assess0", cfg, "prompt", {}, ReferenceAssessment)
    call.ask("sample", "recommend", cfg, "prompt", {"uncertain": []}, Advice)
    assert [stage for stage, *_ in s.events] == [
        "assess0_reference_v2",
        "recommend_reference_v2",
    ]
    assert 0 < planned_cost(SOL, call.bound)[1] <= LIMIT


@pytest.mark.parametrize(
    "request_args",
    [
        {"tool": "trial", "delivery": None},
        {"tool": "limits", "delivery": None},
        {"tool": "brief", "delivery": "delivery_x"},
    ],
)
def test_provider_schema_rejects_invalid_tool_shape(request_args):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        assess_ref(requests=[request_args])


def test_tool_and_finding_variants_in_strict_provider_request():
    from pydantic import ValidationError

    sample = assess_ref(
        requests=[
            {"tool": "trial", "delivery": "delivery_x"},
            {"tool": "brief", "delivery": None},
        ],
        findings=[
            {"reference": "r", "relation": "confirmed_measurement", "constraint": None}
        ],
    )
    assert len(sample.requests) == 2
    with pytest.raises(ValidationError):
        assess_ref(
            findings=[
                {
                    "reference": "r",
                    "relation": "confirmed_measurement",
                    "constraint": "any-rule",
                }
            ]
        )
    with pytest.raises(ValidationError):
        assess_ref(
            findings=[{"reference": "r", "relation": "conflict", "constraint": None}]
        )
    body, _ = request_data(
        Settings(model="gpt-6.2-sol"), ASSESS_REFERENCES, {}, ReferenceAssessment, ()
    )
    schema = body["text"]["format"]["schema"]
    assert schema["type"] == "object" and "anyOf" not in schema
    for field in ("requests", "findings"):
        assert len(schema["properties"][field]["items"]["anyOf"]) == 2
