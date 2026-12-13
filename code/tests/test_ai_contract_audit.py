"""Contract regression cases, including provider wire and real evidence."""

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import TypeAdapter, ValidationError

from campaign.ai.contracts import DeliveryQuery, Query, RequestWideQuery
from campaign.ai.tools import DESCRIPTIONS, Evidence, Invalid


@given(st.sampled_from(tuple(DESCRIPTIONS)), st.sampled_from([None, "delivery-valid"]))
def test_registered_tool_shapes_match_dispatch_requirements(tool, delivery):
    schema = TypeAdapter(RequestWideQuery | DeliveryQuery)
    wire = {"tool": tool, "delivery": delivery}
    if (tool in ("brief", "scopes")) == (delivery is None):
        assert schema.validate_json(json.dumps(wire)).model_dump() == wire
    else:
        with pytest.raises(ValidationError):
            schema.validate_python(wire)


def test_assessment_does_not_offer_existing_facts_or_absent_trials(bundle):
    evidence = Evidence(bundle)
    evidence.required()
    offer = evidence.availability()
    assert Query(tool="brief", delivery=None) not in offer["available"]
    assert Query(tool="metadata", delivery="a") not in offer["available"]
    assert Query(tool="trial", delivery="a") not in offer["available"]
    assert Query(tool="arms", delivery="a") in offer["retrieved"]


def test_incremental_queries_keep_unseen_same_category_and_reject_unknown(bundle):
    evidence = Evidence(bundle)
    evidence.fetch(Query(tool="secondary", delivery="a"))
    q = Query(tool="secondary", delivery="b")
    assert q in evidence.availability()["available"]
    assert evidence.plan_incremental([q, q]) == [q]
    with pytest.raises(Invalid, match="unauthorized"):
        evidence.plan_incremental([Query(tool="secondary", delivery="other-case")])
    assert evidence.plan_incremental([]) == []


def test_conflict_requires_two_incompatible_authoritative_records(bundle):
    from conftest import approval, replace

    from campaign.ai.assessment import catalog, ground_stabilized
    from campaign.ai.contracts import AuthorityConflict, StabilizedAssessment

    first = bundle.observations[0]
    b = replace(
        bundle,
        first,
        approvals=(
            approval(first, limit_id="signed-a", max_spend_usd=4),
            approval(first, limit_id="signed-b", max_spend_usd=7),
        ),
    )
    evidence = Evidence(b)
    evidence.required()
    available, _ = catalog(evidence)

    def find(role, source=None):
        return next(
            k
            for k, r in available.items()
            if role == r[4] and (not source or r[0] == source)
        )

    a, b = find("approval_review", "signed-a"), find("approval_review", "signed-b")
    a, b = [
        next(
            k
            for k, r in available.items()
            if r[0] == available[ref][0] and r[3] == "max_spend_usd"
        )
        for ref in (a, b)
    ]

    def assess(x, y):
        return StabilizedAssessment(
            findings=[
                AuthorityConflict(reference=x, other_reference=y, relation="conflict")
            ],
            requests=[],
            inspect=[],
            unresolved=[],
        )

    grounded, reviews = ground_stabilized(evidence, assess(a, b), available)
    assert reviews and {grounded[0]["source"], grounded[0]["other_source"]} == {
        "signed-a",
        "signed-b",
    }
    with pytest.raises(Invalid, match="authority conflict"):
        ground_stabilized(evidence, assess(a, find("measurement_value")), available)


@pytest.mark.parametrize(
    "field,value",
    [
        ("unallocated_budget_usd", "-1.00"),
        ("unallocated_budget_usd", "NaN"),
        (
            "allocations_json",
            '[{"ad_variant_id":"ad","scope":{"scope_id":"s"},"allocation_usd":-1}]',
        ),
        (
            "allocations_json",
            '[{"ad_variant_id":"ad","scope":{"scope_id":"s"},"allocation_usd":0.001}]',
        ),
        ("decision_metrics_json", '[{"value":NaN}]'),
    ],
)
def test_serializer_rejects_invalid_values_even_on_marked_pass(field, value):
    from io import StringIO

    from campaign.ai.agent import Decision
    from campaign.ai.output import HEADER, serialize

    row = dict.fromkeys(HEADER, "[]")
    row.update(
        case_id="synthetic",
        rationale="Retain the eligible plan.",
        unallocated_budget_usd="10.00",
    )
    row[field] = value
    with pytest.raises(Invalid):
        serialize(StringIO(), [Decision("PASS", [], [], {}, row=row)])


def test_serialized_strict_schemas_use_closed_required_object_branches():
    from campaign.ai.agent import ASSESS_INCREMENTAL, PARSE, WRITE
    from campaign.ai.contracts import Advice, ScopedInterpretation, StabilizedAssessment
    from campaign.ai.provider import SOL, Settings, request_data

    def walk(node):
        if not isinstance(node, dict):
            return
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])
        assert not {"oneOf", "allOf", "if", "then", "else", "default"} & node.keys()
        for k, value in node.items():
            if k == "description":
                continue
            for child in value if isinstance(value, list) else [value]:
                walk(child)

    for typ, prompt in [
        (ScopedInterpretation, PARSE),
        (StabilizedAssessment, ASSESS_INCREMENTAL),
        (Advice, WRITE),
    ]:
        args, _ = request_data(Settings(model=SOL), prompt, {}, typ, ())
        fmt = args["text"]["format"]
        assert (
            fmt["strict"]
            and fmt["schema"]["type"] == "object"
            and "anyOf" not in fmt["schema"]
        )
        walk(fmt["schema"])


def test_failed_threshold_and_pending_report_are_distinct_catalog_roles():
    from campaign.ai.assessment import catalog
    from campaign.evidence import Store

    with Store(sample=True) as store:
        evidence = Evidence(store.bundle("case_12"))
        evidence.required()
        records, partial = catalog(evidence, guardrail_results=True)
    assert not partial
    by_field = {(v[0], v[3]): v[4] for v in records.values()}
    assert by_field["secondary-report_206", "guardrail_result"] == "guardrail_fail"
    assert by_field["secondary-report_207", "guardrail_result"] == "guardrail_pass"
    assert by_field["secondary-report_208", "selection"] == "pending_measurement"
    assert ("secondary-report_208", "guardrail_result") not in by_field


@pytest.mark.parametrize(
    "mutation",
    [
        {"position": 0},
        {"crop": [0.0, 1.0]},
        {"crop": [0.0, 0.0, 1.5, 1.0]},
        {"target_ms": -1},
    ],
)
def test_stabilized_inspection_wire_rejects_invalid_ranges(mutation):
    from campaign.ai.contracts import StabilizedAssessment

    inspection = {
        "delivery": "current",
        "position": 1,
        "crop": None,
        "target_ms": None,
    } | mutation
    with pytest.raises(ValidationError):
        StabilizedAssessment(
            findings=[], requests=[], inspect=[inspection], unresolved=[]
        )
