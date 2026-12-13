"""Synthetic model messages and adversarial checks. No provider inference."""

import csv
import json
from io import StringIO

import pytest
from conftest import approval, change, replace
from PIL import Image

from campaign.ai.agent import Agent
from campaign.ai.claims import check_creative, check_finding, check_visual
from campaign.ai.contracts import (
    Advice,
    Assessment,
    Claim,
    Creative,
    Finding,
    Inspection,
    Interpretation,
    Query,
    Term,
    Visual,
)
from campaign.ai.media import View, audio_clip, frame_indices, prepare
from campaign.ai.output import HEADER, serialize
from campaign.ai.provider import ProviderFailure, Routing
from campaign.ai.semantic import (
    canonical,
    reconcile,
    validate_interpretation,
    validate_term,
)
from campaign.ai.tools import Evidence, Invalid
from campaign.experiments import comparisons


@pytest.fixture
def bundle(bundle):
    # Success fixture supplies explicit ceilings. Missing ceilings deliberately remain REVIEW.
    rows = tuple(
        change(o, scope=change(o.scope, max_spend_usd=10)) for o in bundle.observations
    )
    return change(bundle, observations=rows, scopes=tuple(o.scope for o in rows))


def term(**kw):
    base = {
        "field": "definition",
        "value": "orders",
        "unit": "count",
        "operator": "=",
        "excerpt": "Compare orders",
        "source": "unit",
        "effective_on": None,
        "scope": [],
        "disposition": "permitted",
        "ambiguous": False,
    }
    return Term(**{**base, **kw})


def parse(b):
    return Interpretation(
        header=canonical(b.request),
        terms=[term()],
        required=["definition", "comparison"],
        requests=[Query(tool="delivery", delivery="a")],
        missing=[],
    )


def assess(**kw):
    return Assessment(
        **{
            "requests": [],
            "unresolved": [],
            "additional_terms": [],
            "inspect": [],
            **kw,
        }
    )


def finding():
    return Finding(
        comparison_id="split",
        control="arma",
        intervention="armb",
        assignment="random assignment",
        changed=["CTA"],
        fixed=["offer"],
        comparable=True,
        pooling="single",
        justification="Only the button changed.",
        primary_result="arma",
        secondary_result="tied",
        attribution="isolated",
        limitations=["Same group only."],
        implication="Retain the original button.",
        sources=["split"],
    )


def advice():
    return Advice(
        funded=["a"],
        rationale=Claim(
            text="Retained orders cost less for the first variant.", sources=["resulta"]
        ),
        alternatives=Claim(
            text="Both variants clear the returns ceiling.", sources=["ratea", "rateb"]
        ),
        change_condition=Claim(
            text="Revisit after returns settle for a new cohort.", sources=["unit"]
        ),
        creative=[],
        comparisons=[finding()],
        proposed=None,
        limitations=[],
    )


class Script:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.events = []

    def ask(self, case, stage, cfg, prompt, payload, schema, images):
        self.events.append((stage, cfg.model, payload))
        if not self.replies:
            raise ProviderFailure("refusal")
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return schema.model_validate_json(r.stable(), strict=True)


def test_mocked_full_path(bundle):
    provider = Script(
        parse(bundle),
        assess(requests=[Query(tool="window", delivery="b")]),
        assess(),
        advice(),
    )
    d = Agent(provider, None).decide(bundle)
    assert d.status == "PASS", d.reasons
    assert [r[0] for r in provider.events] == [
        "interpret",
        "assess0",
        "assess1",
        "recommend",
    ]
    stream = StringIO()
    serialize(stream, [d])
    stream.seek(0)
    row = next(csv.DictReader(stream))
    assert (
        tuple(row) == HEADER
        and json.loads(row["allocations_json"])[0]["allocation_usd"] == 10
    )
    assert len(json.loads(row["comparisons_json"])[0]["arm_results"]) == 2
    assert {"resulta", "ratea", "split"} <= d.manifest.keys()


@pytest.mark.parametrize(
    "field,value",
    [
        ("secondary_limit_pct", "0.10"),
        ("secondary_operator", ">="),
        ("budget_usd", "11"),
        ("as_of", "2026-11-13"),
    ],
)
def test_core_conflict(bundle, field, value):
    p = parse(bundle)
    setattr(p.header, field, value)
    with pytest.raises(Invalid):
        validate_interpretation(Evidence(bundle), p)


def test_missing_constraint(bundle):
    p = parse(bundle)
    p.terms = []
    with pytest.raises(Invalid):
        validate_interpretation(Evidence(bundle), p)


@pytest.mark.parametrize(
    "kw", [{"source": "invented"}, {"excerpt": "Not present"}, {"scope": ["foreign"]}]
)
def test_fake_citations(bundle, kw):
    with pytest.raises(Invalid):
        validate_term(Evidence(bundle), term(**kw))


def test_negation(bundle):
    b = change(bundle, request=change(bundle.request, question="Do not use Bay"))
    with pytest.raises(Invalid):
        validate_term(
            Evidence(b), term(field="region", value="Bay", excerpt="Do not use Bay")
        )


def test_signed_exception(bundle, o):
    text = "Signed contribution is $4 for cupa and already reflects incentives"
    a = approval(o, reason=text)
    b = replace(bundle, o, approvals=(a,))
    p = parse(b)
    t = term(
        field="contribution",
        source=a.limit_id,
        excerpt=text,
        value="4",
        unit="USD",
        scope=["cupa"],
    )
    p.terms.append(t)
    s = reconcile(Evidence(b), p, [])
    assert dict(s.constraints.economics)["a"].already_net


def test_conflicting_finance(bundle):
    b = change(
        bundle,
        request=change(
            bundle.request,
            question="Compare orders. Signed $7 for cupa",
            outcome_value_usd=8,
        ),
    )
    with pytest.raises(Invalid, match="financial"):
        reconcile(
            Evidence(b),
            parse(b),
            [
                term(
                    field="contribution",
                    value="7",
                    unit="USD",
                    scope=["cupa"],
                    excerpt="Signed $7 for cupa",
                )
            ],
        )


@pytest.mark.parametrize(
    "tool,key",
    [
        ("delivery", "foreign"),
        ("brief", "a"),
        ("limits", None),
        ("peer", "a"),
        ("copy", "; delete"),
    ],
)
def test_tool_scope(bundle, tool, key):
    with pytest.raises(Invalid):
        Evidence(bundle).fetch(Query(tool=tool, delivery=key))


def test_tool_limit(bundle):
    with pytest.raises(Invalid):
        Evidence(bundle, 0).fetch(Query(tool="brief", delivery=None))
    with pytest.raises(ValueError):
        Query(tool="sql", delivery=None)


@pytest.mark.parametrize(
    "field,value",
    [
        ("attribution", "causal"),
        ("pooling", "reconciled"),
        ("changed", ["copy"]),
        ("primary_result", "armb"),
    ],
)
def test_assignment(bundle, field, value):
    e = Evidence(bundle)
    e.required()
    result = finding()
    setattr(result, field, value)
    with pytest.raises(Invalid):
        check_finding(e, result, comparisons(bundle)[0])


def test_contaminated(bundle, o):
    b = replace(bundle, o, scope=change(o.scope, audience="refill"))
    e = Evidence(b)
    e.required()
    with pytest.raises(Invalid):
        check_finding(e, finding(), comparisons(b)[0])


def test_repair_preserves_fields(bundle):
    bad = advice()
    bad.funded = ["b"]
    malicious = advice()
    malicious.rationale.text = "Invented $999"
    p = Script(parse(bundle), assess(), bad, malicious)
    d = Agent(p, None).decide(bundle)
    assert d.status == "PASS" and "999" not in d.row["rationale"]
    assert p.events[-1][2]["repair_fields"] == ["funded"]


def test_review_and_bound(bundle):
    bad = advice()
    bad.rationale.text = "We have $100"
    p = Script(parse(bundle), assess(), bad, bad, bad)
    d = Agent(p, None).decide(bundle)
    assert d.status == "REVIEW" and len(p.events) == 5 and not d.row
    assert p.events[-1][1] == Routing().escalation.model
    with pytest.raises(Invalid):
        serialize(StringIO(), [d])


def test_partial_handling(bundle):
    p = Script(ProviderFailure("incomplete"), parse(bundle), assess(), advice())
    assert Agent(p, None).decide(bundle).status == "PASS"


def view():
    return View(
        media_id="original",
        asset="clip",
        ad="cupa",
        delivery="a",
        placement="placea",
        position=1,
        crop=None,
        window=(1000, 2000),
        timestamp_us=1500000,
        size=(60, 40),
        transformation="v",
        rendered="pixels",
    )


def vision(**kw):
    return Inspection(
        observations=[
            Visual(
                **{
                    "frame": "pixels",
                    "media_id": "original",
                    "ad": "cupa",
                    "delivery": "a",
                    "placement": "placea",
                    "gallery_position": 1,
                    "crop": None,
                    "window_ms": [1000, 2000],
                    "timestamp_us": 1500000,
                    "region": "top",
                    "feature": "cup",
                    "visible_copy": None,
                    "offer": None,
                    "cta": None,
                    "language": None,
                    "limitations": ["muted"],
                    **kw,
                }
            )
        ]
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timestamp_us": None},
        {"timestamp_us": 2000000},
        {"window_ms": [0, 3000]},
        {"crop": [0.0, 0.0, 1.0, 1.0]},
        {"gallery_position": 2},
        {"feature": "spoken words"},
        {"frame": "other"},
    ],
)
def test_bad_visual(kwargs):
    with pytest.raises(Invalid):
        check_visual(vision(**kwargs), [view()])


def test_invented_feature(bundle):
    e = Evidence(bundle)
    e.put("frame", {})
    e.visible["frame"] = vision().observations[0]
    c = Creative(
        ad="cupa",
        element="image",
        action="Keep it",
        reference="no such logo",
        source="frame",
        delivery="a",
        scene=None,
        headline=None,
        cta=None,
    )
    with pytest.raises(Invalid):
        check_creative(e, c)


def test_versioned_cache():
    v = view()
    assert (
        len(
            {
                v.cache_key("model", "v1"),
                v.cache_key("model", "v2"),
                v.cache_key("other", "v1"),
                change(v, crop=(0, 0, 1, 0.75)).cache_key("model", "v1"),
                change(v, window=None).cache_key("model", "v1"),
            }
        )
        == 5
    )


def test_image_pipeline(tmp_path, o):
    p = tmp_path / "test.png"
    Image.new("RGB", (100, 50), "red").save(p)
    row = change(o, ad=change(o.ad, media_path="test.png"))
    assert prepare(p, row, crop=(0, 0, 1, 0.5))[0].view.size == (100, 25)
    with pytest.raises(ValueError):
        prepare(p, row, crop=(0, 0, 2, 1))
    with pytest.raises(ValueError):
        prepare(p, row, 2)
    with pytest.raises(ValueError):
        audio_clip(p, (0, 1000))


def test_original_pts():
    meta = {
        "frames": ((0, 1), (700000, 0), (1300000, 1), (1450000, 0)),
        "duration_us": 1800000,
    }
    assert frame_indices(meta, (700, 1450)) == [1, 2]
    with pytest.raises(ValueError):
        frame_indices(meta, (700, 1450), 1450)


def test_counterfactual_term_changes_optimum(bundle):
    b = change(
        bundle, request=change(bundle.request, question="Compare orders. Exclude east.")
    )
    first = b.observations[0]
    b = replace(b, first, scope=change(first.scope, region="east"))
    # Remove the completed comparison from this synthetic targeting example.
    b = change(
        b, observations=tuple(change(row, experiments=()) for row in b.observations)
    )
    p = parse(b)
    p.required = ["definition", "region"]
    p.terms.append(
        term(
            field="region",
            value="east",
            excerpt="Exclude east",
            disposition="prohibited",
        )
    )
    a = advice()
    a.comparisons = []
    a.funded = ["b"]
    a.rationale = Claim(
        text="The western cohort has supported retained orders.", sources=["resultb"]
    )
    result = Agent(Script(p, assess(), a), None).decide(b)
    assert result.status == "PASS" and result.calculated["funded"] == {"b": 10}
    assert all(
        x["source"] == "unit"
        for event in result.trace
        if event.get("stage") == "reconciliation"
        for x in event["header"]
    )


def test_negation_fragment(bundle):
    b = change(bundle, request=change(bundle.request, question="Never use Bay."))
    with pytest.raises(Invalid):
        validate_term(Evidence(b), term(field="region", value="Bay", excerpt="Bay"))


def test_bad_proposal(bundle):
    from campaign.ai.contracts import Proposal

    a = advice()
    a.proposed = Proposal(
        control="existing copy",
        treatment="question opening",
        change="opening",
        fixed=["audience"],
        primary="cost_per_outcome",
        guardrail="returns",
        switch="Switch on improvement.",
        sources=["unit"],
    )
    p = Script(parse(bundle), assess(), a)
    d = Agent(p, None, Routing(repairs=0, max_escalations=0)).decide(bundle)
    assert d.status == "REVIEW" and "missing test controls" in d.reasons


def test_same_paired_initial_inputs(bundle):
    from campaign.ai.provider import SOL, TERRA, Settings

    seen = []
    for model in [TERRA, SOL]:
        cfg = Settings(model=model)
        p = Script(parse(bundle), assess(), advice())
        d = Agent(p, None, Routing(routine=cfg, complex=cfg), paired=True).decide(
            bundle
        )
        assert d.status == "PASS"
        seen.append([e["input_hash"] for e in d.trace if "input_hash" in e])
    assert seen[0] == seen[1] and len(seen[0]) == 3


def test_incomplete_supplement(bundle):
    p = Script(
        parse(bundle), assess(requests=[Query(tool="segments", delivery="a")]), advice()
    )
    d = Agent(p, None, Routing(rounds=1)).decide(bundle)
    assert d.status == "REVIEW" and "retrieval round limit" in d.reasons


def test_independent_pending_approval(bundle):
    first = bundle.observations[0]
    b = replace(bundle, first, scope=change(first.scope, max_spend_usd=None))
    result = Agent(Script(parse(b), assess(), advice()), None).decide(b)
    assert result.status == "REVIEW" and any(
        "unspecified ceiling" in reason for reason in result.reasons
    )
    with pytest.raises(Invalid):
        serialize(StringIO(), [result])


def test_duplicate_pixels_distinct_times():
    second = change(view(), timestamp_us=1700000)
    claims = vision()
    with pytest.raises(Invalid, match="missing frame"):
        check_visual(claims, [view(), second])
    claims.observations.extend(vision(timestamp_us=1700000).observations)
    check_visual(claims, [view(), second])


def test_vision_review_and_cache(bundle, tmp_path):
    from types import SimpleNamespace

    from campaign.ai.contracts import Inspect

    path = tmp_path / "photo.jpg"
    Image.new("RGB", (140, 90), "blue").save(path)
    o = bundle.observations[0]
    b = replace(bundle, o, ad=change(o.ad, media_path="photo.jpg"))
    item = prepare(path, b.observations[0])[0].view
    batch = vision(
        frame=item.rendered,
        media_id=item.media_id,
        window_ms=None,
        timestamp_us=None,
        feature="blue background",
    )
    checks = assess(
        inspect=[Inspect(delivery="a", position=1, crop=None, target_ms=None)]
    )
    a = advice()
    a.comparisons[0].changed.append("asset")
    a.comparisons[0].attribution = "package"
    provider = Script(parse(b), checks, batch, a, parse(b), checks, a)
    engine = Agent(provider, SimpleNamespace(media=lambda ad: (path,)))
    first = engine.decide(b)
    second = engine.decide(b)
    assert first.status == second.status == "REVIEW"
    assert first.row and second.row and any("visual truth" in r for r in first.reasons)
    assert len([x for x in provider.events if x[0].startswith("vision")]) == 1
    assert any(e.get("cache_hit") for e in second.trace)


def test_complete_sdk_mock_integration(tmp_path, bundle):
    import httpx2
    import openai

    from campaign.ai.provider import PRICES, Provider
    from campaign.ledger import Ledger, Policy

    replies = [parse(bundle), assess(), advice()]

    def transport(request):
        body = json.loads(request.content)
        reply = replies.pop(0)
        assert body["text"]["format"]["name"] == type(reply).__name__
        return httpx2.Response(
            200,
            json={
                "id": "sim",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": body["model"],
                "parallel_tool_calls": False,
                "tools": [],
                "tool_choice": "auto",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "id": "sim",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "annotations": [],
                                "text": reply.stable(),
                            }
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 700,
                    "input_tokens_details": {
                        "cached_tokens": 10,
                        "cache_write_tokens": 40,
                    },
                    "output_tokens": 230,
                    "output_tokens_details": {"reasoning_tokens": 4},
                    "total_tokens": 930,
                },
            },
        )

    sdk = openai.OpenAI(
        api_key="test-only",
        base_url="https://invalid.example/v1",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(transport)),
    )
    db = Ledger(
        tmp_path / "state",
        Policy(enabled=True, run="offline", prices=PRICES, cap=1, max_output=3500),
    )
    provider = Provider(db, enabled=True, client=sdk)
    d = Agent(provider, None).decide(bundle)
    assert d.status == "PASS" and not replies and len(provider.events) == 3
    assert all(r["spent"] > 0 and r["reserved"] == 0 for r in db.totals().values())
    assert Agent(provider, None).decide(bundle).row == d.row
    assert all(e["status"] == "resumed" for e in provider.events[3:])


@pytest.mark.parametrize("status", ["REVIEW", "FAIL"])
def test_prediction_serialization_preserves_independent_concerns(bundle, status):
    decision = Agent(Script(parse(bundle), assess(), advice()), None).decide(bundle)
    assert decision.row
    decision.status = status
    decision.reasons = ["quality concern"]
    stream = StringIO()
    serialize(stream, [decision], predictions=True)
    assert next(csv.DictReader(StringIO(stream.getvalue()))) == decision.row
    assert decision.status == status and decision.reasons == ["quality concern"]
    decision.row = None
    with pytest.raises(Invalid):
        serialize(StringIO(), [decision], predictions=True)
