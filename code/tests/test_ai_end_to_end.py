"""Synthetic independent oracles, with only scripted provider payloads."""

import csv
import json
from datetime import timedelta
from io import StringIO

import pytest
from conftest import approval, change, refresh
from test_ai import Script, advice, assess, parse, term

from audit.counterfactuals import build
from campaign.ai.agent import Agent
from campaign.ai.contracts import Claim, Interpretation, Proposal, Query
from campaign.ai.output import serialize
from campaign.ai.provider import Routing
from campaign.ai.semantic import canonical, validate_term
from campaign.ai.tools import Evidence, Invalid


def rows(b, *observations, request=None):
    return change(
        b,
        request=request or b.request,
        observations=observations,
        scopes=tuple(o.scope for o in observations),
    )


def with_cap(o, amount):
    return change(o, scope=change(o.scope, max_spend_usd=amount))


@pytest.fixture(name="bounded_bundle")
def _bounded_bundle(bundle):
    return rows(bundle, *(with_cap(o, 10) for o in bundle.observations))


def mock_advice(keys, source):
    a = advice()
    a.rationale = Claim(
        text="The selected historical reports describe retained orders.",
        sources=[source],
    )
    a.alternatives.sources = [source]
    a.change_condition.sources = [source]
    a.funded = keys
    a.comparisons = []
    return a


def text_parse(b, terms=(), required=()):
    question = b.request.question
    definition = (
        "Credit only a retained order after fulfillment."
        if question.endswith("Credit only a retained order after fulfillment.")
        else "Compare orders"
    )
    return Interpretation(
        header=canonical(b.request),
        terms=[
            term(
                source=b.request.case_id,
                value="retained order",
                excerpt=definition,
                unit=None,
                operator=None,
            ),
            *terms,
        ],
        required=["definition", *required],
        requests=[Query(tool="metadata", delivery=b.observations[0].key)],
        missing=[],
    )


def drive(b, p, a, store=None, assessment=None, view=None):
    provider = Script(p, assessment or assess(), *((view,) if view else ()), a)
    decision = Agent(
        provider, store, Routing(rounds=1, repairs=0, max_escalations=0)
    ).decide(b)
    return decision, [event[0] for event in provider.events]


def csv_funds(d, b):
    buf = StringIO()
    serialize(buf, [d])
    row = next(csv.DictReader(StringIO(buf.getvalue())))
    assert row["case_id"] == b.request.case_id
    key_by_pair = {(o.scope.scope_id, o.ad.ad_id): o.key for o in b.observations}
    return {
        key_by_pair[(r["scope"]["scope_id"], r["ad_variant_id"])]: r["allocation_usd"]
        for r in json.loads(row["allocations_json"])
    }, float(row["unallocated_budget_usd"])


@pytest.mark.parametrize(
    "scenario,wanted",
    [
        ("straight", {"a": 10}),
        ("partial", {"a": 4}),
        ("abstain", {}),
        ("compete", {"a": 6, "b": 4}),
        ("ineligible", {"b": 10}),
        ("pending", {"b": 10}),
        ("delayed", {"b": 10}),
    ],
)
def test_complete_allocation_paths(bounded_bundle, scenario, wanted):
    bundle = bounded_bundle
    q = (
        bundle.request
        if scenario != "compete"
        else change(bundle.request, objective="max_confirmed_outcomes")
    )
    a, b = [change(o, experiments=()) for o in bundle.observations]
    if scenario == "partial":
        a, b = with_cap(a, 4), with_cap(b, 0)
    if scenario == "abstain":
        a, b = with_cap(a, 0), with_cap(b, 0)
    if scenario == "compete":
        a = with_cap(a, 6)
    if scenario == "ineligible":
        a = change(a, scope=change(a.scope, eligible=False))
    if scenario == "pending":
        audit = change(
            a.secondary[0],
            report_id="pending",
            numerator=None,
            settles_on=q.as_of + timedelta(days=1),
        )
        a = refresh(a, q, secondary=(*a.secondary, audit))
    if scenario == "delayed":
        prior = approval(a, limit_id="current", max_spend_usd=0)
        future = approval(
            a, limit_id="future", effective_on=q.as_of + timedelta(days=1)
        )
        a = refresh(a, q, approvals=(prior, future))
    fixture = rows(bundle, a, b, request=q)
    p = text_parse(fixture)
    source = "resultb" if wanted == {"b": 10} else "resulta"
    d, calls = drive(fixture, p, mock_advice(list(wanted), source))
    if scenario == "pending":
        assert d.status == "REVIEW" and d.calculated["funded"] == wanted
        assert "unresolved evidence" in d.reasons
        with pytest.raises(Invalid):
            serialize(StringIO(), [d])
        return
    assert d.status == "PASS", d.reasons
    assert calls == ["interpret", "assess0", "recommend"]
    assert csv_funds(d, fixture) == (wanted, 10 - sum(wanted.values()))


@pytest.mark.parametrize(
    "scenario,wanted", [("shared", 7), ("incentive", 12), ("fixed", 5)]
)
def test_economics_and_fixed_bookings(scenario, wanted):
    b = build(scenario)
    terms, required = [], []
    if scenario == "shared":
        terms.append(
            term(
                field="shared",
                value="7",
                unit="USD",
                operator="<=",
                excerpt="The shared cap published and effective on 2026-01-05 is $7.",
                source=b.request.case_id,
            )
        )
        required.append("shared")
    if scenario == "incentive":
        terms.append(
            term(
                field="contribution",
                value="4",
                unit="USD",
                excerpt="@outcome_value_usd",
                source=b.request.case_id,
            )
        )
    if scenario == "fixed":
        terms.append(
            term(
                field="fixed",
                value="whole signed blocks",
                excerpt="No partial blocks.",
                operator=None,
                unit=None,
                source=b.request.case_id,
                disposition="conditional",
            )
        )
        required.append("fixed")
    d, _ = drive(b, text_parse(b, terms, required), mock_advice(["batch1"], "out1"))
    assert d.calculated and d.calculated["funded"] == {"batch1": wanted}, d.reasons
    assert d.status == "PASS", d.reasons
    assert csv_funds(d, b) == ({"batch1": wanted}, 12 - wanted)


def test_insufficient_test_budget(bounded_bundle):
    bundle = bounded_bundle
    q = change(
        bundle.request,
        question="Compare orders. A useful test requires at least $6 of media per arm plus a one-time $2 setup fee.",
    )
    b = rows(
        bundle, *(change(o, experiments=()) for o in bundle.observations), request=q
    )
    a = mock_advice(["a"], "resulta")
    a.proposed = Proposal(
        control="original caption",
        treatment="shorter caption",
        change="caption length",
        fixed=["audience", "placement", "offer"],
        primary=q.objective,
        guardrail=q.secondary_metric,
        switch="Switch if retained orders improve within the limit.",
        sources=[q.case_id],
    )
    d, _ = drive(b, text_parse(b, required=["experiment"]), a)
    assert d.calculated["future"]["estimated_cost_usd"] == 14
    assert d.calculated["future"]["fits_budget"] is False
    assert d.status == "PASS", d.reasons
    assert csv_funds(d, b) == ({"a": 10}, 0)


@pytest.mark.parametrize(
    "mutation",
    [
        "fabricated",
        "direction",
        "wrong amount",
        "ineligible choice",
        "pooling",
        "contradiction",
    ],
)
def test_reject_invalid_model_payload(bounded_bundle, mutation):
    bundle = bounded_bundle
    p = parse(bundle)
    a = advice()
    if mutation == "fabricated":
        a.rationale.sources = ["made-up"]
    elif mutation == "direction":
        p.header.secondary_operator = ">="
    elif mutation == "wrong amount":
        a.rationale.text = "Commit 20 USD."
    elif mutation == "ineligible choice":
        a.funded = ["foreign"]
    elif mutation == "pooling":
        a.comparisons[0].pooling = "reconciled"
    else:
        a.rationale.text = "Buy the other variant."
    d, _ = drive(bundle, p, a)
    assert d.status != "PASS" and d.row is None
    with pytest.raises(Invalid):
        serialize(StringIO(), [d])


@pytest.mark.parametrize("case", ["currency", "sign", "date", "field"])
def test_source_identity_prevents_borrowing_an_amount(bounded_bundle, case):
    bundle = bounded_bundle
    q = change(
        bundle.request,
        question="Revenue is $8. Signed contribution is -$4 for cupa.",
        outcome_value_usd="-4",
    )
    e = Evidence(change(bundle, request=q))
    t = term(
        field="contribution",
        source=q.case_id,
        excerpt="@outcome_value_usd",
        value="-4",
        unit="USD",
    )
    validate_term(e, t)
    edits = {
        "currency": {"unit": "EUR"},
        "sign": {"value": "4"},
        "date": {"effective_on": "2026-04-21"},
        "field": {"value": "8"},
    }
    with pytest.raises(Invalid):
        validate_term(e, t.model_copy(update=edits[case]))


@pytest.mark.parametrize("unsupported", [False, True])
def test_creative_asset_through_workflow(bounded_bundle, tmp_path, unsupported):
    from PIL import Image
    from test_ai import vision

    from campaign.ai.contracts import Creative, Inspect
    from campaign.ai.media import prepare
    from campaign.ai.provider import fingerprint
    from campaign.evidence import Store

    q = change(
        bounded_bundle.request, question="Compare orders and review the creative."
    )
    (tmp_path / "media").mkdir()
    path = tmp_path / "media" / "photo.jpg"
    Image.new("RGB", (80, 80), "blue").save(path)
    first, second = [change(o, experiments=()) for o in bounded_bundle.observations]
    first = change(first, ad=change(first.ad, media_path="media/photo.jpg"))
    b = rows(bounded_bundle, first, second, request=q)
    media = Store.__new__(Store)
    media.root, media.files, media._ads = tmp_path, (), {first.ad.ad_id: first.ad}
    media.stamp = media._stamp()
    v = prepare(path, first)[0].view
    feature = "heard a voice" if unsupported else "blue background"
    batch = vision(
        frame=v.rendered,
        media_id=v.media_id,
        ad=first.ad.ad_id,
        delivery=first.key,
        placement=v.placement,
        window_ms=None,
        timestamp_us=None,
        feature=feature,
    )
    frame = (
        "frame_"
        + fingerprint([v.rendered, first.key, None, None, v.position, None])[:20]
    )
    a = mock_advice(["a"], "resulta")
    a.creative = [
        Creative(
            ad=first.ad.ad_id,
            delivery=first.key,
            action="retain",
            element="background",
            source=frame,
            reference=feature,
            headline=None,
            scene=None,
            cta=None,
        )
    ]
    d, calls = drive(
        b,
        text_parse(b, required=["creative"]),
        a,
        media,
        assess(inspect=[Inspect(delivery="a", position=1, crop=None, target_ms=None)]),
        batch,
    )
    if unsupported:
        assert d.status == "REVIEW" and "unsupported audio or performance" in d.reasons
        assert "recommend" not in calls
    else:
        assert d.status == "REVIEW" and d.row, d.reasons
        assert calls == ["interpret", "assess0", "vision0", "recommend"]
        assert "visual truth and approval need independent inspection" in d.reasons
    with pytest.raises(Invalid):
        serialize(StringIO(), [d])
