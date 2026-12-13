import pytest
from conftest import change
from test_ai import term

from campaign.ai.contracts import Query
from campaign.ai.semantic import validate_term
from campaign.ai.tools import Evidence, Invalid


def test_structured_eligibility_citation(bundle):
    scope = change(bundle.scopes[0], eligible=False)
    b = change(
        bundle,
        scopes=(scope, *bundle.scopes[1:]),
        observations=(
            change(bundle.observations[0], scope=scope),
            *bundle.observations[1:],
        ),
    )
    t = term(
        field="rollout",
        value="ineligible",
        excerpt='"eligible":false',
        source=scope.scope_id,
        scope=[scope.scope_id],
        unit=None,
        disposition="prohibited",
    )
    validate_term(Evidence(b), t)
    with pytest.raises(Invalid):
        validate_term(Evidence(b), t.model_copy(update={"disposition": "permitted"}))


def test_typed_guardrail_relation_cannot_change_amount(bundle):
    t = term(
        field="guardrail",
        value="10",
        excerpt="@secondary_limit_pct",
        unit="percent",
        operator="<=",
    )
    validate_term(Evidence(bundle), t)
    with pytest.raises(Invalid):
        validate_term(Evidence(bundle), t.model_copy(update={"value": "12"}))


def test_evidence_selection_is_qualitative(bundle):
    q = change(
        bundle.request,
        question="The latest cancellation audit replaces the previous rate.",
    )
    validate_term(
        Evidence(change(bundle, request=q)),
        term(
            field="evidence_selection",
            excerpt=q.question,
            value=q.question,
            unit=None,
            operator=None,
            disposition="conditional",
        ),
    )


def test_required_retrievals_do_not_use_discretionary_budget(bundle):
    e = Evidence(bundle, limit=1)
    e.required()
    q = [
        Query(tool="outcomes", delivery="a"),
        Query(tool="secondary", delivery="b"),
        Query(tool="metadata", delivery="a"),
    ]
    assert e.plan_queries(q) == [q[-1]]
    assert e.limit == 1


def test_unique_ad_alias_and_foreign_id(bundle):
    e = Evidence(bundle)
    q = Query(tool="limits", delivery=bundle.observations[0].ad.ad_id)
    assert e.plan_queries([q])[0].delivery == "a"
    with pytest.raises(Invalid, match="unauthorized"):
        e.plan_queries([q.model_copy(update={"delivery": "foreign-ad"})])


def test_repeated_financial_amount_cannot_bind_to_wrong_ad(bundle):
    q = change(
        bundle.request, question="Signed contribution is $4 for cupa and $8 for cupb."
    )
    e = Evidence(change(bundle, request=q))
    t = term(
        field="contribution",
        source=q.case_id,
        excerpt=q.question,
        value="4",
        unit="USD",
        scope=["cupa"],
    )
    validate_term(e, t)
    with pytest.raises(Invalid, match="financial scope"):
        validate_term(e, t.model_copy(update={"value": "8"}))


def test_pub_date_does_not_replace_activation(bundle):
    q = change(
        bundle.request,
        question="Published on 2026-04-21, effective on 2026-04-23. Use Bay.",
    )
    e = Evidence(change(bundle, request=q))
    t = term(
        field="region",
        value="Bay",
        source=q.case_id,
        excerpt=q.question,
        unit=None,
        effective_on="2026-04-21",
    )
    with pytest.raises(Invalid, match="activation date does not match"):
        validate_term(e, t)
    with pytest.raises(Invalid, match="later-effective"):
        validate_term(e, t.model_copy(update={"effective_on": "2026-04-23"}))


def test_ambiguous_alias_and_discretionary_limit(bundle):
    first, second = bundle.observations
    e = Evidence(bundle, limit=1)
    with pytest.raises(Invalid, match="tool budget"):
        e.plan_queries([Query(tool=n, delivery="a") for n in ("metadata", "window")])
    b = change(
        bundle,
        observations=(
            first,
            change(
                second,
                ad=first.ad,
                delivery=change(second.delivery, ad_id=first.ad.ad_id),
            ),
        ),
    )
    with pytest.raises(Invalid, match="ambiguous ad ID"):
        Evidence(b).plan_queries([Query(tool="delivery", delivery=first.ad.ad_id)])


def test_phase5d_dry_cap_and_wave_gate(tmp_path, monkeypatch):
    from decimal import Decimal

    from audit import phase5d
    from campaign.ledger import Stop

    root = tmp_path / "phase5d01"
    monkeypatch.setattr(phase5d, "STATE", root)
    assert sum(
        Decimal(str(phase5d.plan(w)["maximum_usd"])) for w in phase5d.WAVES
    ) == Decimal("1.9895")
    assert all(phase5d.plan(w)["retry_slots"] == 0 for w in phase5d.WAVES)
    with pytest.raises(Stop, match="earlier wave incomplete"):
        phase5d.execute(2, Decimal("2.00"), prompt=False)
    assert {p.name for p in root.iterdir()} == {"lock"}
    with pytest.raises(Stop, match="authorization required"):
        phase5d.execute(1, Decimal("1.99"), prompt=False)


def test_tool_registry_and_served_window_in_assessment():
    from typing import get_args

    from campaign.ai.contracts import Tool
    from campaign.ai.tools import DESCRIPTIONS
    from campaign.evidence import Store, served

    assert set(get_args(Tool)) == set(DESCRIPTIONS)
    with Store() as store:
        b = next(
            b
            for k in store.requests
            if (b := store.bundle(k)).peers
            and any(o.experiments and o.segments for o in b.observations)
        )
        evidence = Evidence(b)
        delivery = next(o for o in b.observations if o.experiments and o.segments)
        for name in DESCRIPTIONS:
            key = (
                None
                if name in ("brief", "scopes")
                else b.peers[0].key
                if name == "peer"
                else delivery.key
            )
            evidence.fetch(Query(tool=name, delivery=key))
        assert evidence.summary()["served_windows"][delivery.key] == served(delivery)
