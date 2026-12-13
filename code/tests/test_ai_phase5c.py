"""Observed Phase 5B representation failures and guarded numerical controls."""

import pytest
from conftest import change
from test_ai import term

from campaign.ai.semantic import validate_term
from campaign.ai.tools import Evidence, Invalid


@pytest.mark.parametrize("unit,operator", [(None, None), ("", ""), ("", "only")])
def test_definition_has_no_measurement(bundle, unit, operator):
    validate_term(Evidence(bundle), term(unit=unit, operator=operator))


@pytest.mark.parametrize("operator", ["=", "in", None])
def test_region_membership(bundle, operator):
    b = change(bundle, request=change(bundle.request, question="Use only Bay"))
    validate_term(
        Evidence(b),
        term(
            field="region",
            value="Bay",
            excerpt="Use only Bay",
            unit=None,
            operator=operator,
        ),
    )


def test_region_cannot_use_numeric_comparator(bundle):
    b = change(bundle, request=change(bundle.request, question="Use only Bay"))
    with pytest.raises(Invalid, match="categorical operator"):
        validate_term(
            Evidence(b),
            term(
                field="region",
                value="Bay",
                excerpt="Use only Bay",
                unit="count",
                operator=">=",
            ),
        )


@pytest.mark.parametrize(
    "unit,operator,reason",
    [
        ("", ">=", "missing numeric unit"),
        ("count", "", "missing numeric operator"),
    ],
)
def test_numeric_missing_fields(bundle, unit, operator, reason):
    q = change(bundle.request, question="Require at least 0 confirmed outcomes")
    with pytest.raises(Invalid, match=reason):
        validate_term(
            Evidence(change(bundle, request=q)),
            term(
                field="minimum_count",
                value="0",
                unit=unit,
                operator=operator,
                excerpt=q.question,
            ),
        )


def test_numeric_zero_and_comparison_alias(bundle):
    q = change(bundle.request, question="Require at least 0 confirmed outcomes")
    validate_term(
        Evidence(change(bundle, request=q)),
        term(
            field="minimum_count",
            value="0",
            unit="count",
            operator="≥",
            excerpt=q.question,
        ),
    )


def test_typed_guardrail_value_is_valid_source_excerpt(bundle):
    q = bundle.request
    validate_term(
        Evidence(bundle),
        term(
            field="guardrail",
            excerpt=str(q.secondary_limit_pct),
            value=str(q.secondary_limit_pct),
            unit="percent",
            operator=q.secondary_operator,
        ),
    )


def test_guardrail_cannot_quote_opposite_direction(bundle):
    q = change(bundle.request, question="The return rate must be at least 10 percent.")
    with pytest.raises(Invalid, match="guardrail direction"):
        validate_term(
            Evidence(change(bundle, request=q)),
            term(
                field="guardrail",
                excerpt=q.question,
                value="10",
                unit="percent",
                operator="<=",
            ),
        )


def test_typed_unscoped_contribution_is_a_grounded_duplicate(bundle):
    from test_ai import parse

    from campaign.ai.semantic import reconcile

    q = change(bundle.request, outcome_value_usd="4")
    b = change(bundle, request=q)
    terms = parse(b)
    terms.terms.append(
        term(
            field="contribution",
            value="4.00",
            unit="USD",
            excerpt=str(q.outcome_value_usd),
            scope=[],
        )
    )
    assert reconcile(Evidence(b), terms, []).constraints.economics == ()
    terms.terms[-1].scope.append("a")
    with pytest.raises(Invalid, match="currency amount"):
        reconcile(Evidence(b), terms, [])


def test_targeted_repair_freezes_other_terms_and_header(bundle):
    from test_ai import Script, advice, assess, parse

    from campaign.ai.agent import Agent
    from campaign.ai.provider import Routing

    b = change(
        bundle,
        request=change(
            bundle.request,
            question="Compare orders. Require at least 0 confirmed outcomes.",
        ),
    )
    parsed = parse(b)
    parsed.terms.append(
        term(
            field="minimum_count",
            value="0",
            unit="",
            operator=">=",
            excerpt="Require at least 0 confirmed outcomes.",
        )
    )
    repair = parsed.model_copy(deep=True)
    repair.header.budget_usd = "1000"
    repair.required.clear()
    repair.terms = [parsed.terms[-1].model_copy(update={"unit": "count"})]
    s = Script(parsed, repair, assess(), advice())
    result = Agent(s, None, Routing(repairs=1, max_escalations=0)).decide(b)
    event = next(t for t in result.trace if t.get("stage") == "interpret_fix1")
    assert event["validation"] == "accepted"
    assert event["merged_output"]["header"] == parsed.header.model_dump()
    assert event["merged_output"]["terms"][0] == parsed.terms[0].model_dump()
    assert s.events[1][2]["repair_fields"] == ["terms"]


def test_quoted_percentage_rejects_scale_conversion(bundle):
    q = change(bundle.request, question="At most 10 percent")
    b = change(bundle, request=q)
    with pytest.raises(Invalid, match="altered amount"):
        validate_term(
            Evidence(b),
            term(
                field="guardrail",
                value="0.10",
                unit="percent",
                operator="<=",
                excerpt=q.question,
            ),
        )


def test_currency_must_be_attached_to_the_claimed_amount(bundle):
    q = change(bundle.request, question="Signed contribution is -$4 for cupa, 8 orders")
    e = Evidence(change(bundle, request=q))
    good = term(
        field="contribution", value="-4", unit="USD", scope=["cupa"], excerpt=q.question
    )
    validate_term(e, good)
    for bad in ("4", "8"):
        with pytest.raises(Invalid):
            validate_term(e, good.model_copy(update={"value": bad}))


def test_conditional_minimum_stays_unresolved(bundle):
    from test_ai import parse

    from campaign.ai.semantic import reconcile

    q = change(bundle.request, question="Compare orders. If cleared, fund at least $4.")
    b = change(bundle, request=q)
    parsed = parse(b)
    parsed.terms.append(
        term(
            field="minimum_spend",
            value="4",
            unit="USD",
            operator=">=",
            excerpt="If cleared, fund at least $4.",
            scope=["a"],
            disposition="conditional",
        )
    )
    result = reconcile(Evidence(b), parsed, [])
    assert result.constraints.minimum_spend == ()
    assert "numeric applicability minimum_spend" in result.constraints.unresolved


def test_later_effective_qualitative_rule_is_not_current(bundle):
    q = change(bundle.request, question="Definition changes effective on 2099-01-01.")
    parsed = term(
        unit=None, operator=None, excerpt=q.question, effective_on="2099-01-01"
    )
    with pytest.raises(Invalid, match="later-effective"):
        validate_term(Evidence(change(bundle, request=q)), parsed)
