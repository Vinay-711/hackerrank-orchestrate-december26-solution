"""Wave 1 reply shapes using invented request and scope data."""

import pytest
from conftest import change
from test_ai import term

from campaign.ai.semantic import validate_term
from campaign.ai.tools import Evidence, Invalid


@pytest.fixture
def evidence(bundle):
    q = change(bundle.request, outcome_value_usd=26)
    first = change(
        bundle.observations[0], scope=change(bundle.scopes[0], max_spend_usd=8)
    )
    b = change(
        bundle,
        request=q,
        observations=(first, bundle.observations[1]),
        scopes=(first.scope, bundle.scopes[1]),
    )
    return Evidence(b)


@pytest.mark.parametrize(
    "source,excerpt",
    [
        ("unit", "Compare orders"),
        ("tea", "tea"),
    ],
)
def test_matching_request_and_brief_ids_are_global(evidence, source, excerpt):
    t = term(source=source, excerpt=excerpt, scope=[source], unit=None, operator=None)
    validate_term(evidence, t)
    with pytest.raises(Invalid, match="unknown scope"):
        validate_term(evidence, t.model_copy(update={"scope": ["other-case"]}))


@pytest.mark.parametrize(
    "updates",
    [
        {
            "field": "guardrail",
            "unit": "%",
            "value": "10",
            "operator": "<=",
            "excerpt": "@secondary_limit_pct",
            "scope": ["unit"],
        },
        {
            "field": "contribution",
            "unit": "USD per kept",
            "value": "26",
            "excerpt": "@outcome_value_usd",
            "scope": ["unit"],
        },
        {
            "field": "rollout",
            "unit": None,
            "operator": None,
            "value": "Eligible Bay inventory",
            "source": "placea",
            "excerpt": "@eligible",
            "scope": ["placea"],
        },
        {
            "field": "capacity",
            "unit": "USD",
            "operator": "<=",
            "value": "8",
            "source": "placea",
            "excerpt": "@max_spend_usd",
            "scope": ["placea"],
        },
    ],
)
def test_recorded_typed_representations(evidence, updates):
    t = term(**updates)
    validate_term(evidence, t)
    with pytest.raises(Invalid, match="typed source field"):
        validate_term(evidence, t.model_copy(update={"value": "1"}))


def test_per_order_unit_must_match_typed_qualifying_event(evidence):
    t = term(
        field="contribution",
        unit="USD per click",
        value="26",
        excerpt="@outcome_value_usd",
        scope=["unit"],
    )
    with pytest.raises(Invalid, match="typed source field"):
        validate_term(evidence, t)
