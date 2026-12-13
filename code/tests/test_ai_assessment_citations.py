"""Assessment date and citation regressions adapted from a saved failure."""

import pytest
from test_ai import Script, assess, parse, term

from campaign.ai.agent import Agent
from campaign.ai.provider import Routing


@pytest.mark.parametrize(
    "edits,reason",
    [
        ({"field": "definition", "effective_on": "2026-04-22"}, "uncited activation"),
        (
            {
                "field": "calculation",
                "excerpt": '"budget_usd":"10"; "success_event":"kept"',
            },
            "invalid source excerpt",
        ),
    ],
)
def test_assessment_stops_at_invalid_citation(bundle, edits, reason):
    t = term(**edits)
    provider = Script(parse(bundle), assess(additional_terms=[t]))
    result = Agent(
        provider, None, Routing(rounds=1, repairs=0, max_escalations=0)
    ).decide(bundle)
    assert result.status == "REVIEW" and result.reasons == [reason]
    assert result.row is None
    assert [stage for stage, *_ in provider.events] == ["interpret", "assess0"]
