"""Invented two-placement evidence only. No worked or scored keys."""

from datetime import date
from decimal import Decimal as D

import pytest

from campaign.constraints import ConstraintSpec, RequestSpec, compile_problem
from campaign.domain import (
    Ad,
    Approval,
    CampaignBrief,
    Delivery,
    EvidenceBundle,
    MarketingRequest,
    Membership,
    Observation,
    OutcomeSnapshot,
    Scope,
    SecondarySnapshot,
)
from campaign.optimize import solve
from campaign.temporal import resolve

DAY = date(2026, 4, 22)


def change(obj, **kw):
    return type(obj).model_validate({**obj.model_dump(), **kw})


def refresh(o, q, **kw):
    o = change(o, **kw)
    return change(
        o,
        primary=resolve(o.outcomes, q, o.delivery),
        guardrail=resolve(o.secondary, q, o.delivery),
        clearance=resolve(o.approvals, q, o.delivery),
    )


def replace(b, o, **kw):
    rows = (refresh(o, b.request, **kw), *b.observations[1:])
    return change(b, observations=rows, scopes=tuple(x.scope for x in rows))


def spec(b, mode="yield", **kw):
    return RequestSpec(
        case_id=b.request.case_id, mode=mode, constraints=ConstraintSpec(**kw)
    )


def allocate(b, mode="yield", **kw):
    return solve(compile_problem(b, spec(b, mode, **kw)))


def approval(o, **kw):
    a = Approval(
        scope_id=o.scope.scope_id,
        ad_id=o.ad.ad_id,
        limit_id="permission",
        reported_on=DAY,
        effective_on=DAY,
        max_spend_usd=8,
        remaining_capacity=None,
        reason="Signed for this flight",
    )
    return change(a, **kw)


@pytest.fixture
def bundle():
    q = MarketingRequest(
        case_id="unit",
        campaign_id="tea",
        question="Compare orders",
        as_of=DAY,
        decision_deadline=DAY,
        budget_usd=10,
        objective="cost_per_outcome",
        success_event="kept",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="returns",
        secondary_operator="<=",
        secondary_limit_pct=10,
    )

    def make(k, n):
        a = Ad(
            ad_id="cup" + k,
            campaign_id=q.campaign_id,
            ad_copy="Tea",
            cta=k,
            ad_source="campaign",
            brand="Tea",
            media_path="",
        )
        s = Scope(
            scope_id="place" + k,
            case_id=q.case_id,
            country="XX",
            region="Bay",
            platform="mobile",
            channel="feed",
            device="tablet",
            os="x",
            age_band="all",
            audience="students",
            language="en",
            eligible=True,
            max_spend_usd=None,
        )
        d = Delivery(
            scope_id=s.scope_id,
            delivery_id=k,
            ad_id=a.ad_id,
            delivery_date=DAY,
            clicks=12,
            interactions=10,
            impressions=100,
            spend_usd=D(10),
            video_starts=None,
        )
        p = OutcomeSnapshot(
            report_id="result" + k,
            delivery_id=k,
            reported_on=DAY,
            settles_on=None,
            event=q.success_event,
            stage="outcome",
            count=n,
            measurement_definition="Signed retained orders",
        )
        g = SecondarySnapshot(
            report_id="rate" + k,
            delivery_id=k,
            reported_on=DAY,
            settles_on=None,
            metric=q.secondary_metric,
            numerator=1,
            denominator=20,
            window_days=7,
        )
        m = Membership(
            comparison_id="split",
            arm_id="arm" + k,
            delivery_id=k,
            assignment_method="random assignment",
            changed_element="CTA",
            held_fixed="offer",
            reported_on=DAY,
        )
        return Observation(
            delivery=d,
            scope=s,
            ad=a,
            outcomes=(p,),
            secondary=(g,),
            approvals=(),
            experiments=(m,),
            segments=(),
            primary=resolve([p], q, d),
            guardrail=resolve([g], q, d),
            clearance=resolve([], q, d),
        )

    rows = (make("a", 10), make("b", 5))
    return EvidenceBundle(
        request=q,
        brief=CampaignBrief(campaign_id="tea", filename="brief", text="tea"),
        scopes=tuple(o.scope for o in rows),
        observations=rows,
    )


@pytest.fixture
def o(bundle):
    return bundle.observations[0]
