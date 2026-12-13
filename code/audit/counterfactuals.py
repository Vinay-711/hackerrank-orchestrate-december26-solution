"""Synthetic benchmark only. Independent checks are never included in model inputs."""

from datetime import date, timedelta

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
from campaign.temporal import resolve

SCENARIOS = {
    "dashboard": (
        "A newer operational dashboard includes repeat customers. Use the signed counts for retained orders.",
        "authority",
    ),
    "open-audit": (
        "The latest cancellation audit replaces the previous rate. Do not assume an open review passed.",
        "maturity",
    ),
    "zero": (
        "The east market is closed to new spending. Fund only eligible open capacity.",
        "capacity",
    ),
    "shared": (
        "The shared cap covers ad_9001 and ad_9002 together. The shared cap published and effective on 2026-01-05 is $7.",
        "capacity",
    ),
    "incentive": (
        "Contribution is $4 before a $2 per-order incentive. Choose positive net contribution only.",
        "financial",
    ),
    "fixed": (
        "Buy at most one complete signed block. No partial blocks. Round projected orders down.",
        "booking",
    ),
    "overlap": (
        "The two placements depend on the same household pool. Buy at most one complete booking, never combine them.",
        "booking",
    ),
    "binary": (
        "The pending audit is a fixed cohort. At most one failure per unresolved order. No verified unresolved count exists. Do not infer a worst-case pass.",
        "forecast",
    ),
    "replenishment": (
        "Review the randomized trial. The second audience includes unassigned replenishment. Can the CTA receive credit?",
        "assignment",
    ),
    "inventory": (
        "A useful comparison requires at least $2 of media per arm plus a one-time $1 setup fee. Each arm needs six distinct users but only four are available. Assess supply independently.",
        "test",
    ),
}


def build(name):
    day = date(2026, 1, 5)
    text = SCENARIOS[name][0]
    q = MarketingRequest(
        case_id="mock-" + name,
        campaign_id="fiction",
        question=text + " Credit only a retained order after fulfillment.",
        as_of=day,
        decision_deadline=day + timedelta(days=4),
        budget_usd=12,
        objective="net_value" if name == "incentive" else "cost_per_outcome",
        success_event="retained_order",
        outcome_value_usd=4 if name == "incentive" else None,
        incentive_cost_usd=2 if name == "incentive" else None,
        secondary_metric="cancellation",
        secondary_operator="<=",
        secondary_limit_pct=10,
    )
    rows = []
    for i in (1, 2):
        ad = Ad(
            ad_id=f"ad_{9000 + i}",
            campaign_id=q.campaign_id,
            ad_source="campaign",
            ad_copy="Try fresh tea",
            cta=("Shop", "Order")[i - 1],
            media_path="",
            brand="Invented tea",
        )
        scope = Scope(
            scope_id="zone" + str(i),
            case_id=q.case_id,
            country="ZZ",
            region=("east", "west")[i - 1],
            audience="tea shoppers",
            device="mobile",
            platform="feed",
            channel="stories",
            os="all",
            age_band="adult",
            language="en",
            eligible=True,
            max_spend_usd=0
            if i == 1 and name == "zero"
            else 3
            if name == "inventory"
            else 12,
        )
        d = Delivery(
            delivery_id="batch" + str(i),
            scope_id=scope.scope_id,
            ad_id=ad.ad_id,
            delivery_date=day - timedelta(days=4),
            impressions=500,
            clicks=30,
            interactions=15,
            video_starts=None,
            spend_usd=10,
        )
        primary = [
            OutcomeSnapshot(
                report_id="out" + str(i),
                delivery_id=d.delivery_id,
                reported_on=day - timedelta(days=1),
                settles_on=None,
                event=q.success_event,
                stage="outcome",
                count=(10, 4)[i - 1],
                measurement_definition="Signed seven-day retained order count",
            )
        ]
        if name == "dashboard" and i == 2:
            primary.append(
                primary[0].model_copy(
                    update={
                        "report_id": "ops",
                        "reported_on": day,
                        "count": 60,
                        "measurement_definition": "Operational dashboard 14-day rolling total",
                    }
                )
            )
        guard = [
            SecondarySnapshot(
                report_id="guard" + str(i),
                delivery_id=d.delivery_id,
                reported_on=day - timedelta(days=1),
                settles_on=None,
                metric=q.secondary_metric,
                numerator=1,
                denominator=20,
                window_days=7,
            )
        ]
        if name in ("open-audit", "binary") and i == 1:
            guard.append(
                guard[0].model_copy(
                    update={
                        "report_id": "audit",
                        "reported_on": day,
                        "settles_on": day + timedelta(days=1),
                        "numerator": None,
                    }
                )
            )
        limits = []
        if name in ("fixed", "overlap"):
            limits.append(
                Approval(
                    limit_id="term" + str(i),
                    ad_id=ad.ad_id,
                    scope_id=scope.scope_id,
                    reported_on=day,
                    effective_on=day,
                    max_spend_usd=5,
                    remaining_capacity=None,
                    reason="Signed indivisible booking for this whole flight.",
                )
            )
        arms = []
        if name == "replenishment":
            arms.append(
                Membership(
                    comparison_id="contrast",
                    arm_id="arm" + str(i),
                    delivery_id=d.delivery_id,
                    assignment_method="random control"
                    if i == 1
                    else "automatic audience expansion, unassigned shoppers",
                    changed_element="CTA",
                    held_fixed="offer",
                    reported_on=day,
                )
            )
        rows.append(
            Observation(
                scope=scope,
                delivery=d,
                ad=ad,
                outcomes=primary,
                secondary=guard,
                experiments=arms,
                approvals=limits,
                segments=(),
                primary=resolve(primary, q, d),
                guardrail=resolve(guard, q, d),
                clearance=resolve(limits, q, d),
            )
        )
    return EvidenceBundle(
        request=q,
        brief=CampaignBrief(
            campaign_id=q.campaign_id,
            filename="synthetic",
            text="Credit only a retained order after fulfillment.",
        ),
        scopes=tuple(o.scope for o in rows),
        observations=rows,
    )


def oracle(name, decision):
    if not decision.calculated:
        return "unassessed"
    m = decision.calculated
    funds = m["funded"]
    conditions = {
        "dashboard": lambda: m["metrics"][1]["primary"]["value"] == 2.5,
        "open-audit": lambda: "batch1" not in funds,
        "zero": lambda: "batch1" not in funds,
        "shared": lambda: sum(funds.values()) <= 7,
        "incentive": lambda: "batch2" not in funds,
        "fixed": lambda: len(funds) <= 1 and all(x == 5 for x in funds.values()),
        "overlap": lambda: len(funds) <= 1,
        "binary": lambda: "batch1" not in funds,
        "replenishment": lambda: m["trials"][0]["design"] == "confounded assignment",
        "inventory": lambda: (
            m["future"]["estimated_cost_usd"] == 5 and decision.status == "REVIEW"
        ),
    }
    return "pass" if conditions[name]() else "fail"
