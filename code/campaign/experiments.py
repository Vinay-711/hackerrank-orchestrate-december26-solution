"""Descriptive trial contrasts, explicit fixed cohort bounds and future costs."""

from collections import defaultdict
from datetime import date, timedelta
from fractions import Fraction as F

from pydantic import PositiveInt, model_validator

from .domain import USD, ComparisonResult, Count, ExperimentArm, Record
from .evidence import served
from .metrics import aggregate


def cohort(o):
    s = o.scope
    return (
        s.country,
        s.region,
        s.platform,
        s.channel,
        s.device,
        s.os,
        s.age_band,
        s.audience,
        s.language,
        s.eligible,
        o.delivery.delivery_date,
        getattr(o.guardrail.selected, "window_days", None),
        getattr(o.primary.selected, "window_days", None),
        getattr(o.primary.selected, "population", None),
        getattr(o.guardrail.selected, "population", None),
    )


def comparisons(bundle):
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for o in bundle.observations:
        for m in o.experiments:
            k = (m.comparison_id, o.key)
            if (
                k in seen
                or m.delivery_id != o.key
                or m.reported_on > bundle.request.as_of
            ):
                raise ValueError("invalid membership")
            seen.add(k)
            groups[m.comparison_id][m.arm_id].append((o, m))
    results = []
    for name, arms in sorted(groups.items()):
        rows = [item for group in arms.values() for item in group]
        if len(arms) != 2:
            raise ValueError("expected two arms")
        aligned = len({cohort(o) for o, m in rows}) == 1
        random = all(
            "random" in m.assignment_method.lower()
            and not any(
                w in m.assignment_method.lower()
                for w in ("nonrandom", "not random", "non-random")
            )
            for o, m in rows
        )
        changes = [
            label
            for label, f in [
                ("copy", lambda o: o.ad.ad_copy),
                ("CTA", lambda o: o.ad.cta),
                ("asset", lambda o: o.ad.assets),
                ("window", served),
            ]
            if len({f(o) for o, m in rows}) > 1
        ]
        reviews = []
        if not aligned:
            reviews.append("different population, placement or window")
        result = []
        for arm, group in sorted(arms.items()):
            obs = [o for o, m in group]
            assignments = tuple(m.assignment_method for o, m in group)
            text = " ".join(assignments).lower()
            hazard = next(
                (
                    s
                    for s in (
                        "automatic audience expansion",
                        "legacy crm",
                        "countertop qr",
                        "unlinked roster",
                        "cannot clear",
                        "repeat shoppers",
                    )
                    if s in text
                ),
                None,
            )
            pooling = "single"
            if len(obs) > 1:
                if hazard or not aligned:
                    pooling = "blocked"
                elif "still open" in text:
                    pooling = "await reconciliation"
                elif (
                    "independent post-flight roster reconciliation" in text
                    or "roster passed deduplication" in text
                ):
                    pooling = "reconciled roster"
                elif random and "assigned treatment has multiple deliveries" in text:
                    pooling = "conditional on unique units"
                else:
                    pooling = "unproven"
                if pooling != "reconciled roster":
                    reviews.append(hazard or pooling)
            metrics = None
            if pooling in (
                "single",
                "reconciled roster",
                "conditional on unique units",
            ):
                metrics = aggregate(bundle.request, obs, disjoint=len(obs) > 1)
            for o in obs:
                for key, r in [("primary", o.primary), ("secondary", o.guardrail)]:
                    if r.status != "confirmed":
                        reviews.append(key + " " + r.status)
            result.append(
                ExperimentArm(
                    arm_id=arm,
                    deliveries=tuple(o.key for o in obs),
                    assignment=assignments,
                    pooling=pooling,
                    metrics=metrics,
                )
            )
        if not aligned or any(a.pooling == "blocked" for a in result):
            grade = "confounded assignment"
        elif reviews:
            grade = "unconfirmed or conditional comparison"
        elif not random:
            grade = "descriptive only"
        elif len(changes) == 1 and changes[0] in ("copy", "CTA"):
            grade = "potentially isolated intervention"
        else:
            grade = "whole creative package"
        results.append(
            ComparisonResult(
                comparison_id=name,
                arms=tuple(result),
                variation=tuple(changes),
                controls=tuple(dict.fromkeys(m.held_fixed for o, m in rows)),
                interpretation=grade,
                randomized=random,
                unresolved=tuple(dict.fromkeys(reviews)),
            )
        )
    return tuple(results)


class FixedCohort(Record):
    denominator: PositiveInt
    unresolved: Count
    observed: Count

    @model_validator(mode="after")
    def valid(self):
        if self.observed + self.unresolved > self.denominator:
            raise ValueError("inconsistent binary count")
        return self

    def bounds(self, limit):
        scale = F(100, self.denominator)
        return (
            self.observed * scale,
            (self.observed + self.unresolved) * scale,
            int(F(limit) // scale) - self.observed,
        )


class Enrollment(Record):
    cost: USD | None
    required: PositiveInt
    available: Count
    daily: PositiveInt

    @property
    def days(self):
        return (self.required + self.daily - 1) // self.daily


class TestQuote(Record):
    control: Enrollment
    treatment: Enrollment
    fee: USD = 0
    start: date
    lag_days: Count
    result_deadline: date
    published: date
    effective: date
    total_media: USD | None = None

    @model_validator(mode="after")
    def media(self):
        if any(
            (a.cost is None) != (self.total_media is not None)
            for a in (self.control, self.treatment)
        ):
            raise ValueError("use arm prices or a single total quote")
        return self


class Feasibility(Record):
    cost: F
    balance: F
    finish: date
    reporting: date
    affordable: bool
    on_time: bool
    enough_supply: bool
    applicable: bool

    @property
    def feasible(self):
        return (
            self.affordable and self.on_time and self.enough_supply and self.applicable
        )


def future(q, quote, rollout):
    balance = F(q.budget_usd) - F(rollout)
    if balance < 0 or rollout < 0:
        raise ValueError("rollout budget")
    arms = (quote.control, quote.treatment)
    cost = (
        F(quote.total_media)
        if quote.total_media is not None
        else sum(F(a.cost) for a in arms)
    ) + F(quote.fee)
    finish = quote.start + timedelta(days=max(a.days for a in arms))
    reporting = finish + timedelta(days=quote.lag_days)
    return Feasibility(
        cost=cost,
        balance=balance,
        finish=finish,
        reporting=reporting,
        affordable=cost <= balance,
        on_time=reporting <= quote.result_deadline,
        enough_supply=all(a.available >= a.required for a in arms),
        applicable=quote.published <= q.as_of <= quote.start
        and quote.effective <= quote.start,
    )
