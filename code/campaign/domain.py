"""Immutable internal records. JSON keeps decimal strings and exact rational values."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from fractions import Fraction as F
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

USD = Annotated[Decimal, Field(ge=0)]
Count = Annotated[int, Field(ge=0)]
Name = Annotated[str, Field(min_length=1)]
Operator = Literal["<=", ">="]
Objective = Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
State = Literal[
    "confirmed",
    "pending",
    "unavailable",
    "undefined",
    "partial_window",
    "projected",
    "ambiguous",
]


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, validate_default=True
    )

    def stable(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )


class MarketingRequest(Record):
    case_id: Name
    campaign_id: Name
    question: Name
    as_of: date
    decision_deadline: date
    budget_usd: USD
    objective: Objective
    success_event: Name
    outcome_value_usd: Decimal | None
    incentive_cost_usd: USD | None
    secondary_metric: Name
    secondary_operator: Operator
    secondary_limit_pct: Annotated[Decimal, Field(ge=0, le=100)]


class CampaignBrief(Record):
    campaign_id: Name
    filename: Name
    text: Name


class Scope(Record):
    scope_id: Name
    case_id: str | None
    country: str
    region: str
    audience: str
    platform: str
    channel: str
    device: str
    os: str
    language: str | None
    age_band: str
    eligible: bool | None
    max_spend_usd: USD | None


class Ad(Record):
    ad_id: Name
    campaign_id: Name
    ad_copy: str | None
    cta: str | None
    ad_source: Literal["campaign", "peer"]
    brand: str
    media_path: str

    @property
    def assets(self):
        return tuple(self.media_path.splitlines())


class Delivery(Record):
    delivery_id: Name
    scope_id: Name
    ad_id: Name
    delivery_date: date
    impressions: Count
    clicks: Count
    interactions: Count
    video_starts: Count | None
    spend_usd: USD


class Snapshot(Record):
    report_id: Name
    delivery_id: Name
    reported_on: date
    settles_on: date | None
    population: str | None = None


class OutcomeSnapshot(Snapshot):
    event: Name
    stage: Literal["outcome", "funnel"]
    count: Count | None
    measurement_definition: str | None
    window_days: Count | None = None


class SecondarySnapshot(Snapshot):
    metric: Name
    numerator: Count | None
    denominator: Count | None
    window_days: Count


class SpendingLimit(Record):
    scope_id: Name
    ad_id: Name
    max_spend_usd: USD | None
    remaining_capacity: Count | None


class Approval(SpendingLimit):
    limit_id: Name
    reported_on: date
    effective_on: date
    reason: str


class Segment(Record):
    segment_report_id: Name
    delivery_id: Name
    segment_start_ms: Count
    segment_end_ms: Count
    playbacks_at_start: Count
    playbacks_at_end: Count
    cta_clicks: Count
    reported_on: date

    @model_validator(mode="after")
    def positive_span(self) -> Self:
        if self.segment_end_ms <= self.segment_start_ms:
            raise ValueError("empty playback span")
        return self


class Membership(Record):
    comparison_id: Name
    arm_id: Name
    delivery_id: Name
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: date


class EvidenceReference(Record):
    source_id: Name
    detail: Name


class Rejection(Record):
    source_id: Name
    reason: Name
    reported_on: date
    effective_on: date | None = None
    definition: str | None = None


class Resolution(Record):
    selected: OutcomeSnapshot | SecondarySnapshot | Approval | None = None
    rejected: tuple[Rejection, ...] = ()
    status: State = "unavailable"
    authority: str = "none"


class Observation(Record):
    delivery: Delivery
    ad: Ad
    scope: Scope
    outcomes: tuple[OutcomeSnapshot, ...]
    secondary: tuple[SecondarySnapshot, ...]
    approvals: tuple[Approval, ...]
    experiments: tuple[Membership, ...]
    segments: tuple[Segment, ...]
    primary: Resolution
    guardrail: Resolution
    clearance: Resolution

    @property
    def key(self):
        return self.delivery.delivery_id

    @property
    def pair(self):
        return (self.scope.scope_id, self.ad.ad_id)


class EvidenceBundle(Record):
    request: MarketingRequest
    brief: CampaignBrief
    scopes: tuple[Scope, ...]
    observations: tuple[Observation, ...]
    peers: tuple[Observation, ...] = ()

    @property
    def ids(self):
        ids = {self.request.case_id, self.request.campaign_id}
        ids.update(s.scope_id for s in self.scopes)
        for o in self.observations + self.peers:
            ids.update((o.key, *o.pair))
            ids.update(r.report_id for r in o.outcomes + o.secondary)
            ids.update(r.limit_id for r in o.approvals)
            ids.update(r.segment_report_id for r in o.segments)
            ids.update(r.comparison_id for r in o.experiments)
        return ids


class MetricResult(Record):
    name: Name
    numerator: F | None
    denominator: F | None
    value: F | None
    display: Decimal | None
    unit: Name
    window: str
    status: State
    refs: tuple[str, ...]
    method: Name

    @property
    def output_status(self):
        return (
            "unavailable" if self.status in ("undefined", "ambiguous") else self.status
        )


class Measures(Record):
    primary: MetricResult
    secondary: MetricResult
    confirmed_count: MetricResult
    yield_per_usd: MetricResult
    meets: bool | None


class CreativeObservation(Record):
    ad_id: Name
    delivery_id: Name
    source: Name
    detail: Name
    interval: tuple[Count, Count] | None = None
    gallery_position: Annotated[int, Field(ge=1)] | None = None
    crop: tuple[float, float, float, float] | None = None
    audio_verified: bool = False


class ExperimentArm(Record):
    arm_id: Name
    deliveries: tuple[str, ...]
    assignment: tuple[str, ...]
    pooling: str
    metrics: Measures | None


class ComparisonResult(Record):
    comparison_id: Name
    arms: tuple[ExperimentArm, ...]
    variation: tuple[str, ...]
    controls: tuple[str, ...]
    interpretation: Name
    randomized: bool
    unresolved: tuple[str, ...] = ()


class VerificationResult(Record):
    status: Literal["PASS", "FAIL", "REVIEW"]
    failures: tuple[str, ...] = ()
    reviews: tuple[str, ...] = ()


class ModelUsage(Record):
    ordinary_input: Count
    cached_input: Count = 0
    write_input: Count = 0
    output: Count

    @property
    def total_input(self):
        return self.ordinary_input + self.cached_input + self.write_input


class ExecutionTrace(Record):
    run_id: Name
    case_id: Name
    stage: Name
    references: tuple[EvidenceReference, ...]
    verdict: VerificationResult | None = None
    usage: ModelUsage | None = None
