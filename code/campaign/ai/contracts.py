"""Strict JSON contracts. Nullable fields are still required by the Responses schema."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict
from pydantic import Field as SchemaField


class Wire(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    def stable(self):
        return self.model_dump_json()


Tool = Literal[
    "brief",
    "scopes",
    "delivery",
    "outcomes",
    "secondary",
    "limits",
    "trial",
    "arms",
    "peer",
    "copy",
    "metadata",
    "window",
    "segments",
]


class Query(Wire):
    tool: Tool
    delivery: str | None


class Header(Wire):
    objective: str
    direction: Literal["min", "max"]
    success_event: str
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: str
    budget_usd: str
    decision_deadline: str
    as_of: str


Field = Literal[
    "definition",
    "rollout",
    "country",
    "region",
    "audience",
    "platform",
    "channel",
    "device",
    "os",
    "age_band",
    "language",
    "creative",
    "minimum_count",
    "minimum_spend",
    "contribution",
    "incentive",
    "refund",
    "fixed",
    "shared",
    "exclusive",
    "overlap",
    "comparison",
    "experiment",
    "forecast",
    "uncertainty",
    "capacity",
    "approval",
    "expiry",
    "allocation_basis",
    "benchmark",
    "offer",
    "assignment",
    "attribution",
    "transfer",
    "peer",
    "original",
    "gallery",
    "crop",
    "silent",
    "served_window",
    "guardrail",
    "financial",
    "evidence_selection",
    "authority",
    "reporting",
    "calculation",
    "historical_observation",
]


class Term(Wire):
    field: Field
    value: str
    unit: str | None
    operator: str | None
    excerpt: str
    source: str
    effective_on: str | None
    scope: list[str]
    disposition: Literal[
        "permitted", "prohibited", "conditional", "unresolved", "unspecified"
    ]
    ambiguous: bool


class Inspect(Wire):
    delivery: str
    position: int
    crop: list[float] | None
    target_ms: int | None


class Interpretation(Wire):
    header: Header
    terms: list[Term]
    required: list[Field]
    requests: list[Query]
    missing: list[str]


class Assessment(Wire):
    additional_terms: list[Term]
    requests: list[Query]
    inspect: list[Inspect]
    unresolved: list[str]


AssessmentRole = Literal[
    "historical_cutoff",
    "decision_deadline",
    "objective",
    "measurement_definition",
    "budget",
    "unit_value",
    "incentive",
    "guardrail",
    "guardrail_pass",
    "guardrail_fail",
    "eligible",
    "excluded",
    "eligibility_unknown",
    "scope_ceiling",
    "event_date",
    "historical_spend",
    "publication_date",
    "reporting_completion",
    "confirmed_measurement",
    "pending_measurement",
    "measurement_review",
    "measurement_value",
    "qualifying_event",
    "secondary_metric",
    "later_approval",
    "current_approval",
    "approval_review",
    "effective_date",
    "approved_capacity",
    "approval_missing",
    "assignment",
]


class AssessmentReference(Wire):
    reference: str
    relation: AssessmentRole
    constraint: None


class AssessmentConflict(Wire):
    reference: str
    relation: Literal["conflict"]
    constraint: str


class RequestWideQuery(Wire):
    tool: Literal["brief", "scopes"]
    delivery: None


class DeliveryQuery(Wire):
    tool: Literal[
        "delivery",
        "outcomes",
        "secondary",
        "limits",
        "trial",
        "arms",
        "peer",
        "copy",
        "metadata",
        "window",
        "segments",
    ]
    delivery: str


class ReferenceAssessment(Wire):
    findings: list[AssessmentReference | AssessmentConflict]
    requests: list[RequestWideQuery | DeliveryQuery]
    inspect: list[Inspect]
    unresolved: list[str]


class ScopedInterpretation(Interpretation):
    requests: list[RequestWideQuery | DeliveryQuery]


class ObservationReference(Wire):
    reference: str
    relation: AssessmentRole


class AuthorityConflict(Wire):
    reference: str
    other_reference: str
    relation: Literal["conflict"]


class ScopedInspection(Inspect):
    position: Annotated[int, SchemaField(ge=1)]
    crop: (
        Annotated[
            list[Annotated[float, SchemaField(ge=0, le=1)]],
            SchemaField(min_length=4, max_length=4),
        ]
        | None
    )
    target_ms: Annotated[int, SchemaField(ge=0)] | None


class StabilizedAssessment(ReferenceAssessment):
    findings: list[ObservationReference | AuthorityConflict]
    inspect: list[ScopedInspection]


class CompactAssessment(StabilizedAssessment):
    findings: Annotated[
        list[ObservationReference | AuthorityConflict], SchemaField(max_length=4)
    ]
    requests: Annotated[
        list[RequestWideQuery | DeliveryQuery], SchemaField(max_length=3)
    ]
    inspect: Annotated[list[ScopedInspection], SchemaField(max_length=0)]
    unresolved: Annotated[
        list[Annotated[str, SchemaField(max_length=220)]], SchemaField(max_length=3)
    ]


class EvidenceGap(Wire):
    kind: Literal[
        "spend", "outcome", "guardrail", "approval", "copy", "assignment", "semantic"
    ]
    delivery: str | None
    source: str | None
    excerpt: str | None


class SemanticDelta(Wire):
    """Only instructions and evidence needs beyond the supplied request record."""

    terms: Annotated[list[Term], SchemaField(max_length=12)]
    required: Annotated[list[Field], SchemaField(max_length=16)]
    requests: Annotated[
        list[RequestWideQuery | DeliveryQuery], SchemaField(max_length=5)
    ]
    gaps: Annotated[list[EvidenceGap], SchemaField(max_length=4)]


class DecisionAssessment(Wire):
    findings: Annotated[
        list[ObservationReference | AuthorityConflict], SchemaField(max_length=4)
    ]
    requests: Annotated[
        list[RequestWideQuery | DeliveryQuery], SchemaField(max_length=3)
    ]
    gaps: Annotated[list[EvidenceGap], SchemaField(max_length=4)]


class VisualDecisionAssessment(DecisionAssessment):
    inspect: Annotated[list[ScopedInspection], SchemaField(max_length=1)]


class Visual(Wire):
    frame: str
    media_id: str
    ad: str
    delivery: str
    placement: str
    gallery_position: int
    crop: list[float] | None
    window_ms: list[int] | None
    timestamp_us: int | None
    region: str
    feature: str
    visible_copy: str | None
    offer: str | None
    cta: str | None
    language: str | None
    limitations: list[str]


class Inspection(Wire):
    observations: list[Visual]


class Claim(Wire):
    text: str
    sources: list[str]


class Finding(Wire):
    comparison_id: str
    control: str
    intervention: str
    assignment: str
    changed: list[str]
    fixed: list[str]
    comparable: bool | None
    pooling: Literal["separate", "conditional", "reconciled", "single"]
    justification: str
    primary_result: str
    secondary_result: str
    attribution: Literal["descriptive", "package", "isolated", "causal", "insufficient"]
    limitations: list[str]
    implication: str
    sources: list[str]


class Proposal(Wire):
    control: str
    treatment: str
    change: str
    fixed: list[str]
    primary: str
    guardrail: str
    switch: str
    sources: list[str]


class Creative(Wire):
    ad: str | None
    element: str
    action: str
    reference: str
    source: str
    delivery: str
    scene: str | None
    headline: str | None
    cta: str | None


class Advice(Wire):
    funded: list[str]
    rationale: Claim
    alternatives: Claim
    change_condition: Claim
    creative: list[Creative]
    comparisons: list[Finding]
    proposed: Proposal | None
    limitations: list[str]


class Review(Wire):
    material_terms: list[Term]
    unresolved: list[str]
    reason: Claim
