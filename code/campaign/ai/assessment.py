"""Reference-based incremental assessment over retrieved evidence."""

import re
from fractions import Fraction

from .provider import fingerprint
from .tools import Invalid


def decision_coverage(e):
    """Verified status from the bundle and retrieved record identities."""
    return {
        o.key: {
            "spend": (
                "available"
                if o.key in e.facts and o.delivery.spend_usd is not None
                else "retrievable"
                if o.delivery.spend_usd is not None
                else "missing"
            ),
            "outcome": (
                o.primary.status
                if not o.primary.selected or o.primary.selected.report_id in e.facts
                else "retrievable"
            ),
            "guardrail": (
                o.guardrail.status
                if not o.guardrail.selected or o.guardrail.selected.report_id in e.facts
                else "retrievable"
            ),
            "approval": o.clearance.status,
            "copy": ("available" if o.ad.ad_id in e.facts else "retrievable")
            if o.ad.ad_copy
            else "missing",
            "assignment": "available"
            if o.experiments and all(t.comparison_id in e.facts for t in o.experiments)
            else "retrievable"
            if o.experiments
            else "not_applicable",
        }
        for o in e.b.observations
        if o.scope.eligible or o.experiments
    }


def adjudicate_gaps(e, gaps, *, recover=False):
    coverage = decision_coverage(e)
    results = []
    for gap in gaps:
        key, kind = gap.delivery, gap.kind
        if recover and key is not None and key not in coverage:
            reference = e.rows.get(key)
            explicit = re.search(
                rf"(?<![\w-]){re.escape(key)}(?![\w-])", e.b.request.question
            )
            if (
                reference
                and reference.scope.eligible is False
                and key in e.facts
                and explicit
                and not gap.source
                and not gap.excerpt
                and kind in {"spend", "outcome", "guardrail", "semantic"}
            ):
                results.append((kind, key, "excluded historical reference", key, None))
                continue
        if recover and kind == "semantic" and key in coverage:
            selected = e.rows[key].clearance.selected
            if (
                selected
                and gap.source == selected.limit_id
                and gap.excerpt
                and e.excerpt(gap.source, gap.excerpt)
            ):
                results.append(
                    (kind, key, "interpretation review", gap.source, gap.excerpt)
                )
                continue
        if (
            recover
            and key is None
            and kind == "approval"
            and gap.source == e.b.request.case_id
            and gap.excerpt
            and e.excerpt(gap.source, gap.excerpt)
        ):
            results.append(
                ("semantic", None, "interpretation review", gap.source, gap.excerpt)
            )
            continue
        if key is not None and key not in coverage:
            raise Invalid("evidence gap outside the relevant scope")
        if recover and key in coverage and kind in {"approval", "outcome", "guardrail"}:
            candidate = e.rows[key]
            resolution = {
                "approval": candidate.clearance,
                "outcome": candidate.primary,
                "guardrail": candidate.guardrail,
            }[kind]
            selected = resolution.selected
            source_id = (
                selected.limit_id
                if selected and kind == "approval"
                else selected.report_id
                if selected
                else None
            )
            if source_id and gap.source == source_id and gap.excerpt is None:
                results.append((kind, key, coverage[key][kind], source_id, None))
                continue
            if (
                source_id
                and gap.source == source_id
                and gap.excerpt
                and e.excerpt(source_id, gap.excerpt)
            ):
                results.append(
                    ("semantic", key, "interpretation review", source_id, gap.excerpt)
                )
                continue
        if kind == "semantic":
            if (
                gap.source not in (e.b.request.case_id, e.b.brief.campaign_id)
                or not gap.excerpt
                or not e.excerpt(gap.source, gap.excerpt)
            ):
                raise Invalid("semantic gap lacks a source span")
            results.append(
                (kind, key, "interpretation review", gap.source, gap.excerpt)
            )
            continue
        if (
            key is not None
            and kind == "approval"
            and gap.excerpt == '"remaining_capacity":null'
        ):
            current = e.rows[key].clearance.selected
            if (
                current
                and current.limit_id == gap.source
                and current.remaining_capacity is None
            ):
                results.append((kind, key, "unavailable", gap.source, gap.excerpt))
                continue
        if key is None or gap.source is not None or gap.excerpt is not None:
            raise Invalid("measurement gap needs only a delivery and field")
        results.append((kind, key, coverage[key][kind], None, None))
    return results


# Keep roles tied to the typed fields in the archive. Approval signature dates,
# expiry and proposed rollout have no dedicated fields in these records.
REQUEST_ROLES = {
    "as_of": "historical_cutoff",
    "decision_deadline": "decision_deadline",
    "objective": "objective",
    "success_event": "measurement_definition",
    "budget_usd": "budget",
    "outcome_value_usd": "unit_value",
    "incentive_cost_usd": "incentive",
    "secondary_limit_pct": "guardrail",
    "secondary_operator": "guardrail",
}


def catalog(e, *, guardrail_results=False):
    """A deterministic list of exact fields from available case-local records."""
    q = e.b.request
    rows = {}

    def add(source, kind, scope, field, role, value):
        ref = fingerprint([q.case_id, source, field, scope, role, value])[:20]
        item = [source, kind, scope, field, role, value]
        if ref in rows and rows[ref] != item:
            raise Invalid("ambiguous evidence reference")
        rows[ref] = item

    def fields(source, kind, scope, record, roles):
        for field, role in roles.items():
            if field in record:
                add(source, kind, scope, field, role, record[field])

    fields(q.case_id, "request", None, e.facts[q.case_id], REQUEST_ROLES)
    for s in e.b.scopes:
        if s.case_id == q.case_id and s.scope_id in e.facts:
            fields(
                s.scope_id,
                "scope",
                s.scope_id,
                e.facts[s.scope_id],
                {
                    "eligible": "eligible"
                    if s.eligible is True
                    else "excluded"
                    if s.eligible is False
                    else "eligibility_unknown",
                    "max_spend_usd": "scope_ceiling",
                },
            )
    for o in e.b.observations:
        scope = o.scope.scope_id
        if o.key in e.facts:
            fields(
                o.key,
                "delivery",
                scope,
                e.facts[o.key],
                {
                    "delivery_date": "event_date",
                    "spend_usd": "historical_spend",
                },
            )
        for selected, outcome in ((o.primary, True), (o.guardrail, False)):
            r = selected.selected
            if r is None or r.report_id not in e.facts or r.reported_on > q.as_of:
                continue
            data = e.facts[r.report_id]
            kind = "outcome" if outcome else "secondary"
            field = "count" if outcome else "numerator"
            roles = {
                "reported_on": "publication_date",
                "settles_on": "reporting_completion",
                "selection": "confirmed_measurement"
                if selected.status == "confirmed"
                else "pending_measurement"
                if selected.status == "pending"
                else "measurement_review",
                field: "measurement_value",
            }
            roles.update(
                {
                    "event": "qualifying_event",
                    "measurement_definition": "measurement_definition",
                }
                if outcome
                else {"metric": "secondary_metric", "denominator": "measurement_value"}
            )
            fields(r.report_id, kind, scope, data, roles)
            if (
                guardrail_results
                and not outcome
                and selected.status == "confirmed"
                and r.metric == q.secondary_metric
                and r.numerator is not None
                and r.denominator
            ):
                rate = Fraction(100 * r.numerator, r.denominator)
                limit = Fraction(q.secondary_limit_pct)
                meets = rate <= limit if q.secondary_operator == "<=" else rate >= limit
                add(
                    r.report_id,
                    kind,
                    scope,
                    "guardrail_result",
                    "guardrail_pass" if meets else "guardrail_fail",
                    meets,
                )
        selected = o.clearance.selected
        for a in o.approvals:
            if a.limit_id not in e.facts or a.reported_on > q.as_of:
                continue
            role = (
                "later_approval"
                if a.effective_on > q.as_of
                else "current_approval"
                if a == selected and o.clearance.status == "confirmed"
                else "approval_review"
            )
            fields(
                a.limit_id,
                "approval",
                scope,
                e.facts[a.limit_id],
                {
                    "reported_on": "publication_date",
                    "effective_on": "effective_date",
                    "max_spend_usd": role,
                    "remaining_capacity": "approved_capacity"
                    if role == "current_approval"
                    else role,
                },
            )
        # A scope ceiling alone does not establish approval.
        if selected is None and o.key in e.facts:
            add(o.key, "delivery", scope, "selected_approval", "approval_missing", None)
        for member in o.experiments:
            if member.comparison_id not in e.facts or member.reported_on > q.as_of:
                continue
            add(
                member.comparison_id,
                "comparison",
                scope,
                "assignment_method:" + o.key,
                "assignment",
                member.assignment_method,
            )
    # Preserve request header and deterministic order. The production tool
    # budget bounds retrieval separately. Truncation is explicit for review.
    limit = 192
    keys = list(rows)[:limit]
    return {k: rows[k] for k in keys}, len(rows) > limit


def pack_catalog(available):
    """Send source/scope metadata once per group of selectable fields."""
    groups = {}
    for ref, (source, kind, scope, field, role, value) in available.items():
        groups.setdefault((source, kind, scope), []).append([ref, field, role, value])
    return [[*identity, fields] for identity, fields in groups.items()]


def frozen_constraints(parsed):
    return {
        fingerprint(t.model_dump())[:20]: [
            t.field,
            t.source,
            t.scope,
            t.value,
            t.unit,
            t.operator,
            t.effective_on,
        ]
        for t in parsed.terms
    }


def ground_assessment(result, available, frozen):
    """Return grounded selections and material review reasons without rewriting rules."""
    grounded, reviews = [], []
    seen = set()
    for item in result.findings:
        if item.reference not in available or item.reference in seen:
            raise Invalid("unknown or duplicate assessment reference")
        seen.add(item.reference)
        row = available[item.reference]
        source, kind, scope, field, role, value = row
        if item.relation == "conflict":
            if item.constraint not in frozen:
                raise Invalid("unknown verified constraint")
            _, old_source, old_scope = frozen[item.constraint][:3]
            if old_scope and scope not in old_scope:
                raise Invalid("conflicting evidence comes from a different scope")
            if source == old_source or role not in (
                "scope_ceiling",
                "current_approval",
                "later_approval",
                "approval_missing",
                "measurement_definition",
                "pending_measurement",
                "assignment",
                "excluded",
            ):
                raise Invalid(
                    "assessment reference cannot establish a material conflict"
                )
            # A model-selected conflict is a review request, never a replacement.
            reviews.append("unresolved conflict with constraint " + item.constraint)
        elif item.constraint is not None or item.relation != role:
            raise Invalid("assessment relation does not match source field role")
        if item.relation == "approval_missing":
            reviews.append("material approval missing for " + source)
        grounded.append(
            {
                "reference": item.reference,
                "source": source,
                "source_type": kind,
                "scope": scope,
                "field": field,
                "role": role,
                "value": value,
                "relation": item.relation,
                "constraint": item.constraint,
            }
        )
    return grounded, reviews


def ground_stabilized(e, result, available, *, recover=False):
    """Separate observations from contradictions between two authority records."""
    from .contracts import AssessmentReference, AuthorityConflict

    observations, conflicts = [], []
    referenced = set()
    seen = set()
    for item in result.findings:
        if recover and not isinstance(item, AuthorityConflict):
            identity = (item.reference, item.relation)
            if identity in seen:
                continue
            seen.add(identity)
        if not isinstance(item, AuthorityConflict):
            observations.append(
                AssessmentReference(
                    reference=item.reference, relation=item.relation, constraint=None
                )
            )
            continue
        left, right = (available.get(k) for k in (item.reference, item.other_reference))
        if item.reference == item.other_reference or not left or not right:
            raise Invalid("authority conflict lacks two distinct references")
        if not (
            left[0] != right[0]
            and left[1] == right[1] == "approval"
            and left[2:5] == right[2:5]
            and left[3] in ("max_spend_usd", "remaining_capacity")
            and left[4] == "approval_review"
        ):
            raise Invalid(
                "authority conflict sources do not describe the same approval field"
            )
        pair = frozenset((item.reference, item.other_reference))
        if pair in referenced:
            raise Invalid("duplicate authority conflict")
        referenced.add(pair)
        for o in e.b.observations:
            records = {a.limit_id: a for a in o.approvals}
            a, b = records.get(left[0]), records.get(right[0])
            if (
                a
                and b
                and (
                    o.clearance.status == "ambiguous"
                    and a.reported_on == b.reported_on
                    and a.effective_on == b.effective_on
                    and a.effective_on <= e.b.request.as_of
                    and getattr(a, left[3]) != getattr(b, left[3])
                )
            ):
                conflicts.append(
                    {
                        "relation": "conflict",
                        "source": a.limit_id,
                        "other_source": b.limit_id,
                        "scope": a.scope_id,
                        "field": left[3],
                        "values": [left[5], right[5]],
                    }
                )
                break
        else:
            raise Invalid("authority conflict is not applicable at the cutoff")
    grounded, reviews = ground_assessment(
        result.model_copy(update={"findings": observations}),
        available,
        {},
    )
    return grounded + conflicts, reviews + [
        "conflicting current approval authority"
    ] * bool(conflicts)
