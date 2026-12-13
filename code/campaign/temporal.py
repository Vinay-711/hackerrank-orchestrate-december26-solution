"""Resolve a single visible series. Unpublished rows leave no observable trace."""

import re
from datetime import date

from .domain import (
    Approval,
    OutcomeSnapshot,
    Record,
    Rejection,
    Resolution,
    SecondarySnapshot,
)


class Definition(Record):
    population: str | None = None
    window_days: int | None = None
    primary_definition: str | None = None
    primary_window_days: int | None = None
    activation: date | None = None


def source(r):
    return r.limit_id if isinstance(r, Approval) else r.report_id


def authority(r):
    if isinstance(r, Approval):
        s = r.reason.lower()
        if (
            s.startswith(
                ("provisional", "preliminary", "draft ", "earlier provisional")
            )
            or "booking proposal" in s
            or re.search(r"\b(?:unsigned|not signed)\b", s)
        ):
            return 0, "provisional"
        return (
            (2, "signed") if re.search(r"\bsigned\b", s) else (1, "published approval")
        )
    s = (getattr(r, "measurement_definition", None) or "").lower()
    if "dashboard" in s or "operational" in s:
        return 0, "dashboard"
    if re.search(r"\bsigned\b", s):
        return 3, "signed"
    if "final" in s or "reconciled" in s:
        return 2, "final"
    if "prelim" in s:
        return 0, "preliminary"
    return 1, "reported series"


DEFAULT = Definition()


def resolve(rows, q, d, definition=DEFAULT):
    rejected = []

    def reject(r, why):
        rejected.append(
            Rejection(
                source_id=source(r),
                reason=why,
                reported_on=r.reported_on,
                effective_on=getattr(r, "effective_on", None),
                definition=getattr(r, "measurement_definition", None)
                or getattr(r, "metric", None)
                or getattr(r, "reason", None),
            )
        )

    eligible = []
    for r in sorted(
        (r for r in rows if r.reported_on <= q.as_of and d.delivery_date <= q.as_of),
        key=source,
    ):
        why = None
        if isinstance(r, Approval):
            if (r.ad_id, r.scope_id) != (d.ad_id, d.scope_id):
                why = "wrong placement"
            elif r.effective_on > (definition.activation or q.as_of):
                why = "not effective"
            elif authority(r)[0] == 0:
                why = "nonbinding terms"
        elif r.delivery_id != d.delivery_id:
            why = "wrong delivery"
        elif definition.population and r.population != definition.population:
            why = "wrong population"
        elif isinstance(r, OutcomeSnapshot):
            if r.stage != "outcome" or r.event != q.success_event:
                why = "wrong stage or event"
            elif (
                definition.primary_window_days is not None
                and definition.primary_window_days != r.window_days
            ):
                why = "wrong primary window"
            elif (
                definition.primary_definition
                and definition.primary_definition != r.measurement_definition
            ):
                why = "wrong definition"
            elif authority(r)[1] == "dashboard" and not definition.primary_definition:
                why = "operational definition"
        elif r.metric != q.secondary_metric:
            why = "wrong metric"
        elif (
            definition.window_days is not None
            and r.window_days != definition.window_days
        ):
            why = "wrong window"
        if why:
            reject(r, why)
        else:
            eligible.append(r)
    if not eligible:
        return Resolution(rejected=tuple(rejected))

    def priority(r):
        if isinstance(r, Approval):
            return (r.effective_on, authority(r)[0], r.reported_on)
        return (authority(r)[0], r.reported_on)

    best = max(eligible, key=priority)
    tied = [r for r in eligible if priority(r) == priority(best)]
    groups = {
        (type(r), getattr(r, "population", None), getattr(r, "window_days", None))
        for r in eligible
    }
    if (
        len(groups) > 1
        or len({r.model_dump_json(exclude={"report_id", "limit_id"}) for r in tied}) > 1
    ):
        for r in eligible:
            reject(
                r,
                "incompatible series"
                if len(groups) > 1
                else "conflict at highest priority",
            )
        return Resolution(rejected=tuple(rejected), status="ambiguous")
    for r in eligible:
        if r is not best:
            reject(r, "superseded revision or lower authority")
    status = "confirmed"
    if not isinstance(best, Approval):
        if best.settles_on and best.settles_on > q.as_of:
            status = "pending"
        elif isinstance(best, SecondarySnapshot):
            if best.numerator is None or best.denominator is None:
                status = "unavailable"
            elif not best.denominator:
                status = "undefined"
            elif best.numerator > best.denominator:
                status = "ambiguous"
        elif best.count is None:
            status = "unavailable"
    return Resolution(
        selected=best,
        status=status,
        authority=authority(best)[1],
        rejected=tuple(rejected),
    )
