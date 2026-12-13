"""Official CSV boundary. Financial fields always come from recomputed objects."""

import csv
import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction as F

from .. import verify
from ..constraints import economic
from ..experiments import comparisons, future
from ..metrics import display, measure
from ..quotes import largest_feasible, price_floor, scheduled
from .claims import outcome
from .provider import encode
from .tools import Invalid

HEADER = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)


def number(x):
    if x is None:
        return None
    return float(display(x))


def usd(x):
    if x < 0 or (F(x) * 100).denominator != 1:
        raise Invalid("non-reportable currency amount")
    return number(x)


def metric(x):
    return {
        "name": x.name,
        "unit": x.unit,
        "status": x.output_status,
        "value": number(x.value),
    }


def metrics(q, m):
    return {
        "primary": metric(m.primary),
        "secondary": dict(
            **metric(m.secondary),
            operator=q.secondary_operator,
            limit=float(q.secondary_limit_pct),
            meets_limit=m.meets,
            numerator=number(m.secondary.numerator),
            denominator=number(m.secondary.denominator),
        ),
    }


def trial_data(b):
    q = b.request
    return [
        {
            "id": t.comparison_id,
            "design": t.interpretation,
            "changed": t.variation,
            "held": t.controls,
            "limitations": t.unresolved,
            "primary_result": outcome(t, False, q),
            "secondary_result": outcome(t, True, q),
            "arms": [
                {
                    "arm": a.arm_id,
                    "deliveries": a.deliveries,
                    "pooling": a.pooling,
                    "results": metrics(q, a.metrics) if a.metrics else None,
                    "spend_usd": usd(
                        sum(
                            F(o.delivery.spend_usd)
                            for o in b.observations
                            if o.key in a.deliveries
                        )
                    ),
                    "qualifying": number(a.metrics.confirmed_count.value)
                    if a.metrics
                    else None,
                }
                for a in t.arms
            ],
        }
        for t in comparisons(b)
    ]


def feasibility(b, plan):
    q = b.request
    balance = plan.best.unallocated
    rollout = F(q.budget_usd) - balance
    slots = scheduled(b)
    result = {}
    if slots:
        entries = []
        for slot in slots:
            r = future(q, slot.quote, rollout)
            if verify.experiment(q, slot.quote, rollout, r).status != "PASS":
                raise Invalid("experiment arithmetic")
            entries.append(
                {
                    "label": slot.label,
                    "source": slot.ref,
                    "estimated_cost_usd": usd(r.cost),
                    "available_for_test_usd": usd(balance),
                    "fits_budget": r.affordable,
                    "fits_deadline": r.on_time,
                    "enrollment_per_arm": slot.quote.control.required,
                    "fee_usd": usd(slot.quote.fee),
                    "available_per_arm": slot.quote.control.available,
                    "daily_per_arm": slot.quote.control.daily,
                    "supply": r.enough_supply,
                    "applicable": r.applicable,
                    "start": str(slot.quote.start),
                    "finish": str(r.finish),
                    "result_date": str(r.reporting),
                    "result_deadline": str(slot.quote.result_deadline),
                    "lag_days": slot.quote.lag_days,
                }
            )
        best = largest_feasible(q, slots, rollout)
        result = dict(
            next(
                (x for x in entries if best and x["label"] == best.label),
                min(entries, key=lambda x: x["estimated_cost_usd"]),
            )
        )
        result.update(slots=entries, feasible_choice=best.label if best else None)
    elif price := price_floor(q):
        result = {
            "estimated_cost_usd": usd(price.minimum()),
            "available_for_test_usd": usd(balance),
            "fits_budget": price.minimum() <= balance,
            "minimum_per_arm_usd": usd(price.arm),
            "one_time_fee_usd": usd(price.fee),
            "shortfall_usd": usd(price.shortfall(balance)),
            "per_arm_room_usd": int(price.per_arm_room(balance) * 100) / 100,
        }
    return result


def calculation(b, spec, plan):
    q = b.request
    by_id = {o.key: o for o in b.observations}
    totals = Counter()
    selected = {}
    for x, opt in zip(plan.best.amounts, plan.problem.options, strict=True):
        if x:
            selected[opt.name] = usd(x)
            for leg in opt.legs:
                totals[by_id[leg.delivery].pair] += x * leg.fraction
    allocations = [
        {
            "ad_variant_id": ad,
            "scope": {"scope_id": scope},
            "allocation_usd": usd(amount),
        }
        for (scope, ad), amount in sorted(totals.items())
    ]
    rows = []
    for o in b.observations:
        if not o.scope.eligible and not o.experiments and o.key not in q.question:
            continue
        m = measure(
            q, o, economic(q, o, spec.constraints), spec.constraints.rounded_guard
        )
        if verify.arithmetic(b, spec, [o], m).failures:
            raise Invalid("calculation check")
        item = dict(
            delivery_id=o.key,
            scope={"scope_id": o.scope.scope_id},
            ad_variant_id=o.ad.ad_id,
            **metrics(q, m),
        )
        if bound := dict(spec.constraints.bounds).get(o.key):
            low, high, extra = bound.bounds(q.secondary_limit_pct)
            item["uncertainty"] = {
                "best_pct": number(low),
                "worst_pct": number(high),
                "additional_tolerated": extra,
            }
        forecasts = []
        for x, opt in zip(plan.best.amounts, plan.problem.options):
            if not opt.fixed or opt.blocked:
                continue
            for leg in opt.legs:
                if leg.delivery == o.key:
                    forecasts.append(
                        {
                            "option": opt.name,
                            "selected": bool(x),
                            "status": "projected",
                            "cost_usd": usd(opt.maximum * leg.fraction),
                            "qualifying": number(leg.units * opt.maximum),
                            "net_usd": number(opt.profit_per_usd * opt.maximum)
                            if opt.profit_per_usd is not None
                            else None,
                            "events": number(leg.events * opt.maximum),
                            "base": number(leg.base * opt.maximum),
                        }
                    )
        if forecasts:
            item["forecasts"] = forecasts
        rows.append(item)
    alternatives = [
        {
            "selected": [o.name for v, o in zip(x.amounts, plan.problem.options) if v],
            "value": number(x.value),
            "remaining": usd(x.unallocated),
        }
        for x in plan.candidates
        if x.feasible and x != plan.best and (x.unallocated * 100).denominator == 1
    ][:5]
    return {
        "funded": selected,
        "allocations": allocations,
        "unallocated": usd(plan.best.unallocated),
        "metrics": rows,
        "binding": plan.best.binding,
        "blocked": {o.name: o.blocked for o in plan.problem.options if o.blocked},
        "alternatives": alternatives,
        "trials": trial_data(b),
        "future": feasibility(b, plan),
    }


def assemble(e, spec, plan, a):
    b = e.b
    q = b.request
    data = calculation(b, spec, plan)
    notes = {}

    def cite(key, text):
        if key not in e.facts:
            raise Invalid("missing manifest reference")
        notes.setdefault(key, [])
        if text not in notes[key]:
            notes[key].append(text)

    cite(q.case_id, "Objective, budget, cutoff and secondary threshold")
    cite(q.campaign_id, "Client brief and qualifying definition")
    for source, text in spec.constraints.timing_conditions:
        cite(source, text)
    for o in b.observations:
        if o.key not in e.facts:
            continue
        cite(o.key, "Observed spend and exposure")
        cite(o.scope.scope_id, "Scope eligibility and ceiling")
        for res, label in (
            (o.primary, "Qualifying event"),
            (o.guardrail, "Secondary check"),
        ):
            if res.selected:
                cite(res.selected.report_id, label + " " + res.status)
        if o.clearance.selected:
            cite(o.clearance.selected.limit_id, "Active terms for " + o.key)
    for claim in [a.rationale, a.alternatives, a.change_condition]:
        for key in claim.sources:
            cite(key, claim.text)
    creative = []
    for c in a.creative:
        ref = c.reference
        source = c.source
        if source in e.visible:
            v = e.visible[source]
            ref += f" ({v.region}, gallery {v.gallery_position}, crop {v.crop}, original timestamp µs {v.timestamp_us}, window ms {v.window_ms})"
            source = v.ad
        cite(source, ref)
        creative.append(
            dict(
                ad_variant_id=c.ad,
                element=c.element,
                proposed_change=c.action,
                reference=ref,
                **(
                    {"scene": c.scene, "headline": c.headline, "cta": c.cta}
                    if c.ad is None
                    else {}
                ),
            )
        )
    trials = []
    for t in a.comparisons:
        fact = next(x for x in data["trials"] if x["id"] == t.comparison_id)
        for key in t.sources:
            cite(key, t.justification)
        summary = []
        for arm in fact["arms"]:
            m = arm["results"]
            summary.append(
                f"{arm['arm']} spend USD {arm['spend_usd']}, qualifying {arm['qualifying']}, primary {m['primary']['value']} ({m['primary']['status']}), secondary {m['secondary']['value']}% ({m['secondary']['status']}, meets limit {m['secondary']['meets_limit']})"
                if m
                else arm["arm"] + " " + arm["pooling"]
            )
        trials.append(
            {
                "status": "analyzed",
                "comparison_id": t.comparison_id,
                "arms": [t.control, t.intervention],
                "varied": t.changed,
                "held_fixed": t.fixed,
                "finding": ". ".join(
                    [
                        *summary,
                        t.assignment,
                        t.justification,
                        t.implication,
                        *t.limitations,
                    ]
                ),
                "arm_results": fact["arms"],
                "attribution": t.attribution,
            }
        )
    if p := a.proposed:
        for key in p.sources:
            cite(key, p.change)
        trials.append(
            dict(
                status="proposed",
                comparison_id=None,
                arms=[p.control, p.treatment],
                varied=[p.change],
                held_fixed=p.fixed,
                decision_rule=f"After settlement require {'lower' if q.objective == 'cost_per_outcome' else 'higher'} {q.objective} and {q.secondary_metric} {q.secondary_operator} {q.secondary_limit_pct}%. "
                + p.switch,
                **data["future"],
            )
        )
    rationale = " ".join(
        [
            a.rationale.text,
            a.alternatives.text,
            f"Rollout leaves USD {data['unallocated']:.2f}.",
            a.change_condition.text,
            *(
                f"The pending {o.scope.region} report {r.report_id} is scheduled to settle "
                f"on {r.settles_on}. The stated decision deadline is {q.decision_deadline}."
                for o in b.observations
                if o.scope.eligible
                and o.guardrail.status == "pending"
                and (r := o.guardrail.selected)
                and r.settles_on
                and r.report_id in a.change_condition.sources
            ),
            *(
                f"Recommendation is subject to this operating condition from {source}: {text.rstrip('.')}."
                for source, text in spec.constraints.timing_conditions
            ),
            *a.limitations,
        ]
    )
    values = [
        q.case_id,
        encode(data["allocations"]),
        f"{data['unallocated']:.2f}",
        encode(data["metrics"]),
        encode(creative),
        encode(trials),
        encode(
            [{"source_id": k, "detail": " ".join(v)} for k, v in sorted(notes.items())]
        ),
        rationale,
    ]
    return dict(zip(HEADER, values, strict=True))


def reject_constant(_):
    raise Invalid("non-finite JSON number")


def validate_allocations(items, balance, calculated):
    def cents(value):
        if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
            raise Invalid("invalid monetary value")
        try:
            amount = Decimal(value)
        except InvalidOperation:
            raise Invalid("invalid monetary value") from None
        if not amount.is_finite() or amount < 0 or (F(amount) * 100).denominator != 1:
            raise Invalid("invalid monetary value")
        return amount

    unallocated = cents(balance)
    funded = set()
    for row in items:
        try:
            ad, scope, amount = (
                row["ad_variant_id"],
                row["scope"]["scope_id"],
                row["allocation_usd"],
            )
        except (TypeError, KeyError):
            raise Invalid("invalid allocation shape") from None
        if not all(isinstance(key, str) and key.strip() for key in (ad, scope)):
            raise Invalid("invalid allocation identity")
        if isinstance(amount, str) or not cents(amount) or (ad, scope) in funded:
            raise Invalid("invalid funded allocation")
        funded.add((ad, scope))
    if calculated is not None and (
        items != json.loads(encode(calculated["allocations"]), parse_float=Decimal)
        or unallocated != Decimal(str(calculated["unallocated"]))
    ):
        raise Invalid("CSV allocation differs from verified calculation")


def serialize(stream, decisions, *, predictions=False):
    rows = []
    seen = set()
    for d in decisions:
        if (
            (not predictions and d.status != "PASS")
            or (
                predictions
                and (d.calculated is None or d.status not in {"PASS", "REVIEW", "FAIL"})
            )
            or not d.row
            or set(d.row) != set(HEADER)
            or d.row["case_id"] in seen
        ):
            raise Invalid("non-release decision")
        if predictions and not d.row["rationale"].strip():
            raise Invalid("missing rationale")
        seen.add(d.row["case_id"])
        for name in HEADER:
            if name.endswith("_json"):
                items = json.loads(
                    d.row[name], parse_float=Decimal, parse_constant=reject_constant
                )
                if not isinstance(items, list) or not all(
                    isinstance(i, dict) for i in items
                ):
                    raise Invalid("JSON array required")
                if (
                    predictions
                    and name in ("decision_metrics_json", "evidence_refs_json")
                    and not items
                ):
                    raise Invalid("missing decision evidence")
                if (
                    predictions
                    and name == "evidence_refs_json"
                    and any(
                        i.get("source_id") not in d.manifest or not i.get("detail")
                        for i in items
                    )
                ):
                    raise Invalid("unknown evidence reference")
                if name == "allocations_json":
                    validate_allocations(
                        items, d.row["unallocated_budget_usd"], d.calculated
                    )
        rows.append(d.row)
    writer = csv.DictWriter(stream, fieldnames=HEADER, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
