"""Second arithmetic path. No solver, constraint compiler or metric engine calls."""

from collections import Counter, defaultdict
from datetime import timedelta
from fractions import Fraction as F

from .domain import VerificationResult


def verdict(errors, reviews=()):
    return VerificationResult(
        status="FAIL" if errors else "REVIEW" if reviews else "PASS",
        failures=tuple(dict.fromkeys(errors)),
        reviews=tuple(dict.fromkeys(reviews)),
    )


def series_status(r, q, secondary):
    if r is None:
        return "unavailable"
    if r.settles_on and r.settles_on > q.as_of:
        return "pending"
    if secondary:
        if r.numerator is None or r.denominator is None:
            return "unavailable"
        if not r.denominator:
            return "undefined"
        if r.numerator > r.denominator:
            return "ambiguous"
    elif r.count is None:
        return "unavailable"
    return "confirmed"


def sources(b):
    q = b.request
    errors = []
    review = []
    if b.brief.campaign_id != q.campaign_id:
        errors.append("brief identity")
    if len({o.key for o in b.observations + b.peers}) != len(b.observations + b.peers):
        errors.append("delivery duplicate")
    for o in b.observations + b.peers:
        if (
            o.delivery.ad_id != o.ad.ad_id
            or o.delivery.scope_id != o.scope.scope_id
            or o.ad.campaign_id != q.campaign_id
            or (
                o in b.observations
                and (
                    o.scope not in b.scopes
                    or o.scope.case_id != q.case_id
                    or o.ad.ad_source != "campaign"
                )
            )
            or (o in b.peers and (o.scope.case_id or o.ad.ad_source != "peer"))
        ):
            errors.append("ownership")
        records = o.outcomes + o.secondary + o.segments + o.experiments
        if any(r.delivery_id != o.key for r in records):
            errors.append("delivery link")
        if any((r.scope_id, r.ad_id) != o.pair for r in o.approvals):
            errors.append("approval link")
        if o.delivery.delivery_date > q.as_of or any(
            r.reported_on > q.as_of for r in records + o.approvals
        ):
            errors.append("cutoff")
        active = [
            r
            for r in o.approvals
            if r.effective_on <= q.as_of
            and not r.reason.lower().startswith(
                ("draft ", "preliminary", "provisional", "earlier provisional")
            )
            and "booking proposal" not in r.reason.lower()
            and "unsigned" not in r.reason.lower().split()
            and "not signed" not in r.reason.lower()
        ]
        current = max(
            active,
            key=lambda r: (
                r.effective_on,
                "signed" in r.reason.lower().split(),
                r.reported_on,
            ),
            default=None,
        )
        if o.clearance.status == "ambiguous":
            if o.clearance.selected:
                errors.append("conflicting approval selected")
            review.append("approval conflict")
        elif current != o.clearance.selected or (
            current and o.clearance.status != "confirmed"
        ):
            errors.append("approval precedence")
        for secondary, res, history in (
            (True, o.guardrail, o.secondary),
            (False, o.primary, o.outcomes),
        ):
            if res.status == "ambiguous":
                review.append("unresolved evidence")
                if res.selected:
                    errors.append("ambiguous evidence selected")
                continue
            if secondary:
                rows = [r for r in history if r.metric == q.secondary_metric]
                winner = max(rows, key=lambda r: r.reported_on, default=None)
            else:
                rows = [
                    r
                    for r in history
                    if r.stage == "outcome"
                    and r.event == q.success_event
                    and all(
                        term not in (r.measurement_definition or "").lower()
                        for term in ("dashboard", "operational")
                    )
                ]

                def precedence(r):
                    text = (r.measurement_definition or "").lower()
                    return (
                        "signed" in text.split(),
                        "final" in text or "reconciled" in text,
                        "prelim" not in text,
                        r.reported_on,
                    )

                winner = max(rows, key=precedence, default=None)
            if (
                res.selected != winner
                or series_status(winner, q, secondary) != res.status
            ):
                errors.append("snapshot precedence or status")
    return verdict(errors, review)


def margin(q, c, o):
    overrides = dict(c.economics)
    e = overrides.get(o.key, overrides.get(o.ad.ad_id))
    if e:
        return F(e.per_unit) - (0 if e.already_net else F(e.incentive))
    if q.outcome_value_usd is not None:
        return F(q.outcome_value_usd) - F(q.incentive_cost_usd or 0)


def allowed(rate, q):
    if rate is None:
        return None
    return (rate - F(q.secondary_limit_pct)) * (
        1 if q.secondary_operator == ">=" else -1
    ) >= 0


def arithmetic(b, spec, obs, m):
    q = b.request
    errors = []
    if not obs or len({o.key for o in obs}) != len(obs):
        return verdict(["duplicated or missing history"])
    price = sum(F(o.delivery.spend_usd) for o in obs)
    n = (
        sum(o.primary.selected.count for o in obs)
        if all(o.primary.status == "confirmed" for o in obs)
        else None
    )
    v = margin(q, spec.constraints, obs[0])
    net = n * v - price if v is not None and n is not None else None
    primary = {
        "cost_per_outcome": price / n if n else None,
        "max_confirmed_outcomes": n,
        "net_value": net,
    }[q.objective]
    rate = None
    if all(o.guardrail.status == "confirmed" for o in obs):
        numerator = sum(o.guardrail.selected.numerator for o in obs)
        base = sum(o.guardrail.selected.denominator for o in obs)
        rate = F(numerator * 100, base)
        if (m.secondary.numerator, m.secondary.denominator) != (numerator, base):
            errors.append("secondary counts")
    for a, value in [
        (m.confirmed_count, n),
        (m.primary, primary),
        (m.secondary, rate),
        (m.yield_per_usd, n / price if n is not None and price else None),
    ]:
        if a.value != value or (F(a.display) if a.display is not None else None) != (
            round(F(value), 2) if value is not None else None
        ):
            errors.append("metric value or display")
        if (value is not None) != (a.status == "confirmed"):
            errors.append("metric status")
        if not set(a.refs) <= b.ids:
            errors.append("invalid evidence")
    if len(obs) == 1:
        o = obs[0]
        if (
            o.primary.status != m.confirmed_count.status
            or o.guardrail.status != m.secondary.status
        ):
            errors.append("maturity")
        if o.primary.selected and o.primary.selected.report_id not in m.primary.refs:
            errors.append("primary source")
        if (
            o.guardrail.selected
            and o.guardrail.selected.report_id not in m.secondary.refs
        ):
            errors.append("secondary source")
    if (
        allowed(
            round(rate, 2)
            if rate is not None and spec.constraints.rounded_guard
            else rate,
            q,
        )
        != m.meets
    ):
        errors.append("guardrail")
    return verdict(errors)


def comparison(b, spec, result):
    rows = defaultdict(list)
    for o in b.observations:
        for r in o.experiments:
            if r.comparison_id == result.comparison_id:
                rows[r.arm_id].append(o)
    errors = []
    reviews = []
    if len(rows) != 2 or set(rows) != {a.arm_id for a in result.arms}:
        errors.append("arms")
    all_keys = [o.key for group in rows.values() for o in group]
    if len(all_keys) != len(set(all_keys)):
        errors.append("membership overlap")
    for a in result.arms:
        obs = rows[a.arm_id]
        if Counter(a.deliveries) != Counter(o.key for o in obs):
            errors.append("membership")
        if a.metrics:
            if len(obs) > 1 and (
                len(
                    {
                        (
                            o.scope.audience,
                            o.scope.region,
                            o.scope.eligible,
                            getattr(o.guardrail.selected, "window_days", None),
                        )
                        for o in obs
                    }
                )
                != 1
                or a.pooling
                not in (
                    "reconciled roster",
                    "conditional on unique units",
                )
            ):
                errors.append("unsupported pooling")
            errors.extend(arithmetic(b, spec, obs, a.metrics).failures)
        else:
            reviews.append("unpooled arm")
    return verdict(errors, [*reviews, *result.unresolved])


def plan(b, spec, plan, *, release=True):
    p = plan.problem
    x = plan.best
    q = b.request
    c = spec.constraints
    base = sources(b)
    errors = list(base.failures)
    review = list(base.reviews)
    if release:
        review.extend((*c.unresolved, *p.unresolved))
    if (p.case_id, p.campaign_id, p.budget, p.objective) != (
        q.case_id,
        q.campaign_id,
        q.budget_usd,
        spec.mode,
    ) or spec.case_id != q.case_id:
        errors.append("identity")
    if c.timing_conditions:
        timing_sources = {q.case_id: q.question, b.brief.campaign_id: b.brief.text}
        if any(
            not text or text not in timing_sources.get(ref, "")
            for ref, text in c.timing_conditions
        ):
            errors.append("unsupported operating condition")
    if q.as_of > q.decision_deadline:
        errors.append("decision deadline passed")
    if len(x.amounts) != len(p.options):
        return verdict(["dimension"])
    total = sum(x.amounts, F(0))
    if min((*x.amounts, x.unallocated)) < 0 or total + x.unallocated != q.budget_usd:
        errors.append("reconciliation")
    if not x.feasible or x.rejected:
        errors.append("rejected")
    if not set(x.refs) <= b.ids or not all(r.ref in b.ids for r in c.restrictions):
        errors.append("invalid reference")
    if any((a * 100).denominator != 1 for a in x.amounts):
        review.append("subcent allocation")
    obs = {o.key: o for o in b.observations}
    spend = Counter()
    names = set()
    units = F(0)
    profit = -total
    num = den = F(0)
    for a, opt in zip(x.amounts, p.options):
        if not a:
            continue
        if opt.name in names:
            errors.append("repeated booking")
        names.add(opt.name)
        if opt.blocked or not set(opt.refs) <= set(x.refs):
            errors.append("blocked or unsupported")
        quote = next((z for z in c.quotes if z.name == opt.name), None)
        if c.quotes:
            if not quote or a != sum(F(l.spend) for l in quote.lines):
                errors.append("indivisible menu")
            elif {l.delivery: l.fraction * a for l in opt.legs} != {
                l.delivery: F(l.spend) for l in quote.lines
            }:
                errors.append("menu distribution")
        elif len(opt.legs) != 1 or opt.legs[0].delivery != opt.name:
            errors.append("unexpected leg")
        for leg in opt.legs:
            o = obs.get(leg.delivery)
            if not o:
                errors.append("unknown client delivery")
                continue
            amount = a * leg.fraction
            spend[o.key] += amount
            if (amount * 100).denominator != 1:
                review.append("subcent leg")
            if (
                o.ad.ad_source != "campaign"
                or not o.scope.eligible
                or o.scope.case_id != q.case_id
                or o.ad.campaign_id != q.campaign_id
            ):
                errors.append("ineligible")
            if any(getattr(o.scope, r.field) not in r.allowed for r in c.restrictions):
                errors.append("targeting")
            if c.creative_required and o.key not in c.authorized:
                errors.append("creative clearance")
            approval = o.clearance.selected
            if c.signed_approval_required and o.clearance.authority != "signed":
                errors.append("missing signed approval")
            if o.approvals and not approval:
                errors.append("clearance")
            if approval and approval.limit_id not in x.refs:
                errors.append("uncited approval")
            if c.fixed and (
                not approval
                or approval.max_spend_usd != amount
                or "signed" not in approval.reason.lower()
            ):
                errors.append("block price")
            if amount < dict(c.minimum_spend).get(o.key, 0):
                errors.append("minimum")
            count = (
                o.primary.selected.count if o.primary.status == "confirmed" else None
            )
            if c.minimum_count and (count is None or count < c.minimum_count):
                errors.append("evidence floor")
            if quote:
                line = next((r for r in quote.lines if r.delivery == o.key), None)
                if not line or not line.base:
                    errors.append("unquoted line")
                    continue
                n, k, d = line.units, line.events, line.base
            else:
                if not count or not o.delivery.spend_usd:
                    errors.append("unsupported extrapolation")
                    continue
                if o.primary.selected.report_id not in x.refs:
                    errors.append("uncited outcome")
                n = count * amount / F(o.delivery.spend_usd)
                if c.fixed:
                    n = n.numerator // n.denominator
                guard = o.guardrail.selected
                if not guard or guard.report_id not in x.refs:
                    errors.append("missing guardrail source")
                    continue
                if o.guardrail.status == "confirmed":
                    k, d = (
                        guard.numerator * amount / F(o.delivery.spend_usd),
                        guard.denominator * amount / F(o.delivery.spend_usd),
                    )
                else:
                    z = dict(c.bounds).get(o.key)
                    if (
                        not z
                        or guard.denominator != z.denominator
                        or o.guardrail.status != "pending"
                        or q.secondary_operator != "<="
                    ):
                        errors.append("unconfirmed rate")
                        continue
                    k, d = z.observed + z.unresolved, z.denominator
            num += k
            den += d
            units += n
            v = margin(q, c, o)
            if spec.mode == "net":
                if v is None:
                    errors.append("unknown economics")
                else:
                    profit += n * v
            ratio = F(100 * k) / d
            if c.local_guard and not allowed(
                round(ratio, 2) if c.rounded_guard else ratio, q
            ):
                errors.append("local guardrail")
    if c.account_guard and total and (not den or not allowed(F(100 * num) / den, q)):
        errors.append("rollout guardrail")
    if (c.one_only and len(names) > 1) or any(
        len(names.intersection(g)) > 1 for g in c.exclusive
    ):
        errors.append("overlap")
    for s in b.scopes:
        if (
            s.max_spend_usd is not None
            and sum(spend[o.key] for o in obs.values() if o.scope == s)
            > s.max_spend_usd
        ):
            errors.append("scope cap")
    for o in obs.values():
        a = o.clearance.selected
        if not a:
            continue
        ids = [i.key for i in obs.values() if i.pair == o.pair]
        if a.max_spend_usd is not None and sum(spend[i] for i in ids) > a.max_spend_usd:
            errors.append("ad cap")
        if a.remaining_capacity is not None:
            weights = dict(c.capacities)
            if any(spend[i] and i not in weights for i in ids) and a.remaining_capacity:
                if release:
                    review.append("unpriced capacity")
            elif sum(spend[i] * weights.get(i, 1) for i in ids) > a.remaining_capacity:
                errors.append("capacity")
    for cap in c.shared:
        w = dict(cap.usage)
        used = sum(
            a * (w.get(key, 0) if w else 1)
            for key, a in spend.items()
            if (not cap.ads or obs[key].ad.ad_id in cap.ads)
            and (not cap.scopes or obs[key].scope.scope_id in cap.scopes)
        )
        if used > cap.ceiling:
            errors.append("shared cap")
    expected = {
        "net": profit,
        "yield": units,
        "ratio": total / units if units else None,
    }[spec.mode]
    if expected != x.value or units != x.expected_outcomes:
        errors.append("forecast arithmetic")
    return verdict(errors, review)


def experiment(q, quote, rollout, result):
    arms = [quote.control, quote.treatment]
    days = max(
        divmod(a.required, a.daily)[0] + bool(a.required % a.daily) for a in arms
    )
    cost = F(quote.fee) + (
        F(quote.control.cost) + F(quote.treatment.cost)
        if quote.total_media is None
        else F(quote.total_media)
    )
    finish = quote.start + timedelta(days=days)
    report = finish + timedelta(days=quote.lag_days)
    valid = (
        result.balance == F(q.budget_usd) - rollout
        and result.cost == cost
        and result.finish == finish
        and result.reporting == report
        and result.affordable == (cost + rollout <= q.budget_usd)
        and result.on_time == (report <= quote.result_deadline)
        and result.enough_supply == all(a.required <= a.available for a in arms)
        and result.applicable
        == (
            quote.published <= q.as_of <= quote.start and quote.effective <= quote.start
        )
    )
    return verdict([] if valid else ["experiment arithmetic"])
