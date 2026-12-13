"""Interpret a deliberately limited grammar. Unresolved terms prevent release.
All leg rates are per dollar of the parent option, including multi-market buys.
"""

import re
from collections import Counter
from datetime import date
from fractions import Fraction as F
from typing import Literal

from .domain import USD, Count, Name, Record
from .experiments import FixedCohort
from .metrics import Economics, measure, terms
from .optimize import ConstraintSet, Leg, Nonnegative, Option, Row


class Cap(Record):
    ref: Name
    ceiling: Nonnegative
    ads: tuple[str, ...] = ()
    scopes: tuple[str, ...] = ()
    # Optional local resource consumption per USD of each constituent leg
    usage: tuple[tuple[Name, Nonnegative], ...] = ()


class Restriction(Record):
    field: Literal[
        "country",
        "region",
        "audience",
        "language",
        "channel",
        "platform",
        "device",
        "os",
        "age_band",
    ]
    allowed: tuple[Name, ...]
    ref: Name


class Forecast(Record):
    delivery: Name
    spend: USD
    units: Count
    events: Count
    base: Count


class Booking(Record):
    name: Name
    lines: tuple[Forecast, ...]
    ref: Name


class ConstraintSpec(Record):
    restrictions: tuple[Restriction, ...] = ()
    creative_required: bool = False
    signed_approval_required: bool = False
    authorized: tuple[str, ...] = ()
    minimum_count: Count = 0
    minimum_spend: tuple[tuple[str, USD], ...] = ()
    capacities: tuple[tuple[str, Nonnegative], ...] = ()
    shared: tuple[Cap, ...] = ()
    exclusive: tuple[tuple[str, ...], ...] = ()
    quotes: tuple[Booking, ...] = ()
    account_guard: bool = False
    local_guard: bool = True
    one_only: bool = False
    fixed: bool = False
    rounded_guard: bool = False
    economics: tuple[tuple[str, Economics], ...] = ()
    bounds: tuple[tuple[str, FixedCohort], ...] = ()
    unresolved: tuple[str, ...] = ()
    timing_conditions: tuple[tuple[str, str], ...] = ()


class RequestSpec(Record):
    case_id: Name
    mode: Literal["yield", "net", "ratio"]
    constraints: ConstraintSpec
    assumptions: tuple[str, ...] = ()


def portfolio(b):
    """Only parse complete two-market, count-based menus with explicit rates."""
    t = b.request.question

    def find(ad, region):
        (o,) = [
            o for o in b.observations if o.ad.ad_id == ad and o.scope.region == region
        ]
        return o.key

    single = re.findall(
        r"spend \$([\d.]+) on (ad_\d+) in ([\w ]+?) for (\d+) qualifying \w+ from (\d+) \w+ with (\d+) expected",
        t,
    )
    bundle = re.search(
        r"bundle: spend \$([\d.]+) on ([\w ]+?) (ad_\d+) for (\d+) qualifying \w+ and \$([\d.]+) on ([\w ]+?) (ad_\d+) for (\d+)\.",
        t,
    )
    stats = re.search(
        r"bundle projects (\d+) \w+ from (\d+) ([\w ]+?) installs and (\d+) from (\d+) ([\w ]+?) installs",
        t,
    )
    if (
        len(single) != 2
        or not bundle
        or not stats
        or "overlaps both" not in t
        or "combined projected" not in t
    ):
        raise ValueError("unsupported menu")
    result = []
    for price, ad, region, n, base, k in single:
        d = find(ad, region)
        result.append(
            Booking(
                name=d,
                ref=b.request.case_id,
                lines=(
                    Forecast(delivery=d, spend=price, units=n, events=k, base=base),
                ),
            )
        )
    legs = []
    for i in range(2):
        price, region, ad, n = bundle.groups()[4 * i : 4 * i + 4]
        events, base, market = stats.groups()[3 * i : 3 * i + 3]
        if region != market:
            raise ValueError("bundle geography")
        legs.append(
            Forecast(
                delivery=find(ad, region),
                spend=price,
                units=n,
                events=events,
                base=base,
            )
        )
    result.append(Booking(name="bundle", ref=b.request.case_id, lines=tuple(legs)))
    return tuple(result)


def interpret(b):
    q = b.request
    t = q.question
    lower = t.lower()
    reviews = ["confirm request, campaign terms and creative suitability"]
    shared = []
    money = {}
    bounds = []
    menu = ()
    conflicts = ()
    fixed = "no partial blocks" in lower or "full-budget alternatives" in lower
    floor = re.search(r"require at least (\d+) confirmed outcomes", lower)
    if "shared cap" in lower:
        ads = re.search(r"shared cap covers (ad_\d+) and (ad_\d+) together", lower)
        quotes = [
            (date.fromisoformat(d), F(v))
            for d, v in re.findall(
                r"shared cap published and effective on ([\d-]+) (?:is|was) \$([\d.]*\d)",
                lower,
            )
            if date.fromisoformat(d) <= q.as_of
        ]
        if ads and quotes and len({v for d, v in quotes if d == max(quotes)[0]}) == 1:
            shared.append(Cap(ads=ads.groups(), ref=q.case_id, ceiling=max(quotes)[1]))
        else:
            reviews.append("shared terms unresolved")
    dated = re.search(
        r"signed contribution terms published and effective on ([\d-]+) are ([^.]+(?:\.\d+[^.]*)*)\.",
        lower,
    )
    if dated and date.fromisoformat(dated[1]) <= q.as_of:
        for value, ad in re.findall(
            r"\$([\d.]+) (?:per qualifying unit )?for (ad_\d+)", dated[2]
        ):
            money[ad] = Economics(
                per_unit=value,
                incentive=q.incentive_cost_usd or 0,
                already_net="already reflect" in lower,
                ref=q.case_id,
            )
    for o in b.observations:
        a = o.clearance.selected
        if a and (v := re.search(r"contribution is \$([\d.]+) per", a.reason.lower())):
            money[o.key] = Economics(
                per_unit=v[1], incentive=q.incentive_cost_usd or 0, ref=a.limit_id
            )
    if "fixed booking options" in lower:
        try:
            menu = portfolio(b)
            conflicts = tuple((m.name, menu[-1].name) for m in menu[:-1])
        except ValueError:
            reviews.append("unsupported fixed menu")
    if "worst-case" in lower:
        cohort = re.search(
            r"fixed (\d+)-\w+ cohort: (\d+) have been adjudicated", lower
        )
        count = re.search(r"records (\d+) misroutes", lower)
        pending = [o for o in b.observations if o.guardrail.status == "pending"]
        if (
            cohort
            and count
            and len(pending) == 1
            and "at most one misroute" in lower
            and f"denominator stays {cohort[1]}" in lower
            and pending[0].guardrail.selected.denominator == int(cohort[1])
            and q.secondary_operator == "<="
        ):
            bounds.append(
                (
                    pending[0].key,
                    FixedCohort(
                        denominator=cohort[1],
                        unresolved=int(cohort[1]) - int(cohort[2]),
                        observed=count[1],
                    ),
                )
            )
        else:
            reviews.append("audit bounds unresolved")
    if any(
        w in lower
        for w in (
            "video",
            "image",
            "crop",
            "gallery",
            "creative",
            "silent",
            "visible",
            "footage",
        )
    ):
        reviews.append("creative evidence needed")
    if any(w in lower for w in ("test ", "per arm", "retest", "comparison")):
        reviews.append("experiment design or quote interpretation")
    for o in b.observations:
        if (
            o.scope.eligible
            and o.clearance.selected
            and o.clearance.selected.remaining_capacity
        ):
            reviews.append(
                "positive capacity needs unit conversion or confirmation of inclusive USD quote"
            )
    spec = ConstraintSpec(
        shared=tuple(shared),
        minimum_count=int(floor[1]) if floor else 0,
        one_only=fixed or bool(dated),
        signed_approval_required=bool(
            re.search(
                r"\b(?:requires?|needs?|must (?:obtain|have)|only with)\s+"
                r"(?:(?:a|an|the)\s+)?signed\s+"
                r"(?:media plan|(?:booking )?approval|authorization|clearance)\b",
                lower,
            )
        ),
        fixed=fixed,
        quotes=menu,
        exclusive=conflicts,
        account_guard=bool(menu),
        local_guard=not menu,
        economics=tuple(money.items()),
        bounds=tuple(bounds),
        unresolved=tuple(dict.fromkeys(reviews)),
    )
    return RequestSpec(
        case_id=q.case_id,
        mode="net" if q.objective == "net_value" else "yield",
        constraints=spec,
        assumptions=(
            "historical per-dollar extrapolation for divisible spend unless replaced by booking terms",
        ),
    )


def economic(q, o, c):
    rules = dict(c.economics)
    return rules.get(o.key, rules.get(o.ad.ad_id, terms(q)))


def eligibility(b, o, c):
    reasons = []
    if o.ad.ad_source != "campaign" or o.ad.campaign_id != b.request.campaign_id:
        reasons.append("ownership")
    if o.scope.case_id != b.request.case_id or not o.scope.eligible:
        reasons.append("scope")
    if (o.delivery.scope_id, o.delivery.ad_id) != o.pair:
        reasons.append("mislinked")
    for r in c.restrictions:
        if getattr(o.scope, r.field) not in r.allowed:
            reasons.append(r.field)
    if c.creative_required and o.key not in c.authorized:
        reasons.append("creative authorization")
    if o.scope.max_spend_usd == 0:
        reasons.append("zero scope")
    a = o.clearance.selected
    if c.signed_approval_required and o.clearance.authority != "signed":
        reasons.append("signed approval required")
    if o.approvals and not a:
        reasons.append("no current clearance")
    if a and (a.max_spend_usd == 0 or a.remaining_capacity == 0):
        reasons.append("zero clearance")
    if a and max(a.effective_on, a.reported_on) > b.request.as_of:
        reasons.append("inactive")
    return reasons


def compile_problem(b, spec):
    q = b.request
    if spec.case_id != q.case_id:
        raise ValueError("case mismatch")
    c = spec.constraints
    if not (c.local_guard or c.account_guard):
        raise ValueError("missing guardrail")
    review = list(c.unresolved)
    obs = {o.key: o for o in b.observations}
    if len(obs) != len(b.observations):
        raise ValueError("duplicate delivery")
    for pairs_input in (
        c.minimum_spend,
        c.capacities,
        c.bounds,
        c.economics,
        *(r.usage for r in c.shared),
    ):
        if len(pairs_input) != len(dict(pairs_input)):
            raise ValueError("ambiguous keyed term")
    refs = [r.ref for r in (*c.shared, *c.restrictions, *c.quotes)] + [
        e.ref for _, e in c.economics
    ]
    if not set(refs) <= b.ids:
        raise ValueError("unknown term source")
    if c.quotes and c.fixed:
        raise ValueError("conflicting forecast types")
    if c.rounded_guard and c.account_guard:
        raise ValueError("rounded portfolio guard requires an explicit rounding model")
    pairs = Counter(o.pair for o in obs.values())
    opts = []

    def references(o):
        return (
            [o.key, *o.pair, *(r.ref for r in c.restrictions)]
            + [r.selected.report_id for r in (o.primary, o.guardrail) if r.selected]
            + [a.limit_id for a in (o.clearance.selected,) if a]
        )

    for booking in c.quotes:
        cost = sum(F(l.spend) for l in booking.lines)
        if not cost or any(l.spend <= 0 or not l.base for l in booking.lines):
            raise ValueError("unsupported forecast")
        blocked = []
        legs = []
        refs = [booking.ref]
        profit = -cost
        for line in booking.lines:
            o = obs[line.delivery]
            refs.extend(references(o))
            blocked.extend(eligibility(b, o, c))
            if line.spend < dict(c.minimum_spend).get(o.key, 0):
                blocked.append("below minimum booking")
            if o.delivery.delivery_date > q.as_of:
                blocked.append("future delivery")
            if c.minimum_count and (
                o.primary.status != "confirmed"
                or o.primary.selected.count < c.minimum_count
            ):
                blocked.append("minimum count")
            if c.local_guard and not guard_ok(q, F(100 * line.events, line.base)):
                blocked.append("local guard")
            if spec.mode == "net":
                e = economic(q, o, c)
                if not e:
                    blocked.append("unknown margin")
                else:
                    profit += line.units * e.margin
                    refs.append(e.ref)
            legs.append(
                Leg(
                    delivery=o.key,
                    fraction=F(line.spend) / cost,
                    units=line.units / cost,
                    events=line.events / cost,
                    base=line.base / cost,
                )
            )
        opts.append(
            Option(
                name=booking.name,
                legs=tuple(legs),
                maximum=cost,
                fixed=True,
                refs=tuple(refs),
                profit_per_usd=profit / cost if spec.mode == "net" else None,
                blocked=tuple(blocked),
            )
        )
    if not c.quotes:
        for o in obs.values():
            e = economic(q, o, c)
            blocked = eligibility(b, o, c)
            if (
                "ownership" in blocked
                or o.scope.case_id != q.case_id
                or o.delivery.delivery_date > q.as_of
            ):
                opts.append(
                    Option(
                        name=o.key,
                        legs=(Leg(delivery=o.key, fraction=1, units=0),),
                        maximum=q.budget_usd,
                        refs=(o.key,),
                        blocked=tuple(blocked or ["future delivery"]),
                    )
                )
                continue
            m = measure(q, o, e, c.rounded_guard)
            refs = references(o)
            if pairs[o.pair] > 1:
                blocked.append("resolve duplicate placement history")
                if o.scope.eligible:
                    review.append("multiple deliveries for placement")
            if m.confirmed_count.value is None or m.confirmed_count.value < max(
                1, c.minimum_count
            ):
                blocked.append("qualifying support")
            if m.yield_per_usd.value is None:
                blocked.append("unknown yield")
            bound = dict(c.bounds).get(o.key)
            if c.local_guard and m.meets is not True:
                if not (
                    bound
                    and o.guardrail.status == "pending"
                    and q.secondary_operator == "<="
                    and bound.denominator == o.guardrail.selected.denominator
                    and bound.bounds(q.secondary_limit_pct)[1] <= q.secondary_limit_pct
                ):
                    blocked.append("secondary")
                else:
                    refs.append(q.case_id)
            if c.account_guard and m.secondary.value is None:
                blocked.append("unknown projected rate")
            maximum = F(q.budget_usd)
            rate = m.yield_per_usd.value or F(0)
            a = o.clearance.selected
            if c.fixed:
                if not a or not a.max_spend_usd or o.clearance.authority != "signed":
                    blocked.append("missing signed booking")
                else:
                    maximum = F(a.max_spend_usd)
                    rate = F(int(rate * maximum)) / maximum
                    if not rate:
                        blocked.append("zero forecast")
            if spec.mode == "net" and not e:
                blocked.append("unknown margin")
            if e:
                refs.append(e.ref)
            if (
                "unsupported fixed menu" in review
                or "shared terms unresolved" in review
            ):
                blocked.append("unknown terms")
            spend = F(o.delivery.spend_usd) or F(1)
            leg = Leg(
                delivery=o.key,
                fraction=1,
                units=rate,
                events=(m.secondary.numerator or 0) / spend,
                base=(m.secondary.denominator or 0) / spend,
            )
            opts.append(
                Option(
                    name=o.key,
                    legs=(leg,),
                    maximum=maximum,
                    minimum=dict(c.minimum_spend).get(o.key, 0),
                    fixed=c.fixed,
                    profit_per_usd=rate * e.margin - 1 if e else None,
                    refs=tuple(refs),
                    blocked=tuple(blocked),
                )
            )
    opts.sort(key=lambda o: o.name)
    rows = []

    def add(label, ceiling, ref, f):
        coeff = tuple(
            sum((l.fraction * f(obs[l.delivery]) for l in opt.legs), F(0))
            for opt in opts
        )
        if any(coeff):
            rows.append(
                Row(label=label, coefficients=coeff, ceiling=ceiling, refs=(ref,))
            )

    for s in b.scopes:
        if s.max_spend_usd is not None:
            add(
                "scope/" + s.scope_id,
                s.max_spend_usd,
                s.scope_id,
                lambda o, s=s: o.scope == s,
            )
    approvals = {
        o.clearance.selected.limit_id: o.clearance.selected
        for o in obs.values()
        if o.clearance.selected
    }
    for a in approvals.values():
        if a.max_spend_usd is not None:
            add(
                "ad/" + a.limit_id,
                a.max_spend_usd,
                a.limit_id,
                lambda o, a=a: o.pair == (a.scope_id, a.ad_id),
            )
        if a.remaining_capacity is not None:
            weights = dict(c.capacities)
            if a.remaining_capacity and any(
                o.pair == (a.scope_id, a.ad_id) and o.key not in weights
                for o in obs.values()
            ):
                review.append("unpriced fulfillment capacity")
            else:
                add(
                    "capacity/" + a.limit_id,
                    a.remaining_capacity,
                    a.limit_id,
                    lambda o, a=a, weights=weights: (
                        weights.get(o.key, 1) if o.pair == (a.scope_id, a.ad_id) else 0
                    ),
                )
    for i, cap in enumerate(c.shared):
        weights = dict(cap.usage)
        add(
            "shared/" + str(i),
            cap.ceiling,
            cap.ref,
            lambda o, cap=cap, weights=weights: (
                (weights.get(o.key, 0) if weights else 1)
                if (not cap.ads or o.ad.ad_id in cap.ads)
                and (not cap.scopes or o.scope.scope_id in cap.scopes)
                else 0
            ),
        )
    if c.account_guard:
        sign = 1 if q.secondary_operator == "<=" else -1
        rows.append(
            Row(
                label="account guard",
                coefficients=tuple(
                    sign
                    * sum(
                        100 * l.events - F(q.secondary_limit_pct) * l.base
                        for l in opt.legs
                    )
                    for opt in opts
                ),
                ceiling=0,
                refs=(q.case_id,),
            )
        )
    exclusive = c.exclusive + ((tuple(o.name for o in opts),) if c.one_only else ())
    return ConstraintSet(
        case_id=q.case_id,
        campaign_id=q.campaign_id,
        budget=q.budget_usd,
        objective=spec.mode,
        options=tuple(opts),
        rows=tuple(rows),
        exclusive=exclusive,
        unresolved=tuple(dict.fromkeys(review)),
    )


def guard_ok(q, rate):
    return (
        rate <= q.secondary_limit_pct
        if q.secondary_operator == "<="
        else rate >= q.secondary_limit_pct
    )
