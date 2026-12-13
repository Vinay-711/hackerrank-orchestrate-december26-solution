"""All historical unit economics use a per-qualifying-unit basis."""

from decimal import Decimal
from fractions import Fraction as F

from .domain import USD, Measures, MetricResult, Name, Record


class Economics(Record):
    per_unit: Decimal
    incentive: USD = Decimal(0)
    already_net: bool = False
    ref: Name

    @property
    def margin(self):
        return F(self.per_unit) - (0 if self.already_net else F(self.incentive))

    def gross(self, n):
        return F(n) * F(self.per_unit)

    def net(self, n, spend):
        return F(n) * self.margin - F(spend)


def terms(q):
    if q.outcome_value_usd is not None:
        return Economics(
            per_unit=q.outcome_value_usd,
            incentive=q.incentive_cost_usd or 0,
            ref=q.case_id,
        )


def display(value):
    return None if value is None else Decimal(round(F(value) * 100)).scaleb(-2)


def check(value, q, rounded=False):
    if value is None:
        return None
    if rounded:
        value = display(value)
    return (
        value <= q.secondary_limit_pct
        if q.secondary_operator == "<="
        else value >= q.secondary_limit_pct
    )


def metric(name, num, den, unit, window, state, refs, method):
    value = None
    if state in ("confirmed", "projected", "partial_window"):
        if num is None or den is None:
            state = "unavailable"
        elif not den:
            state = "undefined"
        else:
            value = F(num) / F(den) * (100 if unit == "percent" else 1)
    return MetricResult(
        name=name,
        numerator=num,
        denominator=den,
        value=value,
        display=display(value),
        unit=unit,
        window=window,
        status=state,
        refs=tuple(dict.fromkeys(refs)),
        method=method,
    )


def maturity(rows):
    states = {r.status for r in rows}
    return next(
        (
            s
            for s in ("ambiguous", "unavailable", "undefined", "pending")
            if s in states
        ),
        "confirmed",
    )


def measure(q, o, economics=None, rounded=False):
    return aggregate(q, [o], economics=economics, rounded=rounded)


def aggregate(q, obs, *, disjoint=False, economics=None, rounded=False):
    if not obs or len({o.key for o in obs}) != len(obs):
        raise ValueError("empty or duplicate history")
    if any(
        o.scope.case_id != q.case_id
        or o.ad.campaign_id != q.campaign_id
        or o.ad.ad_source != "campaign"
        or o.delivery.delivery_date > q.as_of
        for o in obs
    ):
        raise ValueError("only current client observations may support rollout metrics")
    if len(obs) > 1:
        if not disjoint:
            raise ValueError("positive pooling evidence required")
        cohorts = {
            (
                o.ad.campaign_id,
                o.ad.ad_source,
                o.scope.case_id,
                o.scope.country,
                o.scope.region,
                o.scope.audience,
                o.scope.age_band,
                o.scope.platform,
                o.scope.channel,
                o.scope.language,
                o.scope.os,
                o.scope.device,
                o.scope.eligible,
                o.delivery.delivery_date,
                getattr(o.guardrail.selected, "window_days", None),
                getattr(o.primary.selected, "window_days", None),
                getattr(o.primary.selected, "population", None),
                getattr(o.guardrail.selected, "population", None),
            )
            for o in obs
        }
        if len(cohorts) != 1:
            raise ValueError("incompatible population or window")
    pri = [o.primary for o in obs]
    sec = [o.guardrail for o in obs]
    ps, ss = maturity(pri), maturity(sec)
    for o in obs:
        p, s = o.primary.selected, o.guardrail.selected
        for resolution in (o.primary, o.guardrail):
            r = resolution.selected
            if r and (
                r.reported_on > q.as_of
                or (
                    resolution.status == "confirmed"
                    and r.settles_on
                    and r.settles_on > q.as_of
                )
            ):
                raise ValueError("unobservable or immature evidence")
        if p and (
            p.delivery_id != o.key or p.event != q.success_event or p.stage != "outcome"
        ):
            raise ValueError("event identity")
        if s and (s.delivery_id != o.key or s.metric != q.secondary_metric):
            raise ValueError("secondary identity")
    spend = sum(F(o.delivery.spend_usd) for o in obs)
    refs = [o.key for o in obs] + [r.selected.report_id for r in pri if r.selected]
    sr = [o.key for o in obs] + [r.selected.report_id for r in sec if r.selected]
    n = sum(r.selected.count for r in pri) if ps == "confirmed" else None
    num = sum(r.selected.numerator for r in sec) if ss == "confirmed" else None
    den = (
        sum(r.selected.denominator for r in sec)
        if all(r.selected and r.selected.denominator is not None for r in sec)
        else None
    )
    win = (
        " | ".join(
            dict.fromkeys(
                r.selected.measurement_definition or "campaign qualifying window"
                for r in pri
                if r.selected
            )
        )
        or "unknown"
    )
    window = f"{sec[0].selected.window_days} days" if sec[0].selected else "unknown"
    confirmed = metric(
        q.success_event, n, 1, "count", win, ps, refs, "sum of settled qualifying units"
    )
    efficiency = metric(
        "yield_per_usd",
        n,
        spend,
        "count/USD",
        win,
        ps,
        refs,
        "qualifying units / recorded spend",
    )
    guard = metric(
        q.secondary_metric,
        num,
        den,
        "percent",
        window,
        ss,
        sr,
        "100 × sum(numerators) / sum(bases)",
    )
    if q.objective == "cost_per_outcome":
        primary = metric(
            q.objective, spend, n, "USD", win, ps, refs, "spend / qualifying units"
        )
    elif q.objective == "net_value":
        e = economics or terms(q)
        net = e.net(n, spend) if e and n is not None else None
        primary = metric(
            q.objective,
            net,
            1,
            "USD",
            win,
            ps,
            refs + ([e.ref] if e else []),
            "units × signed margin after applicable incentive − spend",
        )
    else:
        primary = confirmed.model_copy(update={"name": q.objective})
    return Measures(
        primary=primary,
        secondary=guard,
        confirmed_count=confirmed,
        yield_per_usd=efficiency,
        meets=check(guard.value, q, rounded),
    )
