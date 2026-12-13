from decimal import Decimal
from fractions import Fraction as F
from itertools import combinations

import pytest
from conftest import allocate, change, refresh, replace, spec
from hypothesis import given, settings
from hypothesis import strategies as st

from audit.reference import check
from campaign import verify
from campaign.constraints import Booking, Cap, Forecast
from campaign.domain import EvidenceBundle
from campaign.metrics import aggregate, measure, metric
from campaign.optimize import AllocationPlan, ConstraintSet, Leg, Option, Row, solve
from campaign.temporal import Definition, resolve


def test_oracle():
    assert check() == 240


def two_variable(u, v, limits):
    options = tuple(
        Option(
            name=k,
            maximum=10,
            legs=(Leg(delivery=k, fraction=1, units=r),),
            refs=("fixture",),
        )
        for k, r in zip("xy", (u, v))
    )
    return ConstraintSet(
        case_id="fixture",
        campaign_id="toy",
        budget=10,
        objective="yield",
        options=options,
        rows=tuple(
            Row(label=str(i), coefficients=(a, b), ceiling=c, refs=("fixture",))
            for i, (a, b, c) in enumerate(limits)
        ),
    )


@settings(max_examples=120, derandomize=True)
@given(
    st.integers(1, 10),
    st.integers(1, 10),
    st.lists(
        st.tuples(st.integers(0, 6), st.integers(0, 6), st.integers(1, 24)),
        min_size=1,
        max_size=4,
    ),
)
def test_independent_intersections(u, v, limits):
    # Determinant formula including non-integral optima. No LP code shared.
    rows = limits + [(1, 1, 10), (-1, 0, 0), (0, -1, 0)]
    values = []
    for (a, b, c), (d, e, f) in combinations(rows, 2):
        if a * e == b * d:
            continue
        x, y = F(c * e - f * b, a * e - b * d), F(a * f - c * d, a * e - b * d)
        if all(r * x + s * y <= t for r, s, t in rows):
            values.append(x * u + y * v)
    assert solve(two_variable(u, v, limits)).best.value == max(values)


def test_greedy_counterexample():
    p = two_variable(3, 2, [(3, 1, 13), (1, 3, 13)])
    assert solve(p).best.amounts == (F(13, 4), F(13, 4))


def test_no_forced_spending(bundle):
    assert allocate(bundle, "ratio").best.value == 1
    b = change(
        bundle,
        request=change(bundle.request, objective="net_value", outcome_value_usd=1),
    )
    assert allocate(b, "net").best.unallocated == 10


def test_minimum(bundle):
    r = allocate(
        bundle, minimum_spend=(("a", Decimal(7)),), shared=(Cap(ref="unit", ceiling=5),)
    )
    assert r.best.amounts == (0, 5)


def test_aggregate_forecast_guard(bundle):
    # One standalone fails. The combined rate is exactly on the threshold.
    menu = tuple(
        Booking(
            name=k,
            ref="unit",
            lines=(Forecast(delivery=k, spend=4, units=7, events=n, base=10),),
        )
        for k, n in [("a", 2), ("b", 0)]
    )
    args = {"quotes": menu, "account_guard": True, "local_guard": False}
    p = allocate(bundle, **args)
    assert (
        p.best.value == 14
        and verify.plan(bundle, spec(bundle, **args), p).status == "PASS"
    )
    assert allocate(bundle, quotes=menu).best.value == 7


def test_cents(bundle):
    p = allocate(
        bundle, shared=(Cap(ref="unit", ceiling=1, usage=(("a", 3), ("b", 4))),)
    )
    assert p.best.amounts == (F(1, 3), 0)
    assert verify.plan(bundle, spec(bundle), p).status == "REVIEW"


def test_rounding_is_not_a_pass(bundle, o):
    b = replace(
        bundle,
        o,
        secondary=(change(o.secondary[0], numerator=10001, denominator=100000),),
    )
    m = measure(b.request, b.observations[0])
    assert m.secondary.display == Decimal("10.00") and not m.meets
    assert measure(b.request, b.observations[0], rounded=True).meets


def test_definition_filter(bundle, o):
    r = o.secondary[0]
    other = change(r, report_id="other", window_days=21)
    assert resolve([r, other], bundle.request, o.delivery).status == "ambiguous"
    assert (
        resolve(
            [r, other], bundle.request, o.delivery, Definition(window_days=7)
        ).selected
        == r
    )
    assert (
        resolve(
            [r], bundle.request, o.delivery, Definition(population="other")
        ).selected
        is None
    )


def test_incompatible_aggregate(bundle, o):
    other = bundle.observations[1]
    other = refresh(
        other, bundle.request, secondary=(change(other.secondary[0], window_days=10),)
    )
    with pytest.raises(ValueError):
        aggregate(bundle.request, [o, other], disjoint=True)


def test_round_trip(bundle):
    assert EvidenceBundle.model_validate_json(bundle.stable()) == bundle
    p = allocate(bundle)
    assert AllocationPlan.model_validate_json(p.stable()).stable() == p.stable()


def test_secondary_partial():
    r = metric(
        "clicks",
        3,
        7,
        "percent",
        "incomplete day",
        "partial_window",
        ("archive",),
        "partial",
    )
    assert r.status == "partial_window" and r.value == F(300, 7)


def test_forged_plans(bundle):
    p = allocate(bundle)
    assert (
        verify.plan(
            bundle, spec(bundle, shared=(Cap(ref="unit", ceiling=1),)), p
        ).status
        == "FAIL"
    )
    assert (
        verify.plan(
            bundle, spec(bundle), change(p, best=change(p.best, refs=("invented",)))
        ).status
        == "FAIL"
    )
    assert (
        verify.plan(
            bundle, spec(bundle), change(p, best=change(p.best, value=55))
        ).status
        == "FAIL"
    )


def test_assigned_is_not_signed(bundle, o):
    earlier = change(o.outcomes[0], measurement_definition="Final reconciliation")
    other = change(
        earlier,
        report_id="alternative",
        measurement_definition="Assigned transactions",
        count=400,
    )
    assert resolve([earlier, other], bundle.request, o.delivery).selected == earlier
    from conftest import approval

    assert (
        resolve(
            [approval(o, reason="Unsigned draft")], bundle.request, o.delivery
        ).selected
        is None
    )


def test_rejected_forecast_not_zero(bundle, o):
    b = replace(bundle, o, outcomes=())
    rejected = [c for c in allocate(b).candidates if c.amounts[0]]
    assert rejected and all(
        not c.feasible and c.value is None and c.expected_outcomes is None
        for c in rejected
    )


def test_duplicate_minimum_rejected(bundle):
    with pytest.raises(ValueError, match="ambiguous keyed term"):
        allocate(bundle, minimum_spend=(("a", 3), ("a", 7)))


def test_tampered_future_selection(bundle, o):
    from datetime import timedelta

    r = change(o.outcomes[0], reported_on=bundle.request.as_of + timedelta(days=1))
    with pytest.raises(ValueError, match="unobservable"):
        measure(bundle.request, change(o, primary=change(o.primary, selected=r)))


def test_invalid_term_ref(bundle):
    with pytest.raises(ValueError, match="unknown term source"):
        allocate(bundle, shared=(Cap(ref="fabricated", ceiling=1),))


def test_explicit_fixed_total_price(bundle):
    from campaign.experiments import Enrollment, future
    from campaign.experiments import TestQuote as Quote
    from campaign.quotes import Slot, largest_feasible

    d = bundle.request.as_of
    from datetime import timedelta

    e = Enrollment(required=6, available=6, daily=6, cost=None)
    q = Quote(
        control=e,
        treatment=e,
        fee=1,
        start=d,
        lag_days=1,
        result_deadline=d + timedelta(days=2),
        published=d,
        effective=d,
        total_media=5,
    )
    s = Slot(label="general", ref="unit", quote=q)
    expensive = change(s, label="premium", quote=change(q, total_media=6))
    assert largest_feasible(bundle.request, (s, expensive), 4) == s
    assert future(bundle.request, q, 4).cost == 6
    assert not future(
        bundle.request, change(q, control=change(e, available=5)), 4
    ).feasible
    with pytest.raises(ValueError):
        change(q, control=change(e, cost=1))
