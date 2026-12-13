import shutil
from datetime import timedelta
from fractions import Fraction as F
from pathlib import Path

import pytest
from conftest import DAY, allocate, approval, change, replace, spec

from campaign import verify
from campaign.constraints import Booking, Cap, Forecast, Restriction
from campaign.evidence import Store
from campaign.experiments import Enrollment, comparisons, future
from campaign.experiments import TestQuote as Quote
from campaign.metrics import Economics, aggregate, measure
from campaign.temporal import resolve

TOMORROW = DAY + timedelta(days=1)
YESTERDAY = DAY - timedelta(days=1)


def test_future_outcome(bundle, o):
    r = change(o.outcomes[0], reported_on=TOMORROW, report_id="late", count=0)
    assert resolve([r, *o.outcomes], bundle.request, o.delivery) == o.primary
    assert (
        verify.sources(replace(bundle, o, outcomes=(r, *o.outcomes))).status == "FAIL"
    )


def test_future_limit(bundle, o):
    r = approval(o, reported_on=TOMORROW, max_spend_usd=0)
    assert resolve([r], bundle.request, o.delivery) == o.clearance


def test_later_effective(bundle, o):
    newer = approval(o, effective_on=TOMORROW, max_spend_usd=1, limit_id="future")
    a = approval(o, reason="Signed request to show a draft")
    b = replace(bundle, o, approvals=(a, newer))
    assert b.observations[0].clearance.selected == a and allocate(b).best.amounts == (
        8,
        2,
    )


def test_pending_audit(bundle, o):
    r = change(o.secondary[0], reported_on=YESTERDAY)
    now = change(
        r, reported_on=DAY, report_id="audit", settles_on=TOMORROW, numerator=None
    )
    b = replace(bundle, o, secondary=(r, now))
    assert b.observations[0].guardrail.status == "pending" and allocate(
        b
    ).best.amounts == (0, 10)


def test_dashboard(bundle, o):
    old = change(o.outcomes[0], reported_on=YESTERDAY)
    other = change(
        old,
        report_id="ops",
        reported_on=DAY,
        count=500,
        measurement_definition="Operational dashboard 14 days",
    )
    r = resolve([old, other], bundle.request, o.delivery)
    assert r.selected == old and r.rejected[0].reason == "operational definition"


def test_null_to_zero(bundle, o):
    assert allocate(
        replace(bundle, o, scope=change(o.scope, max_spend_usd=0))
    ).best.amounts == (0, 10)


def test_zero_to_null(bundle, o):
    zero = change(o.scope, max_spend_usd=0)
    b = replace(
        bundle, o, scope=change(zero, max_spend_usd=None), approvals=(approval(o),)
    )
    assert allocate(b).best.amounts == (8, 2)


@pytest.mark.parametrize("amount", [17, 4], ids=["increase", "reduce"])
def test_budget(bundle, amount):
    b = change(bundle, request=change(bundle.request, budget_usd=amount))
    assert allocate(b).best.amounts == (amount, 0)


def test_shared_cap(bundle):
    cap = Cap(ref="unit", ceiling=10)
    assert allocate(bundle, shared=(change(cap, ceiling=4),)).best.unallocated == 6


def test_local_capacity(bundle, o):
    b = replace(bundle, o, approvals=(approval(o, remaining_capacity=6),))
    assert allocate(b, capacities=(("a", 2),)).best.amounts == (3, 7)


def test_minimum_count(bundle):
    assert allocate(bundle, minimum_count=11).best.unallocated == 10


def test_reverse_limit(bundle):
    b = change(bundle, request=change(bundle.request, secondary_operator=">="))
    assert allocate(b).best.unallocated == 10


def test_equality(bundle, o):
    for op in ["<=", ">="]:
        assert measure(
            change(bundle.request, secondary_operator=op, secondary_limit_pct=5), o
        ).meets


@pytest.mark.parametrize(
    "field,value,state",
    [("numerator", None, "unavailable"), ("denominator", 0, "undefined")],
    ids=["missing_numerator", "zero_denominator"],
)
def test_invalid_rate(bundle, o, field, value, state):
    b = replace(bundle, o, secondary=(change(o.secondary[0], **{field: value}),))
    assert measure(b.request, b.observations[0]).secondary.status == state and allocate(
        b
    ).best.amounts == (0, 10)


def test_duplicate_membership(bundle, o):
    with pytest.raises(ValueError, match="membership"):
        comparisons(replace(bundle, o, experiments=o.experiments * 2))


def test_peer(bundle, o):
    b = replace(bundle, o, ad=change(o.ad, ad_source="peer"))
    assert allocate(b).best.amounts == (0, 10) and verify.sources(b).status == "FAIL"


def test_invalid_market(bundle, o):
    b = replace(bundle, o, scope=change(o.scope, region="outside"))
    assert allocate(
        b, restrictions=(Restriction(field="region", allowed=("Bay",), ref="unit"),)
    ).best.amounts == (0, 10)


def test_overlap(bundle):
    def buy(key, n):
        return Booking(
            name=key,
            ref="unit",
            lines=(Forecast(delivery=key, spend=4, units=n, base=10, events=1),),
        )

    opts = (buy("a", 3), buy("b", 2))
    assert allocate(bundle, quotes=opts).best.value == 5
    assert allocate(bundle, quotes=opts, exclusive=(("a", "b"),)).best.value == 3


def test_contribution(bundle):
    rules = (
        ("a", Economics(per_unit=2, ref="unit")),
        ("b", Economics(per_unit=3, ref="unit")),
    )
    assert allocate(bundle, "net", economics=rules).best.amounts == (10, 0)
    assert allocate(
        bundle, "net", economics=(("a", change(rules[0][1], per_unit=1)), rules[1])
    ).best.amounts == (0, 10)


def quote():
    a = Enrollment(cost=2, required=7, available=7, daily=3)
    return Quote(
        control=a,
        treatment=change(a, daily=5),
        fee=1,
        start=DAY,
        lag_days=2,
        result_deadline=DAY + timedelta(days=5),
        published=DAY,
        effective=DAY,
    )


def test_fee(bundle):
    t = quote()
    result = future(bundle.request, t, 5)
    assert result.feasible and result.cost == 5 and result.balance == 5
    assert not future(bundle.request, change(t, fee=2), 5).affordable
    assert (
        verify.experiment(bundle.request, t, 5, change(result, cost=4)).status == "FAIL"
    )


def test_deadline(bundle):
    t = change(quote(), result_deadline=DAY + timedelta(days=4))
    r = future(bundle.request, t, 0)
    assert not r.on_time and r.reporting == DAY + timedelta(days=5)


def test_population(bundle, o):
    b = replace(bundle, o, scope=change(o.scope, audience="different"))
    assert comparisons(b)[0].interpretation == "confounded assignment"


def test_source_removed(bundle, o):
    bad = change(bundle, observations=(change(o, outcomes=()), bundle.observations[1]))
    assert verify.sources(bad).status == "FAIL"


def test_stale_cache(tmp_path):
    root = Path(__file__).resolve().parents[2] / "dataset"
    for f in [*root.glob("*.sqlite"), root / "marketing_requests.csv"]:
        shutil.copyfile(f, tmp_path / f.name)
    shutil.copytree(root / "campaign_briefs", tmp_path / "campaign_briefs")
    with Store(tmp_path) as db:
        k = next(iter(db.requests))
        assert db.bundle(k) is db.bundle(k)
        with (tmp_path / "marketing_requests.csv").open("ab") as stream:
            stream.write(b"\n")
        with pytest.raises(RuntimeError, match="reopen"):
            db.bundle(k)


def test_cent_conflict(bundle):
    p = allocate(bundle)
    assert (
        verify.plan(
            bundle, spec(bundle), change(p, best=change(p.best, unallocated=F(1, 100)))
        ).status
        == "FAIL"
    )


def test_none_feasible(bundle):
    assert allocate(bundle, creative_required=True).best.unallocated == 10


def test_conflicting_revisions(bundle, o):
    r = resolve(
        [approval(o), approval(o, limit_id="clash", max_spend_usd=5)],
        bundle.request,
        o.delivery,
    )
    assert r.status == "ambiguous" and r.selected is None and len(r.rejected) == 2


def test_unsupported_pooling(bundle):
    with pytest.raises(ValueError, match="pooling"):
        aggregate(bundle.request, bundle.observations)
