"""One synthetic exercise per Phase 2 tag with no worked coverage."""

from datetime import timedelta
from decimal import Decimal
from fractions import Fraction as F

import pytest
from conftest import DAY, allocate, approval, change, replace

from campaign import verify
from campaign.constraints import Cap, Restriction, compile_problem, interpret
from campaign.creative import check_observation
from campaign.domain import CreativeObservation, Segment
from campaign.experiments import (
    Enrollment,
    FixedCohort,
    comparisons,
    future,
)
from campaign.experiments import TestQuote as Quote
from campaign.metrics import Economics, measure
from campaign.optimize import solve
from campaign.temporal import Definition, resolve


def test_cta_variation(bundle):
    t = comparisons(bundle)[0]
    assert (
        t.variation == ("CTA",)
        and t.interpretation == "potentially isolated intervention"
    )


def test_benchmark_extract(bundle, o):
    funnel = change(o.outcomes[0], stage="funnel", count=1000)
    b = replace(bundle, o, outcomes=(funnel,))
    assert (
        b.observations[0].outcomes[0].count == 1000 and allocate(b).best.amounts[0] == 0
    )


def test_credits_embedded():
    e = Economics(per_unit=8, already_net=True, incentive=2, ref="ledger")
    assert e.gross(3) == 24 and e.net(3, 5) == 19


def claim(o, **kw):
    return CreativeObservation(
        ad_id=o.ad.ad_id,
        delivery_id=o.key,
        source=o.ad.assets[0] if o.ad.assets else o.ad.ad_id,
        detail="heading",
        **kw,
    )


def test_crop_review(o):
    r = claim(o, crop=(0, 0, 1, 0.75))
    assert check_observation(o, r, authorized_crop=(0, 0, 1, 0.5)).status == "FAIL"
    assert check_observation(o, r, authorized_crop=r.crop).status == "REVIEW"


def test_dated_limit_revision(bundle, o):
    old = approval(
        o, effective_on=DAY - timedelta(days=1), max_spend_usd=1, limit_id="old"
    )
    new = approval(o)
    assert resolve([old, new], bundle.request, o.delivery).selected == new


def test_delayed_primary(bundle, o):
    p = change(o.outcomes[0], settles_on=DAY + timedelta(days=1))
    b = replace(bundle, o, outcomes=(p,))
    assert measure(b.request, b.observations[0]).primary.value is None


def slot():
    e = Enrollment(cost=3, required=4, available=4, daily=2)
    return Quote(
        control=e,
        treatment=e,
        fee=0,
        start=DAY,
        lag_days=1,
        result_deadline=DAY + timedelta(days=3),
        published=DAY,
        effective=DAY,
    )


def test_exclusive_test_slots(bundle):
    t = slot()
    fast = change(t, lag_days=0, fee=2)
    assert [future(bundle.request, z, 4).feasible for z in (fast, t)] == [False, True]


def test_fixed_cohort_bounds():
    assert FixedCohort(denominator=80, observed=1, unresolved=2).bounds(3) == (
        F(5, 4),
        F(15, 4),
        1,
    )
    with pytest.raises(ValueError):
        FixedCohort(denominator=10, observed=7, unresolved=4)


def test_forecast(bundle, o):
    b = replace(bundle, o, approvals=(approval(o, max_spend_usd="5.50"),))
    x = allocate(b, fixed=True).best
    assert (
        x.expected_outcomes == 5
        and x.basis == "projected"
        and measure(bundle.request, o).confirmed_count.value == 10
    )


def test_gallery_review(o):
    item = change(o, ad=change(o.ad, media_path="first.jpg\nsecond.jpg"))
    assert check_observation(item, claim(item, gallery_position=2)).status == "FAIL"


def test_indivisible(bundle, o):
    b = replace(bundle, o, approvals=(approval(o, max_spend_usd=11),))
    assert allocate(b, fixed=True).best.unallocated == 10


def test_language_check(bundle):
    r = Restriction(field="language", allowed=("fr",), ref="unit")
    assert allocate(bundle, restrictions=(r,)).best.unallocated == 10


def test_missing_secondary_archive(bundle, o):
    b = replace(bundle, o, secondary=())
    assert b.observations[0].scope.eligible and allocate(b).best.amounts == (0, 10)


def test_multi_delivery_arm(bundle, o):
    m = change(o.experiments[0], assignment_method="Roster passed deduplication")
    a = change(o, experiments=(m,))
    other = bundle.observations[1]
    extra = change(
        other,
        delivery=change(other.delivery, delivery_id="c"),
        experiments=(change(m, delivery_id="c"),),
        ad=o.ad,
        scope=o.scope,
    )
    extra = change(
        extra,
        delivery=change(extra.delivery, ad_id=o.ad.ad_id, scope_id=o.scope.scope_id),
        outcomes=(
            change(o.outcomes[0], report_id="resultc", delivery_id="c", count=3),
        ),
        secondary=(
            change(
                o.secondary[0],
                report_id="ratec",
                delivery_id="c",
                numerator=2,
                denominator=5,
            ),
        ),
    )
    from conftest import refresh

    b = change(bundle, observations=(a, other, refresh(extra, bundle.request)))
    arm = comparisons(b)[0].arms[0]
    assert arm.metrics.primary.value == F(20, 13) and arm.metrics.secondary.value == 12


def test_new_creative_brief(bundle, o):
    b = change(
        bundle,
        request=change(
            bundle.request, question="Propose a new creative for this audience."
        ),
    )
    s = interpret(b)
    assert verify.plan(b, s, solve(compile_problem(b, s))).status == "REVIEW"


def test_one_time_fee(bundle):
    assert future(bundle.request, change(slot(), fee=2), 0).cost == 8


def test_overlapping_menu(bundle):
    p = allocate(
        bundle, shared=(Cap(ref="unit", ceiling=7, usage=(("a", 2), ("b", 1))),)
    )
    assert 2 * p.best.amounts[0] + p.best.amounts[1] == 7 and p.best.value == F(7, 2)


def test_pending_primary_now(bundle, o):
    p = change(o.outcomes[0], settles_on=DAY + timedelta(days=3), count=None)
    b = replace(bundle, o, outcomes=(p,))
    assert (
        b.observations[0].primary.status == "pending"
        and not allocate(b).best.amounts[0]
    )


def test_per_unit_incentive():
    assert Economics(ref="s", per_unit="4.30", incentive="0.55").net(3, 10) == F(5, 4)


def test_served_window(o):
    r = Segment(
        segment_report_id="scene",
        delivery_id=o.key,
        segment_start_ms=1000,
        segment_end_ms=3000,
        playbacks_at_start=30,
        playbacks_at_end=10,
        cta_clicks=2,
        reported_on=DAY,
    )
    video = change(o, segments=(r,), ad=change(o.ad, media_path="clip.mp4"))
    assert check_observation(video, claim(video, interval=(0, 2000))).status == "FAIL"
    assert (
        check_observation(video, claim(video, interval=(1000, 3000))).status == "REVIEW"
    )


def test_settled_zero(bundle, o):
    b = replace(bundle, o, outcomes=(change(o.outcomes[0], count=0),))
    m = measure(b.request, b.observations[0])
    assert (
        m.primary.status == "undefined"
        and m.confirmed_count.value == 0
        and m.confirmed_count.status == "confirmed"
    )


def test_shared_ceiling(bundle):
    assert allocate(
        bundle, shared=(Cap(ref="unit", ads=("cupa", "cupb"), ceiling=Decimal("3.25")),)
    ).best.unallocated == F(27, 4)


def test_silent_presentation(o):
    assert (
        check_observation(o, claim(o, audio_verified=True), silent=True).status
        == "FAIL"
    )


def test_test_result_date(bundle):
    t = slot()
    r = future(bundle.request, t, 0)
    assert (
        r.reporting == t.result_deadline
        and r.on_time
        and r.reporting > bundle.request.decision_deadline
    )


def test_threshold_volume(bundle):
    b = change(
        bundle,
        request=change(
            bundle.request,
            question="Require at least 10 confirmed outcomes before funding.",
        ),
    )
    p = compile_problem(b, interpret(b))
    assert not p.options[0].blocked and "qualifying support" in p.options[1].blocked


def test_unspecified_scope_ceiling(bundle, o):
    b = replace(bundle, o, approvals=(approval(o, max_spend_usd=3),))
    assert allocate(b).best.amounts == (3, 7)


def test_visible_primary_revision(bundle, o):
    old = change(
        o.outcomes[0], count=99, measurement_definition="Preliminary", report_id="pre"
    )
    final = change(
        old,
        count=4,
        measurement_definition="Final attributed outcome",
        report_id="correct",
    )
    r = resolve([final, old], bundle.request, o.delivery, Definition())
    assert r.selected.count == 4 and r.rejected[0].source_id == "pre"
