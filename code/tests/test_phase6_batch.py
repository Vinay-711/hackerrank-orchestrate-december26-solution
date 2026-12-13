"""Network-disabled fixture exercise of the real executor and ledger."""

import csv
import json
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest
from test_ai import finding, term
from test_ai_actual_pipeline import SyntheticModel

from campaign import batch
from campaign.ai.claims import (
    allocation_prose,
    check_advice,
    check_requested_reporting,
    check_visual,
    process_advice,
)
from campaign.ai.contracts import (
    Advice,
    Claim,
    DecisionAssessment,
    Inspection,
    Proposal,
    ScopedInterpretation,
    SemanticDelta,
    Visual,
)
from campaign.ai.output import assemble
from campaign.ai.tools import Evidence, Invalid
from campaign.constraints import compile_problem, interpret
from campaign.evidence import Store
from campaign.ledger import Stop
from campaign.optimize import solve

SCHEMAS = {
    "ScopedInterpretation": ("interpret", ScopedInterpretation),
    "DecisionAssessment": ("assess0", DecisionAssessment),
    "Advice": ("recommend", Advice),
}


class Transport:
    def __init__(self, models, *, bad=None, disconnect=False):
        self.models, self.bad, self.disconnect = models, bad, disconnect
        self.calls = []
        self.responses = SimpleNamespace(create=self.create)

    def create(self, *, timeout, **request):
        stage, schema = SCHEMAS[request["text"]["format"]["name"]]
        data = json.loads(request["input"][0]["content"][0]["text"])
        if stage == "interpret":
            key = next(k for k in self.models if k in data["sources"])
        elif stage == "assess0":
            key = next(row[0] for row in data["evidence"] if row[1] == "request")
        else:
            key = data["request"]["case_id"]
        self.calls.append((key, stage))
        assert request["model"] == "gpt-6.2-sol"
        if self.disconnect:
            raise ConnectionError("fixture disconnect")
        if stage == "assess0":
            answer = schema(findings=[], requests=[], gaps=[])
        else:
            answer = self.models[key].ask(key, stage, None, "", data, schema, ())
        if stage == "recommend" and key == self.bad:
            answer = answer.model_copy(update={"funded": ["not-the-solver-choice"]})
        return SimpleNamespace(
            status="completed",
            output=[],
            output_text=answer.stable(),
            usage=SimpleNamespace(input_tokens=250, output_tokens=120),
        )


def test_independent_checkpoints_failure_retry_and_cached_resume(tmp_path):
    batch.Provider(batch.Ledger(tmp_path / "usage.sqlite", batch.POLICY))
    with Store(sample=True) as store:
        keys = ("case_35", "case_13")
        cases = [batch.describe_case(store, key, True) for key in keys]
        models = {key: SyntheticModel(store.bundle(key)) for key in keys}
        transport = Transport(models, bad="case_35")
        directory = tmp_path / "run"

        def execute(client, retry=False):
            return batch.execute(
                tmp_path,
                directory,
                cases,
                {True: store},
                prefix="phase6-fixture.",
                authorized=Fraction(1),
                client=client,
                retry=retry,
            )

        result = execute(transport)
        assert result["outcomes"] == {"REVIEW_REQUIRED": 1, "VERIFIED_ABSTENTION": 1}
        summary = json.loads((directory / "usage.json").read_text())
        assert summary["first_pass_production_acceptance"] == 1
        assert summary["complete_live_predictions"] == 1
        assert summary["manual_review_pending"] == ["case_35"]
        assert summary["offline_recovery_in_live_totals"] == 0
        assert not (directory / "output.csv").exists()
        with (directory / "verified_rows.csv").open(newline="") as f:
            assert [r["case_id"] for r in csv.DictReader(f)] == ["case_13"]
        failed = json.loads((directory / "case_35.r0.json").read_text())
        assert failed["decision"]["reasons"] == ["contradictory funded choices"]

        transport.calls.clear()
        execute(transport)
        assert not transport.calls

        # Simulate journal loss after a successful provider response, with the ledger retained.
        (directory / "case_13.r0.json").unlink()
        execute(transport)
        assert not transport.calls

        transport.bad = None
        result = execute(transport, retry=True)
        assert result["outcomes"] == {
            "VERIFIED_POSITIVE_ALLOCATION": 1,
            "VERIFIED_ABSTENTION": 1,
        }
        assert transport.calls == [("case_35", "recommend")]
        summary = json.loads((directory / "usage.json").read_text())
        assert summary["manual_engineering_interventions"] == ["case_35"]
        with (directory / "output.csv").open(newline="") as f:
            assert [r["case_id"] for r in csv.DictReader(f)] == list(keys)
        assert json.loads((directory / "case_35.r0.json").read_text()) == failed
        from audit.samples import evaluate_batch

        evaluations = evaluate_batch(directory)["independent_checks"]
        assert all(x["worked_reference"]["allocation"] for x in evaluations.values())
        assert all(x["numeric_verification"] == "PASS" for x in evaluations.values())

        transport.calls.clear()
        execute(transport, retry=True)
        assert not transport.calls


def test_uncertain_call_stops_batch_and_never_serializes_failed_row(tmp_path):
    batch.Provider(batch.Ledger(tmp_path / "usage.sqlite", batch.POLICY))
    with Store(sample=True) as store:
        keys = ("case_35", "case_13")
        cases = [batch.describe_case(store, key, True) for key in keys]
        models = {key: SyntheticModel(store.bundle(key)) for key in keys}
        client = Transport(models, disconnect=True)

        def run():
            return batch.execute(
                tmp_path,
                tmp_path / "run",
                cases,
                {True: store},
                prefix="phase6-fixture.",
                authorized=Fraction(1),
                client=client,
            )

        assert run()["systemic_stop"] == "connection"
        assert client.calls == [("case_35", "interpret")]
        summary = json.loads((tmp_path / "run" / "usage.json").read_text())
        assert summary["provider_errors"] == {"connection": 1}
        assert summary["cases"][1]["status"] == "NOT_ATTEMPTED"
        assert not (tmp_path / "run" / "output.csv").exists()
        with pytest.raises(Stop):
            run()
        assert client.calls == [("case_35", "interpret")]


@pytest.mark.parametrize(
    "key,deliveries,frames",
    [
        ("case_71", {"delivery_1978", "delivery_1979"}, 6),
        ("case_639", {"delivery_2472", "delivery_2473", "delivery_2475"}, 3),
    ],
)
def test_group_b_sends_all_required_views_and_rejects_identity_drift(
    key, deliveries, frames
):
    from campaign.ai.media import View

    with Store() as store:
        case = replace(batch.describe_case(store, key, False), structured=True)
        proof = batch.visual_preflight(case, store)
    views = [View.model_validate(v) for v in proof["views"]]
    assert {v.delivery for v in views} == deliveries
    assert len(views) == frames
    assert proof["input_bound"] <= batch.stage_limits(case, "vision0")[0]
    assert all(v.position == 1 and v.crop is None for v in views)
    for view in views:
        if view.window:
            lo, hi = view.window
            assert lo * 1000 <= view.timestamp_us < hi * 1000
    observed = Inspection(
        observations=[
            Visual(
                frame=v.rendered,
                media_id=v.media_id,
                ad=v.ad,
                delivery=v.delivery,
                placement=v.placement,
                gallery_position=v.position,
                crop=None,
                window_ms=list(v.window) if v.window else None,
                timestamp_us=v.timestamp_us,
                region="image",
                feature="Synthetic observation for identity testing.",
                visible_copy=None,
                offer=None,
                cta=None,
                language=None,
                limitations=[],
            )
            for v in views
        ]
    )
    check_visual(observed, views)
    observed.observations[0].placement = "other-scope"
    with pytest.raises(Invalid, match="visual identity"):
        check_visual(observed, views)


def test_budget_prefix_preserves_case_order_when_a_later_case_is_cheaper():
    cases = (
        batch.Case("first", False, "test", False, "hash", structured=True),
        batch.Case("visual", False, "test", True, "hash", structured=True),
        batch.Case("last", False, "test", False, "hash", structured=True),
    )
    available = batch.estimate_cases((cases[0], cases[2]))["maximum"]
    assert batch.budget_prefix(cases, available) == ["first"]
    assert batch.budget_prefix(cases, batch.estimate_cases(cases)["maximum"]) == [
        "first",
        "visual",
        "last",
    ]


def test_compact_semantics_retain_shared_cap_and_future_test_without_echo():
    from campaign.ai.obligations import checklist, output_limit

    class DeltaTransport:
        def ask(self, stream, stage, cfg, prompt, payload, schema, images):
            if stage != "interpret":
                raise Stop("validated semantic delta")
            assert schema is SemanticDelta
            assert "header" not in schema.model_json_schema()["properties"]
            assert {"current_funding", "single_edit"} <= set(payload["obligations"])
            assert payload["request"]["budget_usd"] == "125"
            return schema(terms=[], required=[], requests=[], gaps=[])

    with Store() as store:
        b = store.bundle("case_82")
        case = replace(
            batch.describe_case(store, b.request.case_id, False),
            structured=True,
            semantic_policy=True,
            semantic_output=output_limit(b, checklist(b)),
            interpretation_bound=0,
        )
        r = batch.plan_case(
            case, store, batch.Boundary(DeltaTransport(), case, "test."), {}
        )
        (cap,) = interpret(b).constraints.shared
        assert (cap.ceiling, set(cap.ads)) == (110, {"ad_135", "ad_136"})
    assert r.reasons == ["validated semantic delta"]
    check = next(t for t in r.trace if t.get("stage") == "request_obligations")
    assert {"shared", "experiment"} <= set(check["restored"])


def test_authority_gap_stays_provenance_instead_of_approval():
    from campaign.ai.semantic import canonical

    with Store() as store:
        b = store.bundle("case_43")
        o = next(
            o for o in b.observations if o.scope.eligible and not o.clearance.selected
        )
        parsed = ScopedInterpretation(
            header=canonical(b.request),
            terms=[
                term(
                    field="approval",
                    source="verified_coverage",
                    excerpt="unavailable",
                    scope=[o.key],
                    disposition="unresolved",
                    unit=None,
                    operator=None,
                    value="Delivery-line approval unavailable",
                )
            ],
            required=["approval"],
            requests=[],
            missing=[],
        )
        case = replace(
            batch.describe_case(store, b.request.case_id, False),
            semantic_policy=True,
            archived_interpretation=batch.fingerprint(parsed.stable()),
        )

        class NoNext:
            def ask(self, stream, stage, *args):
                assert stage != "interpret"
                raise Stop("first absent stage")

        result = batch.plan_case(
            case, store, batch.Boundary(NoNext(), case, "test.", cached=parsed), {}
        )
        trace = next(t for t in result.trace if t.get("stage") == "request_obligations")
        assert trace["authority_gaps"] == [
            {
                "delivery": o.key,
                "scope": o.scope.scope_id,
                "status": "unavailable",
                "approval_source": None,
                "as_of": str(b.request.as_of),
            }
        ]
        assert result.reasons == ["first absent stage"]
        forged = parsed.model_copy(
            update={
                "terms": [
                    parsed.terms[0].model_copy(update={"disposition": "permitted"})
                ]
            }
        )
        rejected = batch.plan_case(
            replace(case, archived_interpretation=batch.fingerprint(forged.stable())),
            store,
            batch.Boundary(
                NoNext(),
                replace(
                    case, archived_interpretation=batch.fingerprint(forged.stable())
                ),
                "test.",
                cached=forged,
            ),
            {},
        )
        assert rejected.reasons == ["term 1: invalid source reference"]


@pytest.mark.parametrize(
    "reason,should_retry", [("max_output_tokens", True), ("content_filter", False)]
)
def test_only_settled_output_truncation_reaches_reserved_retry(reason, should_retry):
    from campaign.ai.provider import ProviderFailure

    class Transport:
        def __init__(self):
            self.events = []

        def ask(self, stream, stage, cfg, instruction, payload, schema, images):
            if stage == "interpret_retry":
                assert cfg.max_output == batch.POLICY.max_output
                return "complete"
            self.events.append(
                {
                    "stream": stream + ".interpret",
                    "incomplete_reason": reason,
                    "cost": "0.01",
                }
            )
            raise ProviderFailure("incomplete")

    case = batch.Case(
        "case_test",
        False,
        "test",
        False,
        "hash",
        semantic_output=1900,
        retry_output=True,
    )
    boundary = batch.Boundary(Transport(), case, "test.")
    args = (case.key, "interpret", batch.ROUTE, "prompt", {}, SemanticDelta)
    if should_retry:
        assert boundary.ask(*args) == "complete"
        assert boundary.stages == {"interpret", "interpret_retry"}
    else:
        with pytest.raises(ProviderFailure, match="incomplete"):
            boundary.ask(*args)
        assert boundary.stages == {"interpret"}
    planned = batch.estimate_cases([case])
    assert (
        planned["maximum"]
        > batch.estimate_cases([replace(case, retry_output=False)])["maximum"]
    )
    assert (
        planned["expected"]
        == batch.estimate_cases([replace(case, retry_output=False)])["expected"]
    )


def test_latest_audit_and_locked_full_image_keep_distinct_obligations():
    from campaign.ai.obligations import audit_fallback_verified, checklist, known_fields

    with Store() as store:
        b = store.bundle("case_189")
        assert audit_fallback_verified(b)
        pending = next(
            o
            for o in b.observations
            if o.scope.eligible and o.guardrail.status == "pending"
        )
        older = next(
            r
            for r in pending.secondary
            if r.reported_on < pending.guardrail.selected.reported_on
        )
        altered = pending.model_copy(
            update={
                "guardrail": pending.guardrail.model_copy(update={"selected": older})
            }
        )
        assert not audit_fallback_verified(
            b.model_copy(
                update={
                    "observations": tuple(
                        altered if o.key == pending.key else o for o in b.observations
                    )
                }
            )
        )
        b = store.bundle("case_639")
        tasks = checklist(b)
        assert {
            "completed_arms",
            "what_changed",
            "production_restriction",
        } <= tasks.keys()
        assert {"comparison", "creative"} <= known_fields(b, tasks)
        assert "experiment" not in known_fields(b, tasks)


def test_compatible_archived_recommendation_rejects_changed_arithmetic():
    answer = SemanticDelta(terms=[], required=[], requests=[], gaps=[])
    original = {"math": {"amount": 120}, "uncertain": ["verified audit wording"]}
    case = batch.Case("case_test", False, "test", False, "hash", semantic_policy=True)
    boundary = batch.Boundary(
        None,
        case,
        "test.",
        carry={"recommend": (answer, batch.fingerprint(original), original)},
    )
    current = {"math": {"amount": 120}, "uncertain": [], "client_obligations": {}}
    assert (
        boundary.ask(case.key, "recommend", batch.ROUTE, "", current, SemanticDelta)
        == answer
    )
    for changed in (
        {**current, "math": {"amount": 121}},
        {**current, "uncertain": ["open material constraint"]},
    ):
        with pytest.raises(Stop, match="archived stage no longer matches"):
            boundary.ask(case.key, "recommend", batch.ROUTE, "", changed, SemanticDelta)


def test_contextual_allocation_language_and_unknown_optional_citation():
    with Store(sample=True) as store:
        b = store.bundle("case_35")
        e = Evidence(b)
        e.required()
        closed, open_route = sorted(
            b.observations, key=lambda o: o.clearance.selected.max_spend_usd
        )
        allowed = [
            Claim(
                text='The "Book Now" route has signed clearance.',
                sources=[open_route.ad.ad_id],
            ),
            Claim(
                text="The solver allocates to the cited variant.",
                sources=[open_route.key],
            ),
            Claim(
                text="Reopen when appointments resume. The signed limit bars spending.",
                sources=[closed.clearance.selected.limit_id],
            ),
            Claim(
                text="Observed spend supports the historical cost.",
                sources=[open_route.key],
            ),
        ]
        for claim in allowed:
            allocation_prose(e, claim, {open_route.key})
        for text in (
            "Book now on the cheaper route.",
            "Commit the balance on the cheaper route.",
            "The team should spend the remainder on the Book Now route.",
        ):
            with pytest.raises(Invalid, match="allocation belongs to solver"):
                allocation_prose(
                    e, Claim(text=text, sources=[open_route.ad.ad_id]), {open_route.key}
                )
        with pytest.raises(Invalid, match="allocation belongs to solver"):
            allocation_prose(
                e,
                allowed[1].model_copy(update={"sources": [closed.key]}),
                {open_route.key},
            )
        advice = SyntheticModel(b).ask(
            b.request.case_id,
            "recommend",
            None,
            "",
            {"citation_ids": list(e.facts), "math": {"funded": [open_route.key]}},
            Advice,
            (),
        )
        advice.rationale = Claim(text=advice.rationale.text, sources=["fabricated"])
        with pytest.raises(Invalid, match="unretrieved citation"):
            process_advice(e, advice, [])


def test_optional_benchmark_may_be_omitted_and_mandatory_comparison_still_fails():
    with Store(sample=True) as store:
        b = store.bundle("case_35")
        e = Evidence(b)
        e.required()
        a, other = b.observations
        reports = [
            r.selected.report_id for o in (a, other) for r in (o.primary, o.guardrail)
        ]
        comparison = finding().model_copy(
            update={
                "comparison_id": "unarchived_pair",
                "control": a.key,
                "intervention": other.key,
                "pooling": "separate",
                "comparable": None,
                "attribution": "descriptive",
                "sources": reports,
                "assignment": "Assignment is unknown.",
            }
        )
        raw = SyntheticModel(b).ask(
            b.request.case_id,
            "recommend",
            None,
            "",
            {"citation_ids": list(e.facts), "math": {"funded": [other.key]}},
            Advice,
            (),
        )
        raw.comparisons = [comparison]
        clean, exclusions = process_advice(e, raw, [])
        assert raw.comparisons == [comparison] and not clean.comparisons
        assert exclusions[0]["id"] == "unarchived_pair"
        plan = solve(compile_problem(b, interpret(b)))
        check_advice(e, clean, plan, [])
        with pytest.raises(Invalid, match="comparison not in archived"):
            check_advice(
                e, process_advice(e, raw, ["comparison"])[0], plan, ["comparison"]
            )
        unsafe = comparison.model_copy(update={"sources": ["invented"]})
        with pytest.raises(Invalid, match="unretrieved citation"):
            process_advice(e, raw.model_copy(update={"comparisons": [unsafe]}), [])


def test_experiment_price_does_not_reduce_rollout_balance():
    with Store(sample=True) as store:
        b = store.bundle("case_636")
        q = b.request
        e = Evidence(b)
        e.required()
        spec = interpret(b)
        plan = solve(compile_problem(b, spec))
        funded = [
            o.name
            for o, amount in zip(plan.problem.options, plan.best.amounts)
            if amount
        ]
        raw = SyntheticModel(b).ask(
            q.case_id,
            "recommend",
            None,
            "",
            {"citation_ids": list(e.facts), "math": {"funded": funded}},
            Advice,
            (),
        )
        raw.proposed = Proposal(
            control="current copy",
            treatment="revised copy",
            change="instruction clarity",
            fixed=["offer", "audience", "placement"],
            primary=q.objective,
            guardrail=q.secondary_metric,
            switch="Switch if both metrics meet the decision rule.",
            sources=[q.case_id],
        )
        check_advice(e, raw, plan, ["experiment"])
        row = assemble(e, spec, plan, raw)
        (proposed,) = json.loads(row["comparisons_json"])
        assert proposed["estimated_cost_usd"] > 0
        assert (
            Fraction(str(proposed["available_for_test_usd"])) == plan.best.unallocated
        )
        assert Fraction(row["unallocated_budget_usd"]) == plan.best.unallocated


def test_pending_candidate_and_region_checks_are_independent():
    with Store(sample=True) as store:
        b = store.bundle("case_13")
        e = Evidence(b)
        e.required()
        q = b.request
        active = [o for o in b.observations if o.scope.eligible]
        future = next(
            o
            for o in active
            if o.guardrail.status == "pending"
            and o.guardrail.selected.settles_on <= q.decision_deadline
        )
        late = next(
            o
            for o in active
            if o.guardrail.status == "pending"
            and o.guardrail.selected.settles_on > q.decision_deadline
        )
        reporting = term(
            field="reporting",
            source=q.case_id,
            scope=[],
            excerpt=q.question.split(". ")[1] + ".",
        )
        revisit = term(
            field="approval",
            source=q.case_id,
            scope=[],
            excerpt=q.question.split(". ")[2] + ".",
        )
        raw = SyntheticModel(b).ask(
            q.case_id,
            "recommend",
            None,
            "",
            {"citation_ids": list(e.facts), "math": {"funded": []}},
            Advice,
            (),
        )
        with pytest.raises(Invalid, match="region-specific"):
            check_requested_reporting(e, raw, [reporting])
        raw.rationale = Claim(
            text=f"{future.scope.region} outcomes need assessment.",
            sources=[future.guardrail.selected.report_id],
        )
        raw.alternatives = Claim(
            text=f"{late.scope.region} outcomes are pending.",
            sources=[late.guardrail.selected.report_id],
        )
        raw.change_condition = Claim(
            text="Revisit only after clearance.",
            sources=[late.guardrail.selected.report_id],
        )
        with pytest.raises(Invalid, match="on-time pending"):
            check_requested_reporting(e, raw, [reporting, revisit])
        raw.change_condition = Claim(
            text="Revisit only after clearance.",
            sources=[future.guardrail.selected.report_id],
        )
        check_requested_reporting(e, raw, [reporting, revisit])


def test_exact_field_locator_and_signed_clause_binding():
    from test_ai import term

    from campaign.ai.semantic import normalize_term, validate_term

    with Store() as store:
        b = store.bundle("case_36")
        e = Evidence(b)
        q = b.request
        row = next(o for o in b.observations if o.ad.ad_id == "ad_09")
        display = term(
            field="financial",
            source=q.case_id + "@budget_usd",
            excerpt=str(q.budget_usd),
            value=str(q.budget_usd),
            unit="USD",
            operator=None,
            scope=[],
            disposition="conditional",
        )
        validate_term(e, display)
        for invalid in (
            {"excerpt": "900"},
            {"value": "900"},
            {"source": "foreign@budget_usd"},
            {"operator": ">="},
        ):
            with pytest.raises(Invalid):
                validate_term(e, display.model_copy(update=invalid))

        signed = term(
            field="contribution",
            source=q.case_id,
            excerpt="$22 per qualifying unit for ad_09",
            value="22",
            unit="USD per qualifying unit",
            operator="=",
            scope=[row.key],
            effective_on="2026-12-15",
            disposition="conditional",
        )
        validate_term(e, signed)
        assert normalize_term(e, signed).unit == "USD"
        for invalid in (
            {"scope": ["ad_11"]},
            {"effective_on": "2026-12-14"},
            {"value": "25"},
            {"scope": [row.key, "ad_11"]},
        ):
            with pytest.raises(Invalid):
                validate_term(e, signed.model_copy(update=invalid))


def test_grounded_minimum_scope_and_deadline_forms_preserve_their_roles():
    from campaign.ai.semantic import normalize_term, validate_term

    with Store() as store:
        b = store.bundle("case_43")
        e = Evidence(b)
        minimum = term(
            field="minimum_count",
            source=b.request.case_id,
            excerpt="Require at least 9 confirmed outcomes before funding an unproven option.",
            value="9",
            unit="confirmed outcomes",
            operator=">=",
        )
        validate_term(e, minimum)
        assert normalize_term(e, minimum).unit == "count"
        with pytest.raises(Invalid):
            validate_term(e, minimum.model_copy(update={"value": "8"}))

        b = store.bundle("case_62")
        e = Evidence(b)
        delivery = b.observations[0]
        eligibility = term(
            field="audience",
            source=delivery.scope.scope_id + "@eligible",
            excerpt="true",
            value="true",
            unit=None,
            scope=[delivery.key],
        )
        validate_term(e, eligibility)
        normalized = normalize_term(e, eligibility)
        assert normalized.field == "rollout" and normalized.scope == [
            delivery.scope.scope_id
        ]
        other = next(
            o for o in b.observations if o.scope.scope_id != delivery.scope.scope_id
        )
        with pytest.raises(Invalid):
            validate_term(e, eligibility.model_copy(update={"scope": [other.key]}))

        date = str(b.request.decision_deadline)
        deadline = term(
            field="expiry",
            source=b.request.case_id + "@decision_deadline",
            excerpt=date,
            value=date,
            operator=None,
            unit=None,
            disposition="conditional",
        )
        validate_term(e, deadline)
        with pytest.raises(Invalid):
            validate_term(
                e, deadline.model_copy(update={"value": str(b.request.as_of)})
            )


def test_unspecified_scope_cap_is_metadata_and_unknown_id_is_not_numeric_evidence():
    from test_ai import term

    from campaign.ai.claims import prose
    from campaign.ai.semantic import validate_term

    with Store() as store:
        b = store.bundle("case_38")
        e = Evidence(b)
        s = next(x for x in b.scopes if x.eligible)
        t = term(
            field="capacity",
            source=s.scope_id,
            excerpt="@max_spend_usd",
            value="null",
            unit="USD",
            operator=None,
            scope=[s.scope_id],
            disposition="unspecified",
        )
        assert s.max_spend_usd is None
        validate_term(e, t)
        with pytest.raises(Invalid):
            validate_term(e, t.model_copy(update={"value": "0"}))
    prose("Reconsider delivery_203 if eligible.", identifiers=["delivery_203"])
    for bad in (
        "Reconsider delivery_209 if eligible.",
        "Reconsider delivery_203 for $69.",
        "Reconsider delivery_2030 if eligible.",
    ):
        with pytest.raises(Invalid, match="unsupported numerical claim"):
            prose(bad, identifiers=["delivery_203"])
