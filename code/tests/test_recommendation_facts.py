"""Verify sentence-scoped facts against actual source records and plan objects."""

import csv
import json
from decimal import Decimal
from fractions import Fraction
from io import StringIO

import pytest
from test_ai import term
from test_ai_actual_pipeline import SyntheticModel

from campaign import verify
from campaign.ai.agent import Agent
from campaign.ai.claims import (
    allocation_prose,
    check_advice,
    check_requested_reporting,
    prose,
)
from campaign.ai.contracts import Advice, Claim
from campaign.ai.facts import catalog, grounded_prose, resolve
from campaign.ai.output import HEADER, calculation, serialize
from campaign.ai.provider import SOL, Routing, Settings
from campaign.ai.tools import Evidence, Invalid
from campaign.constraints import compile_problem, interpret
from campaign.evidence import Store
from campaign.optimize import solve


def fixture(store, case):
    bundle = store.bundle(case)
    e = Evidence(bundle)
    e.required()
    spec = interpret(bundle)
    plan = solve(compile_problem(bundle, spec))
    assert verify.plan(bundle, spec, plan, release=False).status == "PASS"
    data = calculation(bundle, spec, plan)
    facts = catalog(e, spec, plan, data)
    advice = SyntheticModel(bundle).ask(
        case,
        "recommend",
        None,
        "",
        {"citation_ids": list(e.facts), "math": data},
        Advice,
        (),
    )
    return e, plan, facts, advice


def amended(base, text, sources):
    return base.model_copy(
        update={"rationale": Claim(text=text, sources=list(sources))}
    )


def test_exact_boundary_and_literal_role_safe_currency():
    with Store() as store:
        e, plan, facts, a = fixture(store, "case_38")
        key = "delivery_814.secondary"
        percent = facts[key]
        assert "82 of 1025" in percent.text and "at the 8%" in percent.text
        assert plan.best.unallocated == 0
        allocation = next(f for k, f in facts.items() if k.startswith("allocation."))
        spend = facts["delivery_814.historical_spend"]
        text = (
            a.rationale.text
            + "\n[["
            + key
            + "]]\n"
            + allocation.text
            + " "
            + spend.text
        )
        refs = set(
            a.rationale.sources
            + list(percent.sources + allocation.sources + spend.sources)
        )
        checked, rendered, edits = resolve(e, amended(a, text, refs), facts)
        check_advice(e, checked, plan, [])
        assert len(edits) == 3 and {v["mode"] for v in edits} == {
            "reference",
            "verified literal",
        }
        assert (
            "$145.00" in rendered.rationale.text
            and "$1,007.36" in rendered.rationale.text
        )
        assert "[[" not in rendered.rationale.text
        wrong = allocation.text.replace("ad_67", "ad_68")
        checked, _, edits = resolve(e, amended(a, wrong, refs), facts)
        assert not edits
        with pytest.raises(Invalid, match="unsupported numerical"):
            check_advice(e, checked, plan, [])
        forecast = "The selected route will return $145.00 next week."
        checked, _, edits = resolve(e, amended(a, forecast, refs), facts)
        assert not edits
        with pytest.raises(Invalid, match="unsupported numerical"):
            check_advice(e, checked, plan, [])


def test_group_b_uses_grounded_scope_with_factual_cost_comparison():
    with Store() as store:
        e, _, facts, a = fixture(store, "case_38")
        spec = interpret(e.b)
        alternatives = Claim(
            text="At the same spend, the fallback received fewer qualifying orders.",
            sources=["delivery_815"],
        )
        a.rationale.sources.append("delivery_814")
        for text in (
            alternatives.text,
            alternatives.text + " Spend the rest on the fallback.",
        ):
            a.alternatives = alternatives.model_copy(update={"text": text})
            checked, _, trace = resolve(e, a, facts)
            grounded, edits = grounded_prose(e, checked, facts, trace, spec)
            assert any(c["mode"] == "equal cited historical costs" for c in edits)
            if text == alternatives.text:
                allocation_prose(e, grounded.alternatives, a.funded)
            else:
                with pytest.raises(Invalid, match="allocation belongs to solver"):
                    allocation_prose(e, grounded.alternatives, a.funded)


def test_exact_historical_spend_and_funded_restatements_preserve_guards():
    with Store() as store:
        e, _, facts, a = fixture(store, "case_38")
        chosen = e.rows[a.funded[0]]
        allocation = f"allocation.{chosen.scope.scope_id}.{chosen.ad.ad_id}"
        template = (
            "At equal spend, the chosen variant recorded more outcomes. "
            "The verified plan commits the full remaining budget to {target}.\n"
            f"[[{allocation}]]\n[[plan.unallocated]]"
        )
        sources = sorted(
            {"delivery_814", "delivery_815"}
            | set(facts[allocation].sources)
            | set(facts["plan.unallocated"].sources)
        )
        for text, valid in (
            (template.format(target=chosen.key), True),
            (template.format(target="delivery_999"), False),
            (
                template.format(target=chosen.key).replace("recorded", "will record"),
                False,
            ),
            (
                template.format(target=chosen.key).replace("[[plan.unallocated]]", ""),
                False,
            ),
        ):
            checked, rendered, edits = resolve(e, amended(a, text, sources), facts)
            grounded, _ = grounded_prose(e, checked, facts, edits, interpret(e.b))
            assert "commits the full remaining budget" in rendered.rationale.text
            if valid:
                allocation_prose(e, grounded.rationale, a.funded)
            else:
                with pytest.raises(Invalid, match="allocation belongs to solver"):
                    allocation_prose(e, grounded.rationale, a.funded)


def test_explicit_denial_preserves_affirmative_causal_claim_guard():
    prose("The benchmark does not guarantee future compliance.")
    prose(
        "The benchmark does not establish performance in other scopes or guarantee the next result."
    )
    prose("That is a benchmark, not a causal comparison.")
    for text in (
        "The benchmark guarantees future compliance.",
        "The benchmark establishes performance in other scopes and guarantees the next result.",
        "The benchmark does not guarantee future compliance. The change caused the gain.",
    ):
        with pytest.raises(Invalid, match="unsupported causal wording"):
            prose(text)


def test_only_cited_reporting_identifiers_and_exact_date_roles_pass():
    with Store(sample=True) as store:
        e, _, facts, a = fixture(store, "case_13")
        fact = facts["delivery_203.secondary_settlement"]
        ref = "secondary-report_226"
        raw = amended(
            a, f"The pending report {ref} remains unresolved. {fact.text}", fact.sources
        )
        checked, rendered, trace = resolve(e, raw, facts)
        assert len(trace) == 1 and fact.text in rendered.rationale.text
        prose(checked.rationale.text, identifiers=checked.rationale.sources)
        with pytest.raises(Invalid, match="unretrieved citation"):
            resolve(
                e,
                amended(
                    a, raw.rationale.text, (*fact.sources, "secondary-report_99999")
                ),
                facts,
            )
        wrong = fact.text.replace("qualified demo no-show rate", "attendance")
        checked, _, trace = resolve(e, amended(a, wrong, fact.sources), facts)
        assert not trace
        with pytest.raises(Invalid, match="unsupported numerical"):
            prose(checked.rationale.text, identifiers=checked.rationale.sources)


def test_net_value_request_reference_and_mixed_guardrail_results():
    with Store(sample=True) as store:
        e, plan, facts, a = fixture(store, "case_12")
        key = e.b.request.case_id
        checked, rendered, steps = resolve(
            e,
            amended(
                a, "Use the stated unit value.\n[[request.outcome_value_usd]]", [key]
            ),
            facts,
        )
        assert steps[0]["reference"] == "request.outcome_value_usd"
        assert f"${e.b.request.outcome_value_usd:.2f}" in rendered.rationale.text
        assert checked.rationale.text == "Use the stated unit value."
        with pytest.raises(Invalid, match="exact evidence"):
            resolve(
                e,
                amended(
                    a,
                    "Value basis:\n[[request.outcome_value_usd]]",
                    [e.b.brief.campaign_id],
                ),
                facts,
            )
        sources = [
            r.guardrail.selected.report_id
            for r in e.b.observations
            if r.scope.eligible and r.ad.ad_id in {"ad_50", "ad_51"}
        ] + ["ad_50", "ad_51"]
        a.alternatives = Claim(
            text="ad_50 met the limit in both regions. ad_51 exceeded the limit.",
            sources=sources,
        )
        check_advice(e, a, plan, [])
        a.alternatives.text = "ad_51 met the limit in both regions."
        with pytest.raises(Invalid, match="unsupported guardrail claim"):
            check_advice(e, a, plan, [])


def test_duplicate_abstention_is_bound_to_allocation_and_cutoff():
    with Store(sample=True) as store:
        e, _, facts, a = fixture(store, "case_13")
        refs = ["request.cutoff", "plan.committed", "plan.unallocated"]
        sources = sorted({s for key in refs for s in facts[key].sources})
        for amount in (200, 201):
            a.rationale = Claim(
                text=(
                    f"As of the evidence cutoff, Ramp can commit $0; the full ${amount} remains unallocated.\n"
                    + "\n".join(f"[[{key}]]" for key in refs)
                ),
                sources=sources,
            )
            checked, rendered, trace = resolve(e, a, facts)
            safe, edits = grounded_prose(e, checked, facts, trace, interpret(e.b))
            if amount == 200:
                assert edits[0]["mode"] == "duplicate verified abstention amounts"
                prose(safe.rationale.text)
                assert "$200 remains unallocated" in rendered.rationale.text
            else:
                with pytest.raises(Invalid, match="unsupported numerical"):
                    prose(safe.rationale.text)


def test_signed_dates_and_versioned_names_require_exact_evidence():
    with Store() as store:
        e, _, facts, a = fixture(store, "case_36")
        spec = interpret(e.b)
        a.limitations = ["Neither rate guarantees compliance."]
        good = "AirPods Max 2 appears in the archive. The signed contributions were published and effective December 15, 2026."
        for text in (
            good,
            good.replace("Max 2", "Max 20"),
            good.replace("December 15", "December 16"),
        ):
            a.rationale = Claim(text=text, sources=["case_36", "delivery_2373"])
            checked, rendered, trace = resolve(e, a, facts)
            safe, edits = grounded_prose(e, checked, facts, trace, spec)
            assert rendered.rationale.text == text
            prose(safe.limitations[0])
            with pytest.raises(Invalid, match="unsupported causal"):
                prose("The rate guarantees compliance.")
            if text == good:
                assert len(edits) == 3
                prose(safe.rationale.text)
            else:
                with pytest.raises(Invalid, match="unsupported numerical"):
                    prose(safe.rationale.text)


@pytest.mark.parametrize(
    "text,reason",
    [
        ("Use [[delivery_814.forecast]].", "unresolved"),
        ("[[delivery_814.forecast]]", "exact evidence"),
        ("[[request.deadline]]\n[[request.deadline]]", "repeated"),
        ("[[request.deadline]", "unresolved"),
    ],
)
def test_reference_syntax_and_reuse_are_strict(text, reason):
    with Store() as store:
        e, _, facts, a = fixture(store, "case_38")
        with pytest.raises(Invalid, match=reason):
            resolve(
                e,
                amended(
                    a, "The decision needs evidence.\n" + text, [e.b.request.case_id]
                ),
                facts,
            )
        with pytest.raises(Invalid, match="unretrieved citation"):
            resolve(
                e,
                amended(
                    a, "Use verified evidence.\n[[request.deadline]]", ["invented"]
                ),
                facts,
            )


def test_actual_pending_dates_have_distinct_roles_and_timing():
    with Store(sample=True) as store:
        e, plan, facts, a = fixture(store, "case_13")
        early = facts["delivery_203.secondary_settlement"]
        late = facts["delivery_209.secondary_settlement"]
        assert (
            "no-show rate report" in early.text and "2026-01-20, before" in early.text
        )
        assert "2026-01-23, after" in late.text
        assert "delivery_203.primary_settlement" not in facts
        assert plan.best.unallocated == 200 and facts["plan.committed"].text.endswith(
            "$0.00."
        )
        wrong = "The decision deadline is 2026-01-20."
        checked, _, edits = resolve(
            e, amended(a, wrong, (e.b.request.case_id, *early.sources)), facts
        )
        assert not edits
        with pytest.raises(Invalid, match="unsupported numerical"):
            check_advice(e, checked, plan, [])
        missing_condition = term(
            field="approval",
            excerpt="Find one pending Northeast candidate the buyer could revisit before the deadline",
        )
        with pytest.raises(Invalid, match="pending alternative"):
            check_requested_reporting(e, a, [missing_condition])
        clearance_term = missing_condition.model_copy(
            update={
                "excerpt": missing_condition.excerpt
                + " and state what it needs to clear"
            }
        )
        a.change_condition = Claim(text=early.text, sources=list(early.sources))
        with pytest.raises(Invalid, match="reconsideration condition"):
            check_requested_reporting(
                e, a, [clearance_term], require_revisit_condition=True
            )
        a.change_condition.text += " Revisit only after the no-show rate meets the limit and the plan is signed."
        check_requested_reporting(
            e, a, [clearance_term], require_revisit_condition=True
        )
        contradiction = a.model_copy(update={"funded": ["delivery_203"]})
        with pytest.raises(Invalid, match="contradictory funded"):
            check_advice(e, contradiction, plan, [])


def test_signed_values_and_partial_spend_with_cited_cta():
    with Store() as store:
        _, plan, facts, _ = fixture(store, "case_36")
        assert any(
            k.endswith("unit_contribution") and "ad_09" in f.text and "$22.00" in f.text
            for k, f in facts.items()
        )
        assert any(
            k.endswith("unit_contribution") and "ad_11" in f.text and "$25.00" in f.text
            for k, f in facts.items()
        )
        assert plan.best.unallocated == 0
    with Store(sample=True) as store:
        e, plan, facts, a = fixture(store, "case_35")
        assert plan.best.unallocated == 20
        raw = amended(
            a,
            'The "Book Now" route has clearance.\n[[plan.unallocated]]',
            set(a.rationale.sources + ["ad_76", *facts["plan.unallocated"].sources]),
        )
        checked, rendered, _ = resolve(e, raw, facts)
        check_advice(e, checked, plan, [])
        assert (
            "Book Now" in rendered.rationale.text
            and "$20.00" in rendered.rationale.text
        )


def test_structured_production_agent_reaches_eight_column_csv():
    with Store(sample=True) as store:
        bundle = store.bundle("case_35")

        class Transport(SyntheticModel):
            def ask(self, case, stage, cfg, instruction, payload, schema, images):
                if stage == "assess0":
                    return schema(findings=[], requests=[], gaps=[])
                raw = super().ask(
                    case, stage, cfg, instruction, payload, schema, images
                )
                if stage != "recommend":
                    return raw
                _, *ids = payload["numeric_facts"]["plan.unallocated"]
                return amended(
                    raw,
                    raw.rationale.text + "\n[[plan.unallocated]]",
                    set(ids + raw.rationale.sources),
                )

        cfg = Settings(model=SOL, retries=0)
        route = Routing(
            routine=cfg, complex=cfg, rounds=1, repairs=0, max_escalations=0
        )
        result = Agent(
            Transport(bundle),
            store,
            route,
            decision_policy=True,
            structured_recommendation=True,
        ).decide(bundle)
    assert result.outcome == "VERIFIED_POSITIVE_ALLOCATION", result.reasons
    stream = StringIO()
    serialize(stream, [result])
    out = csv.DictReader(StringIO(stream.getvalue()))
    assert tuple(out.fieldnames) == HEADER
    row = next(out)
    assert Decimal(row["unallocated_budget_usd"]) == 20
    assert Fraction(str(json.loads(row["allocations_json"])[0]["allocation_usd"])) == 50
    assert "$20.00" in row["rationale"] and "[[" not in row["rationale"]
    assert any(t.get("stage") == "recommendation_grounding" for t in result.trace)
