"""Actual archived requests with synthetic model replies. This is an offline integration test."""

import csv
import json
from decimal import Decimal
from io import StringIO

import pytest

from campaign.ai.agent import Agent
from campaign.ai.claims import outcome
from campaign.ai.contracts import Claim, Creative, Finding, Proposal, Query, Term
from campaign.ai.output import HEADER, serialize
from campaign.ai.provider import Routing
from campaign.ai.semantic import canonical
from campaign.ai.tools import Invalid
from campaign.evidence import Store
from campaign.experiments import comparisons


class SyntheticModel:
    def __init__(
        self, bundle, *, hold=(), creative=False, mutation=None, inspect_asset=False
    ):
        self.b = bundle
        self.calls = []
        self.hold = list(hold)
        self.creative = creative
        self.mutation = mutation
        self.inspect_asset = inspect_asset

    def ask(self, case, stage, cfg, instruction, payload, schema, images):
        self.calls.append(stage)
        q = self.b.request
        trials = comparisons(self.b)
        if stage == "interpret":
            clause = q.question.rstrip(".").split(". ")[-1]
            requirements = ["definition"] + (["comparison"] if trials else [])
            if self.creative:
                requirements.append("creative")
            value = {
                "header": canonical(q).model_dump(mode="json"),
                "terms": [
                    Term(
                        field="definition",
                        value=q.success_event,
                        unit=None,
                        operator=None,
                        excerpt=clause,
                        source=q.case_id,
                        effective_on=None,
                        scope=[],
                        disposition="permitted",
                        ambiguous=False,
                    ).model_dump(mode="json")
                ],
                "required": requirements,
                "requests": [Query(tool="scopes", delivery=None).model_dump()],
                "missing": [],
            }
        elif stage == "assess0":
            assert "available_actions" in payload and "tools" not in payload
            value = {
                "findings": [],
                "requests": [],
                "inspect": [],
                "unresolved": self.hold,
            }
            if self.inspect_asset:
                value["inspect"] = [
                    {
                        "delivery": self.b.observations[0].key,
                        "position": 1,
                        "crop": None,
                        "target_ms": None,
                    }
                ]
        elif stage == "vision0":
            assert images and len(images) == len(payload["views"]) == 1
            v = payload["views"][0]
            value = {
                "observations": [
                    {
                        "frame": v["rendered"],
                        "media_id": v["media_id"],
                        "ad": v["ad"],
                        "delivery": v["delivery"],
                        "placement": v["placement"],
                        "gallery_position": v["position"],
                        "crop": v["crop"],
                        "window_ms": v["window"],
                        "timestamp_us": v["timestamp_us"],
                        "region": "center",
                        "feature": "A single drink cup fills the central inset.",
                        "visible_copy": None,
                        "offer": None,
                        "cta": None,
                        "language": None,
                        "limitations": ["Still image only."],
                    }
                ]
            }
        elif stage == "recommend":
            sources = [
                o.primary.selected.report_id
                for o in self.b.observations
                if o.primary.selected
                and o.primary.selected.report_id in payload["citation_ids"]
            ]
            claim = Claim(
                text="The available outcome reports describe historical results within the request scope.",
                sources=sources[:1],
            ).model_dump()
            trial_findings = []
            for t in trials:
                pools = {a.pooling for a in t.arms}
                trial_findings.append(
                    Finding(
                        comparison_id=t.comparison_id,
                        control=t.arms[0].arm_id,
                        intervention=t.arms[1].arm_id,
                        assignment="Reported assignment"
                        if t.randomized
                        else "Assignment uncertain",
                        changed=list(t.variation),
                        fixed=["audience"],
                        comparable=t.randomized,
                        pooling="single" if pools == {"single"} else "separate",
                        justification="The comparison describes the tested variants.",
                        primary_result=outcome(t, False, q),
                        secondary_result=outcome(t, True, q),
                        attribution="descriptive",
                        limitations=["Element attribution remains uncertain."],
                        implication="Use the observed contrast for the tested placements.",
                        sources=[t.comparison_id],
                    ).model_dump()
                )
            creative = []
            if self.creative:
                o = next(
                    o
                    for o in self.b.observations
                    if o.ad.ad_id in payload["citation_ids"] and o.ad.ad_copy
                )
                creative.append(
                    Creative(
                        ad=o.ad.ad_id,
                        element="caption",
                        action="Keep the evidenced caption for review.",
                        reference=o.ad.ad_copy,
                        source=o.ad.ad_id,
                        delivery=o.key,
                        scene=None,
                        headline=None,
                        cta=None,
                    ).model_dump()
                )
            proposed = None
            if trials:
                proposed = Proposal(
                    control="current asset",
                    treatment="simplified opening",
                    change="opening composition",
                    fixed=["audience", "placement", "offer"],
                    primary=q.objective,
                    guardrail=q.secondary_metric,
                    switch="Change the asset only if outcomes improve and the guardrail is met.",
                    sources=[q.case_id],
                ).model_dump()
            value = {
                "funded": list(payload["math"]["funded"]),
                "rationale": claim,
                "alternatives": {
                    "text": "Other placements require supporting evidence.",
                    "sources": [q.case_id],
                },
                "change_condition": {
                    "text": "Revisit after evidence confirms eligibility.",
                    "sources": [q.case_id],
                },
                "creative": creative,
                "comparisons": trial_findings,
                "proposed": proposed,
                "limitations": [],
            }
            if self.mutation == "funded":
                value["funded"] = ["unknown"]
            if self.mutation == "date":
                value["rationale"]["text"] = "Activation is on 2026-12-16."
            if self.mutation == "source":
                value["rationale"]["sources"] = ["fabricated"]
            if self.mutation == "causality":
                value["rationale"]["text"] = "The caption caused demand."
            if self.mutation == "creative":
                value["creative"][0]["reference"] = "Nonexistent video appearance"
        else:
            raise AssertionError(stage)
        return schema.model_validate_json(json.dumps(value))


@pytest.mark.parametrize(
    "case,hold,creative",
    [
        ("case_06", (), False),
        ("case_12", ("Confirm booking authority and the shipping cutoff.",), False),
        ("case_13", (), False),
        ("case_27", (), False),
        ("case_32", (), True),
    ],
)
def test_actual_sample_pipeline(case, hold, creative):
    with Store(sample=True) as store:
        b = store.bundle(case)
        provider = SyntheticModel(b, hold=hold, creative=creative)
        d = Agent(
            provider,
            store,
            Routing(rounds=1, repairs=0, max_escalations=0),
            stabilized=True,
        ).decide(b)

    assert provider.calls == ["interpret", "assess0", "recommend"], d.reasons
    assert any(t.get("stage") == "independent_verification" for t in d.trace)
    out = StringIO()
    if hold:
        assert d.status == "REVIEW" and d.calculated is not None
        with pytest.raises(Invalid, match="non-release"):
            serialize(out, [d])
    else:
        assert d.status == "PASS", d.reasons
        serialize(out, [d])
        row = next(csv.DictReader(StringIO(out.getvalue())))
        assert tuple(row) == HEADER
        refs = {x["source_id"] for x in json.loads(row["evidence_refs_json"])}
        assert refs <= d.manifest.keys()
        funds = json.loads(row["allocations_json"], parse_float=Decimal)
        pairs = {
            (o.ad.ad_id, o.scope.scope_id) for o in b.observations if o.scope.eligible
        }
        assert all((x["ad_variant_id"], x["scope"]["scope_id"]) in pairs for x in funds)
        assert (
            sum(x["allocation_usd"] for x in funds)
            + Decimal(row["unallocated_budget_usd"])
            == b.request.budget_usd
        )
        if case == "case_13":
            assert not funds
    if case == "case_32":
        assert len(d.calculated["trials"]) == 1


@pytest.mark.parametrize(
    "mutation,reason",
    [
        ("funded", "contradictory funded choices"),
        ("date", "unsupported numerical claim"),
        ("source", "unretrieved citation"),
        ("causality", "unsupported causal wording"),
        ("creative", "uninspected creative"),
    ],
)
def test_recommendation_rejects_mutations_against_actual_calculation(mutation, reason):
    with Store(sample=True) as store:
        b = store.bundle("case_32" if mutation == "creative" else "case_06")
        provider = SyntheticModel(b, creative=mutation == "creative", mutation=mutation)
        d = Agent(
            provider,
            store,
            Routing(rounds=1, repairs=0, max_escalations=0),
            stabilized=True,
        ).decide(b)
        assert d.calculated and d.status == "REVIEW" and reason in d.reasons
        assert provider.calls == ["interpret", "assess0", "recommend"] and d.row is None


def test_inspection_on_actual_comparison_asset_requires_visual_review():
    with Store(sample=True) as store:
        b = store.bundle("case_32")
        provider = SyntheticModel(b, creative=True, inspect_asset=True)
        decision = Agent(
            provider,
            store,
            Routing(rounds=1, repairs=0, max_escalations=0),
            stabilized=True,
        ).decide(b)
    assert provider.calls == ["interpret", "assess0", "vision0", "recommend"]
    assert "visual truth and approval need independent inspection" in decision.reasons
    with pytest.raises(Invalid, match="non-release"):
        serialize(StringIO(), [decision])
