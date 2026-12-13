"""Phase 5E production paths with synthetic replies and no network."""

import csv
import json
from contextlib import nullcontext
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from test_ai_actual_pipeline import SyntheticModel

from audit import phase5e as pilot
from campaign.ai.contracts import CompactAssessment, ScopedInterpretation
from campaign.ai.output import HEADER, serialize
from campaign.ai.provider import (
    SOL,
    Provider,
    ProviderFailure,
    fingerprint,
    request_data,
)
from campaign.ai.tools import Evidence, Invalid
from campaign.evidence import Store
from campaign.ledger import Ledger, Stop


class OfflineModel(SyntheticModel):
    def __init__(self, bundle, mutation=None, *, hold=()):
        super().__init__(bundle, hold=hold)
        self.change = mutation
        self.bounds = {}

    def ask(self, case, stage, cfg, instruction, payload, schema, images):
        self.bounds[stage] = request_data(cfg, instruction, payload, schema, images)[1]
        if stage == "assess0" and self.change == "incomplete":
            raise ProviderFailure("incomplete")
        answer = super().ask(case, stage, cfg, instruction, payload, schema, images)
        if stage == "recommend" and self.change == "abstain":
            return answer.model_copy(update={"funded": []})
        if stage == "assess0" and self.change == "approval":
            ref = next(
                row[0]
                for _, _, _, fields in payload["evidence"]
                for row in fields
                if row[2] == "historical_cutoff"
            )
            return schema.model_validate(
                {
                    **answer.model_dump(),
                    "findings": [{"reference": ref, "relation": "current_approval"}],
                }
            )
        if stage == "assess0" and self.b.request.case_id == "case_12":
            assert payload["available_actions"] == {}
        return answer


@pytest.fixture
def anchored(tmp_path):
    """Self-contained stand-in for the previous successful interpretation."""
    (tmp_path / "lock").touch()
    ledger = Ledger(tmp_path / "usage.sqlite", pilot.original.policy())
    Provider(ledger)
    with Store(sample=True) as store:
        bundles = {key: store.bundle(key) for key, _ in pilot.CASES}
        key = "case_12"
        evidence = Evidence(bundles[key])
        saved = SyntheticModel(bundles[key]).ask(
            key, "interpret", None, "", {}, ScopedInterpretation, ()
        )
    stage = {
        "stage": "interpret",
        "input_hash": fingerprint(evidence.initial()),
        "output": saved.model_dump(mode="json"),
    }
    old = {"jobs": [{"trace": [stage, {"tool": "context", "result": evidence.facts}]}]}
    file = tmp_path / "wave1.json"
    file.write_text(json.dumps(old))
    reply = (f"w1.{key}.{SOL}.interpret", "synthetic", saved.stable())
    with ledger.transaction() as db:
        db.execute("insert into responses values(?,?,?,?)", (pilot.wave.RUN, *reply))
    anchor = {
        "terminal_files": {file.name: sha256(file.read_bytes()).hexdigest()},
        "inputs": {k: fingerprint(b.stable()) for k, b in bundles.items()},
        "calls_hash": fingerprint([]),
        "responses_hash": fingerprint([reply]),
    }
    return tmp_path, anchor


@pytest.mark.parametrize(
    "case,expected,balance",
    [
        ("case_35", "VERIFIED_POSITIVE_ALLOCATION", Decimal(20)),
        ("case_13", "VERIFIED_ABSTENTION", Decimal(200)),
    ],
)
def test_positive_and_abstention_on_actual_archived_inputs(case, expected, balance):
    with Store(sample=True) as store:
        bundle = store.bundle(case)
        model = OfflineModel(bundle)
        boundary = pilot.PilotProvider(case, delegate=model)
        result = pilot.run_case(store, bundle, boundary)
        assert model.calls == list(pilot.STAGES), result.reasons
        assert not boundary.halted and result.outcome == expected, result.reasons
        row = next(csv.DictReader(StringIO(pilot.checked_csv(bundle, result))))
        assert tuple(row) == HEADER
        assert Decimal(row["unallocated_budget_usd"]) == balance
        assert bool(json.loads(row["allocations_json"])) == (case == "case_35")
        assert all(
            model.bounds[s] <= pilot.settings(s).input_limit for s in pilot.STAGES
        )


@pytest.mark.parametrize(
    "mutation,reason",
    [
        ("abstain", "contradictory funded choices"),
        ("incomplete", "incomplete"),
        ("approval", "assessment relation does not match source field role"),
    ],
)
def test_rejects_arbitrary_abstention_incomplete_or_unsupported_authority(
    mutation, reason
):
    with Store(sample=True) as store:
        bundle = store.bundle("case_35")
        model = OfflineModel(bundle, mutation)
        boundary = pilot.PilotProvider("case_35", delegate=model)
        result = pilot.run_case(store, bundle, boundary)
        assert result.outcome == "REVIEW_REQUIRED"
        assert reason in result.reasons
        assert boundary.halted == (mutation == "incomplete")
        assert ("recommend" in model.calls) == (mutation == "abstain")
        with pytest.raises(Invalid, match="non-release"):
            serialize(StringIO(), [result])


def test_compact_caps_passed_to_provider_and_missing_evidence_remains_review(anchored):
    state, anchor = anchored
    replies, _, _, _ = pilot.read_state(state, anchor)
    with Store(sample=True) as store:
        bundles = {key: store.bundle(key) for key, _ in pilot.CASES}
        plan, saved = pilot.describe(state, store, bundles, replies)
        key = "case_12"
        model = OfflineModel(
            bundles[key], hold=("Confirm booking authority and shipping timing.",)
        )
        boundary = pilot.PilotProvider(key, saved[key], model)
        result = pilot.run_case(store, bundles[key], boundary)
    assert model.calls == ["assess0"] and not boundary.halted
    assert result.outcome == "REVIEW_REQUIRED"
    assert "material review conditions block recommendation" in result.reasons
    assert plan[-1]["first_input_bound"][1] == model.bounds["assess0"] < 20385
    assert pilot.settings("assess0").max_output == 1100
    assert {pilot.settings(s).retries for s in pilot.STAGES} == {0}
    maximum = sum(
        pilot.cost(pilot.planned_stages(c), worst=True) for _, c in pilot.CASES
    )
    assert maximum == Fraction("0.5935") < pilot.INCREMENT


def test_compact_contract_accepts_no_findings_and_rejects_unbounded_output():
    base = {"findings": [], "requests": [], "inspect": [], "unresolved": []}
    assert not CompactAssessment.model_validate(base).findings
    with pytest.raises(ValidationError):
        CompactAssessment.model_validate(
            {
                **base,
                "findings": [{"reference": "a", "relation": "eligible"}] * 5,
            }
        )
    with pytest.raises(ValidationError):
        CompactAssessment.model_validate({**base, "unresolved": ["x" * 221]})


def test_independent_terminal_checkpoints_and_interruption(tmp_path):
    case, pending = ("case_35", "case_13")
    for k in (case, pending):
        pilot.wave.write_checkpoint(
            tmp_path / (k + ".started.json"),
            {"signature": "sig", "case": k, "status": "STARTED"},
        )
    with pytest.raises(Stop, match="interrupted"):
        pilot.read_checkpoints(tmp_path, "sig")
    (tmp_path / (pending + ".started.json")).unlink()
    pilot.wave.write_checkpoint(
        tmp_path / (case + ".result.json"),
        {"signature": "sig", "case": case, "halted": False, "status": "REVIEW"},
    )
    assert pilot.read_checkpoints(tmp_path, "sig") == {case}


def test_duplicate_dispatch_blocked_at_boundary():
    with Store(sample=True) as store:
        bundle = store.bundle("case_35")
        model = OfflineModel(bundle)
        boundary = pilot.PilotProvider("case_35", delegate=model)
        result = pilot.run_case(store, bundle, boundary)
        assert result.status == "PASS"
        with pytest.raises(Stop, match="duplicate"):
            boundary.ask(
                "case_35",
                "interpret",
                pilot.settings("interpret"),
                "",
                {},
                pilot.SCHEMAS["interpret"],
            )
        assert model.calls == list(pilot.STAGES)


def test_default_dry_run_never_creates_client_or_changes_ledger(
    anchored, monkeypatch, capsys
):
    state, anchor = anchored
    original = (state / "usage.sqlite").read_bytes()
    monkeypatch.setattr(
        pilot.original, "checked_client", lambda _: pytest.fail("network client")
    )
    pilot.run(state, anchor)
    summary = json.loads(capsys.readouterr().out)
    assert summary["pending"] == [k for k, _ in pilot.CASES]
    assert summary["ledger_available_usd"] == 2
    assert summary["maximum_additional_usd"] == 0.5935
    assert not (state / pilot.VERSION).exists()
    assert (state / "usage.sqlite").read_bytes() == original


@pytest.mark.parametrize("incomplete", [False, True])
def test_semantic_review_continues_provider_failure_halts_and_neither_redispatches(
    anchored, monkeypatch, incomplete
):
    state, anchor = anchored
    stages = [
        ("case_35", "interpret"),
        ("case_35", "assess0"),
        ("case_13", "interpret"),
        ("case_13", "assess0"),
        ("case_13", "recommend"),
        ("case_12", "assess0"),
    ]
    done = []
    with Store(sample=True) as store:
        models = {
            key: OfflineModel(
                store.bundle(key), "approval" if key == "case_35" else None
            )
            for key, _ in pilot.CASES
        }
        models["case_12"].hold = ["Confirm booking authority and shipping timing."]

        def create(*, timeout, **args):
            case, stage = stages[len(done)]
            assert (
                args["model"] == SOL
                and args["max_output_tokens"] == pilot.settings(stage).max_output
            )
            assert args["reasoning"] == {"effort": "low"}
            payload = json.loads(args["input"][0]["content"][0]["text"])
            done.append((case, stage))
            if incomplete and stage == "assess0":
                return SimpleNamespace(
                    status="incomplete",
                    incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                    usage=SimpleNamespace(input_tokens=100, output_tokens=1100),
                )
            return SimpleNamespace(
                status="completed",
                output=[],
                output_text=models[case]
                .ask(
                    case,
                    stage,
                    pilot.settings(stage),
                    args["instructions"],
                    payload,
                    pilot.SCHEMAS[stage],
                    (),
                )
                .stable(),
                usage=SimpleNamespace(input_tokens=100, output_tokens=20),
            )

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        monkeypatch.setattr(
            pilot.original, "checked_client", lambda _: nullcontext(client)
        )
        pilot.run(state, anchor, execute=True, approved=pilot.INCREMENT)
    directory = state / pilot.VERSION
    monkeypatch.setattr(
        pilot.original, "checked_client", lambda _: pytest.fail("duplicate dispatch")
    )
    if incomplete:
        assert done == stages[:2]
        assert not (directory / "case_13.started.json").exists()
        result = json.loads((directory / "case_35.result.json").read_text())
        assert result["halted"] and result["status"] == "REVIEW"
        assert result["provider_events"][-1]["incomplete_reason"] == "max_output_tokens"
        with pytest.raises(Stop, match="systemic stop"):
            pilot.run(state, anchor, execute=True, approved=pilot.INCREMENT)
        return
    assert done == stages
    results = {
        key: json.loads((directory / (key + ".result.json")).read_text())
        for key, _ in pilot.CASES
    }
    assert [results[k]["status"] for k, _ in pilot.CASES] == [
        "REVIEW",
        "PASS",
        "REVIEW",
    ]
    assert all(not result["halted"] for result in results.values())
    assert results["case_13"]["outcomes"]["campaign_plan"] == "VERIFIED_ABSTENTION"
    _, spent, incremental, dispatched = pilot.read_state(state, anchor)
    assert spent == incremental > 0 and dispatched == results.keys()
    pilot.run(state, anchor, execute=True, approved=pilot.INCREMENT)
