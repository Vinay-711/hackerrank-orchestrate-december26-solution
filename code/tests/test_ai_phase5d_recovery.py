"""Isolated synthetic ledgers and mocked Responses transport."""

import json
from decimal import Decimal
from hashlib import sha256
from types import SimpleNamespace

import httpx2 as httpx
import pytest
from conftest import change
from test_ai import assess, parse
from test_ai_provider import client, response

from audit import phase5d
from audit import phase5d_recover as rec
from campaign.ai.agent import PARSE
from campaign.ai.contracts import Interpretation
from campaign.ai.provider import Settings, fingerprint
from campaign.ai.tools import Evidence
from campaign.ledger import Attempt, Ledger, Stop


@pytest.fixture
def recovery(tmp_path, monkeypatch, bundle):
    case = bundle.request.case_id
    model = phase5d.SOL
    monkeypatch.setattr(phase5d, "WAVES", {1: ((case, model),)})
    store = SimpleNamespace(requests={case: bundle.request}, bundle=lambda k: bundle)
    ledger = Ledger(tmp_path / "usage.sqlite", rec.policy())
    stream = f"w1.{case}.{model}"
    p = parse(bundle)
    p.terms[0].scope = [case]
    evidence = Evidence(bundle)
    sends = []
    reply = response()

    def transport(req):
        sends.append(json.loads(req.content))
        return httpx.Response(200, json=reply)

    provider = phase5d.WaveProvider(
        ledger, wave=1, client=client(transport), enabled=True
    )
    cfg = Settings(model=model, retries=0)
    reply["output"][0]["content"][0]["text"] = p.stable()
    provider.ask(stream, "interpret", cfg, PARSE, evidence.initial(), Interpretation)
    job = {
        "case": case,
        "model": model,
        "status": "REVIEW",
        "trace": [
            *evidence.trace,
            {
                "stage": "interpret",
                "model": model,
                "input_hash": fingerprint(evidence.initial()),
                "output": p.model_dump(),
            },
        ],
    }
    file = tmp_path / "wave1.json"
    file.write_text(
        json.dumps({"status": "REVIEW", "jobs": [job], "signature": "prior"})
    )
    with ledger.transaction() as db:
        (original,) = db.execute(
            "select id,attempt,reserved,usage,cost from calls"
        ).fetchall()
    anchor = {
        "checkpoint_sha256": sha256(file.read_bytes()).hexdigest(),
        "original_signature": "prior",
        "inputs": {case: fingerprint(bundle.stable())},
        "request_hash": provider.events[0]["request"],
        "initial_attempt": list(original),
    }
    return SimpleNamespace(
        state=tmp_path,
        ledger=ledger,
        store=store,
        anchor=anchor,
        sends=sends,
        reply=reply,
        case=case,
        stream=stream,
        bundle=bundle,
        provider=provider,
        model=model,
    )


def inspect(fixture, store=None):
    f = fixture
    return rec.inspect(f.state, f.anchor, store or f.store, f.store)


def test_reuse_legacy_scope_and_do_not_send_interpretation(recovery):
    f = recovery
    prepared = inspect(f)
    assert rec.prove_next_stage(prepared) > 0
    assert len(f.sends) == 1
    assert prepared[-2] == ["interpret"]


@pytest.mark.parametrize("change_target", ["request", "evidence"])
def test_changed_inputs_stay_blocked(recovery, change_target):
    f = recovery
    b = (
        change(f.bundle, request=change(f.bundle.request, question="Updated"))
        if change_target == "request"
        else change(f.bundle, brief=change(f.bundle.brief, text="New evidence"))
    )
    with pytest.raises(Stop, match="request or evidence changed"):
        inspect(f, SimpleNamespace(requests=f.store.requests, bundle=lambda k: b))
    assert len(f.sends) == 1


def test_interrupted_assessment_preserves_hold(recovery):
    f = recovery
    prepared = inspect(f)

    def timeout(_):
        raise httpx.ReadTimeout("offline timeout")

    w = phase5d.WaveProvider(f.ledger, wave=1, client=client(timeout), enabled=True)
    d = rec.drive(prepared, rec.ReplayInterpretation(f.stream, prepared[4], w))
    assert d.reasons == ["timeout"]
    with pytest.raises(Stop, match="uncertain provider charge"):
        inspect(f)


def test_completed_assessment_reused_and_invalid_transition_blocked(recovery):
    f = recovery
    prepared = inspect(f)
    f.reply["output"][0]["content"][0]["text"] = assess(
        unresolved=["test gap"]
    ).stable()
    d = rec.drive(prepared, rec.ReplayInterpretation(f.stream, prepared[4], f.provider))
    assert "resolve verification review before recommendation" in d.reasons
    assert len(f.sends) == 2
    prepared = inspect(f)
    assert prepared[-2] == ["interpret", "assess0"]
    with pytest.raises(Stop, match="no recovery event"):
        rec.check_transition(f.state, "stamp", prepared[-2])
    rec.append_event(f.state, 1, {"signature": "stamp", "status": "STARTED"})
    assert rec.check_transition(f.state, "stamp", prepared[-2]) == 2
    rec.drive(prepared, rec.ReplayInterpretation(f.stream, prepared[4], f.provider))
    assert len(f.sends) == 2 and f.provider.events[-1]["status"] == "resumed"
    rec.append_event(f.state, 2, {"signature": "stamp", "status": "REVIEW"})
    with pytest.raises(Stop, match="existing recovery result"):
        rec.check_transition(f.state, "stamp", prepared[-2])


def test_settled_without_result_cannot_be_sent_again(recovery):
    f = recovery
    with f.ledger.transaction() as db:
        db.execute("delete from responses where stream=?", (f"{f.stream}.interpret",))
    with pytest.raises(Stop, match="missing a usable response"):
        inspect(f)


def test_budget_unchanged_before_dispatch(recovery, monkeypatch):
    f = recovery
    lower = Decimal("0.10")
    monkeypatch.setattr(phase5d, "CAP", lower)
    with f.ledger.transaction() as db:
        # Simulate an originally smaller matching ceiling on a disposable ledger.
        db.execute("update runs set policy=?", (rec.policy().stable(),))
    with pytest.raises(Stop, match="insufficient original authorization"):
        inspect(f)
    with pytest.raises(Stop, match="insufficient authorized budget"):
        Ledger(f.ledger.path, rec.policy()).reserve(
            Attempt(
                case=f"{f.stream}.assess0",
                call="offline",
                model=f.model,
                input_bound=100000,
                output_bound=2600,
            )
        )
    assert len(f.sends) == 1


def test_original_review_cannot_be_overwritten(recovery):
    f = recovery
    (f.state / "wave1.json").write_text('{"status":"PASS"}')
    with pytest.raises(Stop, match="original checkpoint changed"):
        inspect(f)


def test_versioned_recovery_preserves_review_and_dispatches_only_assessment(
    recovery, monkeypatch
):
    from contextlib import contextmanager, nullcontext

    f = recovery
    (f.state / "lock").touch()
    original = (f.state / "wave1.json").read_bytes()
    monkeypatch.setattr(rec, "Store", lambda **kwargs: nullcontext(f.store))
    f.reply["output"][0]["content"][0]["text"] = assess(
        unresolved=["known gap"]
    ).stable()

    @contextmanager
    def mock_auth(prompt):
        assert prompt is True
        yield f.provider.client

    monkeypatch.setattr(rec, "checked_client", mock_auth)
    result = rec.operate(f.state, f.anchor, resume=True)
    assert result["status"] == "REVIEW"
    assert len(f.sends) == 2
    assert f.sends[-1]["text"]["format"]["name"] == "Assessment"
    assert (f.state / "wave1.json").read_bytes() == original
    events = [
        json.loads(p.read_text()) for p in sorted(f.state.glob("wave1-recovery-*.json"))
    ]
    assert [x["status"] for x in events] == ["STARTED", "REVIEW"]
    assert all(x["version"] == rec.VERSION for x in events)
    with pytest.raises(Stop, match="existing recovery result"):
        rec.operate(f.state, f.anchor, resume=True)
    assert len(f.sends) == 2
