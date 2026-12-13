"""Reproduce pilot 401s with the real SDK, local HTTP transport and disposable ledgers."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Decimal
from fractions import Fraction

import httpx2 as httpx
import openai
import pytest
from test_ai_provider import response

from audit import pilot, recover
from campaign.ai.contracts import Interpretation
from campaign.ai.semantic import canonical
from campaign.evidence import Store
from campaign.ledger import Ledger, Stop

RUN = "authTest"
CAP = Decimal("5.00")
ARGS = ["--run-id", RUN, "--execute", "--authorized-usd", str(CAP)]


def reject():
    return httpx.Response(
        401, json={"error": {"message": "sensitive detail", "code": "invalid_api_key"}}
    )


def models():
    return httpx.Response(
        200,
        json={
            "object": "list",
            "data": [
                {"id": p.model, "object": "model", "created": 1, "owned_by": "mock"}
                for p in pilot.PRICES
            ],
        },
    )


def files(state):
    return {p.name: p.read_bytes() for p in state.iterdir()}


def rows(state):
    with closing(sqlite3.connect(state / "usage.sqlite")) as db:
        return db.execute(
            "select id,attempt,reserved,usage,cost from calls order by rowid"
        ).fetchall()


@pytest.fixture
def rejected(tmp_path, monkeypatch, request):
    root = tmp_path / "code"
    (root / "audit").mkdir(parents=True)
    (root / "campaign").symlink_to(pilot.ROOT / "campaign", target_is_directory=True)
    (root / "audit/counterfactuals.py").symlink_to(
        pilot.ROOT / "audit/counterfactuals.py"
    )
    monkeypatch.setattr(pilot, "ROOT", root)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")
    requests = []
    replies = [reject()]
    sdk = openai.OpenAI

    def respond(request):
        requests.append(request)
        if not replies:
            pytest.fail("unexpected SDK request")
        reply = replies.pop(0)
        if reply == "timeout":
            raise httpx.ReadTimeout("sensitive detail", request=request)
        return reply

    def offline(**kwargs):
        assert kwargs["base_url"] == "https://api.openai.com/v1"
        assert kwargs["max_retries"] == 0
        return sdk(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond))
        )

    monkeypatch.setattr(openai, "OpenAI", offline)
    m = json.loads(pilot.MANIFEST.read_text())
    with pytest.raises(Stop, match="pilot stopped for dispatch review"):
        pilot.execute(m, getattr(request, "param", CAP), RUN)
    assert len(requests) == 1 and requests[0].url.path == "/v1/responses"
    state = tmp_path / ".venv/pilot" / RUN
    assert b"sensitive detail" not in (state / "evaluations.json").read_bytes()
    return m, state, requests, replies


def test_offline_review_and_original_duplicate(rejected, capsys):
    m, state, requests, _ = rejected
    original = files(state)
    recover.main(["--run-id", RUN])
    info = json.loads(capsys.readouterr().out)
    assert info["settled_usd"] == "0"
    assert Decimal(info["reserved_usd"]) + Decimal(info["available_usd"]) == CAP
    assert info["stop"] == "authentication (HTTP 401)"
    assert files(state) == original and len(requests) == 1
    # Reproduce the old CLI problem on this disposable run only.
    with pytest.raises(Stop, match="pilot stopped"):
        pilot.execute(m, CAP, RUN)
    saved = json.loads((state / "evaluations.json").read_text())
    assert saved["jobs"][0]["metrics"]["reasons"] == ["attempt already exists"]
    assert not saved["attempts"] and len(requests) == 1


def test_explicit_authorization_and_credential(rejected, monkeypatch):
    _, state, requests, _ = rejected
    original = files(state)
    for args in [
        ARGS[:-2],
        ARGS[:2] + ARGS[3:],
        ARGS[:-1] + ["5.01"],
        ARGS[:-1] + ["4.99"],
        ARGS[:-1] + ["NaN"],
        ["--run-id", "other"],
    ]:
        with pytest.raises(SystemExit):
            recover.main(args)
    for value in ("", "\tbad", "has spaces"):
        monkeypatch.setenv("OPENAI_API_KEY", value)
        with pytest.raises(SystemExit, match="credential"):
            recover.main(ARGS)
    assert files(state) == original and len(requests) == 1


@pytest.mark.parametrize(
    "failure, reason",
    [
        (reject(), "invalid_api_key"),
        (
            httpx.Response(200, json={"object": "list", "data": []}),
            "required models missing",
        ),
        ("timeout", "timeout"),
    ],
)
def test_preflight_fails_without_hold(rejected, failure, reason):
    _, state, requests, replies = rejected
    original = files(state)
    replies.append(failure)
    with pytest.raises(SystemExit, match=reason) as error:
        recover.main(ARGS)
    assert "sensitive detail" not in str(error.value)
    assert len(requests) == 2 and requests[-1].method == "GET"
    assert requests[-1].url.path == "/v1/models" and not requests[-1].content
    assert files(state) == original


@pytest.mark.parametrize(
    "change",
    ["frozen", "lock", "usage", "reserved", "cached", "timeout", "hash", "trace"],
)
def test_refuse_inconsistent_evidence(rejected, change):
    _, state, requests, _ = rejected
    sql = {
        "frozen": "update runs set stopped=1",
        "usage": "update calls set usage='{}',cost='0'",
        "reserved": "update calls set reserved='0'",
        "cached": "insert into responses values('a','b','c','d')",
    }
    if change in sql:
        with closing(sqlite3.connect(state / "usage.sqlite")) as db, db:
            db.execute(sql[change])
    elif change == "lock":
        (state / "fingerprint").write_text("different")
    else:
        path = state / "evaluations.json"
        data = json.loads(path.read_text())
        if change == "hash":
            data["attempts"][0]["request"] = "different"
        elif change == "trace":
            data["jobs"][0]["trace"][-1]["reason"] = "timeout"
        else:
            data["attempts"][0]["status"] = "timeout"
        path.write_text(json.dumps(data))
    before = files(state)
    with pytest.raises(SystemExit):
        recover.main(ARGS)
    assert files(state) == before and len(requests) == 1


def interpretation_reply(m):
    with Store(sample=True) as db:
        header = canonical(db.bundle(m["paired"][0]).request)
    output = Interpretation(
        header=header, terms=[], required=[], requests=[], missing=[]
    )
    result = response()
    result["output"][0]["content"][0]["text"] = output.stable()
    return output, httpx.Response(200, json=result)


def test_recovery_settles_only_new_attempt(rejected):
    m, state, requests, replies = rejected
    checked = recover.review(m, RUN)
    original = files(state)
    initial = rows(state)[0]
    output, reply = interpretation_reply(m)
    # A completed retry must lead back into the original schedule. Stop the next call.
    replies.extend([models(), reply, reject()])
    with pytest.raises(SystemExit, match="authentication"):
        recover.main(ARGS)
    assert len(requests) == 4
    assert requests[2].content == requests[0].content != requests[3].content
    first, retry, following = rows(state)
    assert initial == first and first[-2:] == (None, None)
    assert retry[:3] == (checked.retry.call, checked.retry.stable(), first[2])
    assert retry[3] and Fraction(retry[4]) > 0 and following[-2:] == (None, None)
    assert (state / "fingerprint").read_bytes() == original["fingerprint"]
    assert (state / "evaluations.json").read_bytes() == original["evaluations.json"]
    records = json.loads((state / "recovery-attempts.json").read_text())
    assert [(e["attempt"], e["status"]) for e in records] == [
        (1, "completed"),
        (0, "authentication"),
    ]
    with closing(sqlite3.connect(state / "usage.sqlite")) as db:
        assert db.execute("select stream,hash,result from responses").fetchall() == [
            (checked.initial.case, records[0]["request"], output.stable())
        ]
    with pytest.raises(SystemExit, match="already started"):
        recover.main(ARGS)
    assert len(requests) == 4


def test_interrupted_recovery_never_replays(rejected):
    _, state, requests, replies = rejected
    replies.extend([models(), "timeout"])
    with pytest.raises(SystemExit, match="timeout"):
        recover.main(ARGS)
    history = rows(state)
    assert len(history) == 2 and all(r[-2:] == (None, None) for r in history)
    assert history[0][2] == history[1][2]
    with pytest.raises(SystemExit, match="already started"):
        recover.main(ARGS)
    assert len(requests) == 3


def test_duplicate_reservation_and_budget(rejected):
    m, state, requests, _ = rejected
    checked = recover.review(m, RUN)
    ledgers = [recover.RecoveryLedger(checked) for _ in range(2)]

    def reserve(ledger):
        try:
            return ledger.reserve(checked.initial)
        except Stop as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert set(pool.map(reserve, ledgers)) == {
            checked.held,
            "attempt already exists",
        }
    assert len(rows(state)) == 2
    with pytest.raises(Stop, match="original rejected attempt"):
        recover.review(m, RUN)
    used = Ledger(state / "usage.sqlite", checked.policy).totals()[checked.initial.case]
    assert used["reserved"] == 2 * checked.held and used["spent"] == 0
    successful = next(l for l in ledgers if l.retry_reserved)
    with pytest.raises(Stop, match="retry already consumed"):
        successful.reserve(checked.retry)
    assert len(requests) == 1


@pytest.mark.parametrize("rejected", [Decimal("0.04")], indirect=True)
def test_no_budget_for_second_hold(rejected):
    m, state, requests, _ = rejected
    checked = recover.review(m, RUN)
    assert checked.held < checked.policy.cap < 2 * checked.held
    original = files(state)
    with pytest.raises(SystemExit, match="insufficient authorized budget"):
        recover.main(ARGS[:-1] + ["0.04"])
    with pytest.raises(Stop, match="insufficient authorized budget"):
        recover.RecoveryLedger(checked).reserve(checked.initial)
    assert files(state) == original and len(requests) == 1


def test_complete_mock_schedule_without_replaying_first_call(rejected, capsys):
    m, state, requests, replies = rejected
    first = rows(state)[0]
    _, reply = interpretation_reply(m)
    replies.extend([models(), reply])
    refusal = response()
    refusal["output"][0]["content"] = [
        {"type": "refusal", "refusal": "offline fixture"}
    ]
    replies.extend(httpx.Response(200, json=refusal) for _ in range(54))
    recover.main(ARGS)
    assert json.loads(capsys.readouterr().out)["tasks"] == 22
    jobs = json.loads((state / "recovery.json").read_text())
    assert len(jobs["paired_checks"]) == 6 and all(
        j.get("row") is None for j in jobs["jobs"]
    )
    assert rows(state)[0] == first and len(rows(state)) <= 54
    assert [r.content for r in requests].count(requests[0].content) == 2
    assert len(rows(state)) == len(requests) - 1 == len(jobs["attempts"]) + 1


CHECK = ["--run-id", RUN, "--check-auth", "--prompt-key"]


def mock_prompt(monkeypatch, value):
    monkeypatch.setattr(recover.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(recover.getpass, "getpass", lambda _: value)


@pytest.mark.parametrize("same", [False, True])
def test_check_only_uses_entered_key(rejected, monkeypatch, capsys, same):
    _, state, requests, replies = rejected
    before = files(state)
    value = "offline-test-only" if same else "mock-replacement"
    mock_prompt(monkeypatch, value)
    replies.append(models())
    recover.main(CHECK)
    output = capsys.readouterr()
    assert "Authentication passed" in output.out
    assert ("matches" if same else "differs from") in output.out
    assert value not in output.out + output.err
    assert recover.os.getenv("OPENAI_API_KEY") == "offline-test-only"
    assert len(requests) == 2 and requests[-1].method == "GET"
    assert requests[-1].url.path == "/v1/models" and not requests[-1].content
    assert requests[-1].headers["authorization"] == "Bearer " + value
    assert files(state) == before


def test_auth_check_failure_private(rejected, monkeypatch, capsys):
    _, state, requests, replies = rejected
    before = files(state)
    mock_prompt(monkeypatch, "mock-input")
    replies.append(reject())
    with pytest.raises(SystemExit, match="invalid_api_key") as error:
        recover.main(CHECK)
    output = capsys.readouterr()
    for secret in ("mock-input", "offline-test-only", "sensitive detail"):
        assert secret not in str(error.value) + output.out + output.err
    assert files(state) == before and len(requests) == 2


def test_prompt_failure_never_uses_environment(rejected, monkeypatch):
    _, state, requests, _ = rejected
    before = files(state)
    monkeypatch.setattr(recover.sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit, match="interactive terminal"):
        recover.main(CHECK)
    for value in ("", "sk-...masked", "sk-***", "'quoted'", "OPENAI_API_KEY=mock"):
        mock_prompt(monkeypatch, value)
        with pytest.raises(SystemExit, match="credential"):
            recover.main(CHECK)

    def fail(_):
        raise recover.getpass.GetPassWarning()

    monkeypatch.setattr(recover.getpass, "getpass", fail)
    with pytest.raises(SystemExit, match="secure key entry"):
        recover.main(CHECK)
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "aUtHoRiZaTiOn: mock")
    with pytest.raises(SystemExit, match="override"):
        recover.main(CHECK)
    assert files(state) == before and len(requests) == 1


def test_identifiers_fail_locally_for_check_and_resume(rejected, monkeypatch):
    _, state, requests, _ = rejected
    before = files(state)
    for value in ("proj_", "org-", "org_", "key_", "sk-admin-"):
        mock_prompt(monkeypatch, value + "privateMarker")
        for args in (CHECK, ARGS + ["--prompt-key"]):
            with pytest.raises(SystemExit, match="No request sent") as err:
                recover.main(args)
            assert "privateMarker" not in str(err.value)
    assert files(state) == before and len(requests) == 1


def test_no_budget_or_dispatch_mode_for_auth_check(rejected):
    _, state, requests, _ = rejected
    before = files(state)
    for args in (
        CHECK + ["--execute"],
        CHECK + ["--authorized-usd", "5.00"],
        ARGS[:2] + ["--prompt-key"],
    ):
        with pytest.raises(SystemExit):
            recover.main(args)
    assert files(state) == before and len(requests) == 1


def test_prompted_resume_keeps_same_key_for_both_calls(rejected, monkeypatch):
    _, _, requests, replies = rejected
    mock_prompt(monkeypatch, "mock-replacement")
    replies.extend([models(), reject()])
    with pytest.raises(SystemExit, match="authentication"):
        recover.main(ARGS + ["--prompt-key"])
    assert [r.method for r in requests[1:]] == ["GET", "POST"]
    assert all(
        r.headers["authorization"] == "Bearer mock-replacement" for r in requests[1:]
    )
