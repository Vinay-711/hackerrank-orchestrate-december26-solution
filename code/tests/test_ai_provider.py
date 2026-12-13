"""Official SDK against a local HTTP transport and separate scripted failure transports."""

import json
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as F
from types import SimpleNamespace as NS

import httpx2 as httpx
import openai
import pytest

from campaign.ai.contracts import Claim
from campaign.ai.provider import (
    PRICES,
    SOL,
    TERRA,
    Provider,
    ProviderFailure,
    Settings,
    request_data,
    usage_of,
)
from campaign.ledger import Ledger, Policy, Stop

cfg = Settings(model=TERRA, max_output=100)


def ledger(tmp_path, cap=1):
    return Ledger(
        tmp_path / "state",
        Policy(
            enabled=True, prices=PRICES, cap=cap, max_output=100, retries=1, run="mock"
        ),
    )


def client(fn):
    # MockTransport never opens a connection. No real credential is read.
    return openai.OpenAI(
        api_key="test-only",
        base_url="https://invalid.example/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(fn)),
    )


def send(provider, key="trial", config=cfg):
    return provider.ask(key, "parse", config, "evidence", {"term": "rule"}, Claim, ())


def response():
    return {
        "id": "mock",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": TERRA,
        "parallel_tool_calls": False,
        "tools": [],
        "tool_choice": "auto",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "id": "m",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [],
                        "text": '{"text":"brief","sources":["rule"]}',
                    }
                ],
            }
        ],
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20},
            "output_tokens": 20,
            "output_tokens_details": {"reasoning_tokens": 9},
            "total_tokens": 120,
        },
    }


def test_sdk_mock_and_resume(tmp_path):
    captured = []

    def mock(req):
        captured.append(json.loads(req.content))
        return httpx.Response(200, json=response())

    p = Provider(ledger(tmp_path), enabled=True, client=client(mock))
    assert send(p).text == "brief"
    assert captured[0]["store"] is False and captured[0]["text"]["format"]["strict"]
    assert p.events[0]["provider_status"] == "completed"
    assert p.events[0]["output_token_limit"] == cfg.max_output
    assert p.events[0]["reasoning_tokens"] == 9
    assert p.events[0]["nonreasoning_output_tokens"] == 11
    assert p.events[0]["usage"] == {
        "ordinary_input": 50,
        "cached_input": 30,
        "write_input": 20,
        "output": 20,
    }
    assert F(p.events[0]["cost"]) == F(1765, 10000000)
    resumed = Provider(ledger(tmp_path), enabled=True, client=client(mock))
    assert send(resumed).text == "brief" and len(captured) == 1
    with pytest.raises(Stop):
        send(resumed, config=Settings(model=SOL, max_output=100))


@pytest.mark.parametrize(
    "status,expected",
    [
        ("incomplete", "incomplete"),
        ("failed", "failed_response"),
        ("refusal", "refusal"),
        ("malformed", "malformed_output"),
    ],
)
def test_bad_output_billed(tmp_path, status, expected):
    data = response()
    if status == "refusal":
        data["output"][0]["content"] = [{"type": "refusal", "refusal": "cannot"}]
    elif status == "malformed":
        data["output"][0]["content"][0]["text"] = "{bad"
    else:
        data["status"] = status
    p = Provider(
        ledger(tmp_path),
        enabled=True,
        client=client(lambda req: httpx.Response(200, json=data)),
    )
    with pytest.raises(ProviderFailure, match=expected):
        send(p)
    assert p.ledger.totals()["trial.parse"]["spent"] > 0


def test_rate_retry(tmp_path):
    sequence = [429, 200]

    def mock(req):
        status = sequence.pop(0)
        return httpx.Response(
            status,
            json=response() if status == 200 else {"error": {"message": "retry"}},
        )

    p = Provider(
        ledger(tmp_path), enabled=True, client=client(mock), sleep=lambda n: None
    )
    assert send(p).text == "brief"
    assert [e["status"] for e in p.events] == ["rate_limit", "completed"]
    assert p.ledger.totals()["trial.parse"]["reserved"] > 0


def test_interruption(tmp_path):
    def fail(req):
        raise httpx.ReadTimeout("timeout", request=req)

    p = Provider(
        ledger(tmp_path), enabled=True, client=client(fail), sleep=lambda n: None
    )
    with pytest.raises(ProviderFailure, match="timeout"):
        send(p)
    assert len(p.events) == 2
    with pytest.raises(Stop):
        send(Provider(ledger(tmp_path), enabled=True, client=p.client))


def test_disabled_and_budget(tmp_path):
    with pytest.raises(Stop):
        send(Provider())
    p = Provider(ledger(tmp_path, 0), enabled=True, client=NS())
    with pytest.raises(Stop):
        send(p)
    with pytest.raises(ProviderFailure):
        send(p, config=Settings(model=TERRA, input_limit=1))
    with pytest.raises(ValueError):
        Settings(model=SOL, effort="none")
    with pytest.raises(ValueError):
        Settings(model="unknown")
    with pytest.raises(ValueError):
        Settings(model=TERRA, max_output=128001)


def test_concurrent(tmp_path):
    _, bound = request_data(cfg, "evidence", {"term": "rule"}, Claim, ())
    cap = (bound * 1.25 + 500) / 1000000
    p = Provider(
        ledger(tmp_path, cap),
        enabled=True,
        client=client(lambda req: httpx.Response(200, json=response())),
    )

    def book(i):
        try:
            return bool(send(p, str(i)))
        except Stop:
            return False

    with ThreadPoolExecutor(6) as pool:
        assert sum(pool.map(book, range(8))) == 1


def test_usage_missing():
    with pytest.raises(ProviderFailure):
        usage_of(NS(usage=None))
    assert (
        usage_of(
            NS(usage=NS(input_tokens=30, input_tokens_details=None, output_tokens=2))
        ).write_input
        == 30
    )
    with pytest.raises(ProviderFailure):
        usage_of(
            NS(
                usage=NS(
                    input_tokens=30,
                    input_tokens_details=NS(cached_tokens=45, cache_write_tokens=0),
                    output_tokens=2,
                )
            )
        )


@pytest.mark.parametrize(
    "reason,recorded",
    [
        ("max_output_tokens", "max_output_tokens"),
        ("content_filter", "content_filter"),
        ("unexpected detail", "unreported"),
        (None, "unreported"),
    ],
)
def test_incomplete_reason_is_sanitized_and_settled(tmp_path, reason, recorded):
    data = response()
    data.update(
        status="incomplete", incomplete_details={"reason": reason} if reason else None
    )
    p = Provider(
        ledger(tmp_path),
        enabled=True,
        client=client(lambda req: httpx.Response(200, json=data)),
    )
    with pytest.raises(ProviderFailure, match="^incomplete$"):
        send(p)
    (event,) = p.events
    assert event["incomplete_reason"] == recorded
    assert event["status"] == "incomplete"
    assert p.ledger.totals()["trial.parse"]["spent"] > 0
    assert p.ledger.totals()["trial.parse"]["reserved"] == 0
    with p.ledger.transaction() as db:
        assert db.execute("select count(*) from responses").fetchone()[0] == 0
