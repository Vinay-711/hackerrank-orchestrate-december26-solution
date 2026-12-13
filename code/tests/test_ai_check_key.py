"""No network. Exercise the standard library opener through a synthetic HTTPS handler."""

from email.message import Message
from io import BytesIO
from urllib.request import HTTPSHandler
from urllib.response import addinfourl

import pytest

from audit import check_key


@pytest.mark.parametrize("status", [200, 401, 302, 403])
def test_single_private_get(monkeypatch, capsys, status):
    monkeypatch.setenv("OPENAI_API_KEY", "other-test-value")
    monkeypatch.setattr(check_key.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(check_key.getpass, "getpass", lambda _: "test-prompt-value")
    seen = []
    ref = "req_" + "a" * 32

    def send(handler, req):
        assert not seen
        seen.append(req)
        assert req.full_url == "https://api.openai.com/v1/models"
        assert req.get_method() == "GET" and req.data is None
        assert req.get_header("Authorization") == "Bearer test-prompt-value"
        headers = Message()
        headers["x-request-id"] = ref if status == 401 else "test-prompt-value"
        if status == 302:
            headers["Location"] = "https://invalid.example/"
        data = b'{"object":"list","data":[]}' if status == 200 else b"test-prompt-value"
        reply = addinfourl(BytesIO(data), headers, req.full_url, status)
        reply.msg = "test-prompt-value"
        return reply

    monkeypatch.setattr(HTTPSHandler, "https_open", send)
    if status == 200:
        check_key.main()
        text = ""
    else:
        with pytest.raises(SystemExit, match=f"HTTP {status}") as err:
            check_key.main()
        text = str(err.value)
    out = capsys.readouterr()
    text += out.out + out.err
    assert len(seen) == 1 and seen[0].get_header("X-client-request-id") in text
    assert (ref in text) == (status == 401)
    assert "test-prompt-value" not in text and "other-test-value" not in text
    assert f"HTTP {status}" in text


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("", "Empty input"),
        ("proj_privateMarker", "project ID"),
        ("org-privateMarker", "organization ID"),
        ("org_privateMarker", "organization ID"),
        ("key_privateMarker", "key ID"),
        ("sk-admin-privateMarker", "admin key"),
        ("privateMarker...xyz", "Masked"),
        ("privateMarker…xyz", "Masked"),
        ("privateMarker***", "Masked"),
        ("privateMarker\u00a0", "Whitespace"),
        ("privateMarker\u200b", "Non-ASCII"),
        ('"privateMarker"', "Quotes"),
        ("OPENAI_API_KEY=privateMarker", "assignment"),
        ("Bearer privateMarker", "authorization prefix"),
        (".venv/bin/python privateMarker", "command was pasted"),
    ],
)
def test_wrong_input_stops_before_network(monkeypatch, capsys, bad, reason):
    monkeypatch.setattr(check_key.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(check_key.getpass, "getpass", lambda _: bad)
    monkeypatch.setattr(
        check_key, "build_opener", lambda *_: pytest.fail("unexpected network")
    )
    with pytest.raises(SystemExit, match="No request sent") as err:
        check_key.main()
    assert reason in str(err.value)
    output = capsys.readouterr()
    assert "privateMarker" not in str(err.value) + output.out + output.err


def test_project_secret_and_project_id_are_distinct():
    assert check_key.input_problem("sk-proj-synthetic_input") is None
    assert "project ID" in check_key.input_problem("proj_synthetic_input")
