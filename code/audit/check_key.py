"""Independent, interactive GET /v1/models. No SDK, pilot state or exported key."""

import getpass
import json
import re
import sys
import uuid
import warnings
from datetime import UTC, datetime
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def input_problem(key):
    """Return a fixed local hint only. Never include input or change its bytes."""
    if not key.strip():
        return "Empty input. Wait for the hidden prompt, paste once, then press Enter."
    if key.startswith(("OPENAI_API_KEY=", "export OPENAI_API_KEY=", "Bearer ")):
        return (
            "Shell assignment or authorization prefix detected. Paste the secret alone."
        )
    if key.startswith((".venv/bin/python ", "(cd code ")):
        return "A command was pasted. Copy the secret after the hidden prompt appears."
    if key.startswith("proj_"):
        return "This looks like a project ID. Copy the secret from the project's API Keys page."
    if key.startswith(("org-", "org_")):
        return "This looks like an organization ID. Use a project API secret."
    if key.startswith("key_"):
        return "This looks like a key ID. Use the full secret shown at creation."
    if key.startswith("sk-admin-"):
        return "This looks like an admin key. Use a regular project API secret."
    if any(marker in key for marker in ("...", "*", "…", "•")):
        return "Masked or shortened value. Use the full secret saved at creation."
    if any(c in key for c in ("'", '"', "<", ">", "`", "“", "”", "‘", "’")):
        return "Quotes or brackets detected. Paste only the secret."
    if any(c.isspace() for c in key):
        return (
            "Whitespace detected. Copy the secret again without spaces or line breaks."
        )
    if not key.isascii() or not key.isprintable():
        return "Non-ASCII or control character detected. Use the original Copy button."
    return None


def main():
    if not sys.stdin.isatty():
        raise SystemExit("Run in an interactive terminal for hidden input.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            key = getpass.getpass("OpenAI project secret (hidden) > ")
        except (getpass.GetPassWarning, EOFError, OSError, KeyboardInterrupt):
            raise SystemExit("Secure prompt unavailable or cancelled.") from None
    if problem := input_problem(key):
        raise SystemExit(f"{problem} No request sent.")

    ref = uuid.uuid4().hex
    request = Request(
        "https://api.openai.com/v1/models",
        headers={"Authorization": "Bearer " + key, "X-Client-Request-Id": ref},
        method="GET",
    )
    print(datetime.now(UTC).isoformat(timespec="seconds"), "X-Client-Request-Id", ref)
    try:
        with build_opener(NoRedirect()).open(request, timeout=15) as response:
            listing = json.load(response)
            if (
                response.status != 200
                or not isinstance(listing, dict)
                or listing.get("object") != "list"
                or not isinstance(listing.get("data"), list)
            ):
                raise SystemExit("Unexpected response. Authentication unconfirmed.")
    except HTTPError as exc:
        # Error messages can echo the key. Do not display the response body.
        with exc:
            request_id = exc.headers.get("x-request-id", "")
            if re.fullmatch(r"req_[0-9a-fA-F]{32}", request_id):
                print("x-request-id", request_id)
            reason = {
                401: "Authentication rejected",
                403: "Access denied",
                429: "Rate or quota limit",
            }.get(exc.code, "Check failed")
            raise SystemExit(
                f"HTTP {exc.code} {reason}. No inference dispatched."
            ) from None
    except (HTTPException, OSError, ValueError):
        raise SystemExit(
            "Network or response error. Authentication unconfirmed."
        ) from None
    print("HTTP 200. Model listing succeeded. No inference dispatched.")


if __name__ == "__main__":
    main()
