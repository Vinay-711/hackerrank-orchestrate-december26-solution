"""Stage the official files from a complete production run and reviewed traces."""

import argparse
import csv
import io
import json
import re
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from audit.samples import evaluate_batch
from campaign.ai.output import HEADER, reject_constant
from campaign.batch import ROOT
from campaign.evidence import Store

SECRET = re.compile(
    rb"sk-(?:proj-)?[A-Za-z0-9_-]{24,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def clean(data):
    if SECRET.search(data):
        raise ValueError("possible credential in submission input")
    return data


TRACE_SECRET = re.compile(
    rb"sk-(?:proj-)?[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9_]{20,}|"
    rb"github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]+|"
    rb"(?:Bearer|bearer)\s+[A-Za-z0-9._~+/=-]{16,}|"
    rb"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
)
TRACE_KINDS = {
    "message",
    "custom_tool_call",
    "custom_tool_call_output",
    "function_call",
    "function_call_output",
}


def stage_codex_trace(source):
    """Copy visible challenge-session records for review after the session closes."""
    target = ROOT.parent / "agent-trace" / "codex" / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    omitted = Counter()
    with source.open("rb") as origin, target.open("xb") as output:
        for line in origin:
            record = json.loads(line)
            payload = record.get("payload", {})
            kind = payload.get("type")
            if record.get("type") != "response_item" or kind not in TRACE_KINDS:
                omitted["nonvisible_records"] += 1
                continue
            if kind == "message" and payload.get("role") not in {"user", "assistant"}:
                omitted["internal_messages"] += 1
                continue
            for part in payload.get("content") or ():
                if isinstance(part, dict) and part.get("type") in {
                    "input_image",
                    "input_audio",
                    "output_image",
                }:
                    part.clear()
                    part.update(
                        type="text",
                        text="[Media attachment omitted from the staged trace.]",
                    )
                    omitted["media"] += 1
            line = json.dumps(record, ensure_ascii=False).encode("utf-8")
            line, count = TRACE_SECRET.subn(b"[credential redacted]", line)
            omitted["credential_patterns"] += count
            output.write(clean(line) + b"\n")
    if not target.stat().st_size:
        raise ValueError("no visible coding-agent records in the selected trace")
    return {
        "staged_trace": str(target),
        "omissions": omitted,
        "manual_review_required": True,
    }


def validate_official_csv(data, expected):
    if b"\r" in data:
        raise ValueError("output.csv requires LF line endings")
    rows = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    if tuple(rows.fieldnames or ()) != HEADER:
        raise ValueError("wrong official CSV header")
    seen = set()
    for row in rows:
        key = row["case_id"]
        if key in seen or key not in expected or set(row) != set(HEADER):
            raise ValueError("unexpected or duplicate scored row")
        seen.add(key)
        for name in HEADER:
            if name.endswith("_json"):
                cell = row[name]
                items = json.loads(cell, parse_constant=reject_constant)
                if (
                    "\n" in cell
                    or not isinstance(items, list)
                    or not all(isinstance(x, dict) for x in items)
                ):
                    raise ValueError(f"{key} has an invalid JSON-array cell")
    if seen != expected:
        raise ValueError(
            f"output.csv has {len(seen)} of {len(expected)} expected scored IDs"
        )


class PackageBlocked(ValueError):
    """A release prerequisite is missing."""


def stage(directory, trace_path=None, *, diagnostic=False):
    if not (directory / "manifest.json").is_file():
        raise PackageBlocked(
            "No complete release run exists. Recovery creates the release manifest "
            "only for complete runs. Use the generated run directory for offline production."
        )
    result = evaluate_batch(directory)
    checks, usage = result["independent_checks"], result["batch"]
    generated = usage.get("release_status") == "generated"
    with Store() as store:
        expected = set(store.requests)
    flags = (
        "allocation",
        "budget",
        "metrics",
        "source_integrity",
        "archived_comparison_coverage",
    )
    provenance_path = directory / "recovery_provenance.json"
    recovered = usage.get("verified_recovery_predictions", 0)
    if recovered and not provenance_path.is_file():
        raise ValueError("recovered rows require authenticated provenance")
    if diagnostic != (usage.get("release_status") == "diagnostic"):
        raise PackageBlocked(
            "Diagnostic and final release runs must be packaged separately."
        )
    emitted = {
        key
        for key, verdict in checks.items()
        if verdict.get("release") != "no candidate row"
    }
    if (
        set(checks) != expected
        or not emitted
        or (
            not generated
            and any(
                checks[k].get("numeric_verification") != "PASS"
                or any(checks[k].get(f) is not True for f in flags)
                for k in emitted
            )
        )
        or (
            generated
            and (
                usage["generated"] != len(emitted)
                or any(
                    checks[k].get("verdict") not in {"PASS", "REVIEW", "FAIL"}
                    for k in emitted
                )
            )
        )
        or (
            not generated
            and usage["complete_live_predictions"] + recovered != len(emitted)
        )
        or (not diagnostic and emitted != expected)
    ):
        raise PackageBlocked(
            "Packaging requires 500 independently checked scored rows."
            if not diagnostic
            else "The diagnostic rows must match their independent evaluations."
        )
    csv_data = clean((directory / "output.csv").read_bytes())
    validate_official_csv(csv_data, emitted)
    if not generated and csv_data != (directory / "verified_rows.csv").read_bytes():
        raise ValueError("output differs from verified CSV")
    provenance = None
    if provenance_path.is_file():
        provenance = clean(provenance_path.read_bytes())
        details = json.loads(provenance)
        if details["verified_csv_sha256"] != sha256(csv_data).hexdigest() or details[
            "summary"
        ]["independently_checked_rows"] != len(emitted):
            raise ValueError("recovery provenance differs from the verified CSV")
    with_transcript = not diagnostic and (not generated or trace_path is not None)
    if with_transcript:
        if trace_path is None or not trace_path.is_file():
            raise PackageBlocked("The reviewed coding-agent trace ZIP is missing.")
        with ZipFile(trace_path) as inner:
            files = [f for f in inner.infolist() if not f.is_dir()]
            if not files or sum(f.file_size for f in files) > 150_000_000:
                raise ValueError("provide a reviewed, bounded coding-agent trace ZIP")
            for f in files:
                path = Path(f.filename)
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or path.suffix not in {".jsonl", ".json", ".txt", ".md"}
                ):
                    raise ValueError("only reviewed text trace files are supported")
                clean(inner.read(f))
    log = clean((ROOT.parent / "log.txt").read_bytes()) if with_transcript else None
    target = ROOT.parent / (
        "submission-preflight" if diagnostic else "submission-stage"
    )
    target.mkdir()
    with ZipFile(target / "code.zip", "x", ZIP_DEFLATED) as z:
        for package in ("campaign", "audit"):
            for p in sorted((ROOT / package).rglob("*.py")):
                z.writestr(str(p.relative_to(ROOT)), clean(p.read_bytes()))
        z.writestr(
            "campaign/ai/observations.json",
            clean((ROOT / "campaign/ai/observations.json").read_bytes()),
        )
        z.writestr("requirements.txt", clean((ROOT / "requirements.txt").read_bytes()))
        if generated:
            z.writestr(
                "config.example.json",
                json.dumps(
                    {
                        "saved_stages": "evaluation/traces",
                        "destination": "../reproduced",
                        "model": usage["model"],
                        "network_required": False,
                        "limits": json.loads((directory / "manifest.json").read_text())[
                            "limits"
                        ],
                    },
                    indent=2,
                ),
            )
            z.writestr(
                "evaluation/traces/manifest.json",
                clean((directory / "manifest.json").read_bytes()),
            )
            z.writestr(
                "evaluation/traces/usage.json",
                clean((directory / "usage.json").read_bytes()),
            )
            z.writestr(
                "evaluation/checks.json",
                clean(json.dumps(checks, ensure_ascii=False).encode()),
            )
            z.writestr(
                "README.md",
                """# Campaign planner

Extract into code/ alongside the supplied dataset/ directory at the project root. Use Python 3.12 with ffmpeg and ffprobe on PATH. From code/ create a virtual environment with `python3.12 -m venv ../.venv` and run `../.venv/bin/python -m pip install -r requirements.txt`.

Reproduce in a fresh directory from code/ with
```sh
../.venv/bin/python -B -m campaign.batch --offline-production evaluation/traces --destination ../reproduced
```
The generated file is ../reproduced/output.csv. Evaluate with `../.venv/bin/python -B -m audit.samples --evaluate-batch ../reproduced`.

The offline provider uses saved model-stage outputs keyed by case evidence, model, prompt version and payload hash. It never reads prediction fields to choose a plan. The agent re-queries the supplied databases, checks report cutoffs and reconciles the interpreted constraints. When the reasoning chain cannot complete, the agent uses the supported subset of request terms, solves the constrained allocation and renders observed metrics, creative references and trial arms. The asset observation index contains descriptions of locally inspected frames. The tool verifies the original and rendered SHA-256, gallery index, crop and served time before reuse. Visual matching is provisional. The comparison tool checks assignment and pooling before reporting a contrast. Future test costs stay separate from rollout spend.

Evaluation recomputes the plan, checks evidence retrieval, numeric constraints, comparisons and test terms, and preserves unresolved concerns. PASS covers automated checks only. REVIEW indicates uncertainty, including heuristic interpretations and visual clearance. FAIL identifies failed checks. The archive reports the historical inference costs including retries separately from this zero-call replay. Hosted outputs can vary. Video decoding differences can invalidate a cached view.
""",
            )
        else:
            z.writestr(
                "README.md",
                (
                    (
                        "# Diagnostic package — incomplete scored coverage\n\n"
                        if diagnostic
                        else ""
                    )
                    + "# Production campaign agent\n\nExtract into code/ beside the supplied dataset/. "
                    "Install requirements.txt into ../.venv and install ffmpeg and ffprobe. From code/ "
                    "run `../.venv/bin/python -B -m campaign.batch --production --execute "
                    "--authorized-usd <authorized-budget>`.\n\n"
                    "The agent retrieves cutoff-aware records, checks comparisons, solves allocations and "
                    "validates citations. Hosted generation can vary and incurs charges. "
                    "Run audit.samples --evaluate-batch with the run directory for independent checks. "
                    "Exact recovery replay requires the original settled ledger, response checkpoints, "
                    "and baseline candidate inventory from the generating workspace.\n"
                ),
            )
        z.writestr(
            "evaluation/evaluation.md",
            "# Automated scored checks\n\n"
            + "\n".join(
                (
                    f"- {key} — {checks[key]['verdict']}. {checks[key]['steps']} "
                    + " | ".join(
                        str(r).replace("\n", " ") for r in checks[key]["reasons"]
                    )
                    if generated
                    else f"- {key} — PASS budget, allocations, metrics, sources and comparison coverage. Qualitative review pending."
                    if key in emitted
                    else f"- {key} — REVIEW_REQUIRED. No independently verified prediction."
                )
                for key in sorted(checks)
            )
            + "\n",
        )
        z.writestr(
            "evaluation/usage_report.md",
            "# Production usage\n\n```json\n"
            + json.dumps({k: v for k, v in usage.items() if k != "cases"}, indent=2)
            + "\n```\n",
        )
        if provenance is not None:
            z.writestr("evaluation/recovery_provenance.json", provenance)
        for key in sorted(checks):
            for path in sorted(directory.glob(f"{key}.r[01].json")):
                z.writestr(f"evaluation/traces/{path.name}", clean(path.read_bytes()))
    if with_transcript:
        with ZipFile(target / "chat_transcript.zip", "x", ZIP_DEFLATED) as z:
            z.writestr("log.txt", log)
            z.write(trace_path, "agent-trace.zip")
    (target / "output.csv").write_bytes(csv_data)
    for path in target.iterdir():
        if path.stat().st_size > 50_000_000:
            raise ValueError(f"{path.name} exceeds the submission size limit")
        if path.suffix == ".zip":
            with ZipFile(path) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"{path.name} has a damaged member")
    return target


def publish_local(source):
    names = ("output.csv", "code.zip")
    if (source / "chat_transcript.zip").is_file():
        names += ("chat_transcript.zip",)
    if any((ROOT.parent / name).exists() for name in names):
        raise ValueError("repository root already has a submission artifact")
    for name in names:
        with (source / name).open("rb") as src, (ROOT.parent / name).open("xb") as dst:
            shutil.copyfileobj(src, dst)
    return ROOT.parent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path)
    mode.add_argument("--stage-codex-trace", type=Path)
    parser.add_argument("--reviewed-trace-zip", type=Path)
    parser.add_argument("--publish-local", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    if args.stage_codex_trace:
        if args.reviewed_trace_zip or args.publish_local or args.diagnostic:
            parser.error("trace staging and packaging use separate commands")
        print(json.dumps(stage_codex_trace(args.stage_codex_trace)))
    else:
        if args.diagnostic and (args.publish_local or args.reviewed_trace_zip):
            parser.error("diagnostic packages stay in submission-preflight")
        try:
            directory = stage(
                args.run, args.reviewed_trace_zip, diagnostic=args.diagnostic
            )
        except PackageBlocked as exc:
            parser.exit(1, f"Packaging blocked. {exc}\n")
        print(publish_local(directory) if args.publish_local else directory)
