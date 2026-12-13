"""Build the offline report set. Only this reporting layer joins research labels."""

import json
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from . import reference, samples
from .coverage import scan

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
LABELS = ROOT / "research"


def report(name, heading, *paragraphs):
    text = "\n\n".join(["# " + heading, *paragraphs])
    (OUT / (name + ".md")).write_text(text.strip() + "\n", encoding="utf8")


def table(columns, rows):
    def row(items):
        return "| " + " | ".join(str(x).replace("|", "/") for x in items) + " |"

    return "\n".join([row(columns), row(["---"] * len(columns)), *map(row, rows)])


def checks():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "report.xml"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-W",
                "error",
                "tests",
                "--junitxml",
                str(path),
            ],
            cwd=ROOT,
            check=True,
        )
        cases = list(ET.parse(path).iter("testcase"))
        if not cases or any(
            r.find(k) is not None
            for r in cases
            for k in ["failure", "error", "skipped"]
        ):
            raise RuntimeError("not a clean test run")
        tests = defaultdict(list)
        for r in cases:
            tests[r.attrib["classname"].split(".")[-1]].append(r.attrib["name"])
        return tests


def mutations(tests):
    mutations = tests["test_mutations"]
    tags = tests["test_tags"]
    overlap = json.loads((LABELS / "family_overlap.json").read_text())
    names = sorted(k for k, v in overlap.items() if not v[k][1])
    normalize = lambda k: "test_" + re.sub("[^a-z0-9]+", "_", k.lower())
    if {normalize(k) for k in names} != set(tags) or len(mutations) < 30:
        raise ValueError("missing adversarial coverage")
    report(
        "mutation_results",
        "Adversarial checks",
        f"{len(mutations)} requested input and output mutations triggered their expected behavior. These are explicit fault scenarios with assertions, not a source-code mutation score. Test names below come from the successful pytest run.",
        table(["Scenario", "Assertion result"], [(k, "PASS") for k in mutations]),
        f"The {len(names)} additional scenarios below cover every Phase 2 tag without a worked example. They test arithmetic, evidence boundaries or deferral. They do not establish semantic or visual quality.",
        table(
            ["Evidence tag", "Synthetic test", "Result"],
            [(k, normalize(k), "PASS") for k in names],
        ),
        "Run make unit in code/. See tests/test_mutations.py and tests/test_tags.py for fixtures and expected behavior.",
    )
    return len(mutations), len(names)


# Qualitative assessment of the remaining integration work, never read by campaign.
GAPS = {
    "segment breakdown": "Check the requested strata and eligibility narrative.",
    "minimum evidence": "Confirm which alternatives the threshold describes.",
    "archive benchmark": "Check benchmark definitions and relevance of partial funnels.",
    "variant efficiency": "Validate the per-dollar projection assumption.",
    "deck attribution": "Separate deck claims from observed support.",
    "local capacity": "Interpret operational units and substitutability.",
    "element attribution": "Confirm controls, offer and which change is identifiable.",
    "served trial and retest": "Inspect the served interval and preserve the approved cue.",
    "zero-trigger test": "Confirm the follow-up trigger and distinguish an open cohort.",
    "placement cue": "Ground the required cue in approved placement evidence.",
    "peer inspiration": "Verify the cited peer detail and transfer limitations.",
    "shared cap and draft": "Confirm draft authorization and separate the proposed test.",
    "trial transfer": "Check whether the experimental population can transfer.",
    "market split and draft": "Validate geographic scope and draft controls.",
    "priced test": "Validate the test design after the rollout balance is known.",
    "assignment audit": "Connect reconciled arms to rollout options without duplicating deliveries.",
    "funnel reconciliation": "Map requested funnel stages and verify event definitions.",
    "signed placement": "Verify the exact authorized copy or asset and time interval.",
    "fixed volume": "Confirm price, indivisibility and whole outcome projection.",
    "fixed economics": "Confirm the incentive basis of each signed reservation.",
    "audit floor": "Confirm the audited population and supersession wording.",
    "signed unit terms": "Verify the per-product financial mapping and embedded credits.",
    "slot feasibility": "Confirm the result date and slot alternatives after rollout.",
    "signed reconciliation": "Confirm that the signed population governs the requested window.",
    "fixed portfolio": "Verify the entire fixed menu and account-wide guardrail.",
    "render authorization": "Validate crop coordinates against the delivered asset and approval.",
    "translation trial": "Check translation equivalence and control claims.",
    "bounded audit": "Verify the fixed binary cohort and maximum per unresolved unit.",
    "original brief": "Ground the proposed concept and authorized adaptation in evidence.",
}


def families(cases):
    inventory = json.loads((LABELS / "request_inventory.json").read_text())
    text = (
        (LABELS / "request_taxonomy.md")
        .read_text()
        .split("## Primary tasks")[1]
        .split("\n## ")[0]
    )
    hard = {
        r.split("|")[1].strip()
        for r in text.splitlines()
        if r.startswith("|") and r.split("|")[-2].strip() == "—"
    }
    groups = defaultdict(list)
    if {r["case_id"] for r in inventory} != set(cases) or len(inventory) != len(cases):
        raise ValueError("label join")
    for item in inventory:
        groups[item["primary_task"]].append((cases[item["case_id"]], item))
    if set(groups) != set(GAPS):
        raise ValueError("update integration assessments")
    rows = []
    totals = Counter()
    for group, gap in GAPS.items():
        data = groups[group]
        count = len(data)
        priority = sum(i["visual_triage"] == "priority" for _, i in data)
        conditional = sum(i["visual_triage"] == "verify if material" for _, i in data)
        manual = sum(v["manual"] for v, i in data)
        eng = group in (
            "assignment audit",
            "render authorization",
            "served trial and retest",
            "signed placement",
            "placement cue",
            "peer inspiration",
            "original brief",
        )
        options = sum(bool(v["options"]) for v, i in data)
        rows.append(
            (
                group,
                "yes" if group in hard else "—",
                count,
                sum(v["checked"] for v, i in data),
                options,
                0,
                count,
                count,
                priority,
                conditional,
                manual,
                "yes" if eng else "—",
                gap,
            )
        )
        totals.update(
            all=count,
            priority=priority,
            conditional=conditional,
            engineering=eng,
            manual=manual,
        )
        if group in hard:
            totals.update(
                difficult=count,
                difficult_groups=1,
                difficult_with_options=options,
                difficult_manual=manual,
                difficult_metrics=sum(v["checked"] for v, i in data),
                difficult_visual=priority,
                difficult_conditional=conditional,
            )
    report(
        "family_coverage",
        "Family coverage and pending interpretation",
        f"All {totals['all']} scored inputs were scanned before joining analyst labels. The {totals['difficult_groups']} families marked difficult have no close worked analogue. Their {totals['difficult']} bundles produced {totals['difficult_metrics']} checked delivery rows and {totals['difficult_with_options']} requests with at least one mechanically admissible option. {totals['difficult_manual']} need manual triage, {totals['difficult_visual']} have priority visual review and {totals['difficult_conditional']} have conditional visual review.",
        "Full means a complete release-ready answer. Partial means the evidence, arithmetic and constraint construction ran. With options counts requests with at least one provisionally supported option, before natural-language and creative review. No scored problem was solved. AI marks planned interpretation, not a competition requirement. Visual and conditional columns reuse the Phase 2 triage, not a completed inspection. Manual flags assignment, repeated placement or capacity ambiguity. Engineering flags additional family-specific pooling or media integration beyond the common interpreter, evaluator and output work. Counts overlap.",
        table(
            [
                "Family",
                "Difficult",
                "Requests",
                "Rows",
                "With options",
                "Full",
                "Partial",
                "AI",
                "Visual",
                "Conditional",
                "Manual",
                "Engineering",
                "Remaining check",
            ],
            rows,
        ),
        "Analyst annotations come from ../research/request_inventory.json and the first table in ../research/request_taxonomy.md. No family labels enter retrieval, arithmetic or compilation. These categories are internal, not scoring weights.",
    )
    return totals, len(groups)


def main():
    OUT.mkdir(exist_ok=True)
    tests = checks()
    total = sum(map(len, tests.values()))
    n = reference.check()
    scored, cases, trial = scan()
    sample, _, other = scan(True)
    stats, misses = samples.run()
    if misses:
        raise ValueError("sample mismatch")
    both = scored + sample
    m, tags = mutations(tests)
    f, groups = families(cases)

    def compare(labels):
        return table(
            ["Measure", "Scored", "Worked"], [(k, scored[k], sample[k]) for k in labels]
        )

    report(
        "retrieval_audit",
        "Read-only retrieval",
        "The store uses eight immutable SQLite attachments, bound values, explicit identity checks and scoped queries. A separate integration test scanned the production package without worked keys, research, analysis modules or sample inputs. All referenced media paths resolved. No pixel-level assessment was performed.",
        compare(
            [
                "loaded",
                "bundles",
                "scopes",
                "eligible scopes",
                "observations",
                "eligible observations",
                "eligible pairs",
                "peer views",
                "media",
                "missing secondary",
                "eligible missing secondary",
                "approval IDs",
                "clearance",
                "source PASS",
            ]
        ),
        "Media counts are unique files across the ad catalog. Peer views count same-campaign history visible to each request, so repeated peer records can appear across requests. Peer records never enter client options. Approval IDs count distinct selected limits per request. Clearance counts delivery uses of those limits. A missing secondary report never establishes ineligibility.",
        "Each cache belongs to a store and keys the request, definitions, activation date and a private digest of input tables, briefs and request file. Immutable source changes trigger a reopen requirement. Media content is not cached. Full record provenance stays local. compact() omits peer context by default.",
        "The source verifier checks selection and relationships against visible snapshots. The separate date audit compares visible ID sets to independent database queries. These checks cannot establish the client meaning of a sentence or image.",
    )
    report(
        "temporal_audit",
        "Temporal checks",
        compare(
            [
                "hidden outcome_reports",
                "hidden secondary_reports",
                "hidden ad_limits",
                "later effective",
                "dashboard",
                "superseding pending",
                "primary confirmed",
                "primary pending",
                "primary unavailable",
                "guard confirmed",
                "guard pending",
                "guard unavailable",
                "settled zeros",
            ]
        ),
        "Counts use client scopes only. Hidden means reported after the inclusive cutoff. Later effective means published by cutoff but not yet in force. The scanner checks every visible report set, checks hidden IDs are absent and checks that later-effective approvals were never selected. Rejection metadata inside production contains visible alternatives only.",
        "Match delivery, outcome stage, event or secondary metric and any specified population/window. Prefer signed reconciliations and same-day finals over weaker records. A current pending audit supersedes an older settled secondary row. Conflicting equal-priority versions require review. Publication does not imply maturity. A future quote is evaluated separately from rollout clearance.",
        "Authority parsing covers observed forms. New contractual wording, expiry, independent concurrent obligations and unstructured window definitions require interpretation. An as-of cutoff is distinct from the decision and result deadlines.",
    )
    report(
        "metric_validation",
        "Exact arithmetic checks",
        compare(
            [
                "cost_per_outcome",
                "net_value",
                "max_confirmed_outcomes",
                "metric checks",
                "primary numeric",
                "secondary numeric",
                "yield numeric",
                "missing margin",
                "eligible missing margin",
            ]
        ),
        f"The independent path agreed on {both['metric checks']} delivery checks including absences and pending statuses. For scored inputs, {scored['settled zeros']} confirmed zeros make cost per unit undefined and {scored['missing margin']} ineligible records lack applicable unit economics. Unsupported values remain absent. These are internal consistency checks, not accuracy against hidden answers.",
        "Cost divides historical USD by settled qualifying units. Yield reverses that ratio. Count preserves the event-specific retained, fulfilled or confirmed definition. Net multiplies settled units by the signed per-unit amount after any applicable incentive and deducts spend once. Embedded credits are preserved. Forecasts are labeled separately.",
        "Rates divide summed compatible event counts by summed bases and scale by 100. Thresholds use exact rational values, including equality. The display layer uses half-even rounding at two decimals. A zero base is undefined. A missing numerator is unavailable or pending under its settlement schedule.",
        f"Worked key comparison matched {stats['primary']}/{stats['pairs']} primary and {stats['secondary']}/{stats['pairs']} secondary fields including units, names, status and displayed values. See sample_regression.md.",
    )
    report(
        "optimizer_validation",
        "Allocation and independent verification",
        compare(
            [
                "compiled",
                "options",
                "supported options",
                "has options",
                "without options",
                "null scopes",
                "zero scopes",
                "null cases",
                "insufficient",
                "shared",
                "minimum",
                "fixed",
                "economics",
                "quotes",
                "bounds",
                "manual",
            ]
        ),
        "Options include blocked observations or explicit booking alternatives. Supported options pass mechanical filters before joint constraints and semantic review. Insufficient counts requests with all eligible scope ceilings specified and a sum below budget. Missing ceilings contribute no invented USD row. All other restrictions still apply.",
        "For each fixed, minimum or exclusive choice, the solver considers box endpoints and solves active coupled constraints over free variables by rational elimination. Every bounded linear optimum has an optimal vertex. The positive-count cost ratio on a segment is a count-weighted average of endpoint ratios, with zero spend contributing no weight. The solver retains abstention when unsupported. No currency grid is imposed. Subcent plans require review before publication.",
        "Divisible efficiency is a historical extrapolation assumption for supported spend. A literal ratio objective is separate. Net maximizes projected contribution and breaks ties in favor of less spend. Yield uses the same thrift rule. Equal ratios prefer more supported outcomes. Remaining ties favor earlier stable option identifiers for reproducibility. Fixed volume and economics floor projected units only under explicit terms. Portfolio guardrails combine projected counts, not percentages.",
        f"{n}/{n} small mixed problems matched a separate exhaustive oracle over integral box and sum constraints. A separate deterministic Hypothesis property checks nonintegral optima by pairwise line intersections with up to 120 generated examples. A greedy counterexample, aggregate boundaries, overlap and cent reconciliation also passed. This is not a proof for arbitrary language or unseen booking terms.",
        f"{stats['arithmetic']}/{stats['cases']} worked plans passed independent mechanical verification. No scored allocation was selected, optimized or written.",
    )
    report(
        "experiment_validation",
        "Experiment evidence and arithmetic",
        compare(
            [
                "comparisons",
                "arms",
                "memberships",
                "randomized",
                "calculated arms",
                "trial review",
                "pending primary trials",
                "pending secondary trials",
                "direct prices",
                "direct fees",
                "scheduled cases",
                "slots",
                "timely slots",
                "sufficient slots",
            ]
        ),
        "Every observed membership was retained. Descriptive summaries require comparable definitions and compatible cohorts. A narrowly changed randomized comparison is only a candidate for isolation. Controls, delivery changes and offer terms still need review. No significance threshold or causal guarantee is inferred.",
        table(
            ["Trial classification", "Count"],
            [
                (k.removeprefix("grade "), both[k])
                for k in sorted(both)
                if k.startswith("grade ")
            ],
        ),
        "Multi-delivery arm review",
        table(
            ["Trial", "Arm", "Source deliveries", "Pooling", "Caution"], trial + other
        ),
        "Confounded and open-reconciliation arms remain unpooled. Conditional summaries require uniqueness confirmation. Confirmed return corrections are already reflected in retained counts. Exact fixed-cohort bounds require a fixed denominator, a measured count and at most one event per unresolved unit. No imputation is made.",
        "Direct prices specify a per-arm floor and any one-time setup. Scheduled slots use the slower parallel arm, ceiling division by throughput, sufficient supply, a day-zero start and full reporting lag. Explicit total media quotes remain unsplit. The independent check uses zero rollout only as an arithmetic fixture. Timeliness and supply are separate counts. No scored affordability or test choice is claimed. Future fees do not change rollout reconciliation.",
    )
    report(
        "sample_regression",
        "Worked-example evaluation",
        "The harness freezes the 37 sample reconstructions before opening sample_output.csv. Comparisons use exact scope and variant keys, not array position. The production package never reads the answer file.",
        table(
            ["Check", "Matches", "Total"],
            [
                (label, stats[k], stats[base])
                for label, k, base in [
                    ("Eligible metric keys", "metric_coverage", "cases"),
                    ("Primary fields", "primary", "pairs"),
                    ("Secondary fields", "secondary", "pairs"),
                    ("Guardrail including pending", "guard", "pairs"),
                    ("Explicit secondary counts", "counts", "count_pairs"),
                    ("Selected snapshot IDs cited", "cited", "sources"),
                    (
                        "Worked plan present among feasible candidates",
                        "feasible_match",
                        "cases",
                    ),
                    ("Chosen amounts", "allocation", "cases"),
                    ("Unallocated balance", "balance", "cases"),
                    ("Mechanical verification", "arithmetic", "cases"),
                    ("Release REVIEW", "release_review", "cases"),
                ]
            ],
        ),
        f"{stats['feasible_plans']} feasible vertices across the worked problems. Snapshot citation coverage measures whether the selected outcome and secondary IDs occur in the worked notes. One selected primary ID is uncited. An omission is not an independently verified disagreement. The notes are not an exhaustive source key.",
        "These worked examples informed the efficiency hypothesis in earlier research. Agreement is a regression result, not independent held-out generalization. Unresolved creative approval, positive capacity units, request interpretation and narrative quality are outside this comparison.",
    )

    report(
        "remaining_risks",
        "Release blockers and the next integration step",
        f"All {scored['unresolved']} scored requests retain interpretation review. {f['manual']} have additional manual flags in the deterministic audit. {f['priority']} have priority visual triage and {f['conditional']} more have conditional media review. Triage is an analyst estimate, not evidence that every other asset is irrelevant.",
        "1. Bind extraction to quoted evidence, effective scope and dates. Resolve definitions, operational units, approval wording and one-choice mandates. Repeated placements require signed pooling evidence and a verified mapping back to rollout. A pending result never silently becomes a pass.",
        "2. Verify actual playback, language, gallery positions, crop and muted presentation before certification. Media provenance validation cannot substitute for inspecting content. Peer evidence can motivate an idea but cannot authorize spend.",
        "3. Confirm the intended objective, scale assumptions, quote applicability and feasibility against the final remaining budget. Literal ratios and yield extrapolation are separate choices. Subcent vertices need a validated monetary reporting rule. The exact solver is exponential and intended for small instances.",
        "4. Add the scored agent, output renderer, independent semantic and creative evaluator, traces, submission artifacts and full-run usage report in later phases. No scored predictions, official evaluation or submission were made.",
        "5. Start with a stratified offline dry run of typed extraction and citation checks. Focus on the 16 families without close worked analogues. After separate authorization and pricing verification, pilot text interpretation first, route only necessary bounded media to visual review and escalate unresolved disagreements selectively. Persist per-attempt worst-case reservations. Pending charges stay held. A token overrun freezes the run. A new run requires a fresh budget decision. No provider endpoint is connected.",
    )
    versions = ", ".join(
        [f"Python {sys.version.split()[0]}"]
        + [
            name + " " + version(name)
            for name in ("pydantic", "pytest", "hypothesis", "ruff")
        ]
    )
    report(
        "phase4_summary",
        "Phase 4 · Offline implementation",
        "The deterministic foundation is implemented. Release remains blocked on request interpretation, media evidence and integration. Runtime inference cost was USD 0. No model requests, scored allocation choices, output CSV, uploads or submissions.",
        versions + ". Dependency pins are in requirements.txt and dev.txt.",
        table(
            ["Measured check", "Result"],
            [
                ("Tests", f"{total} passed, 0 failed, 0 skipped"),
                ("Input mutations", f"{m} passed"),
                ("Uncovered evidence tags", f"{tags} synthetic checks passed"),
                ("Evidence bundles", f"{both['bundles']}/{both['loaded']}"),
                (
                    "Scored historical exclusions",
                    f"{scored['hidden outcome_reports']} primary, {scored['hidden secondary_reports']} secondary, {scored['hidden ad_limits']} limits and {scored['later effective']} deferred",
                ),
                (
                    "Independent delivery arithmetic",
                    f"{both['metric checks']} rows checked",
                ),
                (
                    "Worked fields",
                    f"{stats['primary']} primary, {stats['secondary']} secondary, {stats['guard']} limit matches out of {stats['pairs']} each",
                ),
                (
                    "Worked plans and balances",
                    f"{stats['allocation']} and {stats['balance']} out of {stats['cases']}",
                ),
                ("Exhaustive oracle", f"{n}/{n} matches"),
                (
                    "Completed comparisons",
                    f"{both['comparisons']} comparisons, {both['arms']} arms, {both['memberships']} memberships",
                ),
                ("Decision families", f"{groups} partial, 0 end-to-end verified"),
                (
                    "No close worked analogue",
                    f"{f['difficult']} scanned across {f['difficult_groups']} families",
                ),
                ("Additional manual triage", f"{f['manual']} scored requests"),
                (
                    "Visual triage",
                    f"{f['priority']} priority and {f['conditional']} conditional",
                ),
            ],
        ),
        "From the repository root run make -C code unit, integration, samples, verify, test, lint or audit. The audit target reruns the suite before regenerating reports. Use the repository-local .venv or override PYTHON. See ../OFFLINE.md for installation and scope.",
        "See [retrieval](retrieval_audit.md), [dates](temporal_audit.md), [metrics](metric_validation.md), [optimization](optimizer_validation.md), [experiments](experiment_validation.md), [worked examples](sample_regression.md), [adversarial tests](mutation_results.md), [families](family_coverage.md) and [risks](remaining_risks.md).",
    )
    print(
        "Offline suite passed",
        total,
        "requests scanned",
        both["bundles"],
        "families",
        groups,
        "difficult",
        f["difficult"],
    )


if __name__ == "__main__":
    main()
