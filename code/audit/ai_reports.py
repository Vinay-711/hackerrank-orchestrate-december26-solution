"""Regenerate Phase 5A reporting from tests and offline inventory. No SDK client."""

import json
from collections import Counter

from .benchmark import MANIFEST, REPORTS, estimate_run, schedule
from .pilot import check_manifest
from .reports import checks, report, table


def main():
    results = checks()
    old = sum(len(v) for k, v in results.items() if not k.startswith("test_ai"))
    new = sum(len(v) for k, v in results.items() if k.startswith("test_ai"))
    m = json.loads(MANIFEST.read_text())
    config = check_manifest(m)
    media = json.loads((REPORTS / "media_processing_manifest.json").read_text())[
        "stats"
    ]
    cost = estimate_run(m)
    families = m["family_signals"]
    direct = Counter(m["strata"].values())
    report(
        "phase5a_summary",
        "Phase 5A · Offline integration",
        f"Python 3.12, OpenAI SDK {config['sdk']}, Pillow {config['pillow']}. The previously passing {old} Phase 4 tests and {new} new tests passed in the final offline run. No failed or skipped tests. SDK responses and successful semantic examples were mocked. No paid requests, account checks, scored predictions, submissions or uploads. Runtime API expenditure USD 0.",
        "The application integrates request parsing, an allowlisted evidence planner, bounded supplementary retrieval, signed-term reconciliation, media preprocessing, comparison interpretation, deterministic candidate selection and an eight-column serializer. Only PASS decisions can be written. Unresolved judgments remain REVIEW. No official scored evaluator run or production CSV exists.",
        f"All {len(families)} families were scanned for semantic routing. The benchmark includes {len(direct)} distinct scored families directly, with {len(m['analogues'])} additional worked analogue groups. All {len(m['assignment'])} multi-delivery assignment cases are in the full manifest. Direct semantic accuracy remains unmeasured.",
        f"The local catalog contains {media['paths']} paths, {media['unique']['image']} unique image contents and {media['unique']['video']} unique video contents. Decoded {media['frames']} selected frames across {media['distinct_windows']} distinct original-content intervals, including {m['trial_windows']} from the scored served-window trial subset. Frame availability does not establish visual meaning.",
        f"The priority pilot is estimated at USD {cost['expected_usd']:.5f} with up to USD {cost['maximum_reserved_usd']:.3f} reserved. The modeled full generation is USD {cost['full_run_scenario_usd']:.5f}. Neither is authorized. See [pilot costs](pilot_cost_estimate.md), [workflow and commands](ai_integration.md), [coverage](semantic_coverage.md), [routing](model_routing.md), [tests](offline_ai_tests.md) and [risks](remaining_ai_risks.md).",
    )
    report(
        "offline_ai_tests",
        "Offline test evidence",
        f"{old + new} pytest test items passed. {old} are unchanged regression tests and {new} exercise Phase 5A. The count includes parametrized tests once per collected item. The report builder refuses a failing or skipped run.",
        table(
            ["Test module", "Passed"], [(k, len(v)) for k, v in sorted(results.items())]
        ),
        "The SDK uses httpx2.MockTransport with no network. The mocked refusal walkthrough checks the benchmark controller without producing a scored allocation. Synthetic semantic fixtures cover accepted and rejected decisions, bounded repair, non-release status, serializer output, financial exceptions, negation, assignment, unsupported visuals and priority controls. The independent Phase 4 suite retains all 37 worked allocation checks and 240 synthetic optimization comparisons.",
        table(
            ["Phase 5A module", "Executed check", "Outcome"],
            [
                (k, x, "PASS")
                for k, v in sorted(results.items())
                if k.startswith("test_ai")
                for x in v
            ],
        ),
        "Model quality, real token usage, SDK acceptance by a live account and reviewer agreement are unmeasured. Regression success cannot be used as an accuracy estimate.",
    )
    report(
        "semantic_coverage",
        "Semantic coverage and benchmark strata",
        "The production classifier reads requests, approval text and trial evidence. After extraction, the audit groups its signals with research labels. Counts show how many cases triggered each diagnostic in each family. Signals overlap and can miss relevant language. They are not ground truth or successful answers. Every family remains semantically unverified.",
        table(
            [
                "Family",
                "Direct scored cases in full pilot",
                "Worked analogue count",
                "Observed routing signals and case counts",
            ],
            [
                (
                    g,
                    direct[g],
                    len(m["analogues"].get(g, [])),
                    ", ".join(f"{k} {n}" for k, n in sorted(data.items()))
                    or "base checks only",
                )
                for g, data in sorted(families.items())
            ],
        ),
        "All 14 priority assignment cases are included in the 35 scored selections. Seven multi-delivery arms have roster reconciliation, four have conflicting assignments, two are conditional on unique units and one awaits settlement. Incompatible arms cannot be pooled. A conditional aggregate is never causal evidence. Trial design, assignment excerpts, both arms and measured results pass to recommendation checks. Unknown offer controls block isolation. Independent creative interpretation and repeated-placement reconciliation remain review tasks.",
        "Coverage of 27 previously unrepresented tags",
        table(
            ["Tested mechanism", "What the agent can express or check"],
            [
                (
                    "CTA variation, language check, new creative brief",
                    "Changed dimensions, copy, CTA, language, scene and new-concept fields",
                ),
                (
                    "benchmark extract, missing secondary archive",
                    "Separate peer roles, selected event history, review on missing evidence",
                ),
                (
                    "credits embedded, per-unit incentive",
                    "Signed excerpts and deterministic unit economics",
                ),
                (
                    "crop review, gallery review, served window, silent presentation",
                    "Bound view identity, normalized crop, position, original presentation time and visual-only claims",
                ),
                (
                    "dated limit revision, visible primary revision",
                    "Publication, effective authority and resolved source checks",
                ),
                (
                    "delayed primary, pending primary now, settled zero, threshold volume",
                    "Maturity state, explicit count and evidence floor",
                ),
                (
                    "exclusive test slots, one-time fee, test result date",
                    "Parallel delivery, supply, reporting lag and separate prices",
                ),
                (
                    "fixed cohort bounds, forecast, indivisible, overlapping menu",
                    "Projected outcomes, conditional binary bounds and exact mixed optimization",
                ),
                (
                    "multi-delivery arm",
                    "Assignment, contamination, pooling and attribution gates",
                ),
                (
                    "shared ceiling, unspecified scope ceiling",
                    "Supported joint limits and explicit review of unpriced capacity",
                ),
            ],
        ),
        "This is representational coverage. The previous synthetic tests exercise boundary behavior. Missing reference semantics are reserved for blinded review.",
    )
    report(
        "pilot_cost_estimate",
        "Phase 5B cost envelope",
        f"The complete manifest has {cost['benchmark_requests']} inputs. Applying the conservative Sol call envelope to three stages of each remaining input plus the priority schedule would reserve USD {cost['full_benchmark_reservation_usd']:.3f}. Only the smaller first wave is enabled by the future pilot command. Current authorization is USD 0.",
        f"The priority schedule covers {cost['agent_requests']} agent cases including {cost['paired']} paired Terra and Sol runs plus {cost['visual_checks']} independent image checks. Some media checks share requests. There are {cost['unique_priority_requests']} distinct priority inputs. The first wave contains no independent paid truth judge. One optional Astra opinion is separate from reference-based scoring.",
        table(
            [
                "Stage",
                "Model",
                "Max calls",
                "Typical text in",
                "Image in",
                "Typical output",
                "Input ceiling",
                "Output ceiling",
                "Assumed use",
            ],
            schedule(m),
        ),
        f"Expected input {cost['expected_total_input']:,} tokens including {cost['expected_image_tokens']:,} visual tokens. Maximum generated tokens {cost['maximum_output_tokens']:,}, including reasoning. Estimated image portion USD {cost['expected_image_usd']:.3f}. Expected total USD {cost['expected_usd']:.5f}. All scheduled slots at their limits reserve USD {cost['maximum_reserved_usd']:.3f}. The USD 5 proposal is not authorization.",
        "The estimate assumes Standard synchronous requests, no read discounts and every input token at the 30-minute write price. Input reservations use UTF-8 bytes for the serialized text and schema plus protocol allowance and 3,000 tokens per prepared image. This is a conservative engineering envelope, not an account-level billing guarantee. Oversized calls stop locally. Uncertain transport outcomes retain their full holds. Unresolved cache splits use the higher write rate. Actual provider accounting can only be checked after authorization.",
        f"Full-run planning scenario for 500 scored requests uses Terra for interpretation, then {m['complex_routes']} Sol and {500 - m['complex_routes']} Terra cases for each of assessment and writing. Estimated text input/output per stage is 2,800/1,400, 4,300/1,350 and 4,700/1,450 tokens. Add 111 Sol visual calls at 3,000/1,000 including images, 70 Sol repairs at 3,500/1,200 and 12 Astra calls at 4,000/1,800. With 10% retry headroom the estimate is USD {cost['full_run_scenario_usd']:.5f}. This exceeds the earlier USD 30 full-run planning cap. Calibrate with measured usage and reconsider routing before scaling. No budget rollover.",
        "See [Standard rates](https://developers.openai.com/api/docs/pricing/) and [cache accounting](https://developers.openai.com/api/docs/guides/prompt-caching/).",
    )
    print("Offline reports generated", old, new)


if __name__ == "__main__":
    main()
