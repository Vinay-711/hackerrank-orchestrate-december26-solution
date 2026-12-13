"""Development-only stratification and cost model. Never imported by campaign."""

import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

from campaign.ai.claims import risk
from campaign.ai.provider import ASTRA, SOL, TERRA, VERSION, estimate, fingerprint
from campaign.ai.semantic import SIGNALS, signals
from campaign.evidence import Store, served
from campaign.experiments import comparisons

from .counterfactuals import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MANIFEST = REPORTS / "pilot_manifest.json"
CAP = F(5)
LIMIT = 30000
OUTPUT = 2800
VISUAL_LIMIT = 18000
VISUAL_OUTPUT = 1400


def make_manifest():
    inventory = json.loads((ROOT / "research/request_inventory.json").read_text())
    labels = {i["case_id"]: i for i in inventory}
    groups = defaultdict(list)
    for item in inventory:
        groups[item["primary_task"]].append(item["case_id"])
    media = json.loads((REPORTS / "media_processing_manifest.json").read_text())
    with Store() as db, Store(sample=True) as sample:
        bundles = {k: db.bundle(k) for k in db.requests}
        if set(labels) != set(bundles):
            raise ValueError("inventory keys")
        manual = [
            k
            for k, b in bundles.items()
            if any(len(a.deliveries) > 1 for t in comparisons(b) for a in t.arms)
        ]
        chosen = sorted(manual)
        # Allocate scarce slots to families with no close analogue.
        analogues = {
            "segment breakdown",
            "variant efficiency",
            "local capacity",
            "placement cue",
            "market split and draft",
            "funnel reconciliation",
        }
        tasks = (
            (ROOT / "research/request_taxonomy.md")
            .read_text()
            .split("## Primary tasks")[1]
            .split("\n## ")[0]
        )
        worked_ids = list(sample.requests)
        examples = {}
        for line in tasks.splitlines():
            if not line.startswith("|"):
                continue
            task = line.split("|")[1].strip()
            if task in analogues:
                examples[task] = [
                    k
                    for k in worked_ids
                    if k.split("_")[-1] in line.split("|")[-2].split()
                ]

        def split_views(k):
            seen = {}
            for o in bundles[k].observations:
                if o.experiments and served(o):
                    previous = seen.get(o.ad.assets)
                    if previous and served(previous) != served(o):
                        return [previous, o]
                    seen[o.ad.assets] = o
            return []

        for group, keys in sorted(groups.items()):
            if group in analogues or any(k in chosen for k in keys):
                continue
            brands = {labels[k]["campaign_id"] for k in chosen}

            def score(k, group=group, brands=brands):
                r = labels[k]
                flags = r["creative_requirements"]
                special = (
                    group == "served trial and retest"
                    and bool(split_views(k))
                    or group == "signed placement"
                    and "silent presentation" in flags
                    or group == "priced test"
                    and "gallery review" in flags
                )
                return (
                    not special,
                    r["campaign_id"] in brands,
                    r["visual_triage"] != "priority",
                    fingerprint(k),
                )

            chosen.append(min(keys, key=score))
        if (
            len(chosen) != 35
            or len(manual) != 14
            or not all(examples.values())
            or len(examples) != 6
        ):
            raise ValueError("stratification drift")
        pick = lambda name: next(k for k in chosen if labels[k]["primary_task"] == name)
        visuals = []

        def visual(k, o, tag, index=1, crop=None):
            visuals.append(
                {
                    "case": k,
                    "delivery": o.key,
                    "position": index,
                    "crop": crop,
                    "check": tag,
                    "sha256": media["assets"][o.ad.assets[index - 1]]["sha256"],
                    "window": served(o),
                }
            )

        k = pick("served trial and retest")
        for i, o in enumerate(split_views(k)):
            visual(k, o, f"same master interval {i + 1}")
        k = pick("render authorization")
        o = next(o for o in bundles[k].observations if o.ad.assets)
        visual(k, o, "storefront original")
        visual(k, o, "address crop", crop=[0, 0, 1, 0.76])
        k = pick("priced test")
        o = next(o for o in bundles[k].observations if len(o.ad.assets) > 1)
        visual(k, o, "gallery first")
        visual(k, o, "gallery second", 2)
        k = pick("signed placement")
        visual(
            k,
            next(
                o
                for o in bundles[k].observations
                if o.ad.assets and o.ad.assets[0].endswith(".mp4")
            ),
            "silent video",
        )
        k = pick("original brief")
        visual(
            k,
            next(o for o in bundles[k].observations + bundles[k].peers if o.ad.assets),
            "brief reference",
        )
        windows = {
            (media["assets"][o.ad.assets[0]]["sha256"], served(o))
            for k, b in bundles.items()
            if "served window" in labels[k]["creative_requirements"]
            for o in b.observations
            if served(o)
        }
        paired = [
            worked_ids[0],
            next(k for k, q in sample.requests.items() if q.objective == "net_value"),
            pick("signed unit terms"),
            next(
                k
                for k in chosen
                if any(
                    t.interpretation == "confounded assignment"
                    for t in comparisons(bundles[k])
                )
            ),
            "mock-open-audit",
            "mock-shared",
        ]
        solo = [pick("fixed portfolio"), "mock-inventory"]
        # Reproduce the published Phase 5B taxonomy, including its old substring rule.
        historical_visual = SIGNALS["visual"].replace(r"\bvisible\b", "visible")
        topics = {
            k: signals(b, visual_pattern=historical_visual) for k, b in bundles.items()
        }
        return {
            "version": VERSION,
            "sample": worked_ids,
            "scored": chosen,
            "assignment": sorted(manual),
            "synthetic": ["mock-" + key for key in SCENARIOS],
            "visual": visuals,
            "paired": paired,
            "solo": solo,
            "astra_candidates": paired[2:5],
            "strata": {k: labels[k]["primary_task"] for k in chosen},
            "analogues": examples,
            "priority": {
                "agent_cases": paired + solo,
                "visual_checks": len(visuals),
                "paired": paired,
            },
            "trial_windows": len(windows),
            "family_signals": {
                group: dict(Counter(tag for k in keys for tag in topics[k]))
                for group, keys in groups.items()
            },
            "scored_count": len(bundles),
            "complex_routes": sum(risk(b) for b in bundles.values()),
            "priority_ceiling_usd": 5,
            "authorized_usd": 0,
            "network_enabled": False,
            "fingerprints": {
                k: fingerprint(v.stable())
                for k, v in [(k, bundles[k]) for k in chosen]
                + [(k, sample.bundle(k)) for k in worked_ids]
            },
        }


def schedule(m):
    paired = len(m["paired"])
    solo = len(m["solo"])
    visual = len(m["visual"])
    # name, model, slots, expected prompt, expected image, expected output, input cap, output cap, planning utilization
    return [
        ("paired", TERRA, paired * 3, 3900, 0, 1450, LIMIT, OUTPUT, 1),
        ("paired and solo", SOL, (paired + solo) * 3, 3900, 0, 1550, LIMIT, OUTPUT, 1),
        ("media", SOL, visual, 900, 1900, 950, VISUAL_LIMIT, VISUAL_OUTPUT, 1),
        ("supplement", SOL, 1, 4500, 0, 1300, LIMIT, OUTPUT, 0.5),
        ("repair", SOL, 1, 2400, 0, 1100, LIMIT, OUTPUT, 0.5),
        ("retry", SOL, 1, 3900, 0, 1450, LIMIT, OUTPUT, 0.25),
        ("adjudication", ASTRA, 1, 4000, 0, 1800, LIMIT, OUTPUT, 0.5),
    ]


def estimate_run(m):
    rows = schedule(m)
    expected = worst = images = 0
    per = Counter()
    nominal = Counter()
    text = visual = max_out = 0
    for label, model, n, t, v, o, ib, ob, weight in rows:
        per[model] += n
        if weight == 1:
            nominal[model] += n
        text += n * weight * t
        visual += n * weight * v
        max_out += n * ob
        expected += float(estimate(model, t + v, o, True)) * n * weight
        images += float(estimate(model, v, 0, True)) * n * weight
        worst += estimate(model, ib, ob, True) * n
    # Full-run assumption includes three actual stages plus extra reviews.
    complex_count = m["complex_routes"]
    full = [
        (TERRA, 500, 2800, 0, 1400),
        (TERRA, 500 - complex_count, 4300, 0, 1350),
        (SOL, complex_count, 4300, 0, 1350),
        (TERRA, 500 - complex_count, 4700, 0, 1450),
        (SOL, complex_count, 4700, 0, 1450),
        (SOL, 111, 900, 2100, 1000),
        (SOL, 70, 3500, 0, 1200),
        (ASTRA, 12, 4000, 0, 1800),
    ]
    full_cost = (
        sum(float(estimate(model, t + v, o, True)) * n for model, n, t, v, o in full)
        * 1.1
    )
    return {
        "benchmark_requests": len(m["sample"]) + len(m["scored"]) + len(m["synthetic"]),
        "agent_requests": len(m["priority"]["agent_cases"]),
        "unique_priority_requests": len(
            set(m["priority"]["agent_cases"]) | {v["case"] for v in m["visual"]}
        ),
        "paired": len(m["paired"]),
        "visual_checks": len(m["visual"]),
        "planned_calls": dict(nominal),
        "maximum_calls": dict(per),
        "expected_text_tokens": int(text),
        "expected_image_tokens": int(visual),
        "expected_total_input": int(text + visual),
        "maximum_output_tokens": max_out,
        "expected_image_usd": round(images, 5),
        "expected_usd": round(expected, 5),
        "maximum_reserved_usd": float(worst),
        "ceiling_usd": float(CAP),
        "authorized_usd": 0,
        "full_benchmark_reservation_usd": round(
            float(estimate(SOL, LIMIT, OUTPUT, True))
            * 3
            * (
                len(m["sample"])
                + len(m["scored"])
                + len(m["synthetic"])
                - len(m["priority"]["agent_cases"])
            )
            + float(worst),
            5,
        ),
        "full_run_scenario_usd": round(full_cost, 5),
        "paid_enabled": False,
    }


if __name__ == "__main__":
    m = make_manifest()
    MANIFEST.write_text(json.dumps(m, sort_keys=True, indent=2) + "\n")
    print(estimate_run(m))
