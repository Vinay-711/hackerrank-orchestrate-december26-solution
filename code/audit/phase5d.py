"""Stage-gated confirmation pilot. Dry run is the default."""

import argparse
import fcntl
import json
from decimal import Decimal
from pathlib import Path

from campaign.ai.agent import Agent
from campaign.ai.claims import source_check
from campaign.ai.contracts import Review
from campaign.ai.output import serialize
from campaign.ai.provider import (
    ASTRA,
    PRICES,
    SOL,
    TERRA,
    Provider,
    ProviderFailure,
    Routing,
    Settings,
    estimate,
    fingerprint,
)
from campaign.ai.semantic import validate_term
from campaign.ai.tools import Evidence, Invalid
from campaign.evidence import Store
from campaign.ledger import Ledger, Policy, Stop

from .benchmark import ROOT
from .recover import checked_client

RUN = "phase5d01"
CAP = Decimal("2.00")
STATE = ROOT.parent / ".venv" / "pilot" / RUN
WAVES = {
    1: (("case_12", SOL), ("case_38", SOL), ("case_82", SOL)),
    2: (("case_36", SOL), ("case_107", SOL)),
    3: (("case_219", TERRA), ("case_219", SOL)),
}
TEXT_IN, TEXT_OUT = 26000, 2600
VIS_IN, VIS_OUT = 18000, 1400
REVIEW_IN, REVIEW_OUT = 10000, 1400


def plan(wave):
    jobs = [
        (case, model, 3, TEXT_IN, TEXT_OUT, 12000, 2000) for case, model in WAVES[wave]
    ]
    if wave == 2:
        jobs.append(("case_107 visual", SOL, 1, VIS_IN, VIS_OUT, 10500, 700))
    if wave == 3:
        jobs.append(
            ("conditional adjudication", ASTRA, 1, REVIEW_IN, REVIEW_OUT, 6500, 900)
        )
    return {
        "wave": wave,
        "jobs": [
            {"case": k, "model": m, "calls": n, "input_cap": i, "output_cap": o}
            for k, m, n, i, o, _, _ in jobs
        ],
        "calls": sum(j[2] for j in jobs),
        "retry_slots": 0,
        "expected_input": sum(n * i for _, _, n, _, _, i, _ in jobs),
        "expected_output": sum(n * o for _, _, n, _, _, _, o in jobs),
        "maximum_output": sum(n * o for _, _, n, _, o, _, _ in jobs),
        "estimated_usd": float(
            sum(n * estimate(m, i, o, write=True) for _, m, n, _, _, i, o in jobs)
        ),
        "maximum_usd": float(
            sum(n * estimate(m, i, o, write=True) for _, m, n, i, o, _, _ in jobs)
        ),
    }


class WaveProvider(Provider):
    def __init__(self, *args, wave, **kwargs):
        super().__init__(*args, **kwargs)
        self.wave = wave

    def ask(self, case, stage, settings, instruction, payload, schema, images=()):
        expected = {
            f"w{self.wave}.{key}.{model}": model for key, model in WAVES[self.wave]
        }
        if stage == "adjudicate" and self.wave == 3 and case == "w3.advisory":
            model, limits = ASTRA, (REVIEW_IN, REVIEW_OUT)
        elif stage == "vision0" and self.wave == 2 and case == f"w2.case_107.{SOL}":
            model, limits = SOL, (VIS_IN, VIS_OUT)
            if not 1 <= len(images) <= 3:
                raise Stop("visual slot requires one to three frames")
        elif (
            stage in ("interpret", "assess0", "recommend")
            and case in expected
            and not images
        ):
            model, limits = expected[case], (TEXT_IN, TEXT_OUT)
        else:
            raise Stop("stage absent from authorized wave")
        cfg = settings.model_copy(
            update={
                "model": model,
                "input_limit": limits[0],
                "max_output": limits[1],
                "retries": 0,
            }
        )
        return super().ask(case, stage, cfg, instruction, payload, schema, images)


def write_checkpoint(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")
    temp.replace(path)


def check_accounting(ledger):
    with ledger.transaction() as db:
        frozen = db.execute("select stopped from runs where run=?", (RUN,)).fetchone()[
            0
        ]
        held = db.execute(
            "select 1 from calls where run=? and cost is null", (RUN,)
        ).fetchone()
        if frozen or held:
            raise Stop("ambiguous previous usage requires reconciliation")


def source_store(store, sample, key):
    return sample if key in sample.requests and key not in store.requests else store


def signature(store, sample):
    inputs = {
        k: fingerprint(source_store(store, sample, k).bundle(k).stable())
        for cases in WAVES.values()
        for k, _ in cases
    }
    sources = [*sorted((ROOT / "campaign").rglob("*.py")), Path(__file__)]
    return fingerprint(
        [
            WAVES,
            [plan(w) for w in WAVES],
            inputs,
            [(p.name, fingerprint(p.read_text())) for p in sources],
        ]
    )


def run_wave(store, sample, provider, wave, path, stamp):
    jobs = []
    advisory = None
    positive = False
    for key, model in WAVES[wave]:
        selected_store = source_store(store, sample, key)
        b = selected_store.bundle(key)
        cfg = Settings(model=model, retries=0)
        route = Routing(
            routine=cfg,
            complex=cfg,
            rounds=1,
            repairs=0,
            max_escalations=0,
            max_visual=int(wave == 2 and key == "case_107"),
        )
        decision = Agent(
            provider,
            selected_store,
            route,
            run_case=f"w{wave}.{key}.{model}",
            paired=wave == 3,
        ).decide(b)
        item = {
            "case": key,
            "model": model,
            "status": decision.status,
            "reasons": decision.reasons,
            "trace": decision.trace,
        }
        jobs.append(item)
        if decision.status == "PASS":
            from io import StringIO

            output = StringIO()
            serialize(output, [decision])
            item["serialized"] = output.getvalue()
            item["funded"] = decision.calculated["funded"]
            positive |= bool(item["funded"])
        write_checkpoint(
            path, {"signature": stamp, "status": "IN_PROGRESS", "jobs": jobs}
        )
        if decision.status != "PASS" and (
            wave != 3 or any("cost" not in event for event in provider.events)
        ):
            write_checkpoint(
                path, {"signature": stamp, "status": "REVIEW", "jobs": jobs}
            )
            return
    if (
        wave == 3
        and all(j["status"] == "PASS" for j in jobs)
        and jobs[0]["funded"] != jobs[1]["funded"]
    ):
        e = Evidence(b)
        e.required()
        try:
            response = provider.ask(
                "w3.advisory",
                "adjudicate",
                Settings(model=ASTRA, retries=0),
                "Review the competing grounded allocations. Cite unresolved evidence. Do not choose amounts.",
                {"facts": e.facts, "choices": [j["funded"] for j in jobs]},
                Review,
            )
            source_check(e, response.reason.sources)
            for term in response.material_terms:
                validate_term(e, term)
            advisory = response.model_dump(mode="json")
        except (Invalid, Stop, ProviderFailure) as exc:
            advisory = {"status": "REVIEW", "reason": str(exc)}
    check_accounting(provider.ledger)
    accepted = all(j["status"] == "PASS" for j in jobs) and (wave != 1 or positive)
    write_checkpoint(
        path,
        {
            "signature": stamp,
            "status": "PASS" if accepted else "REVIEW",
            "jobs": jobs,
            "advisory": advisory,
        },
    )


def execute(wave, cap, prompt):
    if cap != CAP:
        raise Stop("explicit combined USD 2.00 authorization required")
    if sum(Decimal(str(plan(w)["maximum_usd"])) for w in WAVES) > cap:
        raise Stop("schedule exceeds combined ceiling")
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (
        (STATE / "lock").open("a") as lock,
        Store() as store,
        Store(sample=True) as sample,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stamp = signature(store, sample)
        path = STATE / f"wave{wave}.json"
        if path.exists():
            raise Stop(
                "wave already started. Review existing records before further dispatch"
            )
        for prior in range(1, wave):
            checkpoint = STATE / f"wave{prior}.json"
            if not checkpoint.exists():
                raise Stop("earlier wave incomplete")
            previous = json.loads(checkpoint.read_text())
            if previous["status"] != "PASS" or previous["signature"] != stamp:
                raise Stop("earlier wave failed or inputs changed")
        known = STATE / "usage.sqlite"
        if known.exists() and wave == 1:
            raise Stop("prior execution state exists")
        if wave != 1 and not known.exists():
            raise Stop("prior ledger unavailable")
        with checked_client(prompt) as client:
            ledger = Ledger(
                known,
                Policy(
                    run=RUN,
                    enabled=True,
                    prices=PRICES,
                    cap=cap,
                    max_output=TEXT_OUT,
                    retries=0,
                    escalations=0,
                ),
            )
            check_accounting(ledger)
            provider = WaveProvider(ledger, enabled=True, client=client, wave=wave)
            write_checkpoint(
                path, {"signature": stamp, "status": "IN_PROGRESS", "jobs": []}
            )
            run_wave(store, sample, provider, wave, path, stamp)
        print(
            json.dumps({"wave": wave, "status": json.loads(path.read_text())["status"]})
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--wave", required=True, type=int, choices=WAVES)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--authorized-usd", type=Decimal)
    ap.add_argument("--prompt-key", action="store_true")
    args = ap.parse_args()
    try:
        if args.execute:
            execute(args.wave, args.authorized_usd, args.prompt_key)
        elif args.authorized_usd is not None or args.prompt_key:
            raise Stop("dry runs do not accept authorization or credentials")
        else:
            print(
                json.dumps(
                    {"run_id": RUN, "authorized_usd": 0, **plan(args.wave)}, indent=2
                )
            )
    except (Stop, BlockingIOError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
