"""Offline benchmark validation. Refuse all mocked inference before any scored solve."""

import json
from decimal import Decimal

import pytest

from audit import benchmark, pilot
from audit.counterfactuals import SCENARIOS, build
from campaign import verify
from campaign.ai import contracts
from campaign.ai.provider import ProviderFailure
from campaign.ai.semantic import signals
from campaign.ai.tools import Evidence, Invalid
from campaign.evidence import Store
from campaign.experiments import comparisons
from campaign.ledger import Stop


def test_schedule():
    m = benchmark.make_manifest()
    saved = json.loads(benchmark.MANIFEST.read_text())
    assert json.loads(json.dumps(m)) == saved
    assert len(m["assignment"]) == 14 and set(m["assignment"]) <= set(m["scored"])
    assert len(set(m["strata"].values()) | set(m["analogues"])) == 29
    assert (
        len(m["sample"]) == 37 and len(m["scored"]) == 35 and len(m["synthetic"]) == 10
    )
    assert m["trial_windows"] == 20
    est = benchmark.estimate_run(m)
    assert (
        est["expected_usd"]
        < est["maximum_reserved_usd"]
        <= 5
        < est["full_benchmark_reservation_usd"]
    )
    assert est["authorized_usd"] == 0 and not est["paid_enabled"]
    assert sum(est["maximum_calls"].values()) == 54


def test_refusal_walkthrough(tmp_path):
    class Mock:
        def __init__(self):
            self.events = []

        def ask(self, case, stage, *args):
            self.events.append((case, stage))
            raise ProviderFailure("refusal")

    m = json.loads(benchmark.MANIFEST.read_text())
    p = Mock()
    path = tmp_path / "pilot.json"
    results = pilot.run_jobs(p, m, path)
    assert len(results) == 22 and len(p.events) == 22
    assert all(x.get("row") is None for x in results)
    assert len(json.loads(path.read_text())["paired_checks"]) == 6


def test_locked():
    m = json.loads(benchmark.MANIFEST.read_text())
    for cap in ("0", "-1", "5.01"):
        with pytest.raises(Stop):
            pilot.execute(m, Decimal(cap), "test")
    with pytest.raises(Stop):
        pilot.check_manifest({**m, "network_enabled": True})


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_synthetic_scenario(name):
    b = build(name)
    assert verify.sources(b).status == "PASS"
    assert SCENARIOS[name][1] in signals(b)
    if name == "replenishment":
        assert comparisons(b)[0].interpretation == "confounded assignment"


def test_strict_schemas():
    def walk(node):
        if not isinstance(node, dict):
            return
        if node.get("type") == "object":
            assert not node["additionalProperties"]
            assert set(node["properties"]) == set(node["required"])
        for item in node.values():
            walk(item)

    for typ in [
        contracts.Interpretation,
        contracts.Assessment,
        contracts.Advice,
        contracts.Inspection,
        contracts.Review,
    ]:
        walk(typ.model_json_schema())


def test_material_pair_difference():
    left = {"material_interpretation": [], "funded": {"alpha": 4}, "adjudicate": False}
    assert pilot.paired_difference(left, {**left, "funded": {}})
    assert not pilot.paired_difference(left, left)


def test_cross_request_modes():
    with Store() as db:
        first, second = list(db.requests)[:2]
        a = Evidence(db.bundle(first))
        other = next(o for o in db.bundle(second).observations if o.key not in a.rows)
        with pytest.raises(Invalid):
            a.fetch(contracts.Query(tool="delivery", delivery=other.key))
        assert other.key not in a.facts
