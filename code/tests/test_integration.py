import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from audit.coverage import scan
from campaign.constraints import compile_problem, interpret
from campaign.domain import EvidenceBundle
from campaign.evidence import Store, compact
from campaign.experiments import comparisons
from campaign.temporal import Definition


@pytest.mark.parametrize(
    "sample,n,obs,trials,arms,members",
    [(False, 500, 1584, 96, 192, 206), (True, 37, 526, 2, 4, 4)],
)
def test_all_sources(sample, n, obs, trials, arms, members):
    counts, cases, details = scan(sample)
    assert (
        counts["loaded"]
        == counts["bundles"]
        == counts["source PASS"]
        == counts["compiled"]
        == len(cases)
        == n
    )
    assert counts["observations"] == counts["metric checks"] == obs
    assert (counts["comparisons"], counts["arms"], counts["memberships"]) == (
        trials,
        arms,
        members,
    )
    if not sample:
        assert [
            counts["hidden " + k]
            for k in ["outcome_reports", "secondary_reports", "ad_limits"]
        ] == [54, 11, 116]
        assert [
            counts[k]
            for k in [
                "later effective",
                "primary pending",
                "guard pending",
                "dashboard",
                "superseding pending",
            ]
        ] == [68, 32, 12, 2, 1]
        assert [
            counts[k]
            for k in [
                "null scopes",
                "zero scopes",
                "null cases",
                "insufficient",
                "missing secondary",
                "eligible missing secondary",
            ]
        ] == [80, 20, 73, 54, 42, 0]
        assert [
            counts[k]
            for k in ["minimum", "shared", "fixed", "economics", "quotes", "bounds"]
        ] == [40, 18, 20, 16, 2, 2]
        assert len(details) == 14 and counts["pool blocked"] == 4
        assert (
            counts["scheduled cases"] == 6
            and counts["slots"] == 8
            and counts["direct prices"] == 14
            and counts["direct fees"] == 6
        )
        assert counts["eligible missing margin"] == 0 and counts["settled zeros"] == 10
    else:
        assert counts["hidden secondary_reports"] == 60 and counts["direct prices"] == 2


def test_read_only_and_cache():
    with Store() as db:
        with pytest.raises(sqlite3.OperationalError):
            db.db.execute("create table temp.inert(x int)")
        k = next(iter(db.requests))
        b = db.bundle(k)
        other = db.bundle(k, Definition(population="invented"))
        assert other is not b and all(
            o.primary.selected is None for o in other.observations
        )
        assert EvidenceBundle.model_validate_json(b.stable()) == b
        assert compact(db.bundle(k)) == compact(b)
        assert all(r["owner"] == "campaign" for r in compact(b)["records"])
        with pytest.raises(KeyError):
            db.bundle("' OR 1=1 --")


def test_isolated_production(tmp_path):
    # No research directory, answer key, sample file, audit, profile or initialized imports.
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(
        root / "campaign",
        tmp_path / "code" / "campaign",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    data = tmp_path / "dataset"
    data.mkdir()
    for f in [
        *(root.parent / "dataset").glob("*.sqlite"),
        root.parent / "dataset" / "marketing_requests.csv",
    ]:
        shutil.copyfile(f, data / f.name)
    shutil.copytree(
        root.parent / "dataset" / "campaign_briefs", data / "campaign_briefs"
    )
    script = """
import sys
sys.path.insert(0,'code')
from campaign.evidence import Store
from campaign.constraints import compile_problem, interpret
with Store() as db:
    bundles=[db.bundle(k) for k in db.requests]
    print(sum(compile_problem(b,interpret(b)).case_id==b.request.case_id for b in bundles))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "500"


def test_all_memberships():
    stats = Counter()
    for sample in (False, True):
        with Store(sample=sample) as store:
            for k in store.requests:
                b = store.bundle(k)
                problem = compile_problem(b, interpret(b))
                assert all(set(o.refs) <= b.ids for o in problem.options)
                for trial in comparisons(b):
                    for arm in trial.arms:
                        stats.update(arm.deliveries)
                        assert not (arm.pooling == "blocked" and arm.metrics)
    assert sum(stats.values()) == 210 and max(stats.values()) == 1
