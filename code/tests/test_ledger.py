from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as F

import pytest
from conftest import change

from campaign.domain import ModelUsage
from campaign.ledger import Attempt, Ledger, Policy, Pricing, Stop

# Invented test prices, deliberately high for small arithmetic examples.
price = Pricing(
    model="mock",
    verified=True,
    ordinary_input=2000,
    cached_input=1000,
    write_input=3000,
    output=4000,
)
policy = Policy(
    run="offline",
    prices=(price,),
    enabled=True,
    cap=1,
    max_output=100,
    retries=1,
    escalations=1,
)
attempt = Attempt(
    case="alpha", call="first", model="mock", input_bound=100, output_bound=50
)
usage = ModelUsage(ordinary_input=20, cached_input=30, write_input=10, output=15)


def test_off_by_default(tmp_path):
    db = Ledger(tmp_path / "usage", Policy(run="off", max_output=1))
    with pytest.raises(Stop, match="disabled"):
        db.reserve(attempt)


def test_unknown(tmp_path):
    db = Ledger(
        tmp_path / "usage", change(policy, prices=(change(price, verified=False),))
    )
    for name in ("mock", "absent"):
        with pytest.raises(Stop, match="unverified"):
            db.reserve(change(attempt, model=name))


def test_caps(tmp_path):
    db = Ledger(tmp_path / "usage", change(policy, cap="0.49999"))
    with pytest.raises(Stop, match="output cap"):
        db.reserve(change(attempt, output_bound=101))
    with pytest.raises(Stop, match="budget"):
        db.reserve(attempt)
    assert not db.totals()


def test_restart(tmp_path):
    path = tmp_path / "usage"
    assert Ledger(path, policy).reserve(attempt) == F(1, 2)
    db = Ledger(path, policy)
    assert db.totals()["alpha"]["reserved"] == F(1, 2)
    with pytest.raises(Stop):
        db.reserve(attempt)
    with pytest.raises(Stop):
        Ledger(path, change(policy, cap=2))
    assert db.settle("first", usage) == F(16, 100)
    assert db.totals()["alpha"] == dict(
        spent=F(16, 100), reserved=0, **usage.model_dump()
    )
    with pytest.raises(Stop):
        db.settle("first", usage)


def test_concurrency(tmp_path):
    path = tmp_path / "usage"
    db = Ledger(path, policy)

    def book(i):
        try:
            Ledger(path, policy).reserve(change(attempt, case=str(i), call=str(i)))
        except Stop:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(book, range(12))) == 2
    assert sum(r["reserved"] for r in db.totals().values()) == 1


def test_retry_and_escalation(tmp_path):
    db = Ledger(tmp_path / "usage", change(policy, cap=5))
    db.reserve(attempt)
    with pytest.raises(Stop):
        db.reserve(change(attempt, call="again"))
    for stage in ("retry", "escalation"):
        db.reserve(change(attempt, call=stage, kind=stage))
        with pytest.raises(Stop, match="cap"):
            db.reserve(change(attempt, call=stage + "2", kind=stage))


def test_overrun(tmp_path):
    db = Ledger(tmp_path / "usage", policy)
    db.reserve(attempt)
    with pytest.raises(Stop, match="overrun"):
        db.settle(attempt.call, change(usage, output=200))
    with pytest.raises(Stop, match="frozen"):
        Ledger(tmp_path / "usage", policy).reserve(
            change(attempt, call="next", case="beta")
        )
    assert db.totals()["alpha"]["output"] == 200
