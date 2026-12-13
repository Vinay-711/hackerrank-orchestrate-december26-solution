"""Offline controller. Only opaque identifiers, verified per-million USD and counts.
No provider SDK. A pending attempt stays fully reserved across process restarts.
"""

import sqlite3
from contextlib import closing, contextmanager
from fractions import Fraction as F
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, PositiveInt, model_validator

from .domain import USD, Count, ModelUsage, Record

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.:/-]{1,100}$")]


class Pricing(Record):
    model: Identifier
    verified: bool = False
    ordinary_input: USD
    cached_input: USD
    write_input: USD
    output: USD

    def cost(self, usage):
        return (
            sum(
                F(getattr(self, k)) * getattr(usage, k) for k in ModelUsage.model_fields
            )
            / 1000000
        )


class Policy(Record):
    enabled: bool = False
    run: Identifier
    prices: tuple[Pricing, ...] = ()
    cap: USD = 0
    max_output: PositiveInt
    retries: Count = 0
    escalations: Count = 0

    @model_validator(mode="after")
    def unique(self):
        if len({p.model for p in self.prices}) != len(self.prices):
            raise ValueError("duplicate model")
        return self


class Attempt(Record):
    case: Identifier
    call: Identifier
    model: Identifier
    kind: Literal["initial", "retry", "escalation"] = "initial"
    input_bound: Count
    output_bound: PositiveInt


class Stop(RuntimeError):
    pass


class Ledger:
    def __init__(self, path, policy: Policy):
        self.path = Path(path)
        self.policy = policy
        with self.transaction() as db:
            db.execute(
                "create table if not exists runs(run text primary key, policy text, stopped integer)"
            )
            db.execute(
                "create table if not exists calls(run text, id text, request text, attempt text, reserved text, usage text, cost text, primary key(run,id))"
            )
            db.execute(
                "insert or ignore into runs values(?,?,0)",
                (policy.run, policy.stable()),
            )
            self._check(db, allow_stopped=True)

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.execute("begin immediate")
            yield db

    def _check(self, db, allow_stopped=False):
        stored, frozen = db.execute(
            "select policy,stopped from runs where run=?", (self.policy.run,)
        ).fetchone()
        if stored != self.policy.stable():
            raise Stop("run policy changed")
        if frozen and not allow_stopped:
            raise Stop("run frozen for accounting review")

    def _price(self, model):
        for p in self.policy.prices:
            if p.model == model and p.verified:
                return p
        raise Stop("unknown or unverified model pricing")

    def reserve(self, attempt: Attempt):
        p = self.policy
        if not p.enabled:
            raise Stop("disabled")
        if attempt.output_bound > p.max_output:
            raise Stop("output cap")
        price = self._price(attempt.model)
        worst = (
            F(max(price.ordinary_input, price.cached_input, price.write_input))
            * attempt.input_bound
            + F(price.output) * attempt.output_bound
        ) / 1000000
        with self.transaction() as db:
            self._check(db)
            history = []
            used = F(0)
            for request, identity, payload, amount, cost in db.execute(
                "select request,id,attempt,reserved,cost from calls where run=?",
                (p.run,),
            ):
                if identity == attempt.call:
                    raise Stop("attempt already exists")
                if attempt.case == request:
                    history.append(Attempt.model_validate_json(payload))
                used += F(cost if cost is not None else amount)
            if attempt.kind == "initial" and history:
                raise Stop("repeated initial")
            if attempt.kind != "initial" and not history:
                raise Stop("initial required")
            if (
                attempt.kind == "retry"
                and sum(a.kind == "retry" for a in history) >= p.retries
            ):
                raise Stop("retry cap")
            if attempt.kind == "retry" and all(
                a.model != attempt.model for a in history
            ):
                raise Stop("new model needs escalation")
            if (
                attempt.kind == "escalation"
                and sum(a.kind == "escalation" for a in history) >= p.escalations
            ):
                raise Stop("escalation cap")
            if used + worst > F(p.cap):
                raise Stop("insufficient authorized budget")
            db.execute(
                "insert into calls values(?,?,?,?,?,NULL,NULL)",
                (p.run, attempt.call, attempt.case, attempt.stable(), str(worst)),
            )
        return worst

    def settle(self, call: str, usage: ModelUsage):
        with self.transaction() as db:
            self._check(db, allow_stopped=True)
            params = self.policy.run, call
            row = db.execute(
                "select attempt,reserved from calls where run=? and id=? and cost is null",
                params,
            ).fetchone()
            if not row:
                raise Stop("unknown or settled attempt")
            a = Attempt.model_validate_json(row[0])
            cost = self._price(a.model).cost(usage)
            violation = (
                usage.output > a.output_bound
                or usage.total_input > a.input_bound
                or cost > F(row[1])
            )
            db.execute(
                "update calls set usage=?,cost=? where run=? and id=?",
                (usage.stable(), str(cost), *params),
            )
            if violation:
                db.execute("update runs set stopped=1 where run=?", (self.policy.run,))
        if violation:
            raise Stop("recorded overrun and froze run")
        return cost

    def totals(self):
        out = {}
        with self.transaction() as db:
            self._check(db, allow_stopped=True)
            for case, amount, usage, cost in db.execute(
                "select request,reserved,usage,cost from calls where run=? order by request,id",
                (self.policy.run,),
            ):
                item = out.setdefault(
                    case,
                    dict(
                        reserved=F(0),
                        spent=F(0),
                        **{k: 0 for k in ModelUsage.model_fields},
                    ),
                )
                if cost is None:
                    item["reserved"] += F(amount)
                else:
                    item["spent"] += F(cost)
                    for k, v in (
                        ModelUsage.model_validate_json(usage).model_dump().items()
                    ):
                        item[k] += v
        return out
