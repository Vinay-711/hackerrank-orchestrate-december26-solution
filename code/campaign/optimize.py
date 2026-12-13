"""Small exact mixed problems. Each variable is total USD in one option.
Enumerate disjunctions then active row sets, with the remaining variables at box
endpoints. Linear-fractional cost has a vertex optimum on the positive-count
domain (a zero-spend vertex contributes no weight). Never round a vertex.
"""

from fractions import Fraction as F
from itertools import combinations, product
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .domain import Name, Record

Nonnegative = Annotated[F, Field(ge=0)]


class Leg(Record):
    delivery: Name
    fraction: Annotated[F, Field(gt=0, le=1)]
    units: Nonnegative
    events: Nonnegative = F(0)
    base: Nonnegative = F(0)


class Option(Record):
    name: Name
    legs: tuple[Leg, ...]
    maximum: Nonnegative
    minimum: Nonnegative = F(0)
    fixed: bool = False
    profit_per_usd: F | None = None
    refs: tuple[Name, ...]
    blocked: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_legs(self):
        if (
            not self.refs
            or sum(l.fraction for l in self.legs) != 1
            or any(l.events > l.base for l in self.legs)
        ):
            raise ValueError("option proportions, rate or provenance")
        if len({l.delivery for l in self.legs}) != len(self.legs):
            raise ValueError("duplicate leg")
        return self

    @property
    def rate(self):
        return sum(l.units for l in self.legs)


class Row(Record):
    label: Name
    coefficients: tuple[F, ...]
    ceiling: Nonnegative
    refs: tuple[Name, ...]


class ConstraintSet(Record):
    case_id: Name
    campaign_id: Name
    budget: Nonnegative
    objective: Literal["yield", "net", "ratio"]
    options: tuple[Option, ...]
    rows: tuple[Row, ...] = ()
    exclusive: tuple[tuple[str, ...], ...] = ()
    unresolved: tuple[str, ...] = ()

    @model_validator(mode="after")
    def valid(self):
        names = {o.name for o in self.options}
        if len(names) != len(self.options) or len({r.label for r in self.rows}) != len(
            self.rows
        ):
            raise ValueError("duplicate option or row")
        if any(len(r.coefficients) != len(names) or not r.refs for r in self.rows):
            raise ValueError("row dimensions or provenance")
        if any(not set(group) <= names for group in self.exclusive):
            raise ValueError("unknown option")
        if self.objective == "net" and any(
            o.profit_per_usd is None and not o.blocked for o in self.options
        ):
            raise ValueError("unknown contribution")
        return self


class AllocationCandidate(Record):
    amounts: tuple[F, ...]
    value: F | None
    expected_outcomes: F | None
    unallocated: F
    constraints: tuple[str, ...]
    binding: tuple[str, ...]
    refs: tuple[str, ...]
    feasible: bool
    rejected: tuple[str, ...]
    basis: Literal["projected"] = "projected"


class AllocationPlan(Record):
    problem: ConstraintSet
    best: AllocationCandidate
    candidates: tuple[AllocationCandidate, ...]


def dot(a, x):
    return sum((v * w for v, w in zip(a, x, strict=True)), F(0))


def evaluate(p, x):
    if len(x) != len(p.options):
        raise ValueError("allocation dimension")
    rejected = []
    binding = []
    labels = ["budget"]
    refs = [p.case_id]
    spend = sum(x, F(0))
    if spend > p.budget:
        rejected.append("budget")
    if spend == p.budget:
        binding.append("budget")
    selected = set()
    for a, o in zip(x, p.options):
        labels.append("bounds/" + o.name)
        if a:
            selected.add(o.name)
            refs.extend(o.refs)
            rejected.extend(o.blocked)
            if a < o.minimum or a > o.maximum or (o.fixed and a != o.maximum):
                rejected.append("bounds/" + o.name)
            if a == o.maximum or a == o.minimum:
                binding.append("bounds/" + o.name)
    for group in p.exclusive:
        label = "exclusive/" + "+".join(group)
        labels.append(label)
        if len(selected.intersection(group)) > 1:
            rejected.append(label)
        elif selected.intersection(group):
            binding.append(label)
    for r in p.rows:
        labels.append(r.label)
        v = dot(r.coefficients, x)
        refs.extend(r.refs)
        if v > r.ceiling:
            rejected.append(r.label)
        if v == r.ceiling:
            binding.append(r.label)
    units = dot([o.rate for o in p.options], x)
    if p.objective == "net":
        value = (
            None
            if any(a and o.profit_per_usd is None for a, o in zip(x, p.options))
            else dot([o.profit_per_usd or F(0) for o in p.options], x)
        )
    elif p.objective == "ratio":
        value = spend / units if units > 0 else None
    else:
        value = units
    if any(a and o.blocked for a, o in zip(x, p.options)):
        # The rejected zero-rate placeholder is not a measured zero or a forecast.
        units = value = None
    return AllocationCandidate(
        amounts=x,
        value=value,
        expected_outcomes=units,
        unallocated=p.budget - spend,
        constraints=tuple(labels),
        binding=tuple(binding),
        refs=tuple(dict.fromkeys(refs)),
        feasible=not rejected,
        rejected=tuple(dict.fromkeys(rejected)),
    )


def linear(matrix):
    n = len(matrix)
    for j in range(n):
        k = next((i for i in range(j, n) if matrix[i][j]), None)
        if k is None:
            return
        matrix[j], matrix[k] = matrix[k], matrix[j]
        matrix[j] = [v / matrix[j][j] for v in matrix[j]]
        for i, row in enumerate(matrix):
            if i != j and row[j]:
                matrix[i] = [a - row[j] * b for a, b in zip(row, matrix[j])]
    return tuple(row[-1] for row in matrix)


def vertices(p):
    n = len(p.options)
    zero = (F(0),) * n
    yield zero
    upper = [o.maximum for o in p.options]
    coupled = [((F(1),) * n, p.budget)]
    for r in p.rows:
        ids = [i for i, c in enumerate(r.coefficients) if c]
        if len(ids) == 1 and r.coefficients[ids[0]] > 0:
            i = ids[0]
            upper[i] = min(upper[i], r.ceiling / r.coefficients[i])
        elif len(ids) > 1:
            coupled.append((r.coefficients, r.ceiling))
    active = []
    for i, o in enumerate(p.options):
        if (
            o.blocked
            or not upper[i]
            or upper[i] < o.minimum
            or (o.fixed and upper[i] < o.maximum)
        ):
            yield zero[:i] + (o.maximum,) + zero[i + 1 :]
        else:
            active.append(i)
    # Drop redundant inequalities using the positive box maximum.
    coupled = [
        (a, b) for a, b in coupled if sum(max(0, a[i]) * upper[i] for i in active) > b
    ]
    free = [i for i in active if not p.options[i].fixed]
    for k in range(min(len(free), len(coupled)) + 1):
        for cols in combinations(free, k):
            rest = [i for i in active if i not in cols]
            endpoints = [
                sorted(
                    {F(0), upper[i], p.options[i].minimum}
                    if not p.options[i].fixed
                    else {F(0), upper[i]}
                )
                for i in rest
            ]
            for values in product(*endpoints):
                x = list(zero)
                for i, v in zip(rest, values):
                    x[i] = v
                if not k:
                    yield tuple(x)
                    continue
                for rows in combinations(coupled, k):
                    sol = linear(
                        [
                            [a[i] for i in cols] + [b - sum(a[i] * x[i] for i in rest)]
                            for a, b in rows
                        ]
                    )
                    if sol is not None and all(
                        p.options[i].minimum <= v <= upper[i] for i, v in zip(cols, sol)
                    ):
                        for i, v in zip(cols, sol):
                            x[i] = v
                        yield tuple(x)


def solve(p):
    candidates = tuple(evaluate(p, x) for x in sorted(set(vertices(p))))

    def rank(c):
        if p.objective == "ratio":
            return (
                c.value is not None,
                -(c.value or 0),
                c.expected_outcomes,
                c.unallocated,
                c.amounts,
            )
        return (c.value, c.unallocated, c.amounts)

    best = max((c for c in candidates if c.feasible), key=rank)
    return AllocationPlan(problem=p, best=best, candidates=candidates)
