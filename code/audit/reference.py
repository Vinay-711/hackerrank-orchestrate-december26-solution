"""Synthetic oracle for two independent boxes, coupled caps and discrete choices.
Generate possible spend pairs directly, independently of solver feasibility code.
"""

from fractions import Fraction as F
from itertools import product
from random import Random

from campaign.optimize import ConstraintSet, Leg, Option, Row, solve


def scenarios(seed=711, count=240):
    rng = Random(seed)
    for n in range(count):
        budget = rng.randint(1, 12)
        maxima = [rng.randint(1, 9) for _ in range(2)]
        discrete = [bool(rng.getrandbits(1)) for _ in range(2)]
        minima = [rng.randint(0, u) for u in maxima]
        yields = [F(rng.randint(1, 15), rng.randint(1, 5)) for _ in range(2)]
        profits = [r - 2 for r in yields]
        mode = ("yield", "net", "ratio")[n % 3]
        choice = rng.random() < 0.3
        # Integral polytope for continuous variables: box, sum and singleton cuts.
        shared = rng.randint(1, 14)
        local = rng.randint(1, 7)
        options = tuple(
            Option(
                name=str(i),
                maximum=maxima[i],
                minimum=minima[i],
                fixed=discrete[i],
                profit_per_usd=profits[i],
                legs=(Leg(delivery=str(i), fraction=1, units=yields[i]),),
                refs=("invented",),
            )
            for i in range(2)
        )
        rows = (
            Row(
                label="shared", coefficients=(1, 1), ceiling=shared, refs=("invented",)
            ),
            Row(label="local", coefficients=(0, 1), ceiling=local, refs=("invented",)),
        )
        p = ConstraintSet(
            case_id="simulation",
            campaign_id="fiction",
            budget=budget,
            objective=mode,
            options=options,
            rows=rows,
            exclusive=(("0", "1"),) if choice else (),
        )

        def values(i, maxima=maxima, minima=minima, discrete=discrete):
            return (
                {0, maxima[i]} if discrete[i] else {0, *range(minima[i], maxima[i] + 1)}
            )

        feasible = []
        for a, b in product(values(0), values(1)):
            if a + b > min(budget, shared) or b > local or (choice and a * b):
                continue
            units = a * yields[0] + b * yields[1]
            if mode == "ratio":
                key = (
                    bool(units),
                    -F(a + b) / units if units else 0,
                    units,
                    -a - b,
                    a,
                    b,
                )
            else:
                key = (
                    units if mode == "yield" else a * profits[0] + b * profits[1],
                    -a - b,
                    a,
                    b,
                )
            feasible.append((key, (a, b)))
        yield p, max(feasible)[1]


def check():
    n = 0
    for p, expected in scenarios():
        if solve(p).best.amounts != expected:
            raise ArithmeticError("synthetic oracle disagreement")
        n += 1
    return n


if __name__ == "__main__":
    print("Exhaustive synthetic matches", check())
