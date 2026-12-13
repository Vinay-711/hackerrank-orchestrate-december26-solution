"""Extract explicit experiment prices without imputing enrollment or splitting total quotes."""

import re
from datetime import date
from fractions import Fraction as F

from .domain import USD, Name, Record
from .experiments import Enrollment, TestQuote, future


class PriceFloor(Record):
    arm: USD
    fee: USD
    ref: Name

    def minimum(self):
        return 2 * F(self.arm) + F(self.fee)

    def per_arm_room(self, available):
        return max(F(0), (F(available) - F(self.fee)) / 2)

    def shortfall(self, available):
        return max(F(0), self.minimum() - F(available))


class Slot(Record):
    label: Name
    ref: Name
    quote: TestQuote


def price_floor(q):
    match = re.search(
        r"\$(\d+(?:\.\d+)?)(?: of media (?:for each|per) arm|-per-arm minimum)(?: plus a one-time \$(\d+(?:\.\d+)?) setup fee)?",
        q.question,
        re.IGNORECASE,
    )
    if match:
        return PriceFloor(arm=match[1], fee=match[2] or 0, ref=q.case_id)


MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def calendar(text, year):
    days = re.findall(r"\b(" + "|".join(MONTHS) + r") (\d{1,2})\b", text)
    if len(set(days)) != 1:
        raise ValueError("ambiguous date")
    return date(year, MONTHS.index(days[0][0]) + 1, int(days[0][1]))


def scheduled(b):
    q = b.request
    slots = []
    for a in {o.clearance.selected for o in b.observations if o.clearance.selected}:
        text = a.reason
        if "day zero" not in text:
            continue
        deadline = calendar(q.question, q.as_of.year)
        starts = re.search(r"begins (\d{4}-\d\d-\d\d)", text)
        start = (
            date.fromisoformat(starts[1]) if starts else calendar(text, q.as_of.year)
        )
        if start < q.as_of:
            raise ValueError("stale or ambiguous year")
        lag = re.search(
            r"allow (\d+|two)(?: more)? days after delivery", text, re.IGNORECASE
        )
        if not lag:
            raise ValueError("missing lag")
        days = 2 if lag[1] == "two" else int(lag[1])

        def add(
            label,
            arm,
            fee=0,
            total=None,
            *,
            start=start,
            days=days,
            deadline=deadline,
            a=a,
        ):
            quote = TestQuote(
                control=arm,
                treatment=arm,
                fee=fee,
                start=start,
                lag_days=days,
                result_deadline=deadline,
                published=a.reported_on,
                effective=a.effective_on,
                total_media=total,
            )
            slots.append(Slot(label=label, ref=a.limit_id, quote=quote))

        if "mutually exclusive" in text:
            offers = re.findall(r"(\w+) costs \$(\d+) total, needs (\d+) [^.]+", text)
            for label, price, minimum in offers:
                sentence = next(s for s in text.split(".") if label + " costs" in s)
                available = re.search(
                    r"has (\d+) (?:available|approved unique users) per arm", sentence
                )
                daily = re.search(r"deliver[s]? (\d+) per arm per day", sentence)
                if not available or not daily:
                    raise ValueError("inventory missing")
                add(
                    label,
                    Enrollment(
                        cost=None,
                        required=minimum,
                        available=available[1],
                        daily=daily[1],
                    ),
                    total=price,
                )
            if len(offers) < 2:
                raise ValueError("incomplete alternatives")
        else:
            price = re.search(r"\$(\d+) (?:for each|per) arm", text)
            setup = re.search(r"setup is \$(\d+) once", text)
            minimum = re.search(r"(?:must book|slot takes) (\d+) ", text)
            available = re.search(r"(\d+) available per arm", text)
            daily = re.search(r"(\d+) (?:assigned )?per arm (?:per|each) day", text)
            if (
                not all((price, minimum, available, daily))
                or not setup
                and "no setup charge" not in text
            ):
                raise ValueError("incomplete scheduled terms")
            add(
                "quoted",
                Enrollment(
                    cost=price[1],
                    required=minimum[1],
                    available=available[1],
                    daily=daily[1],
                ),
                setup[1] if setup else 0,
            )
    return tuple(sorted(slots, key=lambda s: (s.ref, s.label)))


def largest_feasible(q, slots, rollout):
    """Only for alternatives explicitly ordered by enrollment."""
    fits = [s for s in slots if future(q, s.quote, rollout).feasible]
    return max(
        fits,
        key=lambda s: (s.quote.control.required + s.quote.treatment.required, s.label),
        default=None,
    )
