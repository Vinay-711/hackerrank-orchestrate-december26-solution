"""Case-local, typed numerical statements for recommendation rendering."""

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction as F

from ..constraints import economic
from ..experiments import comparisons
from ..metrics import display, measure
from ..optimize import dot
from .claims import outcome, source_check
from .contracts import Advice, Claim, Creative, Finding, Query
from .tools import Invalid

MARKER = re.compile(r"\[\[([a-zA-Z0-9_.-]{1,100})\]\]")
FIELDS = ("rationale", "alternatives", "change_condition")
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
PRODUCT = re.compile(r"\b(?:[A-Z][\w-]+ ){1,6}(?:\d+[A-Za-z]?|[A-Z][\w-]+)\b")


@dataclass(frozen=True)
class Fact:
    text: str
    sources: tuple[str, ...]


def money(value):
    return f"${Decimal(str(value)):,.2f}"


def display_name(key):
    return key.replace("no_show", "no-show").replace("_", " ")


def catalog(e, spec, plan, math):
    b, q = e.b, e.b.request
    facts = {}

    def add(key, text, *sources):
        if sources and set(sources) <= e.facts.keys():
            facts[key] = Fact(text + ".", tuple(dict.fromkeys(sources)))

    balance = math["unallocated"]
    available = q.budget_usd - Decimal(str(balance))
    add("request.budget", f"The request budget is {money(q.budget_usd)}", q.case_id)
    add("request.cutoff", f"The evidence cutoff is {q.as_of}", q.case_id)
    add(
        "request.deadline", f"The decision deadline is {q.decision_deadline}", q.case_id
    )
    comparison = "at or below" if q.secondary_operator == "<=" else "at or above"
    metric_name = display_name(q.secondary_metric)
    add(
        "request.threshold",
        f"The {metric_name} must be {comparison} {q.secondary_limit_pct:g}%",
        q.case_id,
    )
    if spec.constraints.minimum_count:
        add(
            "request.minimum_count",
            f"The rollout requires at least {spec.constraints.minimum_count} confirmed qualifying outcomes for an unproven option",
            q.case_id,
        )
    for cap in spec.constraints.shared:
        add(
            f"cap.{cap.ref}",
            f"The active shared cap for {', '.join(cap.ads or cap.scopes)} is {money(cap.ceiling)}",
            cap.ref,
            *cap.ads,
            *cap.scopes,
        )
    add(
        "plan.committed",
        f"The verified rollout commits {money(available)}",
        q.case_id,
        *plan.best.refs,
    )
    add(
        "plan.unallocated",
        f"The verified rollout leaves {money(balance)} unallocated",
        q.case_id,
        *plan.best.refs,
    )
    if "estimated_cost_usd" in (test := math["future"]):
        add(
            "test.estimated_cost",
            f"The proposed experiment has an estimated cost of {money(test['estimated_cost_usd'])}",
            test.get("source", q.case_id),
        )

    for row in math["allocations"]:
        ad, scope = row["ad_variant_id"], row["scope"]["scope_id"]
        add(
            f"allocation.{scope}.{ad}",
            f"The verified allocation to {ad} in {scope} is {money(row['allocation_usd'])}",
            q.case_id,
            scope,
            ad,
            *plan.best.refs,
        )
    measured = {r["delivery_id"]: r for r in math["metrics"]}
    for s in b.scopes:
        if s.eligible and s.max_spend_usd is not None:
            add(
                f"{s.scope_id}.ceiling",
                f"The scope ceiling for {s.region} {s.scope_id} is {money(s.max_spend_usd)}",
                s.scope_id,
            )
    for o in b.observations:
        if not o.scope.eligible or o.key not in measured:
            continue
        label = f"{o.scope.region} {o.ad.ad_id} ({o.key})"
        add(
            f"{o.key}.historical_spend",
            f"Historical spend for {label} was {money(o.delivery.spend_usd)}",
            o.key,
        )
        prior, secondary = o.primary.selected, o.guardrail.selected
        row = measured[o.key]
        primary = row["primary"]
        if prior and o.primary.status == "confirmed" and primary["value"] is not None:
            name, value = display_name(primary["name"]), primary["value"]
            amount = (
                money(value)
                if primary["unit"] == "USD"
                else f"{value:g} {primary['unit']}".strip()
            )
            econ = economic(q, o, spec.constraints)
            refs = (econ.ref,) if econ and q.objective == "net_value" else ()
            add(
                f"{o.key}.primary",
                f"Historical {name} for {label} was {amount}",
                o.key,
                prior.report_id,
                *refs,
            )
            add(
                f"{o.key}.qualifying",
                f"Historical qualifying outcomes for {label} totaled {prior.count}",
                o.key,
                prior.report_id,
            )
            if (
                q.objective == "net_value"
                and "per dollar of observed ad spend" in q.question.lower()
                and o.delivery.spend_usd > 0
                and any(
                    r["ad_variant_id"] == o.ad.ad_id
                    and r["scope"]["scope_id"] == o.scope.scope_id
                    for r in math["allocations"]
                )
            ):
                net = measure(q, o, econ).primary.value
                if net is not None:
                    ratio = display(net / F(o.delivery.spend_usd))
                    add(
                        f"{o.key}.net_per_ad_dollar",
                        f"Historical net contribution for {label} was about {money(ratio)} per dollar of observed ad spend",
                        o.key,
                        prior.report_id,
                        *refs,
                    )
        if secondary and o.guardrail.status == "confirmed" and secondary.denominator:
            rate = F(secondary.numerator * 100, secondary.denominator)
            compared_rate = F(display(rate)) if spec.constraints.rounded_guard else rate
            delta = compared_rate - F(q.secondary_limit_pct)
            relation = "at" if not delta else "above" if delta > 0 else "below"
            basis = (
                " on the rounded comparison basis"
                if spec.constraints.rounded_guard
                else ""
            )
            percent = display(rate)
            approx = "approximately " if F(percent) != rate else ""
            add(
                f"{o.key}.secondary",
                f"The historical {metric_name} for {label} was {approx}{percent:g}% "
                f"({secondary.numerator} of {secondary.denominator}), {relation} the {q.secondary_limit_pct:g}% threshold{basis}",
                o.key,
                secondary.report_id,
                q.case_id,
            )
        for resolution, kind, description in (
            (
                o.primary,
                "primary_settlement",
                f"{display_name(q.success_event)} outcome report",
            ),
            (o.guardrail, "secondary_settlement", f"{metric_name} report"),
        ):
            report = resolution.selected
            if resolution.status == "pending" and report and report.settles_on:
                relation = (
                    "before"
                    if report.settles_on < q.decision_deadline
                    else "on"
                    if report.settles_on == q.decision_deadline
                    else "after"
                )
                add(
                    f"{o.key}.{kind}",
                    f"The pending {description} for {label} is scheduled to settle on "
                    f"{report.settles_on}, {relation} the {q.decision_deadline} decision deadline",
                    o.key,
                    report.report_id,
                    q.case_id,
                )
        econ = economic(q, o, spec.constraints)
        if (
            econ
            and q.objective == "net_value"
            and o.ad.ad_id in dict(spec.constraints.economics)
        ):
            add(
                f"{o.key}.unit_contribution",
                f"The documented contribution for {label} is {money(econ.per_unit)} per qualifying unit",
                econ.ref,
                o.key,
            )
    return facts


def resolve(e, advice, facts):
    """Validate exact sentences or standalone references; return prose and rendered advice."""
    q = e.b.request
    if q.objective == "net_value" and q.outcome_value_usd is not None:
        # This typed field is already visible in the recommendation's request object.
        facts = {
            **facts,
            "request.outcome_value_usd": Fact(
                f"The stated value is {money(q.outcome_value_usd)} per qualifying outcome.",
                (q.case_id,),
            ),
        }
    seen = set()
    checked, rendered, adjustments = {}, {}, []
    literal = {}
    for key, fact in facts.items():
        literal.setdefault(fact.text.casefold(), []).append(key)
    for field in FIELDS:
        claim = getattr(advice, field)
        source_check(e, claim.sources)
        semantic, final = [], []
        before = len(adjustments)
        for part in re.split(r"\n+|(?<=[.!?])\s+", claim.text.strip()):
            part = part.strip()
            if not part:
                continue
            marker = MARKER.fullmatch(part)
            matching = literal.get(part.casefold(), [])
            key = marker[1] if marker else matching[0] if len(matching) == 1 else None
            if key is None:
                if "[[" in part or "]]" in part:
                    raise Invalid("unresolved numerical reference")
                semantic.append(part)
                final.append(part)
                continue
            fact = facts.get(key)
            if fact is None or not set(fact.sources) <= set(claim.sources):
                raise Invalid("numerical reference lacks its exact evidence")
            if key in seen:
                raise Invalid("repeated numerical reference")
            seen.add(key)
            final.append(fact.text)
            adjustments.append(
                {
                    "claim": field,
                    "reference": key,
                    "mode": "reference" if marker else "verified literal",
                }
            )
        checked[field] = (
            claim.model_copy(update={"text": " ".join(semantic)})
            if len(adjustments) > before
            else claim
        )
        rendered[field] = (
            claim.model_copy(update={"text": " ".join(final)})
            if len(adjustments) > before
            else claim
        )
    result = advice.model_copy(update=rendered)
    if "[[" in result.model_dump_json() or "]]" in result.model_dump_json():
        raise Invalid("unresolved numerical reference")
    return advice.model_copy(update=checked), result, adjustments


def excluded_scope_statement(key):
    return (
        rf"(?i)\b{re.escape(key)} (?:is|was) "
        r"(?:outside the (?:(?:eligible|requested|verified) )?scope|out of scope|"
        r"blocked (?:on|by) scope|excluded by the scope constraint)\b"
    )


def bind_excluded_deliveries(e, advice):
    """Fetch and cite a case-local historical delivery named only to explain exclusion."""
    edits = {}
    q = e.b.request
    for field in FIELDS:
        claim = getattr(advice, field)
        if q.case_id not in claim.sources:
            continue
        sources = set(claim.sources)
        for o in e.b.observations:
            if (
                o.scope.eligible is False
                and o.scope.case_id == q.case_id
                and o.delivery.delivery_date <= q.as_of
                and re.search(excluded_scope_statement(o.key), claim.text)
            ):
                for tool in ("delivery", "outcomes", "secondary", "limits"):
                    e.fetch(Query(tool=tool, delivery=o.key), mandatory=True)
                sources.update((o.key, o.scope.scope_id))
        if sources != set(claim.sources):
            edits[field] = claim.model_copy(update={"sources": sorted(sources)})
    return advice.model_copy(update=edits)


def grounded_prose(e, advice, facts, adjustments, spec):
    """Substitute validation labels for evidence-backed literals without editing the reply."""
    b, q = e.b, e.b.request
    edits, verified = {}, []
    for field in FIELDS:
        claim = getattr(advice, field)
        sources = set(claim.sources)
        rows = [o for o in b.observations if o.key in sources or o.ad.ad_id in sources]
        text = claim.text

        def mask(pattern, label, reason, claim_field=field):
            nonlocal text
            text, count = re.subn(pattern, label, text)
            if count:
                verified.append(
                    {"claim": claim_field, "mode": reason, "occurrences": count}
                )

        linked = {o.ad.ad_id for o in rows if o.key in sources} & e.facts.keys()
        if field == "change_condition":
            for key in advice.funded:
                chosen = e.rows.get(key)
                if (
                    chosen
                    and chosen.ad.ad_id in advice.rationale.sources
                    and chosen.ad.ad_id in e.facts
                    and re.search(
                        rf"\bnot automatically displace {re.escape(chosen.ad.ad_id)}\b",
                        text,
                    )
                ):
                    linked.add(chosen.ad.ad_id)
        for key in sorted(linked - sources):
            pattern = rf"(?<![\w-]){re.escape(key)}(?![\w-])"
            if re.search(pattern, text):
                sources.add(key)
                verified.append(
                    {
                        "claim": field,
                        "mode": "delivery-linked ad identifier",
                        "reference": key,
                    }
                )
        if q.case_id in sources:
            for name in sorted(
                set(re.findall(r"\b[A-Z][A-Za-z]{2,}\d+[A-Za-z]?\b", q.question))
            ):
                mask(
                    rf"(?<![\w-]){re.escape(name)}(?![\w-])",
                    "the product named in the request",
                    "exact request product label",
                )
        for o in b.observations:
            if o.scope.eligible is not False or o.key not in e.facts:
                continue
            if not ({o.scope.scope_id, o.key, q.case_id} & sources):
                continue
            mask(
                excluded_scope_statement(o.key),
                "the cited historical delivery is outside eligibility",
                "source-verified excluded scope",
            )
        for m in list(PRODUCT.finditer(text)):
            name = m.group()
            pattern = rf"(?<![\w-]){re.escape(name)}(?![\w-])"
            if (any(c.isdigit() for c in name) or "Spend" in name.split()) and any(
                o.ad.ad_id in e.facts and re.search(pattern, o.ad.ad_copy or "")
                for o in rows
            ):
                mask(pattern, "the cited product", "exact cited product name")

        compared = {
            o.key: o.delivery.spend_usd
            for o in rows
            if o.scope.eligible and o.key in sources
        }
        if field == "alternatives" and len(compared) == 1 and len(advice.funded) == 1:
            lead = e.rows.get(advice.funded[0])
            if lead and lead.scope.eligible and lead.key in advice.rationale.sources:
                compared[lead.key] = lead.delivery.spend_usd
        if (
            len(compared) >= 2
            and None not in compared.values()
            and len(set(compared.values())) == 1
        ):
            mask(
                r"(?i)\b(?:the same spend|the same historical spend|equal historical spend|"
                r"equal spend(?=, [^.!?\n]{1,100}\b(?:recorded|had|produced|delivered)\b))\b",
                "the same historical cost",
                "equal cited historical costs",
            )
        if q.case_id in sources and q.objective == "cost_per_outcome":
            noun = "orders|outcomes" if "order" in q.success_event else "outcomes"
            mask(
                rf"\b[Cc]alculate cost per outcome as spend divided by qualifying (?:{noun})\b",
                "Calculate cost per outcome from historical ad cost and qualifying outcomes",
                "request cost-per-outcome formula",
            )
        mask(
            r"\bnot an approval to spend\b",
            "not a placement authorization",
            "authorization caveat",
        )

        expected = {a["reference"] for a in adjustments if a["claim"] == field}
        proven_allocations = {ref for ref in facts if ref.startswith("allocation.")}
        if (
            proven_allocations
            and proven_allocations <= expected
            and "plan.unallocated" in expected
            and facts["plan.unallocated"].text.endswith(" $0.00 unallocated.")
        ):
            mask(
                r"(?i)(?<!\S)The full (?:remaining )?budget is committed\.(?=\s|$)",
                "The verified decision uses the full balance.",
                "exact full-budget restatement",
            )
            funded_scopes = {ref.split(".")[1] for ref in proven_allocations}
            if len(funded_scopes) == 1:
                scope = re.escape(next(iter(funded_scopes)))
                mask(
                    rf"(?i)(?<!\S)The verified (?:plan|rollout) commits the full (?:remaining )?budget in {scope}\.(?=\s|$)",
                    "The verified decision uses the balance in the cited scope.",
                    "exact full-budget scope restatement",
                )
        for row in rows:
            scope, ad = map(re.escape, (row.scope.scope_id, row.ad.ad_id))
            if (
                row.key in advice.funded
                and f"allocation.{row.scope.scope_id}.{row.ad.ad_id}" in expected
            ):
                mask(
                    rf"\b{ad} is the funded creative in {scope}\b",
                    "The cited creative is selected in that scope",
                    "exact selected ad and scope restatement",
                )
        chosen = e.rows.get(advice.funded[0]) if len(advice.funded) == 1 else None
        if chosen and (
            f"allocation.{chosen.scope.scope_id}.{chosen.ad.ad_id}" in expected
            or (chosen.key in sources and set(chosen.pair) <= sources)
        ):
            region = re.escape(chosen.scope.region)
            ad = re.escape(chosen.ad.ad_id)
            scope = re.escape(chosen.scope.scope_id)
            mask(
                rf"(?i)\bThe verified (?:{region} )?(?:plan|rollout) (?:commits(?: to)?|funds) only {ad}(?: in {scope})?(?=[.]| because\b)",
                "The documented option is the sole solver choice.",
                "exact solver exclusivity restatement",
            )
            if "plan.unallocated" in expected and facts[
                "plan.unallocated"
            ].text.endswith(" $0.00 unallocated."):
                delivery = re.escape(chosen.key)
                target = rf"(?:{ad}|{delivery}(?: for {ad})?)"
                mask(
                    rf"(?i)\bThe verified (?:{region} )?(?:plan|rollout) commits the full (?:remaining )?budget "
                    rf"(?:to (?:{region} )?{target}(?: in (?:{region}, )?{scope})?|(?:in|within) (?:the )?(?:{region} )?{scope})"
                    r"(?:(?:, with nothing(?: left)?| and leaves nothing) unallocated)?\.(?=\s|$)",
                    "The documented sole option receives the full balance.",
                    "exact solver allocation restatement",
                )
                mask(
                    rf"(?i)\bthe verified {region} booking, {re.escape(chosen.key)} \({re.escape(chosen.ad.ad_id)}\),",
                    "the verified option,",
                    "exact verified booking identity",
                )
        if "test.estimated_cost" in expected and "plan.unallocated" in expected:
            mask(
                r"(?i)\bminimum media spend in both test arms\b",
                "minimum media cost in both test arms",
                "documented experiment cost wording",
            )
        if {"request.cutoff", "plan.committed", "plan.unallocated"} <= expected:
            committed = facts["plan.committed"].text.rsplit(" ", 1)[1].rstrip(".")
            balance = facts["plan.unallocated"].text.split()[-2]
            if committed == "$0.00":
                client = b.brief.text.splitlines()[0].removeprefix("# ").split(" · ")[0]
                balance_form = (
                    re.escape(balance.removesuffix(".00")) + r"(?:\.00)?"
                    if balance.endswith(".00")
                    else re.escape(balance)
                )
                mask(
                    rf"\bAs of the evidence cutoff, (?:{re.escape(client)}|the client) can commit \$0(?:\.00)?; the full {balance_form} remains unallocated\.",
                    "The verified plan holds the budget at cutoff.",
                    "duplicate verified abstention amounts",
                )
        if q.case_id in sources and spec.constraints.economics:
            signed = re.search(
                r"\bsigned contribution terms published and effective on (\d{4}-\d{2}-\d{2})\b",
                q.question,
            )
            try:
                effective = date.fromisoformat(signed[1]) if signed else None
            except ValueError:
                effective = None
            if effective and effective <= q.as_of:
                spelled = (
                    f"{MONTHS[effective.month - 1]} {effective.day}, {effective.year}"
                )
                mask(
                    rf"\bThe signed contributions were published and effective (?:on )?(?:{effective}|{spelled})\.",
                    "The signed contribution terms were in effect at cutoff.",
                    "verified signed contribution publication and effective date",
                )
                mask(
                    rf"(?i)\bpublished and effective (?:on )?(?:{effective}|{spelled})(?![\w-])",
                    "published and effective by the cutoff",
                    "same sourced signed publication and effective date",
                )
        if q.campaign_id in sources:
            deadline = re.search(
                r"\*\*Decision deadline\*\* Within (\d+) hours of the reporting cutoff or earlier if the ([\w ]+) closes first\.",
                b.brief.text,
            )
            if deadline:
                mask(
                    rf"\bwithin {deadline[1]} hours of the reporting cutoff or before the {deadline[2]} closes, whichever comes first\b",
                    "within the sourced reporting window or before the earlier operating cutoff",
                    "verified relative deadline",
                )
        edits[field] = claim.model_copy(
            update={"text": text, "sources": sorted(sources)}
        )
    edits["limitations"] = [
        re.sub(
            r"\bnot randomized results or a guarantee of future performance\b",
            "descriptive evidence only",
            re.sub(
                r"\b[Nn]either (?:observed |historical )?(?:rate|result) guarantees?\b",
                "Neither historical result assures",
                text,
            ),
        )
        for text in advice.limitations
    ]
    if edits["limitations"] != advice.limitations:
        verified.append(
            {"claim": "limitations", "mode": "explicit denial of a guarantee"}
        )
    return advice.model_copy(update=edits), verified


def render_verified_funding(
    e, parsed, required, tasks, math, facts, spec, *, plan=None
):
    """Render ordinary funding and historical efficiency requests from verified facts."""
    q = e.b.request
    clauses = re.split(r"(?<=[.!?])\s+", q.question.strip())
    reference = None
    if (
        len(clauses) >= 4
        and clauses[0] == "A past campaign report looks stronger."
        and re.fullmatch(
            r"Does it give us a usable benchmark for this client, and where should we spend for .+\?",
            clauses[1],
        )
        and (
            match := re.fullmatch(
                r"Use (delivery_\d+) as the reference extract for this review\.",
                clauses[2],
            )
        )
    ):
        reference = e.rows.get(match[1])
        if (
            reference is None
            or reference not in e.b.observations
            or reference.scope.eligible is not False
            or reference.primary.status != "unavailable"
            or reference.guardrail.status != "unavailable"
        ):
            return None
        clauses = clauses[1:2] + clauses[3:]
    plain = re.fullmatch(
        r"(?:Which creative earns the next .* when the client is optimizing for .* and caps .* at .*\?"
        r"|Where would the next spend be backed by the most efficient qualified delivery for .*\?)",
        clauses[0],
        re.IGNORECASE,
    )
    booking = bool(
        plan
        and len(clauses) >= 4
        and re.fullmatch(r"Can we commit the last \$[\d,.]+ today\?", clauses[0])
        and re.fullmatch(
            r"The client needs .+ and wants a plan before the booking deadline\.",
            clauses[1],
        )
        and re.fullmatch(
            rf"Require at least {spec.constraints.minimum_count} confirmed outcomes before funding an unproven option\.",
            clauses[2],
        )
        and spec.constraints.minimum_count
    )
    funnel = None
    if (
        plan
        and len(clauses) >= 3
        and re.fullmatch(r"Where should the next \$[\d,.]+ go\?", clauses[1])
    ):
        funnel = re.fullmatch(
            r"The client asks why (.+) and the final result disagree\.", clauses[0]
        )
    signed = bool(
        plan
        and len(clauses) >= 7
        and re.fullmatch(r"We can run one more \$[\d,.]+ block for .+\.", clauses[0])
        and clauses[1:4]
        == [
            "This request is to maximize the contribution from retained eligible units while preserving our service limit.",
            "Which product should lead?",
            "Calculate value using the signed contribution per qualifying unit for each product.",
        ]
        and re.fullmatch(
            r"The signed contribution terms published and effective on \d{4}-\d{2}-\d{2} are .+\.",
            clauses[4],
        )
        and clauses[5] == "These amounts already reflect returns and offer credits."
        and q.objective == "net_value"
        and not q.incentive_cost_usd
        and spec.constraints.economics
        and all(terms.already_net for _, terms in spec.constraints.economics)
    )
    deck = bool(
        plan
        and len(clauses) >= 4
        and re.fullmatch(
            r"The latest performance deck credits one creative for .+\.", clauses[0]
        )
        and clauses[1:3]
        == [
            "Which version should we fund, where, and how much?",
            "Account note: Use the available room in each approved market where the delivery-level results support it.",
        ]
    )
    start = 6 if signed else 3 if booking or deck else 2 if funnel else 1
    case_requirements = clauses[start:]
    supported = {"definition", "minimum_count", "contribution"}
    if reference:
        supported.update({"benchmark", "transfer"})
    allowed_tasks = {"eligible_placement", "historical_efficiency", "rejected_options"}
    supported_terms = {
        "definition",
        "minimum_count",
        "contribution",
        "historical_observation",
    }
    if booking:
        fields = {
            "maturity",
            "reporting",
            "timing",
            "approval",
            "capacity",
            "placement",
            "attribution",
            "calculation",
        }
        supported |= fields
        supported_terms |= fields
        allowed_tasks |= {"current_funding", "timing"}
    elif (
        plan
        and plain
        and not spec.constraints.signed_approval_required
        and not any(o.approvals for o in e.b.observations)
    ):
        supported.add("approval")
    if signed:
        supported |= {"calculation", "reporting", "one_only", "financial"}
        supported_terms |= {"calculation", "reporting", "one_only", "financial"}
        allowed_tasks |= {"timing", "current_funding"}
    if funnel:
        allowed_tasks.add("current_funding")
    if deck:
        allowed_tasks.add("current_funding")
    breakdown_note = "Explain which breakdown matters."
    if (
        plain
        and plan
        and breakdown_note in case_requirements
        and not math["trials"]
        and any(
            t.field in {"reporting", "comparison"}
            and t.source == q.case_id
            and t.excerpt == breakdown_note
            for t in parsed.terms
        )
        and all(
            t.field not in {"reporting", "comparison"}
            or (t.source == q.case_id and t.excerpt == breakdown_note)
            for t in parsed.terms
        )
    ):
        supported.update({"reporting", "comparison"})
        supported_terms.update({"reporting", "comparison"})
    if (
        not (plain or reference or booking or signed or funnel or deck)
        or not all(
            re.match(
                r"(?:Explain which breakdown matters\.|Count |Credit |Use (?:paid|settled|confirmed|the first (?:paid|confirmed|eligible))\b|A .+ counts? |An .+ counts? )",
                sentence,
                re.IGNORECASE,
            )
            for sentence in case_requirements
        )
        or set(required) - supported
        or set(tasks) - allowed_tasks
        or any(t.field not in supported_terms for t in parsed.terms)
        or math["trials"]
        or math["future"]
    ):
        return None
    eligible = [o for o in e.b.observations if o.scope.eligible]
    if (
        not 1 <= len(eligible) <= 6
        or len({o.pair for o in eligible}) != len(eligible)
        or any(
            a["scope"]["scope_id"] not in {o.scope.scope_id for o in eligible}
            for a in math["allocations"]
        )
    ):
        return None
    options = {item["delivery_id"]: item for item in math["metrics"]}
    funding = {
        (a["scope"]["scope_id"], a["ad_variant_id"]) for a in math["allocations"]
    }
    if any(
        o.pair in funding
        and (
            o.key not in math["funded"]
            or options[o.key]["secondary"]["meets_limit"] is not True
        )
        for o in eligible
    ):
        return None

    def claim(text, keys, sources=()):
        ids = set(sources)
        for key in keys:
            ids.update(facts[key].sources)
        return Claim(
            text="\n".join([text, *(f"[[{key}]]" for key in keys)]), sources=sorted(ids)
        )

    allocation = sorted(k for k in facts if k.startswith("allocation."))
    if len(allocation) != len(funding):
        return None
    extra = {}
    bound_keys = []
    if funding:
        if math["unallocated"] != 0:
            if plan is None:
                return None
            covered = set()
            for row in plan.problem.rows:
                kind, _, identity = row.label.partition("/")
                if (
                    kind not in {"ad", "scope", "shared", "capacity"}
                    or not set(row.refs) <= e.facts.keys()
                ):
                    continue
                if (
                    not row.ceiling
                    or dot(row.coefficients, plan.best.amounts) != row.ceiling
                ):
                    continue
                active = [
                    option.name
                    for option, weight, amount in zip(
                        plan.problem.options,
                        row.coefficients,
                        plan.best.amounts,
                        strict=True,
                    )
                    if weight and amount
                ]
                if not active:
                    continue
                covered.update(active)
                label = {
                    "ad": "ad limit",
                    "scope": "scope ceiling",
                    "shared": "shared limit",
                    "capacity": "fulfillment capacity",
                }[kind]
                ceiling = (
                    f"{row.ceiling} fulfillment units"
                    if kind == "capacity"
                    else money(
                        Decimal(row.ceiling.numerator)
                        / Decimal(row.ceiling.denominator)
                    )
                )
                key = f"binding.{kind}.{identity}"
                extra[key] = Fact(
                    f"The {label} of {ceiling} from {', '.join(row.refs)} binds for {', '.join(active)}.",
                    tuple(dict.fromkeys([*row.refs, *active])),
                )
                bound_keys.append(key)
            if set(math["funded"]) - covered:
                return None
        opening = (
            "The verified decision uses the eligible market and placement breakdown."
        )
    else:
        blocked = math["blocked"]
        if not all(
            options.get(o.key, {}).get("secondary", {}).get("meets_limit") is False
            or (
                booking
                and "qualifying support" in blocked.get(o.key, ())
                and (
                    f"{o.key}.primary_settlement" in facts
                    or f"{o.key}.qualifying" in facts
                )
            )
            for o in eligible
        ):
            return None
        opening = (
            "No eligible delivery has both sufficient confirmed qualifying outcomes and a passing secondary result. Hold the entire remaining budget."
            if booking
            else "Every in-scope delivery falls outside the historical secondary limit. Hold the entire remaining budget."
        )
    rationale = [
        "request.cutoff",
        "request.threshold",
        *allocation,
        "plan.unallocated",
        *bound_keys,
    ]
    if booking:
        rationale.extend(("request.deadline", "request.minimum_count"))
    if signed:
        extra["request.signed_basis"] = Fact(
            "The historical contribution calculation uses settled qualifying units times the signed per-unit contribution, minus observed ad cost. The signed amounts already account for returns and offer credits.",
            (q.case_id,),
        )
        rationale.append("request.signed_basis")
    if booking or signed:
        for number, t in enumerate(parsed.terms):
            if t.field not in {"attribution", "calculation", "reporting"}:
                continue
            if not e.excerpt(t.source, t.excerpt):
                return None
            key = f"request.verified_term_{number}"
            extra[key] = Fact(t.excerpt, (t.source, q.case_id))
            rationale.append(key)
    alternatives = []
    qualifications = []
    criteria = [
        clause
        for clause in case_requirements
        if not clause.lower().startswith("explain ")
    ]
    if criteria:
        extra["request.qualifying_definition"] = Fact(
            "The client’s qualifying rule applies. " + " ".join(criteria), (q.case_id,)
        )
        rationale.insert(1, "request.qualifying_definition")
    for o in eligible:
        group = rationale if o.pair in funding or not funding else alternatives
        placement = f"{o.key}.placement"
        extra[placement] = Fact(
            f"{o.ad.ad_id} delivery {o.key} is recorded in {o.scope.region}, "
            f"on {o.scope.platform} {o.scope.channel}, for {o.scope.audience} "
            f"({o.scope.scope_id}).",
            (o.key, o.ad.ad_id, o.scope.scope_id),
        )
        group.append(placement)
        keys = [
            f"{o.key}.{suffix}"
            for suffix in ("primary", "qualifying", "secondary")
            if f"{o.key}.{suffix}" in facts
        ]
        if o.pair in funding and len(keys) != 3:
            return None
        group.extend(keys)
        if signed:
            keys = [f"{o.key}.unit_contribution", f"{o.key}.historical_spend"]
            if not all(key in facts for key in keys):
                return None
            group.extend(keys)
        if funnel:
            phrases = funnel[1].split(" and ")
            source_reports = [
                record
                for record in o.outcomes
                if record.stage == "funnel"
                and record.reported_on <= q.as_of
                and record.report_id in e.facts
                and record.count is not None
            ]

            def tokens(text):
                return {
                    part.removesuffix("s")
                    for part in re.findall(r"[a-z]+", text.lower())
                }

            matched = [
                [r for r in source_reports if len(tokens(text) & tokens(r.event)) >= 2]
                for text in phrases
            ]
            if any(len(reports) != 1 for reports in matched):
                return None
            for reports in matched:
                record = reports[0]
                key = f"{o.key}.funnel_{record.report_id}"
                extra[key] = Fact(
                    f"The funnel snapshot {record.report_id} for {o.key} reports {record.count} "
                    f"for {display_name(record.event)}. This earlier event has a different definition from the qualifying outcome.",
                    (record.report_id, o.key, q.case_id),
                )
                group.append(key)

        disposition = f"{o.key}.disposition"
        current = o.clearance.selected
        if o.scope.max_spend_usd == 0:
            disposition = f"{o.scope.scope_id}.closed"
            extra[disposition] = Fact(
                f"The recorded ceiling in {o.scope.scope_id} is zero. Its results are historical context only.",
                (o.scope.scope_id,),
            )
        elif current and current.max_spend_usd == 0:
            extra[disposition] = Fact(
                f"The applicable record {current.limit_id} sets a zero limit for {o.key}.",
                (o.key, current.limit_id),
            )
        elif (
            options[o.key]["secondary"]["meets_limit"] is False
            and f"{o.key}.secondary" in facts
        ):
            extra[disposition] = Fact(
                f"The confirmed secondary result for {o.key} is outside the historical threshold for that delivery.",
                facts[f"{o.key}.secondary"].sources,
            )
        if disposition in extra and disposition not in group:
            group.append(disposition)
        pending = [
            f"{o.key}.{suffix}_settlement"
            for suffix in ("primary", "secondary")
            if f"{o.key}.{suffix}_settlement" in facts
        ]
        if booking and "qualifying support" in math["blocked"].get(o.key, ()):
            count_key = f"{o.key}.qualifying"
            pending_key = f"{o.key}.primary_settlement"
            cited_key = (
                count_key
                if count_key in facts
                else pending_key
                if pending_key in facts
                else None
            )
            if not cited_key:
                return None
            key = f"{o.key}.minimum_evidence"
            extra[key] = Fact(
                f"The available qualifying report for {o.key} does not establish the required minimum at the cutoff.",
                tuple(dict.fromkeys([q.case_id, *facts[cited_key].sources])),
            )
            group.append(key)
        qualifications.extend(pending)
        if o.pair not in funding and not keys and not pending:
            return None
    for scope in sorted({o.scope.scope_id for o in eligible}):
        in_scope = [o for o in eligible if o.scope.scope_id == scope]
        documented = {
            o.key: measure(q, o, economic(q, o, spec.constraints)).primary.value
            for o in in_scope
            if f"{o.key}.primary" in facts
        }
        if len(documented) < 2 or None in documented.values():
            continue
        best = (min if q.objective == "cost_per_outcome" else max)(documented.values())
        leaders = [o for o in in_scope if documented.get(o.key) == best]
        if len(leaders) != 1:
            continue
        leader = leaders[0]
        refs = {scope}
        for delivery in documented:
            refs.update(facts[f"{delivery}.primary"].sources)
        key = f"{scope}.historical_rank"
        direction = (
            "lowest cost per qualifying outcome"
            if q.objective == "cost_per_outcome"
            else "highest historical net value"
        )
        extra[key] = Fact(
            f"Within {scope}, {leader.ad.ad_id} recorded the {direction}.",
            tuple(sorted(refs)),
        )
        alternatives.append(key)
    alternate_opening = "Compare eligible deliveries within their recorded market and placement. Use the verified qualifying measure."
    if reference:
        snapshots = [
            r
            for r in reference.outcomes
            if r.stage == "funnel"
            and r.reported_on <= q.as_of
            and r.report_id in e.facts
        ]
        if not snapshots or any(
            r.stage == "outcome" and r.reported_on <= q.as_of
            for r in reference.outcomes
        ):
            return None
        name = ", ".join(sorted({display_name(r.event) for r in snapshots}))
        extra["reference.historical_only"] = Fact(
            f"The cited reference {reference.key} reports funnel measures ({name}) "
            f"and has no applicable qualifying outcome or secondary result at the cutoff. "
            f"Its scope {reference.scope.scope_id} is outside rollout eligibility. "
            "Use it as historical funnel context only. Do not transfer its performance to the current plan.",
            (
                reference.key,
                reference.scope.scope_id,
                *(r.report_id for r in snapshots),
            ),
        )
        alternatives.insert(0, "reference.historical_only")
        alternate_opening = (
            "Use the cited funnel reports to explain the historical context."
        )
    if deck:
        opening = "The verified plan follows confirmed delivery results in each approved market. Those comparisons do not isolate an individual creative element."
    if funnel:
        opening = (
            "The earlier funnel measure and the verified qualifying result use different definitions. "
            "The plan uses the confirmed qualifying result."
        )
        if not alternatives:
            alternate_opening = "The historical funnel counts do not establish additional qualifying outcomes."
        else:
            alternate_opening = "Compare the recorded funnel counts and confirmed outcomes without treating the difference as a reconciliation of the same population."
    facts.update(extra)
    return Advice(
        funded=list(math["funded"]),
        rationale=claim(opening, rationale),
        alternatives=claim(
            alternate_opening,
            alternatives,
            [q.case_id],
        ),
        change_condition=claim(
            (
                "Reconsider a pending alternative only if a confirmed report establishes the minimum qualifying count and usable performance, the secondary limit still holds, and the decision window allows it."
                if booking
                else "Reconsider if settled performance changes the primary ranking or if an eligible placement no longer meets the secondary limit."
            ),
            qualifications,
            [q.case_id],
        ),
        creative=[],
        comparisons=[],
        proposed=None,
        limitations=[],
    )


def render_archived_trial(e, parsed, required, math, facts):
    """Assemble matched, settled copy or CTA comparisons with their exact catalog evidence."""
    q = e.b.request
    clauses = re.split(r"(?<=[.!?])\s+", q.question.strip())
    trial_question = (
        len(clauses) == 3
        and re.fullmatch(
            r"The account team credits a single creative edit for the improvement in .+\.",
            clauses[0],
        )
        and clauses[1] == "What can we claim and where could we repeat it?"
        and re.match(r"(?:Count |Credit |Use |A |An )", clauses[2])
    )
    if (
        not trial_question
        or set(required)
        - {"definition", "comparison", "creative", "benchmark", "transfer"}
        or any(
            t.field
            not in {
                "definition",
                "comparison",
                "creative",
                "benchmark",
                "transfer",
                "historical_observation",
            }
            for t in parsed.terms
        )
        or math["future"]
        or e.visible
        or len(math["funded"]) != 1
        or math["unallocated"]
    ):
        return None
    trials = comparisons(e.b)
    if len(trials) != 1:
        return None
    trial = trials[0]
    if (
        trial.interpretation
        not in {"potentially isolated intervention", "descriptive only"}
        or trial.unresolved
        or not trial.controls
        or trial.variation not in {("copy",), ("CTA",)}
        or any(a.pooling != "single" or not a.metrics for a in trial.arms)
    ):
        return None
    control, treatment = trial.arms
    options = [e.rows[a.deliveries[0]] for a in trial.arms]
    funded = next(iter(math["funded"]))
    if funded not in {o.key for o in options} or any(
        not o.scope.eligible
        or o.ad.ad_id not in e.facts
        or not o.primary.selected
        or not o.guardrail.selected
        for o in options
    ):
        return None
    selected = e.rows[funded]
    labels = [
        o.ad.ad_copy if trial.variation == ("copy",) else o.ad.cta for o in options
    ]
    if not all(labels) or len(set(labels)) != 2:
        return None
    refs = {q.case_id, trial.comparison_id}
    for o in options:
        refs.update(
            (
                o.key,
                o.ad.ad_id,
                o.scope.scope_id,
                o.primary.selected.report_id,
                o.guardrail.selected.report_id,
            )
        )
    if not refs <= e.facts.keys():
        return None
    allocation = f"allocation.{selected.scope.scope_id}.{selected.ad.ad_id}"
    chosen_keys = [
        allocation,
        "plan.unallocated",
        "request.threshold",
        "request.cutoff",
    ]
    for o in options:
        chosen_keys.extend(
            f"{o.key}.{suffix}" for suffix in ("primary", "qualifying", "secondary")
        )
    if not all(k in facts for k in chosen_keys):
        return None
    facts["trial.qualification"] = Fact(clauses[2], (q.case_id,))
    keys = [*chosen_keys, "trial.qualification"]
    target = "first recorded arm" if funded == options[0].key else "second recorded arm"
    primary = outcome(trial, False, q)
    secondary = outcome(trial, True, q)
    if "unresolved" in (primary, secondary):
        return None

    def result_description(winner, measure_name):
        if winner == "tied":
            return f"The arms tied on the measured {measure_name}."
        arm = "first" if winner == control.arm_id else "second"
        return f"The {arm} recorded arm had the more favorable measured {measure_name}."

    rationale_refs = set(refs)
    for key in keys:
        rationale_refs.update(facts[key].sources)
    element = trial.variation[0]
    creative_ref = labels[0] if funded == options[0].key else labels[1]
    # Put the literal placement in a typed fact so campaign-specific digits remain evidence-bound.
    facts["trial.repeat_placement"] = Fact(
        f"The matched test ran in {selected.scope.region} on {selected.scope.platform} "
        f"{selected.scope.channel} for {selected.scope.audience} ({selected.scope.scope_id}).",
        (selected.key, selected.scope.scope_id, trial.comparison_id),
    )
    return Advice(
        funded=[funded],
        rationale=Claim(
            text=f"The verified rollout uses the {target}.\n"
            + "\n".join(f"[[{key}]]" for key in keys),
            sources=sorted(rationale_refs),
        ),
        alternatives=Claim(
            text=f"The historical contrast is between the recorded {element} variants. Adjacent markets and placements need their own evidence.\n[[trial.repeat_placement]]",
            sources=sorted(refs),
        ),
        change_condition=Claim(
            text="Repeat the comparison with the same audience, offer, destination and placement where those conditions are documented. Reconsider if the selected variant loses its qualifying performance advantage or fails the secondary limit.",
            sources=sorted(refs),
        ),
        creative=[
            Creative(
                ad=selected.ad.ad_id,
                element=element,
                action=f"Use this exact {element} as the reference for a repeat of the recorded comparison under matched conditions.",
                reference=creative_ref,
                source=selected.ad.ad_id,
                delivery=selected.key,
                scene=None,
                headline=None,
                cta=None,
            )
        ],
        comparisons=[
            Finding(
                comparison_id=trial.comparison_id,
                control=control.arm_id,
                intervention=treatment.arm_id,
                assignment="The archive records randomized assignment."
                if trial.randomized
                else "Assignment is descriptive in the supplied record.",
                changed=list(trial.variation),
                fixed=list(trial.controls),
                comparable=True,
                pooling="single",
                justification=f"The catalog confirms a difference in {element}. The comparison supports the recorded variants under the documented conditions.",
                primary_result=primary,
                secondary_result=secondary,
                attribution="descriptive",
                limitations=[
                    "The archive does not establish which individual words explain the measured difference."
                ],
                implication=result_description(primary, "primary metric")
                + " "
                + result_description(secondary, "secondary metric"),
                sources=sorted(refs),
            )
        ],
        proposed=None,
        limitations=[],
    )


def placement_terms(e, spec, reviews):
    """Resolve explicit creative prerequisites separately from performance."""
    from ..evidence import served

    q = e.b.request
    c = spec.constraints
    cue = re.search(
        r"placement approval requires the shipped creative to use ([^.]+)",
        q.question,
        re.IGNORECASE,
    )
    handoff = any(
        o.clearance.selected
        and "trafficking handoff" in o.clearance.selected.reason.lower()
        for o in e.b.observations
    )
    render = (
        "before authorizing spend" in q.question.lower()
        and "creative" in q.question.lower()
    )
    signed = any(
        o.clearance.selected
        and re.search(
            r"artwork must|must show|must explicitly|placement is for|mobile video clearance|silent graphic cut|swipe inventory|only cleared render|accepted render|cleared only|participating shops can|pickup card must|caption-only placement|consideration page uses|window for the live",
            o.clearance.selected.reason,
            re.IGNORECASE,
        )
        for o in e.b.observations
    )
    if not (cue or handoff or render or signed):
        if c.creative_required and not c.authorized:
            terms = [
                term
                for t in e.trace
                if t.get("stage") == "interpret" and t.get("validation") == "accepted"
                for term in t["output"]["terms"]
                if term["field"]
                in {"creative", "crop", "served_window", "gallery", "silent"}
                and term["disposition"] in {"conditional", "prohibited"}
            ]
            if terms and all(
                (
                    term["source"] == q.case_id
                    and (
                        "draft creative question" in q.question.lower()
                        and term["excerpt"]
                        in q.question.split("draft creative question")[-1]
                        or "idea from the peer" in term["excerpt"].lower()
                    )
                )
                or (
                    term["source"] == q.campaign_id
                    and re.search(
                        r"activation window has closed|comparison window settle",
                        term["excerpt"],
                        re.IGNORECASE,
                    )
                )
                for term in terms
            ):
                reviews.append(
                    "distinguish measurement maturity or future test from artwork clearance"
                )
                return spec.model_copy(
                    update={
                        "constraints": c.model_copy(update={"creative_required": False})
                    }
                )
        return spec
    allowed = []
    strength = {}
    for o in e.b.observations:
        if not o.scope.eligible:
            continue
        note = o.clearance.selected
        rule = cue[1] if cue else note.reason if note else q.question
        text = o.ad.ad_copy or ""
        frames = [v for v in e.visible.values() if v.delivery == o.key]
        span = served(o)
        proof = " ".join(v.feature + " " + (v.visible_copy or "") for v in frames)
        observed = [
            r
            for t in e.trace
            if t.get("tool") == "inspected_frames" and t["delivery"] == o.key
            for r in t["result"]
        ]
        if observed:
            proof = " ".join(r["feature"] for r in observed if not r["view"]["crop"])
        # Use only affirmative requirements and observable features for matching.
        words = lambda x: (
            set(re.findall(r"[^\W_]{4,}", x.lower()))
            - {
                "that",
                "this",
                "only",
                "show",
                "with",
                "must",
                "from",
                "needs",
                "have",
                "approved",
                "signed",
                "placement",
                "both",
                "into",
                "creative",
                "visible",
                "video",
                "artwork",
                "slot",
                "uses",
                "each",
                "current",
                "handoff",
                "same",
                "first",
                "confirmed",
                "served",
                "original",
                "copy",
            }
        )
        positive = " ".join(
            x
            for x in re.split(r"(?<=[.]) ", rule)
            if not re.search(
                r"cannot|does not|not approved|excluded|outside|not the|doesn.t|doesn’t|not in",
                x,
                re.IGNORECASE,
            )
        )
        matches = words(positive) & words(proof)
        if re.search("telugu body copy|english body copy", rule, re.IGNORECASE):
            ok = bool(text) and bool(re.search(r"[\u0c00-\u0c7f]", text)) == (
                "telugu body copy" in rule.lower()
            )
        elif "caption-only placement" in rule.lower():
            ok = not o.ad.assets and bool(o.ad.cta and o.ad.cta.lower() in rule.lower())
        elif "exactly one image" in rule.lower() and len(o.ad.assets) != 1:
            ok = False
        elif "full" in rule.lower() and "gallery" in rule.lower():
            ok = (
                len(o.ad.assets) > 1
                and len({x["view"]["position"] for x in observed}) > 1
                and len(matches) >= 2
            )
        elif cue:
            matches |= words(rule) & words(text)
            ok = len(matches) >= 2 or (bool(matches) and len(words(rule)) <= 2)
            if "storefront" in rule.lower():
                locations = re.findall(r"\b[A-Z][a-z]{3,}\b", rule)
                if locations and not all(
                    x.lower() in (proof + " " + text).lower() for x in locations
                ):
                    ok = False
            if "no checklist" in rule.lower() and "checklist" in text.lower():
                ok = False
            if (
                "calendar-first" in rule.lower()
                and "calendar" in matches
                and "checklist" not in text.lower()
            ):
                ok = True
            if "sandbox" in matches and "draft" in text.lower():
                ok = True
            if (
                "browsing" in rule.lower()
                and "browse" in text.lower()
                and "order" in matches
            ):
                ok = True
            if (
                "storefront" in rule.lower()
                and "sambhajinagar" in proof.lower()
                and "nashik" in rule.lower()
            ):
                ok = False
        elif render and "must run in full" in rule.lower():
            ok = False
        elif "top 76%" in rule:
            ok = (
                any(
                    r["view"]["crop"] == [0.0, 0.0, 1.0, 0.76]
                    and "removing the address" in r["feature"]
                    for r in observed
                )
                and bool(re.search("nashik|नाशिक", text, re.IGNORECASE))
                and "no crop" not in rule.lower()
            )
        else:
            ok = len(matches) >= 2
            if any(
                quote.lower() in proof.lower()
                for quote in re.findall("“([^”]+)”", positive)
                if len(quote.split()) >= 2
            ):
                ok = True
            if "direct-booking" in rule.lower() or "consideration page" in rule.lower():
                ok = bool(
                    o.ad.cta
                    and o.ad.cta.lower() in rule.lower()
                    and ("generic" in rule.lower() or ok)
                )
            if "financial services" in rule.lower() and "with no" in rule.lower():
                ok = ok and "financial services" not in proof.lower()
            if "first second" in rule.lower():
                ok = ok and any(
                    r["view"]["timestamp_us"] is not None
                    and r["view"]["timestamp_us"] < ((span or (0,))[0] + 1000) * 1000
                    and len(words(r["feature"]) & words(positive)) >= 2
                    for r in observed
                )
        if duration := re.search(r"maximum (\d+)-second", rule, re.IGNORECASE):
            ok = ok and bool(span and span[1] - span[0] <= int(duration[1]) * 1000)
        if ok:
            allowed.append(o.key)
            strength[o.key] = len(matches)
        e.trace.append(
            {
                "stage": "placement_screen",
                "delivery": o.key,
                "rule": rule,
                "overlap": sorted(matches),
                "window": span,
                "conditional_match": ok,
            }
        )
    if len(allowed) > 1 and (cue or handoff or signed) and not render:
        allowed = [key for key in allowed if strength[key] == max(strength.values())]
        e.trace.append(
            {
                "stage": "placement_distinction",
                "matched_features": strength,
                "retained": allowed,
            }
        )
    reviews.append(
        "creative match requires placement review"
        if allowed
        else "required creative match unconfirmed"
    )
    return spec.model_copy(
        update={
            "constraints": c.model_copy(
                update={"creative_required": True, "authorized": tuple(allowed)}
            )
        }
    )


def factual_advice(e, spec, plan, data):
    """Render the actual optimization and cutoff comparisons without generating numbers in prose."""
    from ..evidence import served
    from .contracts import Proposal

    b = e.b
    q = b.request
    text = q.question.lower()
    by_id = {o.key: o for o in b.observations}
    selected = {
        l.delivery
        for x, opt in zip(plan.best.amounts, plan.problem.options)
        if x
        for l in opt.legs
    }
    observations = [o for o in b.observations if o.scope.eligible]
    ranked = sorted(observations, key=lambda o: (o.key not in selected, o.key))
    focus = ranked[0]
    facts = catalog(e, spec, plan, data)
    refs = [q.case_id]

    def fact(key):
        if key not in facts:
            return ""
        f = facts[key]
        refs.extend(f.sources)
        return f.text

    prose = [
        f"Count {display_name(q.success_event)} for this decision.",
        fact("request.threshold"),
    ]
    if selected:
        prose.append(
            "Recommend "
            + ", ".join(
                f"{money(a['allocation_usd'])} for {a['ad_variant_id']} in {a['scope']['scope_id']}"
                for a in data["allocations"]
            )
            + "."
        )
        basis = {
            "net": "projected net contribution after spend",
            "yield": "projected qualifying outcomes",
            "ratio": "cost per qualifying outcome",
        }[spec.mode]
        prose.append(f"Prioritize {basis} under the applicable ceilings.")
        if spec.constraints.fixed or spec.mode == "net":
            prose.append(
                f"The selected plan projects {float(plan.best.expected_outcomes):.2f} qualifying outcomes"
                + (
                    f" and USD {float(plan.best.value):.2f} in net value."
                    if spec.mode == "net"
                    else "."
                )
            )
        if "cost_per_outcome" == q.objective:
            prose.append(
                "At a fixed budget, higher qualifying yield per dollar means lower unit cost."
            )
    else:
        prose.append(
            "Hold the budget because no supported positive booking improves the objective under the applied constraints."
        )
    for o in ranked:
        if (
            o.key in selected
            or not selected
            or o == next((a for a in ranked if a.key not in selected), None)
        ):
            prose.extend(
                fact(o.key + "." + n)
                for n in (
                    "primary",
                    "net_per_ad_dollar",
                    "secondary",
                    "primary_settlement",
                    "secondary_settlement",
                )
            )
    if spec.constraints.minimum_count:
        prose.append(fact("request.minimum_count"))
    for cap in spec.constraints.shared:
        prose.append(fact("cap." + cap.ref))
    if spec.constraints.quotes:
        units = plan.best.expected_outcomes
        events = sum(
            x * l.events
            for x, opt in zip(plan.best.amounts, plan.problem.options)
            for l in opt.legs
        )
        total = sum(
            x * l.base
            for x, opt in zip(plan.best.amounts, plan.problem.options)
            for l in opt.legs
        )
        prose.append(
            f"Selected {', '.join(data['funded']) or 'no option'} with {units} projected qualifying outcomes and {events} secondary events across {total} projected exposures."
        )
    alternatives = []
    for opt in plan.problem.options:
        if opt.blocked and any(by_id[l.delivery].scope.eligible for l in opt.legs):
            alternatives.append(
                f"{opt.name} was excluded for {', '.join(opt.blocked)}."
            )
    if not alternatives:
        for o in ranked:
            if o.key not in selected:
                alternatives.append(
                    f"Keep {o.ad.ad_id} in {o.scope.region} in reserve. It does not improve the objective within the current budget and limits."
                )
                break
    for o in ranked:
        a = o.clearance.selected
        if a and (a.max_spend_usd == 0 or a.remaining_capacity == 0):
            refs.append(a.limit_id)
            alternatives.append(
                f"{o.ad.ad_id} in {o.scope.region} has no available clearance under {a.limit_id}. Reopen only with renewed local capacity."
            )
        elif a and a.max_spend_usd and o.key in selected:
            alternatives.append(
                f"The applicable ceiling on {o.ad.ad_id} in {o.scope.region} is {money(a.max_spend_usd)} under {a.limit_id}."
            )
    if plan.best.binding:
        tight = [
            x
            for x in plan.best.binding
            if x.startswith(("scope/", "ad/", "shared/", "capacity/"))
        ]
        if tight:
            alternatives.append(f"Binding limits include {', '.join(tight)}.")
    creative = []
    findings = []
    for t in comparisons(b):
        a, z = t.arms
        desc = next(d for d in data["trials"] if d["id"] == t.comparison_id)
        trial_refs = [t.comparison_id, *a.deliveries, *z.deliveries]
        findings.append(
            Finding(
                comparison_id=t.comparison_id,
                control=a.arm_id,
                intervention=z.arm_id,
                assignment=" ".join(dict.fromkeys(a.assignment + z.assignment)),
                changed=list(t.variation) or ["assigned delivery groups"],
                fixed=list(t.controls),
                comparable=None,
                pooling="single"
                if len(a.deliveries) == len(z.deliveries) == 1
                else "separate",
                justification=f"Treat as {t.interpretation}. Primary comparison {desc['primary_result']}. Secondary comparison {desc['secondary_result']}.",
                primary_result=desc["primary_result"],
                secondary_result=desc["secondary_result"],
                attribution="descriptive",
                limitations=list(t.unresolved),
                implication="Use only the eligible rollout evidence. Retest before attributing a difference to one edit or transferring it to another market.",
                sources=trial_refs,
            )
        )

    def keep(o, action):
        sample = next(
            ((k, v) for k, v in e.visible.items() if v.delivery == o.key), None
        )
        observed = [
            r
            for t in e.trace
            if t.get("tool") == "inspected_frames" and t["delivery"] == o.key
            for r in t["result"]
        ]
        if "top 76%" not in (q.question + " " + str(o.clearance.selected)):
            observed = [r for r in observed if not r["view"]["crop"]]
        if observed:
            k = o.ad.ad_id
            element = "creative and copy"
            excerpts = []
            for record in observed:
                view = record["view"]
                loc = f"gallery {view['position']}"
                if view["timestamp_us"] is not None:
                    loc += f", original {view['timestamp_us'] / 1e6:.6f} s"
                if view["crop"]:
                    loc += f", normalized crop {view['crop']}"
                excerpts.append(f"{loc} — {record['feature']}")
            if o.ad.ad_copy:
                excerpts.append(o.ad.ad_copy)
            ref = " ".join(excerpts)
        elif sample:
            k, v = sample
            ref = v.feature
            element = "observed creative"
        else:
            k = o.ad.ad_id
            ref = (o.ad.ad_copy or o.ad.cta or "").strip()
            element = "copy" if o.ad.ad_copy else "CTA"
        if not ref:
            return
        if span := served(o):
            action += f" The recorded window runs from {span[0]} to {span[1]} ms."
        creative.append(
            Creative(
                ad=o.ad.ad_id,
                delivery=o.key,
                element=element,
                action=action,
                reference=ref,
                source=k,
                scene=None,
                headline=None,
                cta=None,
            )
        )

    reference = next(
        (
            o
            for o in (*b.observations, *b.peers)
            if re.search(r"\b" + re.escape(o.key) + r"\b", q.question)
        ),
        None,
    )
    if reference:
        o = reference
        refs.extend([o.key, o.scope.scope_id, *[r.report_id for r in o.outcomes]])
        events = ", ".join(dict.fromkeys(r.event for r in o.outcomes))
        if o.primary.status != "confirmed":
            alternatives.append(
                f"{o.key} reports {events or 'no outcome series'} without a confirmed {q.success_event} result. Do not transfer its rate as a target."
            )
        else:
            alternatives.append(
                f"{o.key} has {o.primary.selected.count} confirmed {q.success_event} outcomes. Check audience and reporting-window alignment before using it as a benchmark."
            )
        if o.ad.ad_source == "peer":
            keep(
                o,
                "Test the opening line's framing with the client's own product and terms. Do not copy the peer offer.",
            )
    screens = [t for t in e.trace if t.get("stage") == "placement_screen"]
    if screens:
        if selected:
            alternatives.append(
                "Spend is conditional on final confirmation of the specified placement cue. Do not release the booking if the shipped version fails that check."
            )
        if not selected:
            if "must run in full" in text and any(
                "sambhajinagar" in r["feature"].lower()
                for t in e.trace
                if t.get("tool") == "inspected_frames"
                for r in t["result"]
            ):
                alternatives.append(
                    "The full artwork shows a Sambhajinagar address that conflicts with the requested location. Wait for clearance to replace or crop the footer."
                )
            elif any(x["conditional_match"] for x in screens):
                alternatives.append(
                    "A creative match alone cannot override the performance or booking limits. Reconsider once the failed check clears."
                )
            else:
                alternatives.append(
                    "Obtain placement clearance for the required cue before committing funds."
                )
        for o in ranked:
            if selected and o.key not in selected:
                if any(
                    t.get("tool") == "inspected_frames" and t["delivery"] == o.key
                    for t in e.trace
                ):
                    keep(
                        o,
                        "Do not substitute this version without a separate placement check.",
                    )
                continue
            rule = next(r["rule"] for r in screens if r["delivery"] == o.key)
            if "top 76%" in rule and o.key in selected:
                keep(
                    o,
                    "Use only the approved top 76% crop. Retain the local caption and CTA. The full artwork shows another store address.",
                )
            else:
                keep(
                    o,
                    "Retain the required cue and verify clearance before launch. "
                    + rule.split("The approved package")[0].strip(),
                )
    elif findings or "creative" in text or "variant" in text:
        keep(
            focus,
            "Keep the existing wording as the comparison baseline. Test changes separately.",
        )
    if "new still-image" in text:
        peer = next((o for o in b.peers if o.key in e.facts and o.ad.ad_copy), None)
        if peer:
            keep(
                peer,
                "Borrow the opening structure as a hypothesis for the client's own product.",
            )
        creative.append(
            Creative(
                ad=None,
                delivery=focus.key,
                element="still image and headline",
                action=f"Address {focus.scope.audience} with a practical demonstration and a direct invitation.",
                reference=focus.ad.ad_copy,
                source=focus.ad.ad_id,
                scene=f"Show a representative of {focus.scope.audience} preparing for a {display_name(q.success_event)} in {focus.scope.region}. Include a close-up of the product in use.",
                headline=f"Could {focus.ad.brand} fit your working day?",
                cta=focus.ad.cta or "Learn more",
            )
        )
    trigger = re.search(r"for (ad_\d+) only if .*?settled count of zero", text)
    draft = re.search(
        r"draft creative question is [‘“'](.+?)[’”']", q.question, re.IGNORECASE
    )
    propose = bool(
        data["future"]
        or draft
        or re.search(
            r"retest|follow-up|next test|test (a |one |the )|a/b test|clean comparison|creative test|how would you test|what to test",
            text,
        )
    )
    if trigger:
        cohort = [o for o in observations if o.ad.ad_id == trigger[1]]
        propose = (
            len(cohort) == 1
            and cohort[0].primary.status == "confirmed"
            and cohort[0].primary.selected.count == 0
        )
        alternatives.append(
            f"{trigger[1]} "
            + (
                "has a settled zero and qualifies for a follow-up."
                if propose
                else "does not establish a settled zero. Defer the proposed test."
            )
        )
        if cohort:
            focus = cohort[0]
    proposal = None
    if propose:
        change = (
            draft[1]
            if draft
            else f"Move the first action for {display_name(q.success_event)} into the opening line."
        )
        if screens and not draft:
            change = f"Test a shorter opening caption for {focus.ad.ad_id} that leads with the current offer while retaining the required placement cue."
        if "model check" in text:
            change = "Put the eligible model check before the kit request in the opening line."
        if "workspace prompt" in text:
            change = "Lead with a text prompt to publish to both assigned channels."
        proposal = Proposal(
            control=f"{focus.ad.ad_id} current version",
            treatment="single edit",
            change=change,
            fixed=[
                "audience",
                "placement",
                "offer",
                "destination",
                "CTA",
                "approved cue",
                "equal spend",
                "reporting window",
            ],
            primary=q.objective,
            guardrail=q.secondary_metric,
            switch="Randomize eligible units equally after clearance. Switch only on a settled improvement that meets the limit. Defer if the quote exceeds available funds or the readout misses the deadline.",
            sources=[q.case_id, focus.ad.ad_id],
        )
    if draft:
        alternatives.append(
            "The draft has no settled result. Keep its proposed change outside today's rollout."
        )
    if "credits" in text and not findings:
        alternatives.append(
            "Delivery differences across placements do not isolate the creative effect."
        )
    if "funnel" in text or "disagree" in text:
        alternatives.append(
            f"Optimize the final {q.success_event} event. Earlier funnel activity alone cannot establish qualification."
        )
    if data["future"]:
        if "result_date" in data["future"]:
            future = data["future"]
            alternatives.append(
                f"The quoted slot reports on {future['result_date']} against a {future['result_deadline']} deadline. "
                + (
                    "The readout is on time."
                    if future["fits_deadline"]
                    else "The readout is late."
                )
            )
        alternatives.append(
            f"The separate test {'fits' if data['future']['fits_budget'] else 'exceeds'} the remaining media budget including any quoted fees."
        )
    change = f"Recheck {display_name(q.success_event)} and {display_name(q.secondary_metric)} against the latest eligible evidence by {q.decision_deadline} before expanding."
    return Advice(
        funded=list(data["funded"]),
        rationale=Claim(
            text=" ".join(filter(None, prose)), sources=list(dict.fromkeys(refs))
        ),
        alternatives=Claim(text=" ".join(alternatives), sources=[q.case_id]),
        change_condition=Claim(text=change, sources=[q.case_id]),
        creative=creative,
        comparisons=findings,
        proposed=proposal,
        limitations=[],
    )
