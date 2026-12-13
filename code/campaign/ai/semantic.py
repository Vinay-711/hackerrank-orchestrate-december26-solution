"""Quoted obligations narrow executable constraints. Unknown obligations block release."""

import json
import re
from datetime import date
from decimal import Decimal, InvalidOperation

from ..constraints import ConstraintSpec, RequestSpec, Restriction, interpret
from ..metrics import Economics
from .contracts import Header
from .tools import Invalid

SIGNALS = {
    "maturity": r"settle|pending|mature|confirmed|qualif|zero",
    "financial": r"contribution|incentive|refund|credits|net value",
    "authority": r"signed|dashboard|audit|reconcil|approval|certif",
    "placement": r"market|region|audience|placement|language|translat",
    "booking": r"booking|prorat|block|bundle|overlap|exclusive",
    "capacity": r"capacity|shared cap|local|ceiling|clearance",
    "comparison": r"trial|comparison|experiment|arm|control",
    "assignment": r"assign|expand|roster|household|repeated|refill|replenish",
    "attribution": r"credit|caus|isolat|lift|attribut|changed",
    "visual": r"video|image|\bvisible\b|gallery|footage|shown|crop|silent|opening scene|served playback",
    "transfer": r"transfer|carry|reuse|generaliz|benchmark|roll out",
    "test": r"\b(?:test|retest|tests|testing)\b|control arm|treatment|per arm|setup fee",
    "forecast": r"forecast|expect|project|worst.case|uncertain|unresolved",
    "peer": r"peer|competitor|reference extract|inspir",
    "original": r"new creative|new concept|brief|storyboard",
}


def signals(b, *, visual_pattern=SIGNALS["visual"]):
    text = (
        b.request.question.lower()
        + " "
        + " ".join(
            o.clearance.selected.reason.lower()
            for o in b.observations
            if o.clearance.selected
        )
    )
    kinds = {
        kind
        for kind, p in SIGNALS.items()
        if re.search(visual_pattern if kind == "visual" else p, text)
    }
    if any(
        r.status == "pending" for o in b.observations for r in (o.primary, o.guardrail)
    ):
        kinds.add("maturity")
    if b.request.objective == "net_value":
        kinds.add("financial")
    if any(o.experiments for o in b.observations):
        kinds.update(("comparison", "assignment", "attribution"))
    if any(o.segments for o in b.observations) and "visual" in kinds:
        kinds.add("served")
    return sorted(kinds)


def canonical(q):
    fields = {k: str(getattr(q, k)) for k in Header.model_fields if k != "direction"}
    return Header(
        **fields, direction="min" if q.objective == "cost_per_outcome" else "max"
    )


def header_provenance(q):
    # Original strings come from the typed request row, independent of model formatting.
    items = []
    for name, value in canonical(q).model_dump().items():
        field = "objective" if name == "direction" else name
        unit = {
            "secondary_limit_pct": "percent",
            "budget_usd": "USD",
            "as_of": "date",
            "decision_deadline": "date",
        }.get(name, "identifier")
        items.append(
            {
                "field": name,
                "value": value,
                "unit": unit,
                "operator": q.secondary_operator
                if name == "secondary_limit_pct"
                else "=",
                "source": q.case_id,
                "excerpt": str(getattr(q, field)),
                "source_field": field,
                "effective_on": None,
                "scope": [q.case_id],
                "ambiguous": False,
                "disposition": "permitted",
                "derived": name == "direction",
            }
        )
    return items


NUMERIC_TERMS = {
    "minimum_count",
    "minimum_spend",
    "contribution",
    "incentive",
    "shared",
    "guardrail",
}
TARGET_FIELDS = frozenset(Restriction.model_fields["field"].annotation.__args__)
OPERATOR_ALIASES = {"≥": ">=", "≤": "<=", "==": "="}
REQUEST_FIELD_MARKERS = frozenset(
    ("@budget_usd", "@decision_deadline", "@secondary_limit_pct", "@outcome_value_usd")
)
TYPED_MARKERS = REQUEST_FIELD_MARKERS | {"@eligible", "@max_spend_usd"}


def term_operator(t):
    return OPERATOR_ALIASES.get(t.operator, t.operator) or None


def typed_contribution(t, q):
    return (
        t.field == "contribution"
        and t.source == q.case_id
        and not t.scope
        and q.outcome_value_usd is not None
        and t.excerpt == str(q.outcome_value_usd)
        and Decimal(t.value) == q.outcome_value_usd
        and term_operator(t) == "="
        and t.disposition == "permitted"
    )


class TermError(Invalid):
    def __init__(self, index, reason):
        self.index = index
        self.reason = str(reason)
        super().__init__(f"term {index + 1}: {reason}")


def scope_field(e, t):
    if t.scope == [t.source]:
        return next((s for s in e.b.scopes if s.scope_id == t.source), None)
    return None


def exact_amount(text, expected):
    try:
        value = Decimal(text)
        return expected is not None and value.is_finite() and value == expected
    except InvalidOperation:
        return False


def raw_fields(text):
    # Legacy model output sometimes quotes an exact JSON field or field list.
    if not text.startswith('"'):
        return {}
    try:
        pairs = json.loads("{" + text + "}", object_pairs_hook=list)
    except (ValueError, TypeError):
        return {}
    return dict(pairs) if len(dict(pairs)) == len(pairs) else {}


def signed_contribution_clause(e, t):
    """Associate a quoted amount with its named product and enclosing signed date."""
    q = e.b.request
    if (
        t.field != "contribution"
        or t.source != q.case_id
        or len(t.scope) != 1
        or t.ambiguous
        or t.disposition not in ("conditional", "permitted")
        or t.unit not in ("USD", "USD per qualifying unit")
        or term_operator(t) != "="
        or not t.effective_on
    ):
        return None
    key = t.scope[0]
    target = {o.ad.ad_id for o in e.b.observations if key in (o.key, o.ad.ad_id)}
    for match in re.finditer(
        r"\bsigned contribution terms published and effective on (\d{4}-\d{2}-\d{2}) "
        r"are ((?:[^.\n]|(?<=\d)\.(?=\d))+)\.",
        q.question,
        re.IGNORECASE,
    ):
        if match[1] != t.effective_on or match[1] > str(q.as_of):
            continue
        for amount in re.finditer(
            r"\$([\d.]+) (?:per qualifying unit )?for (ad_\d+)\b", match[2]
        ):
            if (
                t.excerpt == amount[0]
                and target == {amount[2]}
                and exact_amount(t.value, Decimal(amount[1]))
            ):
                return match[0]
    return None


def normalize_term(e, t):
    """Canonicalize only verified source representations. Preserve asserted values."""
    source, delimiter, field = t.source.rpartition("@")
    marker = "@" + field
    if (
        delimiter
        and marker in TYPED_MARKERS
        and isinstance(record := e.facts.get(source), dict)
        and field in record
    ):
        value = record[field]
        literal = (
            json.dumps(value)
            if value is None or isinstance(value, bool)
            else str(value)
        )
        if t.excerpt in (literal, marker):
            t = t.model_copy(update={"source": source, "excerpt": marker})
    record = e.facts.get(t.source)
    q = e.b.request
    updates = {}
    if t.excerpt in ("@eligible", "@max_spend_usd") and len(t.scope) == 1:
        delivery = e.rows.get(t.scope[0])
        if delivery and delivery.scope.scope_id == t.source:
            updates["scope"] = [t.source]
    if (
        t.excerpt == "@eligible"
        and t.field in ("audience", "approval")
        and t.value in ("true", "false")
    ):
        updates["field"] = "rollout"
    if (
        t.field == "minimum_count"
        and t.unit == "confirmed outcomes"
        and re.search(r"\bconfirmed outcomes\b", t.excerpt, re.IGNORECASE)
        and e.excerpt(t.source, t.excerpt)
    ):
        updates["unit"] = "count"
    if t.source in (q.case_id, e.b.brief.campaign_id) and t.scope == [t.source]:
        updates["scope"] = []
    if t.source == q.case_id:
        # A redundant scope is equivalent to the request only when the
        # archive has exactly one eligible scope. Never widen a subset.
        if t.excerpt in REQUEST_FIELD_MARKERS and t.scope:
            eligible = [s.scope_id for s in e.b.scopes if s.eligible is True]
            if len(eligible) == 1 and t.scope == eligible:
                updates["scope"] = []
        if (
            t.field in ("financial", "evidence_selection", "calculation")
            and t.effective_on == str(q.as_of)
            and e.excerpt(t.source, t.excerpt)
            and re.search(r"\btoday\b", t.excerpt, re.IGNORECASE)
            and not re.search(r"\beffective\b|\bactivat\w+", t.excerpt, re.IGNORECASE)
        ):
            updates["effective_on"] = None
        if (
            t.field == "guardrail"
            and t.excerpt == "@secondary_limit_pct"
            and t.unit == "%"
        ):
            updates["unit"] = "percent"
        if (
            t.excerpt == "@decision_deadline"
            and t.field == "reporting"
            and exact_decision_date(q, t)
        ):
            updates["field"] = "expiry"
        if (
            t.field == "contribution"
            and t.excerpt == "@outcome_value_usd"
            and t.unit == "USD per " + q.success_event.replace("_", " ")
        ):
            updates["unit"] = "USD"
    if updates:
        t = t.model_copy(update=updates)
    if clause := signed_contribution_clause(e, t):
        t = t.model_copy(
            update={"excerpt": clause, "unit": "USD", "disposition": "permitted"}
        )
    scope = scope_field(e, t)
    supplied = raw_fields(t.excerpt)
    if t.source == q.case_id and not t.scope:
        if (
            t.field == "financial"
            and exact_amount(t.value, q.budget_usd)
            and t.unit == "USD"
            and term_operator(t) in ("=", "<=")
            and (
                supplied == {"budget_usd": record["budget_usd"]}
                or e.excerpt(t.source, t.excerpt)
                and not re.search(
                    r"\b(?:no|not|never|cannot|except|only)\b", t.excerpt, re.IGNORECASE
                )
                and any(
                    exact_amount(amount, q.budget_usd)
                    for alternatives in re.findall(
                        r"\btoday['’]s\s+\$([\d.]+)|\bhas\s+\$([\d.]+)\s+to\s+commit\b",
                        t.excerpt,
                        re.IGNORECASE,
                    )
                    for amount in alternatives
                    if amount
                )
            )
        ):
            return t.model_copy(update={"excerpt": "@budget_usd"})
        if t.field == "expiry" and supplied == {
            "decision_deadline": record["decision_deadline"]
        }:
            return t.model_copy(update={"excerpt": "@decision_deadline"})
    if (
        isinstance(record, dict)
        and supplied
        and all(
            k in record and type(record[k]) is type(v) and record[k] == v
            for k, v in supplied.items()
        )
    ):
        if (
            scope
            and t.field == "rollout"
            and (
                set(supplied) == {"eligible"}
                or set(supplied) == {"audience"}
                and not scope.eligible
            )
        ):
            return t.model_copy(update={"excerpt": "@eligible"})
        if scope and t.field == "financial" and set(supplied) == {"max_spend_usd"}:
            return t.model_copy(update={"excerpt": "@max_spend_usd"})
    if scope and t.field == "rollout" and t.excerpt == str(scope.eligible).lower():
        return t.model_copy(update={"excerpt": "@eligible"})
    if (
        t.field == "guardrail"
        and t.source == q.case_id
        and not t.scope
        and (
            (
                t.excerpt in (q.secondary_metric, q.secondary_operator)
                or supplied
                and isinstance(record, dict)
                and "secondary_metric" in supplied
                and "secondary_operator" in supplied
                and all(
                    record.get(k) == v and v is not None for k, v in supplied.items()
                )
            )
            and exact_amount(t.value, q.secondary_limit_pct)
            and term_operator(t) == q.secondary_operator
        )
    ):
        return t.model_copy(update={"excerpt": "@secondary_limit_pct"})
    if (
        t.field == "guardrail"
        and not t.unit
        and not t.operator
        and e.excerpt(t.source, t.excerpt)
        and re.fullmatch(
            r"the latest [a-z -]+ audit replaces the previous [a-z -]+[.]?",
            t.excerpt.lower(),
        )
        and (
            t.value.lower().rstrip(".").removeprefix("the ")
            == t.excerpt.lower().rstrip(".").removeprefix("the ")
            or t.value.lower().rstrip(".").removeprefix("use ")
            == t.excerpt.lower().rstrip(".").replace(" replaces ", " in place of ")
        )
    ):
        return t.model_copy(
            update={
                "field": "evidence_selection",
                "unit": None,
                "operator": None,
            }
        )
    if (
        t.field == "refund"
        and t.effective_on
        and t.source == q.case_id
        and t.excerpt.lower().startswith("these amounts already reflect ")
        and q.question.count(t.excerpt) == 1
    ):
        prefix = q.question.split(t.excerpt, 1)[0]
        # The immediately preceding signed clause must have the quoted date and
        # the same subjects. Digits or dates elsewhere cannot license expansion.
        match = re.search(
            r"(signed contribution terms published and effective on (\d{4}-\d{2}-\d{2}) "
            r"are ((?:[^.\n]|(?<=\d)\.(?=\d))+)\.\s*)$",
            prefix,
            re.IGNORECASE,
        )
        if (
            match
            and t.scope
            and set(t.scope) == set(re.findall(r"\bfor ([\w-]+)", match[3]))
        ) and match[2] == t.effective_on:
            return t.model_copy(update={"excerpt": match[1] + t.excerpt})
    return t


def exact_decision_date(q, t):
    return (
        not t.unit
        and term_operator(t) in (None, "=", "<=")
        and t.value == str(q.decision_deadline)
    )


def validate_typed_field(e, t):
    q = e.b.request
    scope = scope_field(e, t)
    op = term_operator(t)
    if t.excerpt == "@max_spend_usd" and t.field in (
        "financial",
        "capacity",
        "approval",
    ):
        current = [
            (o, o.clearance.selected)
            for o in e.b.observations
            if o.clearance.selected and o.clearance.selected.limit_id == t.source
        ]
        if len(current) == 1:
            o, a = current[0]
            if (
                t.scope == [o.key]
                and not t.ambiguous
                and t.effective_on in (None, str(a.effective_on))
                and t.unit == "USD"
                and op == "<="
                and exact_amount(t.value, a.max_spend_usd)
                and t.disposition
                in (
                    ("conditional", "permitted", "prohibited")
                    if a.max_spend_usd == 0
                    else ("conditional", "permitted")
                )
            ):
                return
            raise Invalid("approval citation does not match current record")
    if t.effective_on or t.ambiguous:
        raise Invalid("typed citation needs an unambiguous current record")
    if t.excerpt == "@eligible" and t.field == "rollout" and scope:
        label = "eligible" if scope.eligible else "ineligible"
        expected = {
            "true" if scope.eligible else "false",
            label,
            f"{scope.region} scope {label}".lower(),
            f"{label} {scope.region} inventory".lower(),
            f"{scope.audience} is {label}".lower(),
            f"{label} {scope.region} {scope.channel.replace('_', ' ')} scope".lower()
            if scope.channel
            else "",
        }
        if (
            t.value.lower() in expected
            and not t.unit
            and op in (None, "=")
            and (t.disposition == ("permitted" if scope.eligible else "prohibited"))
        ):
            return
    if (
        t.excerpt == "@max_spend_usd"
        and t.field in ("financial", "capacity")
        and scope
        and (
            (
                t.unit == "USD"
                and op == "<="
                and exact_amount(t.value, scope.max_spend_usd)
                and t.disposition in ("conditional", "permitted")
            )
            or (
                scope.max_spend_usd is None
                and t.unit in (None, "USD")
                and op is None
                and t.value == "null"
                and t.disposition == "unspecified"
            )
        )
    ):
        return
    if t.source == q.case_id and not t.scope:
        if (
            t.excerpt == "@budget_usd"
            and t.field == "financial"
            and t.unit == "USD"
            and op in (None, "=", "<=")
            and exact_amount(t.value, q.budget_usd)
            and t.disposition in ("conditional", "permitted")
        ):
            return
        if (
            t.excerpt == "@decision_deadline"
            and t.field == "expiry"
            and exact_decision_date(q, t)
            and t.disposition in ("conditional", "permitted")
        ):
            return
        if (
            t.excerpt == "@secondary_limit_pct"
            and t.field == "guardrail"
            and (
                t.unit == "percent"
                and op == q.secondary_operator
                and exact_amount(t.value, q.secondary_limit_pct)
                and t.disposition != "prohibited"
            )
        ):
            return
        if (
            t.excerpt == "@outcome_value_usd"
            and t.field == "contribution"
            and (
                t.unit == "USD"
                and exact_amount(t.value, q.outcome_value_usd)
                and op == "="
                and t.disposition == "permitted"
            )
        ):
            return
    raise Invalid("typed source field or claimed relation mismatch")


def validate_term(e, t):
    t = normalize_term(e, t)
    if t.source not in e.facts:
        raise Invalid("invalid source reference")
    if not t.value.strip():
        raise Invalid("missing constraint value")
    if t.excerpt.startswith("@"):
        validate_typed_field(e, t)
        return
    if not e.excerpt(t.source, t.excerpt):
        raise Invalid("invalid source excerpt")
    op = term_operator(t)
    if t.field in TARGET_FIELDS:
        if op not in (None, "=", "in", "!=", "not in"):
            raise Invalid("categorical operator")
        if op in ("!=", "not in") and t.disposition != "prohibited":
            raise Invalid("categorical polarity")
        if t.unit not in (None, "") and (t.unit, op) != ("count", "="):
            raise Invalid("categorical unit")
    if not set(t.scope) <= set(e.index()) | {s.scope_id for s in e.b.scopes} | {
        o.ad.ad_id for o in e.b.observations
    }:
        raise Invalid("unknown scope")
    text = t.excerpt.lower()
    record = e.facts[t.source]
    fragments = (
        [record]
        if isinstance(record, str)
        else (record.values() if isinstance(record, dict) else [])
    )
    for val in fragments:
        if not isinstance(val, str) or t.excerpt not in val:
            continue
        start = val.index(t.excerpt)
        context = re.split(r"[.!?\n]", val[:start])[-1][-100:].lower()
        if t.disposition == "permitted" and re.search(
            r"\b(no|never|not|except|without|unless|cannot|exclude|only if)\b", context
        ):
            raise Invalid("negated permission")
        if t.effective_on and not (
            t.effective_on in t.excerpt
            or isinstance(record, dict)
            and record.get("effective_on") == t.effective_on
        ):
            raise Invalid("uncited activation")
    if t.effective_on:
        explicit = set(re.findall(r"\beffective (?:on|from) (\d{4}-\d{2}-\d{2})", text))
        if explicit and explicit != {t.effective_on}:
            raise Invalid("activation date does not match cited clause")
        if isinstance(record, dict) and record.get("effective_on") not in (
            None,
            t.effective_on,
        ):
            raise Invalid("activation date does not match source record")
        if t.effective_on not in t.excerpt and not (
            isinstance(e.facts[t.source], dict)
            and e.facts[t.source].get("effective_on") == t.effective_on
        ):
            raise Invalid("uncited activation")
        try:
            effective = date.fromisoformat(t.effective_on)
        except ValueError:
            raise Invalid("invalid effective date") from None
        if effective > e.b.request.as_of and t.field not in (
            "experiment",
            "rollout",
            "expiry",
        ):
            raise Invalid("later-effective constraint")
    if t.disposition == "permitted" and re.search(
        r"\b(?:cannot|except|not|never|excluded|prohibited|unless|only if|without)\b",
        text,
    ):
        raise Invalid("negated permission")
    if t.field in NUMERIC_TERMS:
        if not t.unit:
            raise Invalid("missing numeric unit")
        if not op:
            raise Invalid("missing numeric operator")
        try:
            v = Decimal(t.value)
        except InvalidOperation:
            raise Invalid("numeric term") from None
        nums = re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?", text.replace("$", ""))
        if not v.is_finite() or v not in map(Decimal, nums):
            raise Invalid("unsigned or altered amount")
        if t.field in ("minimum_spend", "contribution", "incentive", "shared"):
            # The amount must be attached to a currency marker. A different
            # dollar figure elsewhere in the quote does not ground this value.
            amounts = re.findall(
                r"(?<![\w.])([+-]?\$[+-]?\d+(?:\.\d+)?|[+-]?\d+(?:\.\d+)?\s*usd\b)",
                text,
            )
            if (
                t.unit != "USD"
                or not typed_contribution(t, e.b.request)
                and v
                not in {
                    Decimal(a.replace("$", "").removesuffix("usd").strip())
                    for a in amounts
                    if not re.search(r"[+-]\$[+-]", a)
                }
            ):
                raise Invalid("currency amount")
        if (
            t.field == "contribution"
            and t.scope
            and (
                len(amounts) > 1 or re.search(r"\b(?:revenue|historical spend)\b", text)
            )
        ):
            # Resolve only amount-to-subject relations explicitly stated in this quote.
            clauses = re.split(r"[;\n]|(?<=[a-z])\.\s|,|\band\b", text)
            covered = set()
            for clause in clauses:
                if re.search(r"\b(?:revenue|historical spend)\b", clause):
                    continue
                for amount, subject in re.findall(
                    r"([+-]?\$[+-]?\d+(?:\.\d+)?) (?:per qualifying unit )?for ([\w-]+)",
                    clause,
                ):
                    if exact_amount(amount.replace("$", ""), v):
                        covered.add(subject)
            linked = {
                o.key.lower() for o in e.b.observations if o.ad.ad_id.lower() in covered
            }
            if not set(map(str.lower, t.scope)) <= covered | linked:
                raise Invalid("financial scope or amount role unsupported")
        if t.field in ("contribution", "incentive") and not (
            op == "=" or op == "per qualifying unit" and "per qualifying unit" in text
        ):
            raise Invalid("financial operator")
        if t.field == "shared" and op != "<=":
            raise Invalid("shared operator")
        if t.field == "minimum_spend" and (op != ">=" or v < 0):
            raise Invalid("minimum spend")

        if t.field in ("minimum_count", "minimum_spend") and not re.search(
            r"at least|minimum|>=|no less|must (?:fund|spend)", text
        ):
            raise Invalid("unverified minimum")
        if t.field == "minimum_count" and (
            v < 0 or v != int(v) or op != ">=" or t.unit != "count"
        ):
            raise Invalid("minimum count")
        if t.field == "guardrail":
            q = e.b.request
            typed_limit = t.source == q.case_id and t.excerpt == str(
                q.secondary_limit_pct
            )
            percentages = {
                Decimal(n)
                for n in re.findall(
                    r"(?<![\w.])([-+]?\d+(?:\.\d+)?)\s*(?:%|percent\b)", text
                )
            }
            if (
                v != q.secondary_limit_pct
                or op != q.secondary_operator
                or t.unit != "percent"
                or not (typed_limit or v in percentages)
            ):
                raise Invalid("guardrail conflict")
            # Explicit bounds in prose cannot contradict the typed limit.
            for direction, n in re.findall(
                r"(at least|no less than|>=|≥|at most|no more than|<=|≤)\s*"
                r"([-+]?\d+(?:\.\d+)?)\s*(?:%|percent\b)",
                text,
            ):
                sign = (
                    ">="
                    if direction in ("at least", "no less than", ">=", "≥")
                    else "<="
                )
                if Decimal(n) == v and op != sign:
                    raise Invalid("guardrail direction")
    if (
        t.field in Restriction.model_fields["field"].annotation.__args__
        and t.value.lower().rstrip(".").strip() not in text
    ):
        raise Invalid("unsupported target")


def validate_interpretation(e, parsed, *, deterministic_fields=()):
    header = canonical(e.b.request)
    for k in Header.model_fields:
        x, y = getattr(parsed.header, k), getattr(header, k)
        if k in ("budget_usd", "secondary_limit_pct"):
            try:
                match = Decimal(x) == Decimal(y)
            except InvalidOperation:
                match = False
        else:
            match = x == y
        if not match:
            raise Invalid("structured conflict " + k)
    for index, t in enumerate(parsed.terms):
        try:
            validate_term(e, t)
        except Invalid as exc:
            raise TermError(index, exc) from None
    expected = {"definition"}
    c = interpret(e.b).constraints
    if c.minimum_count:
        expected.add("minimum_count")
    if c.shared:
        expected.add("shared")
    if c.fixed:
        expected.add("fixed")
    if c.quotes:
        expected.update(["overlap", "forecast"])
    if c.economics:
        expected.add("contribution")
    if c.bounds:
        expected.add("uncertainty")
    text = e.b.request.question.lower()
    if re.search(r"\b(?:new creative|original brief|new concept)\b", text):
        expected.add("original")
    if re.search(r"\b(?:only|must|never|do not|cannot)\b", text) and not any(
        re.search(r"\b(?:only|must|never|do not|cannot)\b", t.excerpt, re.IGNORECASE)
        for t in parsed.terms
    ):
        raise Invalid("missing restriction")
    if any(o.experiments for o in e.b.observations):
        expected.add("comparison")
    if not expected <= set(parsed.required):
        raise Invalid(
            "missing obligations " + ",".join(sorted(expected - set(parsed.required)))
        )
    if not (expected - {"comparison", "original"} - set(deterministic_fields)) <= {
        t.field for t in parsed.terms
    }:
        raise Invalid("missing quoted constraint")
    if (
        c.minimum_count
        and (
            "minimum_count" not in deterministic_fields
            or any(t.field == "minimum_count" for t in parsed.terms)
        )
        and not any(
            t.field == "minimum_count" and Decimal(t.value) == c.minimum_count
            for t in parsed.terms
        )
    ):
        raise Invalid("weakened minimum")
    if (
        c.shared
        and (
            "shared" not in deterministic_fields
            or any(t.field == "shared" for t in parsed.terms)
        )
        and not any(
            t.field == "shared" and Decimal(t.value) == c.shared[0].ceiling
            for t in parsed.terms
        )
    ):
        raise Invalid("shared conflict")


def reconcile(
    e,
    parsed,
    extra,
    *,
    confirmed_visual=(),
    decision_policy=False,
    deterministic_fields=(),
    audited_fallback=False,
):
    validate_interpretation(e, parsed, deterministic_fields=deterministic_fields)
    b = e.b
    base = interpret(b)
    c = base.constraints
    terms = parsed.terms + list(extra)
    issues = [
        r
        for r in c.unresolved
        if r
        not in (
            "confirm request, campaign terms and creative suitability",
            "experiment design or quote interpretation",
            "creative evidence needed",
        )
    ]
    if not decision_policy and any(
        o.scope.eligible and o.scope.max_spend_usd is None for o in b.observations
    ):
        issues.append("check unspecified ceiling against terms")
    restrictions = list(c.restrictions)
    minimum = c.minimum_count
    one = c.one_only
    monetary = dict(c.economics)
    floor = dict(c.minimum_spend)
    require_creative = False
    require_signed = c.signed_approval_required
    timing = []
    fields = set()
    for t in terms:
        validate_term(e, t)
        raw = t
        raw_field = raw.field
        t = normalize_term(e, t)
        fields.update((raw_field, t.field))
        # These fields describe the explanation. Their evidence and output are
        # checked after optimization, independently of booking constraints.
        if t.field in ("reporting", "calculation", "historical_observation"):
            continue
        if audited_fallback and t.source == b.request.case_id and not t.ambiguous:
            text = t.excerpt.strip().lower().rstrip(".")
            if (
                t.field == "evidence_selection"
                and re.fullmatch(
                    r"use (?:its|the) latest published (?:audit )?snapshot even if reconciliation is pending",
                    text,
                )
                or t.field == "approval"
                and not t.scope
                and re.fullmatch(r"check the [\w -]+ audit before booking", text)
                or t.field == "rollout"
                and re.fullmatch(
                    r"if the latest audit is pending, defer that ad and use the settled eligible alternative if available",
                    text,
                )
                and set(t.scope) <= {o.key for o in b.observations if o.scope.eligible}
            ):
                continue
        if (
            t.field == "approval"
            and t.source == b.request.case_id
            and not t.scope
            and not t.ambiguous
            and t.disposition == "conditional"
            and re.search(r"\bsigned\b", t.excerpt, re.IGNORECASE)
            and re.search(
                r"\b(?:needs?|requires?|must|only)\b", t.excerpt, re.IGNORECASE
            )
        ):
            require_signed = True
            continue
        if (
            t.field == "approval"
            and t.source == b.request.case_id
            and t.disposition == "unresolved"
            and re.search(r"\b(?:revisit|reconsider)\b", t.excerpt, re.IGNORECASE)
        ):
            continue
        if (
            t.field == "expiry"
            and not t.excerpt.startswith("@")
            and not t.ambiguous
            and not t.effective_on
            and t.disposition == "conditional"
            and t.source in (b.request.case_id, b.brief.campaign_id)
            and re.search(r"\b(?:before|within|after|by)\b", t.excerpt, re.IGNORECASE)
            and not re.search(r"\d{4}-\d{2}-\d{2}", t.excerpt)
            and not re.search(
                r"\b(?:expired|closed|elapsed|cannot|no longer)\b",
                t.excerpt,
                re.IGNORECASE,
            )
        ):
            # A recommendation can be conditional on the cited operating
            # window. An expired or conflicting dated restriction still reviews.
            timing.append((t.source, t.excerpt))
            continue
        if (
            t.field == "financial"
            and t.source == b.brief.campaign_id
            and not t.ambiguous
            and not t.scope
            and t.disposition in ("conditional", "permitted")
            and any(
                t.excerpt in line
                and line.startswith(("- **Total budget**", "- **Testing allowance**"))
                and re.search(rf"\bUSD\s+{re.escape(t.value)}\b", line)
                for line in b.brief.text.splitlines()
            )
        ):
            # Campaign totals provide context. The request row controls
            # this tranche. Proposed test pricing is verified separately.
            continue
        if decision_policy and (
            brief_testing_allowance(e, t) or descriptive_audience(e, t)
        ):
            continue
        if deterministic_fields and (
            descriptive_region(e, t) or verified_local_nontransfer(e, t)
        ):
            continue
        if (
            t.excerpt == "@max_spend_usd"
            and t.disposition == "unspecified"
            and t.value == "null"
        ):
            continue
        if t.ambiguous or t.disposition in ("unresolved", "unspecified"):
            issues.append("pending " + t.field)
            continue
        if any(
            a.limit_id == t.source and a != o.clearance.selected
            for o in b.observations
            for a in o.approvals
        ):
            issues.append("superseded approval")
            continue
        if t.excerpt.startswith("@"):
            # Verified duplicates of constraints the typed request/scope already owns.
            if (
                t.excerpt == "@budget_usd"
                and not raw.excerpt.startswith("@")
                and e.excerpt(raw.source, raw.excerpt)
                and re.search(
                    r"\b(?:before|within|after|by)\b", raw.excerpt, re.IGNORECASE
                )
                and not any(
                    x.field == "expiry"
                    and x.source == raw.source
                    and x.excerpt in raw.excerpt
                    for x in terms
                )
            ):
                timing.append((raw.source, raw.excerpt))
            continue
        if (
            t.field == "evidence_selection"
            and t.scope
            and set(t.scope)
            <= {
                key
                for term in terms
                if term.excerpt == "@max_spend_usd"
                and any(
                    o.clearance.selected
                    and o.clearance.selected.limit_id == term.source
                    for o in b.observations
                )
                for key in term.scope
            }
            and "signed" in t.excerpt.lower()
            and t.source == b.request.case_id
        ):
            continue
        if t.field in ("evidence_selection", "authority"):
            issues.append("confirm " + t.field)
            continue
        if (
            t.scope
            and t.field
            in ("minimum_count", "minimum_spend", "exclusive", "fixed", "shared")
            and t.field != "minimum_spend"
        ):
            issues.append("scoped rule review " + t.field)
        if (
            t.disposition == "prohibited"
            and t.field not in Restriction.model_fields["field"].annotation.__args__
        ):
            issues.append("prohibition check " + t.field)
        if t.field in NUMERIC_TERMS and t.disposition in ("conditional", "prohibited"):
            if (
                t.field == "minimum_count"
                and t.field in deterministic_fields
                and t.disposition == "conditional"
                and not t.scope
                and t.source == b.request.case_id
                and exact_amount(t.value, c.minimum_count)
            ):
                continue
            issues.append("numeric applicability " + t.field)
            continue
        if t.field == "minimum_count":
            minimum = max(minimum, int(Decimal(t.value)))
        elif t.field == "minimum_spend":
            if not t.scope or not set(t.scope) <= e.rows.keys():
                issues.append("minimum placement")
            else:
                for key in t.scope:
                    floor[key] = max(floor.get(key, 0), Decimal(t.value))
        elif t.field in Restriction.model_fields["field"].annotation.__args__:
            scope = scope_field(e, t)
            if (
                scope
                and t.disposition == "permitted"
                and getattr(scope, t.field) == t.value
            ):
                continue
            if t.scope or t.disposition == "conditional":
                issues.append("scoped targeting needs review")
            values = {getattr(s, t.field) for s in b.scopes if getattr(s, t.field)}
            allowed = (
                values - {t.value}
                if t.disposition == "prohibited"
                else values.intersection({t.value})
            )
            if t.value not in values:
                issues.append("unmapped target")
            restrictions.append(
                Restriction(field=t.field, allowed=tuple(sorted(allowed)), ref=t.source)
            )
        elif t.field == "exclusive":
            if (
                re.search(
                    r"at most one|only one|one complete|mutually exclusive",
                    t.excerpt,
                    re.IGNORECASE,
                )
                and not t.scope
            ):
                one = True
            elif not c.exclusive:
                issues.append("exclusive scope")
        elif t.field == "contribution":
            if typed_contribution(t, b.request):
                continue
            if not t.scope:
                issues.append("unscoped finance")
            for k in t.scope:
                matches = [o for o in b.observations if k in (o.key, o.ad.ad_id)]
                if not matches:
                    issues.append("finance identity")
                for o in matches:
                    existing = monetary.get(o.key, monetary.get(o.ad.ad_id))
                    value = Decimal(t.value)
                    if (
                        existing
                        and existing.per_unit != value
                        or b.request.outcome_value_usd is not None
                        and value != b.request.outcome_value_usd
                    ):
                        raise Invalid("conflicting financial terms")
                    if existing is None:
                        if (
                            "signed" not in t.excerpt.lower()
                            or o.ad.ad_id not in t.excerpt
                        ):
                            issues.append("signed finance authority")
                        monetary[o.key] = Economics(
                            per_unit=value,
                            ref=t.source,
                            incentive=b.request.incentive_cost_usd or 0,
                            already_net="already reflect" in t.excerpt.lower(),
                        )
        elif (
            t.field == "incentive" and Decimal(t.value) != b.request.incentive_cost_usd
        ):
            raise Invalid("conflicting incentive")
        elif t.field in (
            "creative",
            "crop",
            "served_window",
            "gallery",
            "silent",
        ) and t.disposition in ("conditional", "prohibited"):
            require_creative = True
        elif t.field == "approval":
            issues.append("applicable approval unresolved")
        elif (
            t.field in ("shared", "fixed", "overlap", "uncertainty")
            and not {
                "shared": c.shared,
                "fixed": c.fixed,
                "overlap": c.quotes,
                "uncertainty": c.bounds,
            }[t.field]
        ):
            issues.append("uncompiled " + t.field)
        elif t.field in (
            "capacity",
            "expiry",
            "refund",
            "allocation_basis",
            "financial",
            "rollout",
        ):
            issues.append("check " + t.field)
    sourced_approval = any(
        re.search(
            r"\b(?:signed|approval|clearance|authorization)\b", text, re.IGNORECASE
        )
        for text in (b.request.question, b.brief.text)
    ) or any(o.approvals for o in b.observations)
    for name in sorted(
        set(parsed.required)
        - fields
        - set(deterministic_fields)
        - {
            "experiment",
            "comparison",
            "creative",
            "original",
            "peer",
            "attribution",
            "assignment",
            "transfer",
            "benchmark",
            "forecast",
            "historical_observation",
        }
    ):
        if name == "approval" and not sourced_approval:
            continue
        issues.append("unanswered " + name)
    if require_creative and not confirmed_visual:
        issues.append("creative authorization unresolved")
    if b.request.as_of > b.request.decision_deadline:
        issues.append("decision deadline passed")
    updates = {
        "minimum_count": minimum,
        "restrictions": tuple(restrictions),
        "one_only": one,
        "economics": tuple(monetary.items()),
        "minimum_spend": tuple(floor.items()),
        "creative_required": require_creative,
        "signed_approval_required": require_signed,
        "timing_conditions": tuple(dict.fromkeys(timing)),
        "authorized": tuple(confirmed_visual),
        "unresolved": tuple(dict.fromkeys(issues)),
    }
    return RequestSpec(
        case_id=base.case_id,
        mode=base.mode,
        assumptions=base.assumptions,
        constraints=ConstraintSpec.model_validate({**c.model_dump(), **updates}),
    )


def brief_testing_allowance(e, term):
    if (
        term.field != "experiment"
        or term.source != e.b.brief.campaign_id
        or term.unit != "USD"
        or term_operator(term) != "<="
        or term.scope
        or term.ambiguous
        or term.effective_on
        or term.disposition != "conditional"
    ):
        return False
    for line in e.b.brief.text.splitlines():
        match = re.fullmatch(
            r"- \*\*Testing allowance\*\* Up to USD (\d+(?:\.\d+)?) of the total\.",
            line,
        )
        if (
            match
            and term.excerpt in line
            and exact_amount(term.value, Decimal(match[1]))
        ):
            return True
    return False


def descriptive_audience(e, term):
    """A broad eligible-area overview does not replace a more specific eligible scope."""
    if (
        term.field != "audience"
        or term.source != e.b.brief.campaign_id
        or term.scope
        or term.ambiguous
        or term.effective_on
        or term.unit
        or term_operator(term)
        or term.disposition != "conditional"
        or term.value.strip().rstrip(".").casefold()
        != term.excerpt.strip().rstrip(".").casefold()
    ):
        return False
    overview = e.b.brief.text.partition("## What the campaign is about")[2].split(
        "\n## ", 1
    )[0]
    text = term.excerpt.casefold()
    eligible = [s for s in e.b.scopes if s.eligible is True]
    return (
        bool(eligible)
        and term.excerpt in overview
        and "eligible" in text
        and not re.search(
            r"\b(?:only|must|cannot|never|exclude\w*|restrict\w*)\b",
            overview,
            re.IGNORECASE,
        )
        and bool(re.search(r"\badults\b", text))
        and all(
            s.region.casefold() in text
            and (band := re.fullmatch(r"(\d+)(?:-\d+|\+)", s.age_band))
            and int(band[1]) >= 18
            for s in eligible
        )
    )


def descriptive_region(e, term):
    if (
        term.field != "region"
        or term.source != e.b.brief.campaign_id
        or term.scope
        or term.ambiguous
        or term.effective_on
        or term.unit
        or term_operator(term)
        or term.disposition != "conditional"
        or term.value.casefold().rstrip(".") != term.excerpt.casefold().rstrip(".")
    ):
        return False
    overview = e.b.brief.text.partition("## What the campaign is about")[2].split(
        "\n## ", 1
    )[0]
    if term.excerpt not in overview or re.search(
        r"\b(?:only|must|cannot|never|exclude\w*|restrict\w*)\b",
        overview,
        re.IGNORECASE,
    ):
        return False
    eligible = {s.region for s in e.b.scopes if s.eligible and s.region}
    return (
        bool(eligible)
        and "eligible" in term.excerpt.lower()
        and all(
            re.search(rf"(?<!\w){re.escape(region)}(?!\w)", term.excerpt, re.IGNORECASE)
            for region in eligible
        )
    )


def verified_local_nontransfer(e, term):
    if (
        term.field != "transfer"
        or term.disposition != "prohibited"
        or term.ambiguous
        or len(term.scope) != 1
        or not re.fullmatch(
            r"availability is local and cannot be transferred\.?",
            term.excerpt,
            re.IGNORECASE,
        )
    ):
        return False
    row = e.rows.get(term.scope[0])
    return bool(
        row
        and row.clearance.selected
        and row.clearance.selected.limit_id == term.source
        and row.clearance.selected.max_spend_usd is not None
        and e.excerpt(term.source, term.excerpt)
    )
