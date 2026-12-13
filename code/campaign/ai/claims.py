"""Mechanical claim checks remain independent of the text generator."""

import re

from ..experiments import comparisons
from ..quotes import price_floor, scheduled
from .semantic import signals
from .tools import Invalid


def check_visual(batch, views):
    known = {(v.rendered, v.delivery, v.position, v.timestamp_us): v for v in views}
    if not batch.observations:
        raise Invalid("no observations")
    for claim in batch.observations:
        v = known.pop(
            (claim.frame, claim.delivery, claim.gallery_position, claim.timestamp_us),
            None,
        )
        if not v or (
            claim.media_id,
            claim.ad,
            claim.delivery,
            claim.placement,
            claim.gallery_position,
        ) != (v.media_id, v.ad, v.delivery, v.placement, v.position):
            raise Invalid("visual identity")
        if (
            claim.window_ms != (list(v.window) if v.window else None)
            or claim.timestamp_us != v.timestamp_us
        ):
            raise Invalid("incorrect original timestamp or window")
        if claim.crop != (list(v.crop) if v.crop else None):
            raise Invalid("wrong crop")
        if not claim.region.strip() or not claim.feature.strip():
            raise Invalid("missing visual evidence")
        if re.search(
            r"\b(heard|spoken|voiceover|audio says|sings|narrator|converts|outperform\w*|improves|increases|causes)\b",
            claim.feature,
            re.IGNORECASE,
        ):
            raise Invalid("unsupported audio or performance")
    if known:
        raise Invalid("missing frame observations")


def source_check(e, ids):
    if not ids or not set(ids) <= e.facts.keys():
        raise Invalid("unretrieved citation")


def prose(text, *, identifiers=()):
    if not text.strip():
        raise Invalid("empty explanation")
    if re.search(
        r"\b(caus\w+|guarantees?|proves?|drove|solely responsible|due to|will improve)\b",
        re.sub(
            r"\b(?:not a (?:guarantee|causal comparison)|"
            r"(?:does|do) not guarantee|neither guarantees?|"
            r"(?:does|do) not (?:establish (?:performance|efficiency) in (?:other|another) "
            r"(?:scopes?|placements?)|isolate a creative effect) or guarantee)\b",
            "leaves uncertainty about",
            text,
            flags=re.IGNORECASE,
        ),
        re.IGNORECASE,
    ):
        raise Invalid("unsupported causal wording")
    masked = text
    for key in identifiers:
        if key.startswith(
            (
                "ad_",
                "delivery_",
                "scope_",
                "outcome-report_",
                "secondary-report_",
                "ad-limit_",
            )
        ):
            masked = re.sub(
                rf"(?<![\w-]){re.escape(key)}(?![\w-])", "", masked, flags=re.IGNORECASE
            )
    if re.search(r"[$%]|\d", masked):
        raise Invalid("unsupported numerical claim")


def outcome(trial, secondary, q):
    values = []
    for arm in trial.arms:
        if not arm.metrics:
            return "unresolved"
        v = (arm.metrics.secondary if secondary else arm.metrics.primary).value
        if v is None:
            return "unresolved"
        values.append((v, arm.arm_id))
    if len({v for v, _ in values}) == 1:
        return "tied"
    minimize = (
        q.secondary_operator == "<=" if secondary else q.objective == "cost_per_outcome"
    )
    return (min if minimize else max)(values)[1]


def check_finding(e, x, trial):
    source_check(e, x.sources)
    if trial.comparison_id not in x.sources or [x.control, x.intervention] != [
        a.arm_id for a in trial.arms
    ]:
        raise Invalid("comparison identity")
    if not x.fixed or not set(trial.variation) <= set(x.changed) or not x.changed:
        raise Invalid("missing changed dimensions")
    if not all(s.strip() for s in [x.assignment, x.justification, x.implication]):
        raise Invalid("comparison support")
    if x.primary_result != outcome(
        trial, False, e.b.request
    ) or x.secondary_result != outcome(trial, True, e.b.request):
        raise Invalid("arm arithmetic disagreement")
    if x.attribution == "causal":
        raise Invalid("causal proof unavailable")
    if x.attribution == "isolated" and (
        trial.interpretation != "potentially isolated intervention"
        or len(x.changed) != 1
        or not trial.randomized
        or x.comparable is not True
        or not all("offer" in item.lower() for item in trial.controls)
    ):
        raise Invalid("unjustified attribution")
    if (
        not trial.randomized
        and re.search(r"\brandom(?:ized|ly)?\b", x.assignment.lower())
        and not re.search(
            r"unknown|unstated|not |unverified|unclear", x.assignment.lower()
        )
    ):
        raise Invalid("unsupported randomization")
    pools = {a.pooling for a in trial.arms}
    allowed = (
        "single"
        if pools == {"single"}
        else "reconciled"
        if "reconciled roster" in pools
        else "conditional"
        if "conditional on unique units" in pools
        else "separate"
    )
    if x.pooling != allowed:
        raise Invalid("unsupported pooling")
    if trial.unresolved and (
        not x.limitations or x.attribution not in ("descriptive", "insufficient")
    ):
        raise Invalid("assignment or settlement uncertainty omitted")
    if trial.interpretation == "confounded assignment" and x.comparable is not False:
        raise Invalid("incompatible population")
    if x.attribution == "package" and (
        x.comparable is not True or not trial.randomized
    ):
        raise Invalid("unverified package comparison")
    for text in [x.implication, x.justification, x.assignment, *x.limitations]:
        prose(text)


def check_creative(e, c):
    source_check(e, [c.source])
    o = e.rows.get(c.delivery)
    if o is None or (c.ad is not None and c.ad != o.ad.ad_id):
        raise Invalid("creative identity")
    if not c.action.strip() or not c.element.strip() or not c.reference.strip():
        raise Invalid("empty creative")
    if c.ad is None and not all((c.headline, c.scene, c.cta)):
        raise Invalid("incomplete original brief")
    if c.source in e.visible:
        observation = e.visible[c.source]
        if observation.delivery != o.key or c.reference not in (
            observation.feature,
            observation.visible_copy,
            observation.offer,
            observation.cta,
        ):
            raise Invalid("invented visual feature")
    elif c.source != o.ad.ad_id or not any(
        c.reference in value for value in (o.ad.ad_copy or "", o.ad.cta or "")
    ):
        raise Invalid("uninspected creative")
    if re.search(
        r"\b(causes?|guarantees?|proved|outperformed|will increase)\b",
        c.action,
        re.IGNORECASE,
    ):
        raise Invalid("creative performance inference")


def allocation_prose(e, claim, selected=()):
    text = re.sub(
        r"\b(?:check its status before booking|confirm any applicable booking approval before acting|"
        r"booking (?:decision )?deadline|before booking(?=[,.]| if\b)|for (?:the|a) (?:new|next|later) booking)\b",
        "applicable operating condition",
        claim.text,
        flags=re.IGNORECASE,
    )
    if not selected:
        text = re.sub(
            r"\bno (?:rollout )?(?:spend(?:ing)?|bookings?|funding) "
            r"(?:is|are) (?:currently )?(?:authorized|justified|available|supported)\b",
            "the rollout remains empty",
            text,
            flags=re.IGNORECASE,
        )
    for o in e.b.observations:
        label = o.ad.cta
        if not label or o.ad.ad_id not in e.facts:
            continue
        linked = {o.key, o.ad.ad_id}
        linked.update(
            r.selected.report_id for r in (o.primary, o.guardrail) if r.selected
        )
        if o.clearance.selected:
            linked.add(o.clearance.selected.limit_id)
        if linked.intersection(claim.sources):
            text = re.sub(
                rf'["“]{re.escape(label)}["”](?=\s+(?:CTA|button|label)\b)',
                "the cited action",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(
                rf'(?:\bthe\s+["“]?{re.escape(label)}["”]?|["“]{re.escape(label)}["”])\s+(?:route|variant|ad|placement)\b',
                "the cited variant",
                text,
                flags=re.IGNORECASE,
            )
        a = o.clearance.selected
        if (
            a
            and a.limit_id in claim.sources
            and (a.max_spend_usd == 0 or a.remaining_capacity == 0)
        ):
            text = re.sub(
                r"\b(?:bars|prevents|prohibits) spending\b",
                "bars disbursement",
                text,
                flags=re.IGNORECASE,
            )
        if o.delivery.spend_usd is not None and (
            o.key in claim.sources
            or any(
                r.selected and r.selected.report_id in claim.sources
                for r in (o.primary, o.guardrail)
            )
        ):
            text = re.sub(
                r"\b(?:historical|observed|recorded|past)(?: ad)? spend\b|\b(?:cost per outcome|unit cost) (?:is|equals) spend divided by\b",
                "historical cost",
                text,
                flags=re.IGNORECASE,
            )
        if o.key in selected and linked.intersection(claim.sources):
            text = re.sub(
                r"\bthe solver (?:funds|allocates to|selects) the (?:cited|selected) variant\b",
                "the solver selects the cited variant",
                text,
                flags=re.IGNORECASE,
            )
    if re.search(
        r"\b(?:fund(?:s|ed|ing)?|allocat(?:e[sd]?|ing)|spend(?:s|ing)?|spent|"
        r"book(?:s|ed|ing)?|commit(?:s|ted|ting)?|invest(?:s|ed|ing)?|buy(?:s|ing)?|switch to)\b",
        text,
        re.IGNORECASE,
    ):
        raise Invalid("allocation belongs to solver")


def check_advice(e, a, plan, required):
    b = e.b
    q = b.request
    selected = {o.name for v, o in zip(plan.best.amounts, plan.problem.options) if v}
    if sorted(a.funded) != sorted(selected):
        raise Invalid("contradictory funded choices")
    for claim in (a.rationale, a.alternatives, a.change_condition):
        source_check(e, claim.sources)
        prose(claim.text, identifiers=claim.sources)
        allocation_prose(e, claim, selected)
    pass_wording = r"(?:passes|passed|clears|met the (?:[\w-]+ )?(?:limit|guardrail))"
    for claim in (a.rationale, a.alternatives, a.change_condition):
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", claim.text):
            if not re.search(rf"\b{pass_wording}\b", sentence, re.IGNORECASE):
                continue
            subject = re.match(rf"((?:ad|delivery)_\d+)\s+{pass_wording}\b", sentence)
            guards = [
                o.guardrail
                for o in b.observations
                if o.guardrail.selected
                and o.guardrail.selected.report_id in claim.sources
            ]
            if subject:
                linked = [
                    o
                    for o in b.observations
                    if o.scope.eligible and subject[1] in (o.key, o.ad.ad_id)
                ]
                if (
                    not linked
                    or re.search(r"\bin both regions\b", sentence, re.IGNORECASE)
                    and len({o.scope.region for o in linked}) != 2
                    or any(
                        not o.guardrail.selected
                        or o.guardrail.selected.report_id not in claim.sources
                        for o in linked
                    )
                ):
                    raise Invalid("unsupported guardrail claim")
                guards = [o.guardrail for o in linked]
            if not guards or any(
                r.status != "confirmed"
                or (
                    100 * r.selected.numerator
                    > q.secondary_limit_pct * r.selected.denominator
                    if q.secondary_operator == "<="
                    else 100 * r.selected.numerator
                    < q.secondary_limit_pct * r.selected.denominator
                )
                for r in guards
            ):
                raise Invalid("unsupported guardrail claim")
    if not set(a.rationale.sources).intersection(
        {
            r.selected.report_id
            for o in b.observations
            for r in (o.primary, o.guardrail)
            if r.selected
        }
    ):
        raise Invalid("no performance support")
    trials = comparisons(b)
    if {t.comparison_id for t in a.comparisons} - {t.comparison_id for t in trials}:
        raise Invalid("comparison not in archived tests")
    if sorted(t.comparison_id for t in trials) != sorted(
        t.comparison_id for t in a.comparisons
    ):
        raise Invalid("missing trial")
    for t in trials:
        check_finding(
            e, next(x for x in a.comparisons if x.comparison_id == t.comparison_id), t
        )
    for item in a.creative:
        check_creative(e, item)
    if set(required) & {"creative", "peer", "original"} and not a.creative:
        raise Invalid("creative required")
    if "original" in required and not any(c.ad is None for c in a.creative):
        raise Invalid("original brief required")
    if "peer" in required and not any(
        e.rows[c.delivery].ad.ad_source == "peer" for c in a.creative
    ):
        raise Invalid("peer reference required")
    p = a.proposed
    if not p and ("experiment" in required or price_floor(b.request) or scheduled(b)):
        raise Invalid("missing test")
    if p:
        source_check(e, p.sources)
        if (
            not all(x.strip() for x in (p.control, p.treatment, p.change, p.switch))
            or p.control == p.treatment
            or not {"audience", "placement", "offer"} <= set(p.fixed)
        ):
            raise Invalid("missing test controls")
        if (p.primary, p.guardrail) != (
            b.request.objective,
            b.request.secondary_metric,
        ):
            raise Invalid("test criterion")
        prose(p.switch)
    cited = {
        source
        for claim in (a.rationale, a.alternatives, a.change_condition)
        for source in claim.sources
    }
    for item in a.limitations:
        prose(item, identifiers=cited)


def normalize_trial_arm_labels(e, advice):
    """Allow a raw arm identifier annotated only with its exact archived members."""
    trials = {trial.comparison_id: trial for trial in comparisons(e.b)}
    edits, record = [], []
    for finding in advice.comparisons:
        trial = trials.get(finding.comparison_id)
        substitutions = {}
        if trial is not None and finding.comparison_id in finding.sources:
            for field, arm in zip(("control", "intervention"), trial.arms, strict=True):
                text = getattr(finding, field)
                match = re.fullmatch(
                    rf"{re.escape(arm.arm_id)}\s+[—–-]\s+((?:(?:ad|delivery)_\d+)(?:, (?:ad|delivery)_\d+)*)",
                    text,
                )
                if not match:
                    continue
                ids = set(match[1].split(", "))
                allowed = set(arm.deliveries) | {
                    e.rows[key].ad.ad_id for key in arm.deliveries
                }
                if (
                    ids <= allowed
                    and ids <= set(finding.sources)
                    and ids <= e.facts.keys()
                ):
                    substitutions[field] = arm.arm_id
                    record.append(
                        {
                            "comparison": finding.comparison_id,
                            "field": field,
                            "original": text,
                        }
                    )
        edits.append(
            finding.model_copy(update=substitutions) if substitutions else finding
        )
    return advice.model_copy(update={"comparisons": edits}), record


def process_advice(e, advice, required):
    """Keep supported business prose and report every excluded optional field."""
    edits, exclusions = {}, []
    trials = comparisons(e.b)
    if (
        advice.comparisons
        and not trials
        and not set(required) & {"comparison", "experiment"}
        and not advice.proposed
    ):
        for finding in advice.comparisons:
            source_check(e, finding.sources)
            keys = (finding.control, finding.intervention)
            rows = [e.rows.get(key) for key in keys]
            if (
                finding.attribution != "descriptive"
                or finding.comparable is True
                or finding.pooling != "separate"
                or keys[0] == keys[1]
                or not all(
                    o is not None
                    and o in e.b.observations
                    and o.scope.eligible
                    and o.primary.status == o.guardrail.status == "confirmed"
                    and {o.primary.selected.report_id, o.guardrail.selected.report_id}
                    <= set(finding.sources)
                    for o in rows
                )
            ):
                raise Invalid("comparison not in archived tests")
            for claim in (
                finding.assignment,
                finding.justification,
                finding.implication,
                finding.primary_result,
                finding.secondary_result,
                *finding.limitations,
            ):
                prose(claim)
            exclusions.append(
                {
                    "field": "comparisons",
                    "id": finding.comparison_id,
                    "reason": "optional historical benchmark has no archived test; qualified metrics remain",
                }
            )
        edits["comparisons"] = []

    funnel = {
        r.report_id for o in e.b.observations for r in o.outcomes if r.stage == "funnel"
    }
    for key in ("rationale", "alternatives", "change_condition"):
        claim = getattr(advice, key)
        source_check(e, claim.sources)
        sources = list(claim.sources)
        if not re.search(
            r"\b(?:funnel|click\w*|book(?:ing|ed|ings)|starts?|impressions?)\b",
            claim.text,
            re.IGNORECASE,
        ):
            omitted = [k for k in sources if k in funnel]
            if omitted:
                sources = [k for k in sources if k not in funnel]
                source_check(e, sources)
                exclusions.append(
                    {
                        "field": key + ".sources",
                        "ids": omitted,
                        "reason": "funnel records do not support the qualifying-outcome claim",
                    }
                )
        for o in e.b.observations:
            if o.ad.ad_id in e.facts and o.ad.cta and o.ad.cta in claim.text:
                sources.append(o.ad.ad_id)
        edits[key] = claim.model_copy(update={"sources": list(dict.fromkeys(sources))})
    return advice.model_copy(update=edits), exclusions


def check_requested_reporting(e, advice, terms, *, require_revisit_condition=False):
    claims = (advice.rationale, advice.alternatives, advice.change_condition)
    citations = {source for claim in claims for source in claim.sources}
    for term in terms:
        wording = term.excerpt.lower()
        if "pending" in wording and re.search(r"\b(?:revisit|reconsider)\b", wording):
            future = [
                o
                for o in e.b.observations
                if o.scope.eligible
                and o.guardrail.status == "pending"
                and o.guardrail.selected.settles_on
                and o.guardrail.selected.settles_on <= e.b.request.decision_deadline
                and (
                    not term.scope
                    or {o.key, o.scope.scope_id, o.ad.ad_id}.intersection(term.scope)
                )
            ]
            if future and not any(
                o.guardrail.selected.report_id in advice.change_condition.sources
                for o in future
            ):
                raise Invalid("missing cited on-time pending alternative")
            if future and require_revisit_condition and "clear" in wording:
                condition = advice.change_condition.text
                if not (
                    re.search(
                        r"\b(?:if|provided|only when|only after|depends on)\b",
                        condition,
                        re.IGNORECASE,
                    )
                    and re.search(
                        r"\b(?:limit|threshold|cap|guardrail)\b",
                        condition,
                        re.IGNORECASE,
                    )
                ):
                    raise Invalid(
                        "missing pending alternative reconsideration condition"
                    )
        if term.field not in ("reporting", "calculation"):
            continue
        if term.field == "reporting" and re.search(r"\b(?:separately|each)\b", wording):
            regional = {}
            for o in e.b.observations:
                if o.scope.eligible and o.scope.region.lower() in wording:
                    regional.setdefault(o.scope.region, set()).update(
                        {
                            o.key,
                            *(
                                r.selected.report_id
                                for r in (o.primary, o.guardrail)
                                if r.selected
                            ),
                        }
                    )
            for region, refs in regional.items():
                if not any(
                    region.lower() in c.text.lower() and refs.intersection(c.sources)
                    for c in claims
                ):
                    raise Invalid("missing region-specific explanation")
        deliveries = [
            e.rows[k] for k in term.scope if k in e.rows and e.rows[k].scope.eligible
        ]
        for o in deliveries:
            reports = {
                r.selected.report_id for r in (o.primary, o.guardrail) if r.selected
            }
            if reports and not citations & reports:
                raise Invalid("missing scoped comparison evidence in explanation")
        if term.field == "reporting" and "reopen" in term.excerpt.lower():
            alternative_refs = set(
                advice.alternatives.sources + advice.change_condition.sources
            )
            closed = {
                a.limit_id
                for o in deliveries
                if (a := o.clearance.selected)
                and (a.max_spend_usd == 0 or a.remaining_capacity == 0)
            }
            if closed and (
                not alternative_refs & closed
                or not re.search(
                    r"\b(?:open\w*|reopen\w*|appointments?|capacity)\b",
                    f"{advice.alternatives.text} {advice.change_condition.text}",
                    re.IGNORECASE,
                )
            ):
                raise Invalid("missing grounded reopening condition")


def risk(b):
    kinds = signals(b)
    return bool(
        set(kinds)
        & {"financial", "assignment", "visual", "forecast", "capacity", "authority"}
    )
