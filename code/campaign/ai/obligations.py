"""Source-derived request deliverables and complexity for semantic extraction."""

import re

from ..constraints import interpret

PATTERNS = {
    "current_funding": r"\b(?:fund|buy|commit|rollout|go live|additional spend|reserve|allocate)\b",
    "eligible_placement": r"\b(?:eligible|bookable|inventory|which placement)\b",
    "historical_efficiency": r"\b(?:cost per|net contribution|per dollar|divide|efficiency)\b",
    "rejected_options": r"\b(?:what blocks|reject\w*|why (?:not|each)|explain separately)\b",
    "creative_inspection": (
        r"\b(?:look at|inspect|check|show|read|cite|compare)\b[^.!?]*"
        r"\b(?:framing|footage|clips|visible|image|timestamp|gallery|address|served)\b"
        r"|\b(?:must run in full|served playback|specific timestamp)\b"
    ),
    "single_edit": (
        r"\b(?:propose|recommend|design|how would you test)\b[^.!?]*"
        r"\b(?:test|comparison|creative edit|single|one change)\b"
    ),
    "controlled_conditions": r"\b(?:hold|keep)\b[^.!?]*\b(?:fixed|same|constant|unchanged)\b",
    "reconsideration": r"\b(?:revisit|reconsider|if the latest audit is pending|what would change)\b",
    "timing": r"\b(?:deadline|before .{0,60}cutoff|settles? on|reporting window)\b",
    "production_restriction": r"\b(?:must run in full|no alternate artwork|production is locked|no crop)\b",
}


def checklist(bundle):
    q = bundle.request
    tasks = {}
    for key, pattern in PATTERNS.items():
        for clause in re.split(r"(?<=[.!?])\s+", q.question):
            if re.search(pattern, clause, re.IGNORECASE):
                tasks[key] = clause
                break
    trials = sorted(
        {t.comparison_id for o in bundle.observations for t in o.experiments}
    )
    if trials:
        tasks["completed_arms"] = trials
        tasks["what_changed"] = trials
    return tasks


def known_fields(bundle, tasks):
    rules = interpret(bundle).constraints
    fields = {"definition"}
    for field, present in (
        ("minimum_count", rules.minimum_count),
        ("shared", rules.shared),
        ("fixed", rules.fixed),
        ("overlap", rules.quotes),
        ("forecast", rules.quotes),
        ("contribution", rules.economics),
        ("uncertainty", rules.bounds),
        ("comparison", "completed_arms" in tasks),
        ("creative", "creative_inspection" in tasks),
        ("experiment", "single_edit" in tasks),
    ):
        if present:
            fields.add(field)
    return fields


def output_limit(bundle, tasks):
    rules = interpret(bundle).constraints
    output = 1050
    if (
        bundle.request.objective == "net_value"
        or rules.shared
        or rules.economics
        or rules.fixed
        or rules.quotes
        or rules.bounds
    ):
        output += 550
    if "completed_arms" in tasks:
        output += 450
    if "creative_inspection" in tasks or "production_restriction" in tasks:
        output += 450
    if "single_edit" in tasks:
        output += 350
    if len(tasks) >= 5 or len(bundle.request.question) >= 500:
        output += 350
    return min(output, 2450)


def audit_fallback_verified(bundle):
    q = bundle.request
    text = q.question.lower()
    if not (
        "latest published snapshot even if reconciliation is pending" in text
        and "if the latest audit is pending, defer that ad" in text
        and "settled eligible alternative" in text
    ):
        return False
    rows = [o for o in bundle.observations if o.scope.eligible]
    if not rows:
        return False
    for o in rows:
        applicable = [
            r
            for r in o.secondary
            if r.metric == q.secondary_metric and r.reported_on <= q.as_of
        ]
        if not applicable:
            return False
        newest = max(r.reported_on for r in applicable)
        if [r for r in applicable if r.reported_on == newest] != [o.guardrail.selected]:
            return False
    return True
