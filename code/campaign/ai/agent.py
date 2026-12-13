"""Bounded local controller. The model proposes semantic terms and actions only."""

import re
import subprocess
from dataclasses import dataclass

from pydantic import ValidationError

from .. import verify
from ..constraints import compile_problem
from ..experiments import comparisons
from ..ledger import Stop
from ..optimize import solve
from .assessment import (
    adjudicate_gaps,
    catalog,
    decision_coverage,
    frozen_constraints,
    ground_assessment,
    ground_stabilized,
    pack_catalog,
)
from .claims import (
    check_advice,
    check_requested_reporting,
    check_visual,
    normalize_trial_arm_labels,
    process_advice,
    risk,
)
from .contracts import (
    Advice,
    Assessment,
    CompactAssessment,
    DecisionAssessment,
    Inspection,
    Interpretation,
    Query,
    ReferenceAssessment,
    ScopedInterpretation,
    SemanticDelta,
    StabilizedAssessment,
    VisualDecisionAssessment,
)
from .facts import (
    bind_excluded_deliveries,
    grounded_prose,
    render_archived_trial,
    render_verified_funding,
)
from .facts import catalog as numerical_catalog
from .facts import resolve as resolve_numerical_claims
from .media import prepare
from .obligations import audit_fallback_verified, checklist, known_fields
from .output import assemble, calculation
from .provider import VERSION, ProviderFailure, Routing, fingerprint
from .semantic import (
    TermError,
    brief_testing_allowance,
    canonical,
    header_provenance,
    normalize_term,
    reconcile,
    signals,
    validate_interpretation,
    validate_term,
)
from .tools import Evidence, Invalid

PARSE = """Use supplied facts only. Copy the typed header. List the definition and all material obligations in required. Include comparison when trials exist. Name missing evidence.
Cite a short exact span, or use @eligible, @max_spend_usd, @secondary_limit_pct, @outcome_value_usd for the corresponding typed field on its own record. Use empty scope for a request-wide rule. Use listed delivery, scope or ad keys for narrower rules. Preserve negation, timing and exceptions. Never invent values, dates or IDs.
Use numeric strings with their supported unit and operator. Keep percentage points as written. Use null for inapplicable units and operators. A rule to use a dated audit is evidence_selection. A ceiling of 5% is guardrail. Historical spend is an observation, and a requested return calculation is calculation. Do not calculate either metric or allocation.
Use delivery keys from the index. Only brief and scopes take null. Use at most 24 distinct requests beyond mandatory delivery, outcomes, secondary, limits, copy and assignment evidence."""
ASSESS = """Use retrieved facts to resolve dates, authority, assignment, scope and capacity. Add only new terms.
Use effective_on only for an explicit activation date supported by the cited clause or record. Use null otherwise. The request cutoff, decision deadline, publication and settlement dates are separate from activation.
Use one exact source-text span or one supported @field marker per citation. Never construct a quotation from JSON keys and values or combine several scopes under a single scope citation.
Keep calculations with the tools. Request only missing evidence that could change the decision. State unresolved conflicts."""
ASSESS_REFERENCES = """Check retrieved evidence against verified constraints. Select catalog references using their exact relation. Python supplies the source, scope and value. A definition has no activation date. A cutoff or publication is not an approval. A signed effective-date field can support timing. Missing authority stays unresolved when material.
Set constraint to null for ordinary findings. Use conflict with a constraint ID only for new evidence that contradicts the rule itself. A measurement failing a guardrail does not contradict the threshold. An operational dashboard does not override the selected audit. Never replace a constraint. Use findings=[] when no incremental finding is needed. Only brief and scopes take a null delivery. All other tools, including trial and arms, need a listed delivery key. Request missing evidence or state the unresolved decision condition. Do not return dates, quotations or calculations as new constraints."""

ASSESS_INCREMENTAL = """Assess the supplied field references and verified interpretation. Select each reference with its field role. A failed measurement is a guardrail result. Use conflict only for two incompatible applicable approval records about the same field. Python validates and preserves the underlying rules.
Select only listed actions. Each available_actions key is a delivery ID or the request-wide bucket for null delivery and its values are tool names. Return requests=[] when no offered retrieval could change the decision. State unresolved authority, timing, evidence or test requirements without reproducing quotes or dates."""

ASSESS_COMPACT = """Report only decision-changing gaps or conflicts. Python already checks the counts, thresholds, dates, budget and eligibility. Use findings=[] without an incremental finding. Match each reference to its field role. Flag missing authority only when the request or brief makes it material. A conflict needs two competing authority records for the same field. Use requests=[] without a listed action that could change the decision. Return inspect=[]. Group unresolved conditions in brief phrases."""
PARSE_DECISION = """Copy the typed header. Identify material obligations from the request and brief. Cite a short exact span for prose. Use scope=[] with request-level @budget_usd, @decision_deadline, @secondary_limit_pct and @outcome_value_usd. Cite @eligible and @max_spend_usd on the relevant scope. For a selected approval use field=capacity, its own @max_spend_usd, and one delivery key. Use literal true or false for eligibility. Set effective_on to null unless the cited clause or record explicitly establishes activation. Today and reporting or decision dates never establish activation. Use reporting and calculation for deliverables. Check verified_coverage before listing missing evidence. Request only listed additional_actions. Keep requests and missing empty when there is no decision-changing gap. Python determines metrics and amounts."""
PARSE_DELTA = """Return only additional decision-changing rules and deliverables. Python supplies identities, measurements, dates, budget, thresholds, source records and listed obligations. Do not repeat them. Preserve explicit overrides, exceptions, scope, activation and actual approval requirements. Use one short exact source span per added term. Use source IDs, never a coverage label, as evidence. Report a missing record as a typed gap. Request only offered actions. Use empty lists where nothing needs adding."""
ASSESS_DECISION = """Resolve only decision-changing evidence gaps. Use the verified coverage table. Report gaps by delivery and field. Use source and excerpt only for a genuine semantic conflict in the request or brief. Pending results for alternatives can inform future reconsideration. Use only listed additional actions. Return empty lists when the decision has enough evidence."""
ASSESSMENT_ROLES = {
    "historical_cutoff",
    "decision_deadline",
    "measurement_definition",
    "unit_value",
    "incentive",
    "eligible",
    "excluded",
    "eligibility_unknown",
    "scope_ceiling",
    "pending_measurement",
    "measurement_review",
    "reporting_completion",
    "guardrail_pass",
    "guardrail_fail",
    "assignment",
    "current_approval",
    "later_approval",
    "approval_review",
    "effective_date",
    "approved_capacity",
    "approval_missing",
}

VISION = """Record one observation per supplied image, using rendered digest as frame. Echo its exact view metadata including gallery position, normalized crop, served window in milliseconds and original timestamp in microseconds. Describe visible details and limitations only. Transcribe only legible text. Never infer audio, eligibility, behavior or performance."""
WRITE = """Explain this decision to the client with concise claims grounded in retrieved source IDs. The solver owns action, amounts and arithmetic. Copy the funded option keys. Write qualitative reasons, limitations and decision-changing evidence. Use digits only in exact cited ad, delivery and scope IDs. Leave currency, rates, counts and dates to the structured plan. Avoid allocation instructions and causal language. Cite measured report IDs in the rationale. Address the requested benchmark and transfer limits when applicable. For creative advice quote an exact copy substring with the ad ID as source, or use the exact feature of an inspected frame and its frame key. Give a scene, headline and CTA for new ideas. Use both arm IDs in order, retain all changed fields, fixed conditions, limitations and assignment weaknesses. Copy primary_result and secondary_result codes from the trial table. Do not claim causation. If a test is called for, isolate one edit, include audience, placement and offer as separate fixed labels, copy objective and secondary metric names and state a qualitative switch rule. Never change verified rollout or arithmetic."""


@dataclass
class Decision:
    status: str
    reasons: list
    trace: list
    manifest: dict
    row: dict | None = None
    calculated: dict | None = None

    @property
    def outcome(self):
        if self.status != "PASS" or not self.row or self.calculated is None:
            return "REVIEW_REQUIRED"
        if self.calculated["funded"]:
            return "VERIFIED_POSITIVE_ALLOCATION"
        return "VERIFIED_ABSTENTION"


def repair_fields(schema, reason):
    if schema == Advice:
        for tokens, key in [
            (
                (
                    "arm",
                    "assignment",
                    "trial",
                    "pooling",
                    "attribution",
                    "comparison",
                    "population",
                    "package",
                    "randomization",
                ),
                "comparisons",
            ),
            (("creative", "visual", "brief", "peer"), "creative"),
            (("test",), "proposed"),
            (("funded",), "funded"),
        ]:
            if any(word in reason for word in tokens):
                return [key]
        return ["rationale", "alternatives", "change_condition", "limitations"]
    if issubclass(schema, Interpretation):
        return (
            ["header"]
            if "structured conflict" in reason
            else ["terms", "required", "requests", "missing"]
        )
    if schema == Assessment:
        return ["requests", "additional_terms", "inspect", "unresolved"]
    if issubclass(schema, ReferenceAssessment):
        return ["requests", "findings", "inspect", "unresolved"]
    return ["observations"]


DEFAULT_ROUTE = Routing()


class Agent:
    def __init__(
        self,
        provider,
        store,
        route=DEFAULT_ROUTE,
        *,
        cache=None,
        run_case=None,
        paired=False,
        reference_assessment=False,
        stabilized=False,
        compact_assessment=False,
        decision_policy=False,
        structured_recommendation=False,
        required_inspections=(),
        semantic_policy=False,
        compact_interpretation=False,
        keep_assessment=False,
        recover=False,
        recovery_extension=False,
    ):
        self.provider = provider
        self.store = store
        self.route = route
        self.cache = cache if cache is not None else {}
        self.run_case = run_case
        self.paired = paired
        self.reference_assessment = (
            reference_assessment or stabilized or compact_assessment or decision_policy
        )
        self.stabilized = stabilized or compact_assessment or decision_policy
        self.compact_assessment = compact_assessment or decision_policy
        self.decision_policy = decision_policy
        self.structured_recommendation = structured_recommendation
        self.required_inspections = required_inspections
        self.semantic_policy = semantic_policy
        self.compact_interpretation = compact_interpretation
        self.keep_assessment = keep_assessment
        self.recover = recover
        self.recovery_extension = recovery_extension

    def call(self, stage, settings, prompt, data, schema, validate, images=()):
        original = None
        reason = None
        bad_term = None
        for i in range(self.route.repairs + 1 + self.route.max_escalations):
            if i > self.route.repairs:
                if self.escalations >= self.route.max_escalations:
                    break
                settings = self.route.escalation
                self.escalations += 1
            name = stage if not i else f"{stage}_fix{i}"
            payload = data
            instruction = prompt
            if i:
                fields = repair_fields(schema, reason)
                instruction = (
                    prompt
                    + "\nRepair only the specified fields. Return the same complete schema. All unrelated fields are frozen."
                )
                payload = {
                    "validation_error": reason,
                    "repair_fields": fields,
                    "verified": self.relevant(data, fields),
                }
                if bad_term is not None and original is not None:
                    term = original.terms[bad_term]
                    fields = ["terms"]
                    instruction += (
                        " Return exactly one term in terms, replacing the term shown."
                        " All other terms are retained."
                    )
                    payload = {
                        "validation_error": reason,
                        "repair_fields": fields,
                        "previous_fields": {"terms": [term.model_dump()]},
                        "verified": {
                            "source": self.e.facts.get(term.source),
                            "request": self.e.b.request.model_dump(mode="json"),
                            "index": self.e.index(),
                        },
                    }
                elif original:
                    payload["previous_fields"] = {
                        k: original.model_dump()[k] for k in fields
                    }
            event = {
                "stage": name,
                "model": settings.model,
                "prompt": VERSION,
                "input_hash": fingerprint(payload),
            }
            self.e.trace.append(event)
            try:
                answer = self.provider.ask(
                    self.run_case or self.e.b.request.case_id,
                    name,
                    settings,
                    instruction,
                    payload,
                    schema,
                    images,
                )
                event["output"] = answer.model_dump(mode="json")
                if original and bad_term is not None:
                    if len(answer.terms) != 1:
                        raise TermError(bad_term, "repair must return one term")
                    terms = original.terms.copy()
                    terms[bad_term] = answer.terms[0]
                    answer = original.model_copy(update={"terms": terms})
                    event["merged_output"] = answer.model_dump(mode="json")
                elif original:
                    answer = schema.model_validate(
                        {
                            **original.model_dump(),
                            **{k: answer.model_dump()[k] for k in fields},
                        }
                    )
                    event["merged_output"] = answer.model_dump(mode="json")
                original = answer
                validate(answer)
                terms = getattr(
                    answer, "terms", getattr(answer, "additional_terms", ())
                )
                normalized = [
                    {"index": index, "term": item.model_dump(mode="json")}
                    for index, term in enumerate(terms)
                    if (item := normalize_term(self.e, term)) != term
                ]
                if normalized:
                    event["normalized_terms"] = normalized
                event["validation"] = "accepted"
                return answer
            except (Invalid, ProviderFailure) as exc:
                reason = str(exc)
                bad_term = exc.index if isinstance(exc, TermError) else None
                event["validation"] = reason
                if isinstance(exc, ProviderFailure) and reason not in (
                    "malformed_output",
                    "incomplete",
                ):
                    raise
        raise Invalid(reason or "repair exhausted")

    def relevant(self, data, fields):
        if "header" in fields:
            return {"request": self.e.b.request.model_dump(mode="json")}
        if "funded" in fields:
            return {"funded": data["math"]["funded"]}
        if "comparisons" in fields:
            return {"trials": data["math"]["trials"], "assignment": data["assignment"]}
        if "proposed" in fields:
            return {"request": data["request"], "future": data["math"]["future"]}
        if "creative" in fields:
            return {"creative": data["creative"], "request": data["request"]}
        if "rationale" in fields:
            return {
                "request": data["request"],
                "math": data["math"],
                "citation_ids": data["citation_ids"],
            }
        return data

    def inspect(self, request, index):
        self.inspect_many((request,), index)

    def prepare_inspection(self, request):
        e = self.e
        o = e.rows.get(request.delivery)
        if not o or not 1 <= request.position <= len(o.ad.assets):
            raise Invalid("invalid inspection")
        for tool in ("metadata", "window", "segments"):
            e.fetch(Query(tool=tool, delivery=o.key))
        path = self.store.media(o.ad.ad_id)[request.position - 1]
        if request.crop and len(request.crop) != 4:
            raise Invalid("invalid crop")
        if (
            self.decision_policy
            and request.crop
            and "must run in full" in e.b.request.question.lower()
        ):
            raise Invalid("request requires the full asset")
        return prepare(path, o, request.position, request.crop, request.target_ms)

    def inspect_many(self, requests, index):
        e = self.e
        views = [
            view for request in requests for view in self.prepare_inspection(request)
        ]
        cfg = self.route.complex
        key = tuple(v.view.cache_key(cfg.model, VERSION) for v in views)
        meta = [v.view.model_dump(mode="json") for v in views]
        e.trace.append(
            {
                "tool": "inspect",
                "arguments": (
                    requests[0].model_dump()
                    if len(requests) == 1
                    else [r.model_dump() for r in requests]
                ),
                "result": meta,
                "cache_hit": key in self.cache,
            }
        )
        if key not in self.cache:
            self.cache[key] = self.call(
                f"vision{index}",
                cfg,
                VISION,
                {"views": meta},
                Inspection,
                lambda a: check_visual(a, [v.view for v in views]),
                [v.data for v in views],
            )
        observations = self.cache[key]
        check_visual(observations, [v.view for v in views])
        for v in observations.observations:
            source = (
                "frame_"
                + fingerprint(
                    [
                        v.frame,
                        v.delivery,
                        v.crop,
                        v.window_ms,
                        v.gallery_position,
                        v.timestamp_us,
                    ]
                )[:20]
            )
            e.visible[source] = v
            e.put(source, v.model_dump())

    def decide(self, b):
        self.escalations = 0
        try:
            self.e = Evidence(b)
        except Invalid as exc:
            return Decision("FAIL", [str(exc)], [], {})
        e = self.e
        try:
            return self.workflow()
        except (
            Stop,
            Invalid,
            ProviderFailure,
            ValueError,
            ValidationError,
            KeyError,
            OSError,
            subprocess.SubprocessError,
        ) as exc:
            reason = (
                str(exc)
                if isinstance(exc, (Stop, Invalid, ProviderFailure))
                else type(exc).__name__
            )
            e.trace.append(
                {"stage": "verification", "status": "REVIEW", "reason": reason}
            )
            return Decision("REVIEW", [reason], e.trace, e.manifest())

    def factual_decision(self, b, attempted):
        """Complete a plan from retrieved facts. Keep the failed stage and review record."""
        from ..constraints import RequestSpec, interpret
        from .facts import factual_advice, placement_terms

        e = self.e
        if e.b is not b or attempted.row or attempted.status == "FAIL":
            raise Invalid("incompatible recovery state")
        e.required()
        q = b.request
        for o in b.peers:
            if o.key in q.question or (
                "new still-image" in q.question.lower()
                and o.ad.brand.lower() in q.question.lower()
            ):
                for tool in ("peer", "copy", "outcomes", "secondary"):
                    e.fetch(Query(tool=tool, delivery=o.key), mandatory=True)
        for o in b.observations:
            if o.key in e.facts and o.segments:
                e.fetch(Query(tool="window", delivery=o.key), mandatory=True)
        cached = next(
            (t["spec"] for t in e.trace if t.get("stage") == "reconciliation"), None
        )
        spec = RequestSpec.model_validate(cached) if cached else interpret(b)
        reviews = list(attempted.reasons)
        if not cached:
            reviews.append("request terms parsed by deterministic grammar only")
        from .media import local_details

        if any(
            w in q.question.lower()
            for w in (
                "placement",
                "gallery",
                "creative",
                "artwork",
                "still-image",
                "crop",
                "visible",
                "video",
                "image",
                "footage",
                "playback",
            )
        ):
            for o in (*b.observations, *b.peers):
                if o.key not in e.facts or not (
                    o.scope.eligible or o.ad.ad_source == "peer"
                ):
                    continue
                if details := local_details(self.store, o):
                    e.trace.append(
                        {
                            "tool": "inspected_frames",
                            "delivery": o.key,
                            "sources": [o.ad.ad_id],
                            "result": details,
                        }
                    )
        spec = placement_terms(e, spec, reviews)
        e.trace.append(
            {
                "stage": "reconciliation",
                "spec": spec.model_dump(mode="json"),
                "signals": signals(b),
                "source": "validated interpretation" if cached else "published terms",
            }
        )
        plan = solve(compile_problem(b, spec))
        checks = [
            verify.plan(b, spec, plan),
            *[verify.comparison(b, spec, t) for t in comparisons(b)],
        ]
        e.trace.append(
            {
                "stage": "independent_verification",
                "checks": [x.model_dump() for x in checks],
            }
        )
        data = calculation(b, spec, plan)
        e.trace.append({"stage": "calculation", "result": data})
        advice = factual_advice(e, spec, plan, data)
        e.trace.append(
            {
                "stage": "offline_rationale",
                "origin": "current source records and optimized plan",
                "advice": advice.model_dump(mode="json"),
            }
        )
        row = assemble(e, spec, plan, advice)
        failures = [f for check in checks for f in check.failures]
        reviews.extend(r for check in checks for r in check.reviews)
        status = "FAIL" if failures else "REVIEW"
        reasons = list(dict.fromkeys(failures + reviews))
        e.trace.append(
            {"stage": "final_verification", "status": status, "issues": reasons}
        )
        return Decision(status, reasons, e.trace, e.manifest(), row, data)

    def workflow(self):
        e = self.e
        b = e.b
        q = b.request
        tasks = checklist(b) if self.semantic_policy else {}
        supplied = known_fields(b, tasks) if self.semantic_policy else set()
        audited_fallback = self.semantic_policy and audit_fallback_verified(b)
        # Paired diagnostic readings use the same evidence snapshot for both models.
        # Only subsequent endogenous plan data may differ. Do not compare mismatched stage hashes.
        common = None
        if self.paired:
            common = Evidence(b)
            common.required()
            for o in b.observations:
                if o.experiments:
                    for tool in ("trial", "window"):
                        common.fetch(Query(tool=tool, delivery=o.key))

        covered = set(e.required_queries())
        if common is not None:
            covered.update(common.used)

        initial = e.initial()
        initial_visual = "visual" in signals(b) and self.route.max_visual > 0
        initial_peer = "peer" in signals(b)
        if self.decision_policy:
            e.required()
            initial.pop("tools")
            initial["verified_coverage"] = decision_coverage(e)
            initial["additional_actions"] = [
                action.model_dump()
                for action in e.availability(
                    include_visual=initial_visual, include_peer=initial_peer
                )["available"]
            ]

        def first_lookups(a):
            if self.decision_policy:
                return e.decision_queries(
                    a.requests,
                    include_visual=initial_visual,
                    include_peer=initial_peer or "peer" in a.required,
                    covered=covered,
                )[0]
            return e.plan_queries(a.requests, covered=covered)

        def prepared(a, record=False):
            if isinstance(a, SemanticDelta):
                gaps = adjudicate_gaps(e, a.gaps, recover=self.recover)
                if record:
                    e.trace.append({"stage": "semantic_gaps", "checks": gaps})
                a = ScopedInterpretation(
                    header=canonical(q),
                    terms=a.terms,
                    required=a.required,
                    requests=a.requests,
                    missing=[
                        f"semantic gap at {source}: {excerpt}"
                        if status == "interpretation review"
                        else f"{kind} for {delivery}: {status}"
                        for kind, delivery, status, source, excerpt in gaps
                        if status
                        in {
                            "interpretation review",
                            "unavailable",
                            "missing",
                            "retrievable",
                            "ambiguous",
                        }
                    ],
                )
            if not self.semantic_policy:
                return a
            terms, authority = [], []
            required = set(a.required)
            for t in a.terms:
                row = e.rows.get(t.scope[0]) if len(t.scope) == 1 else None
                if (
                    t.source == "verified_coverage"
                    and t.field == "approval"
                    and t.disposition == "unresolved"
                    and t.excerpt == "unavailable"
                    and row
                    and row.scope.eligible
                    and row.clearance.status == "unavailable"
                    and re.fullmatch(
                        r"[\w -]+ approval unavailable", t.value, re.IGNORECASE
                    )
                ):
                    authority.append(
                        {
                            "delivery": row.key,
                            "scope": row.scope.scope_id,
                            "status": "unavailable",
                            "approval_source": None,
                            "as_of": str(q.as_of),
                        }
                    )
                    continue
                if (
                    t.field == "original"
                    and "production_restriction" in tasks
                    and t.source == q.case_id
                    and e.excerpt(t.source, t.excerpt)
                    and "must run in full" in t.excerpt.lower()
                    and not re.search(
                        r"new (?:creative|concept)|original brief",
                        q.question,
                        re.IGNORECASE,
                    )
                ):
                    t = t.model_copy(update={"field": "crop"})
                    required.discard("original")
                if (
                    t.field == "experiment"
                    and "completed_arms" in tasks
                    and "single_edit" not in tasks
                    and t.source == q.case_id
                    and re.fullmatch(r"Both arms use the same [\w -]+\.?", t.excerpt)
                    and e.excerpt(t.source, t.excerpt)
                ):
                    t = t.model_copy(update={"field": "historical_observation"})
                    required.discard("experiment")
                terms.append(t)
            if (
                authority
                and not any(normalize_term(e, t).field == "approval" for t in terms)
                and not re.search(
                    r"\b(?:signed|approval|authorization|clearance)\b",
                    q.question + " " + b.brief.text,
                    re.IGNORECASE,
                )
            ):
                required.discard("approval")
            if record:
                e.trace.append(
                    {
                        "stage": "request_obligations",
                        "checklist": tasks,
                        "supplied_fields": sorted(supplied),
                        "restored": sorted(supplied - required),
                        "authority_gaps": authority,
                    }
                )
            return a.model_copy(
                update={
                    "terms": terms,
                    "required": list(
                        dict.fromkeys(
                            [
                                *(x for x in a.required if x in required),
                                *sorted(supplied),
                            ]
                        )
                    ),
                }
            )

        def check_first(a):
            candidate = prepared(a)
            validate_interpretation(e, candidate, deterministic_fields=supplied)
            first_lookups(candidate)

        if self.compact_interpretation:
            initial = {
                "request": e.facts[q.case_id],
                "brief": b.brief.text,
                "scopes": [e.facts[s.scope_id] for s in b.scopes],
                "deliveries": e.index(),
                "current_approvals": {
                    o.clearance.selected.limit_id: e.facts[
                        o.clearance.selected.limit_id
                    ]
                    for o in b.observations
                    if o.clearance.selected
                },
                "covered": decision_coverage(e),
                "obligations": list(tasks),
                "supplied_fields": sorted(supplied),
                "additional_actions": initial["additional_actions"],
            }
            schema, prompt = SemanticDelta, PARSE_DELTA
        else:
            schema = ScopedInterpretation if self.stabilized else Interpretation
            prompt = PARSE_DECISION if self.decision_policy else PARSE
        parsed = prepared(
            self.call(
                "interpret",
                self.route.routine,
                prompt,
                initial,
                schema,
                check_first,
            ),
            record=True,
        )
        e.required()
        if common is not None:
            for tool, k in sorted(common.used):
                e.fetch(Query(tool=tool, delivery=k), mandatory=True)
        for r in first_lookups(parsed):
            e.fetch(r)
        cfg = self.route.complex if risk(b) else self.route.routine
        extra = []
        inspections = []
        reviews = []

        visual_relevant = bool(
            "visual" in signals(b)
            or set(parsed.required)
            & {"creative", "gallery", "crop", "served_window", "silent"}
        )
        peer_relevant = (
            not self.decision_policy or initial_peer or "peer" in parsed.required
        )

        def plan_more(queries):
            if self.stabilized:
                return e.plan_incremental(
                    queries, include_visual=visual_relevant, include_peer=peer_relevant
                )
            return e.plan_queries(queries)

        def check_more(a):
            plan_more(a.requests)
            for term in getattr(a, "additional_terms", ()):
                validate_term(e, term)
            for item in getattr(a, "inspect", ()):
                if item.delivery not in e.rows:
                    raise Invalid("unauthorized visual ID")
                if self.stabilized and item.position > len(
                    e.rows[item.delivery].ad.assets
                ):
                    raise Invalid("inspection position outside delivery gallery")
            if isinstance(a, StabilizedAssessment):
                ground_stabilized(e, a, available, recover=self.recover)
            elif isinstance(a, DecisionAssessment):
                ground_stabilized(e, a, available, recover=self.recover)
                adjudicate_gaps(e, a.gaps, recover=self.recover)
            elif isinstance(a, ReferenceAssessment):
                ground_assessment(a, available, frozen)
            else:
                reconcile(e, parsed, [*extra, *a.additional_terms])

        assessed = None
        provisional = (
            reconcile(
                e,
                parsed,
                [],
                decision_policy=True,
                deterministic_fields=supplied,
                audited_fallback=audited_fallback,
            )
            if self.decision_policy
            else None
        )
        skip = (
            self.decision_policy
            and not self.keep_assessment
            and not visual_relevant
            and not provisional.constraints.unresolved
            and not e.missing()
            and not parsed.missing
            and not e.availability(include_visual=False, include_peer=peer_relevant)[
                "available"
            ]
        )
        if skip:
            e.trace.append(
                {"stage": "assessment_gate", "status": "no unresolved semantic work"}
            )
        for i in range(0 if skip else self.route.rounds):
            data = {
                **e.summary(),
                "obligations": parsed.required,
                "signals": signals(b),
                "gaps": e.missing() + parsed.missing,
                "round": i + 1,
            }
            if common is not None:
                data = {
                    **common.summary(),
                    "signals": signals(b),
                    "gaps": common.missing(),
                    "round": i + 1,
                }
            prompt, schema = ASSESS, Assessment
            if self.reference_assessment:
                available, partial = catalog(
                    common or e, guardrail_results=self.stabilized
                )
                if self.compact_assessment:
                    available = {
                        k: row
                        for k, row in available.items()
                        if row[4] in ASSESSMENT_ROLES
                        and not (self.decision_policy and row[4] == "approval_missing")
                    }
                frozen = frozen_constraints(parsed)
                data = {
                    "source_columns": ["source", "kind", "scope", "fields"],
                    "field_columns": ["reference", "field", "role", "value"],
                    "evidence": pack_catalog(available),
                    "catalog_partial": partial,
                    "constraint_columns": [
                        "field",
                        "source",
                        "scope",
                        "value",
                        "unit",
                        "operator",
                        "effective_on",
                    ],
                    "verified_constraints": frozen,
                    "delivery_keys": sorted(e.rows),
                    "tools": data["tools"],
                    "gaps": data["gaps"],
                    "round": i + 1,
                }
                prompt, schema = ASSESS_REFERENCES, ReferenceAssessment
                if self.stabilized:
                    availability = e.availability(
                        include_visual=visual_relevant, include_peer=peer_relevant
                    )
                    data.pop("tools")
                    data.pop("delivery_keys")
                    actions = {}
                    for action in availability["available"]:
                        actions.setdefault(
                            action.delivery or "request-wide", []
                        ).append(action.tool)
                    data["available_actions"] = actions
                    data["availability_counts"] = {
                        k: len(v) for k, v in availability.items()
                    }
                    data["clarify"] = [q.model_dump() for q in availability["clarify"]]
                    prompt, schema = ASSESS_INCREMENTAL, StabilizedAssessment
                    if self.compact_assessment:
                        prompt, schema = ASSESS_COMPACT, CompactAssessment
                    if self.decision_policy:
                        data["coverage"] = decision_coverage(e)
                        prompt, schema = ASSESS_DECISION, DecisionAssessment
                        if visual_relevant and self.route.max_visual:
                            data["asset_index"] = e.index()
                            if self.required_inspections:
                                data["scheduled_visual"] = [
                                    r.model_dump() for r in self.required_inspections
                                ]
                                prompt += " Scheduled visual inspections run after this assessment."
                            else:
                                schema = VisualDecisionAssessment
                                prompt += (
                                    " Select one relevant visual inspection using the delivery ID and"
                                    " one-based gallery position. Supply the requested crop or timestamp"
                                    " only when grounded in the task. The tool enforces the served window."
                                )
            assessed = self.call(f"assess{i}", cfg, prompt, data, schema, check_more)
            if self.reference_assessment:
                grounded, issues = (
                    ground_stabilized(e, assessed, available, recover=self.recover)
                    if self.stabilized
                    else ground_assessment(assessed, available, frozen)
                )
                e.trace.append({"stage": "assessment_grounded", "findings": grounded})
                reviews.extend(issues)
                if partial:
                    reviews.append("partial assessment evidence catalog")
            else:
                extra.extend(assessed.additional_terms)
            for ins in getattr(assessed, "inspect", ()):
                if ins not in inspections:
                    inspections.append(ins)
            prior = len(e.used)
            requests = list(assessed.requests)
            if self.decision_policy:
                tools = {
                    "spend": "delivery",
                    "outcome": "outcomes",
                    "guardrail": "secondary",
                    "approval": "limits",
                    "copy": "copy",
                    "assignment": "arms",
                }
                offered = {
                    (q.tool, q.delivery)
                    for q in e.availability(
                        include_visual=visual_relevant, include_peer=peer_relevant
                    )["available"]
                }
                requests.extend(
                    Query(tool=tools[kind], delivery=key)
                    for kind, key, status, _, _ in adjudicate_gaps(
                        e, assessed.gaps, recover=self.recover
                    )
                    if status == "retrievable" and (tools[kind], key) in offered
                )
            for r in plan_more(requests):
                e.fetch(r)
            if self.decision_policy:
                checks = adjudicate_gaps(e, assessed.gaps, recover=self.recover)
                e.trace.append({"stage": "evidence_gap_check", "checks": checks})
                reviews.extend(
                    f"unresolved source interpretation for {source}"
                    for _, _, status, source, _ in checks
                    if status == "interpretation review"
                )
            if len(e.used) == prior:
                break
        else:
            if not skip and (not self.decision_policy or e.missing()):
                reviews.append("retrieval round limit")
        reviews.extend(getattr(assessed, "unresolved", []) + e.missing())
        if self.required_inspections:
            self.inspect_many(self.required_inspections, 0)
        else:
            if len(inspections) > self.route.max_visual:
                reviews.append("visual budget")
            for i, r in enumerate(inspections[: self.route.max_visual]):
                self.inspect(r, i)
        required = set(parsed.required)
        experiment_terms = [t for t in parsed.terms if t.field == "experiment"]
        if (
            self.decision_policy
            and experiment_terms
            and all(brief_testing_allowance(e, t) for t in experiment_terms)
            and (
                not re.search(
                    r"\b(?:test|retest|experiment|comparison)\b",
                    q.question,
                    re.IGNORECASE,
                )
            )
        ):
            required.discard("experiment")
        if (
            (not self.semantic_policy or "single_edit" in tasks)
            and "test" in signals(b)
            and (
                "test" in q.question.lower().split() or "per arm" in q.question.lower()
            )
        ):
            required.add("experiment")
        wording = q.question.lower()
        # A reference to an asset as the unit of allocation does not ask for a
        # creative recommendation. Preserve explicit creative or visual work.
        creative_task = (
            bool(set(signals(b)) & {"visual", "original", "peer"})
            or bool(
                re.search(
                    r"\bcreative (?:edit|change|review|recommendation|brief)\b", wording
                )
            )
            or bool(
                re.search(
                    r"\b(?:inspect|design|edit|change|review|compare) (?:the |a )?creative\b",
                    wording,
                )
            )
        )
        if (
            "creative" in wording
            and "creative" not in required
            and (not self.decision_policy or creative_task)
        ):
            reviews.append("verify creative coverage")
        if "peer" in q.question.lower() and "peer" not in required:
            reviews.append("verify peer coverage")
        if (
            "experiment" in required
            and "available" in q.question.lower()
            and not any(
                "day zero" in a.reason for o in b.observations for a in o.approvals
            )
        ):
            reviews.append("check experiment supply")
        if (
            "visual" in signals(b) or required & {"crop", "gallery", "served_window"}
        ) and not e.visible:
            reviews.append("missing visual support")
        if e.visible:
            reviews.append("visual truth and approval need independent inspection")
        if (
            not self.decision_policy
            and parsed.missing
            and not (parsed.requests or assessed.requests)
        ):
            reviews.append("unresolved initial evidence gap")
        if self.semantic_policy and any(
            gap.startswith("semantic gap at ") for gap in parsed.missing
        ):
            reviews.extend(
                gap for gap in parsed.missing if gap.startswith("semantic gap at ")
            )
        spec = reconcile(
            e,
            parsed,
            extra,
            decision_policy=self.decision_policy,
            deterministic_fields=supplied,
            audited_fallback=audited_fallback,
        )
        e.trace.append(
            {
                "stage": "reconciliation",
                "header": header_provenance(q),
                "spec": spec.model_dump(mode="json"),
                "signals": signals(b),
            }
        )
        problem = compile_problem(b, spec)
        plan = solve(problem)
        checks = [
            verify.plan(b, spec, plan),
            *[verify.comparison(b, spec, t) for t in comparisons(b)],
        ]
        for check in checks:
            reviews.extend(check.reviews)
        e.trace.append(
            {
                "stage": "independent_verification",
                "checks": [r.model_dump() for r in checks],
            }
        )
        failures = [x for r in checks for x in r.failures]
        if failures:
            return Decision("FAIL", failures, e.trace, e.manifest())
        math = calculation(b, spec, plan)
        if (
            "experiment" in required
            and not math["future"]
            and any(
                token in q.question.lower()
                for token in (
                    "per arm",
                    "setup fee",
                    "result by",
                    "test quote",
                    "inventory",
                )
            )
        ):
            reviews.append("unresolved test terms")
        e.trace.append({"stage": "calculation", "result": math})
        data = {
            "request": q.model_dump(mode="json"),
            "terms": [x.model_dump() for x in parsed.terms + extra],
            "required": sorted(required),
            "math": math,
            "citation_ids": sorted(e.facts),
            "assignment": {k: v for k, v in e.facts.items() if isinstance(v, list)},
            "creative": {
                k: v
                for k, v in e.facts.items()
                if k in e.visible or isinstance(v, dict) and "ad_copy" in v
            },
            "uncertain": reviews,
        }
        if self.semantic_policy:
            data["client_obligations"] = tasks

        checked_advice = None
        facts = numerical_catalog(e, spec, plan, math) if self.decision_policy else {}

        def check_recommendation(advice):
            nonlocal checked_advice
            candidate, exclusions = (
                process_advice(e, advice, required)
                if self.decision_policy
                else (advice, [])
            )
            if self.recover:
                candidate = bind_excluded_deliveries(e, candidate)
            if self.recovery_extension and candidate.comparisons:
                candidate, aliases = normalize_trial_arm_labels(e, candidate)
                if aliases:
                    e.trace.append(
                        {"stage": "validated_arm_aliases", "aliases": aliases}
                    )
            if exclusions:
                e.trace.append(
                    {"stage": "recommendation_exclusions", "exclusions": exclusions}
                )
            checked, rendered, adjustments = resolve_numerical_claims(
                e, candidate, facts
            )
            if self.structured_recommendation:
                checked, literals = grounded_prose(e, checked, facts, adjustments, spec)
                adjustments.extend(literals)
            check_advice(e, checked, plan, required)
            if self.decision_policy:
                check_requested_reporting(
                    e,
                    rendered,
                    parsed.terms,
                    require_revisit_condition=self.structured_recommendation,
                )
            if adjustments:
                e.trace.append(
                    {"stage": "recommendation_grounding", "adjustments": adjustments}
                )
            checked_advice = rendered

        instruction = WRITE
        if self.decision_policy:
            instruction += (
                " Answer every reporting and calculation instruction in terms. "
                "Cite each compared delivery's reports. For a requested reopening, "
                "cite the closed limit and explain which route to reopen and under what condition. "
                'Use exact cited CTA names as labels, for example the "Book Now" route. '
                "The comparisons array is only for trials listed in math.trials. "
                "Explain historical benchmarks in rationale or alternatives. "
                "Cite settled qualifying outcomes for outcome claims."
            )
            data["timing_conditions"] = spec.constraints.timing_conditions
            data["pending_secondary"] = [
                {
                    "delivery": o.key,
                    "region": o.scope.region,
                    "source": r.report_id,
                    "settles_on": str(r.settles_on) if r.settles_on else None,
                    "by_deadline": r.settles_on <= q.decision_deadline
                    if r.settles_on
                    else None,
                }
                for o in b.observations
                if o.scope.eligible
                and o.guardrail.status == "pending"
                and (r := o.guardrail.selected)
                and r.report_id in e.facts
            ]
        if self.structured_recommendation:
            instruction = instruction.replace(
                "Use digits only in exact cited ad, delivery and scope IDs. Leave currency, rates, counts and dates to the structured plan.",
                "Use digits in exact cited ad, delivery and scope IDs and in supplied reference keys.",
            )
            instruction += (
                " Write the qualitative explanation in your own words. "
                "Use supplied references for currency, rates, counts and dates. "
                "For a grounded numerical statement, put its exact [[reference.key]] alone on a new line in "
                "rationale, alternatives or change_condition, without punctuation on that line. "
                "Include all of the reference's evidence IDs in that claim's sources. "
                "For example, a separate line containing [[request.deadline]] names the decision deadline. "
                "Use each reference once. Keep it separate from prose. "
                "Pending report dates describe only the named report type and delivery. "
                "If asked for a pending candidate to revisit, name its on-time report and state "
                "in change_condition that reconsideration depends on that report meeting the applicable limit. "
                "Describe any additional documented approval that would still be required."
            )
            data["numeric_facts"] = {
                key: [fact.text, *fact.sources] for key, fact in facts.items()
            }

        earlier_reviews = tuple(reviews)
        reusable_recommendation_failure = True
        try:
            self.call(
                "recommend",
                cfg,
                instruction,
                data,
                Advice,
                check_recommendation,
            )
            # Text repair cannot modify terms. Material interpretation repairs finish before compilation.
            row = assemble(e, spec, plan, checked_advice)
        except (ProviderFailure, Invalid, Stop) as exc:
            row = None
            reusable_recommendation_failure = isinstance(exc, Invalid) or str(exc) in {
                "incomplete",
                "recommend has no saved response",
                "recommend archived response incompatible",
            }
            rendered = (
                render_verified_funding(
                    e,
                    parsed,
                    required,
                    tasks,
                    math,
                    facts,
                    spec,
                    plan=plan if self.recovery_extension else None,
                )
                if self.recover
                and not reviews
                and str(exc)
                in {
                    "allocation belongs to solver",
                    "unsupported numerical claim",
                    "unsupported causal wording",
                    "incomplete",
                    "recommend has no saved response",
                }
                else None
            )
            if rendered:
                try:
                    check_recommendation(rendered)
                    row = assemble(e, spec, plan, checked_advice)
                except Invalid:
                    pass
                else:
                    e.trace.append(
                        {
                            "stage": "offline_rationale",
                            "origin": "deterministic_verified_facts",
                            "replaced_validation": str(exc),
                        }
                    )
            if row is None:
                reviews.append(str(exc))
        if (
            self.recovery_extension
            and reviews == ["verify creative coverage"]
            and row
            and checked_advice
            and checked_advice.creative
            and math["trials"]
            and re.search(
                r"^Review the A/B report for [^.]+\. Can the team apply the proposed creative edit\b",
                q.question,
            )
            and "visual" not in signals(b)
            and all(check.status == "PASS" for check in checks)
        ):
            e.trace.append(
                {
                    "stage": "creative_coverage_verified",
                    "sources": sorted(
                        {item.source for item in checked_advice.creative}
                    ),
                }
            )
            reviews.clear()
        if (
            self.recovery_extension
            and reviews
            and reusable_recommendation_failure
            and set(earlier_reviews) <= {"verify creative coverage"}
            and all(check.status == "PASS" for check in checks)
            and "visual" not in signals(b)
        ):
            rendered_trial = render_archived_trial(e, parsed, required, math, facts)
            if rendered_trial is not None:
                try:
                    check_recommendation(rendered_trial)
                    trial_row = assemble(e, spec, plan, checked_advice)
                except Invalid:
                    pass
                else:
                    row = trial_row
                    e.trace.append(
                        {
                            "stage": "offline_rationale",
                            "origin": "verified_archived_trial_and_catalog",
                            "replaced_validation": list(reviews),
                        }
                    )
                    reviews.clear()
        status = "REVIEW" if reviews else "PASS"
        e.trace.append(
            {"stage": "final_verification", "status": status, "issues": reviews}
        )
        return Decision(
            status, list(dict.fromkeys(reviews)), e.trace, e.manifest(), row, math
        )
