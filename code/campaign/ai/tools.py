"""Capability-scoped retrieval. A model selects typed operations, never queries a DB."""

from .. import verify
from ..evidence import eligible_ads, served
from .contracts import Query
from .provider import fingerprint

DESCRIPTIONS = {
    "brief": "Campaign rules and measurement definition",
    "scopes": "Case eligibility and ceilings",
    "delivery": "Observed exposure and spend",
    "outcomes": "Published events, funnel and primary revisions",
    "secondary": "Guardrail history and selected status",
    "limits": "Visible approvals and activation dates",
    "trial": "Completed comparison design",
    "arms": "Assignment and arm membership",
    "peer": "Peer delivery for inspiration",
    "copy": "Variant caption and CTA",
    "metadata": "Ordered asset names",
    "window": "Played interval in original ms",
    "segments": "Published segment metrics",
}


class Invalid(ValueError):
    pass


def obj(r):
    return r.model_dump(mode="json")


class Evidence:
    def __init__(self, b, limit=48):
        if verify.sources(b).status == "FAIL":
            raise Invalid("unsafe bundle")
        self.b = b
        self.limit = limit
        self.rows = {o.key: o for o in b.observations + b.peers}
        self.facts = {}
        self.trace = []
        self.used = set()
        self.visible = {}
        self.seen = set()
        self.put(b.request.case_id, obj(b.request))
        self.put(b.brief.campaign_id, b.brief.text)
        for s in b.scopes:
            self.put(s.scope_id, obj(s))
        for o in b.observations:
            for a in o.approvals:
                if a == o.clearance.selected:
                    self.put(a.limit_id, obj(a))
        self.trace.append(
            {
                "tool": "context",
                "sources": sorted(self.facts),
                "result": dict(self.facts),
            }
        )

    def put(self, key, value):
        if key in self.facts and self.facts[key] != value:
            raise Invalid("ambiguous identifier")
        self.facts[key] = value

    def index(self):
        return {
            k: [
                o.ad.ad_id,
                o.scope.scope_id,
                o.ad.ad_source,
                len(o.ad.assets),
                bool(o.experiments),
                bool(o.segments),
            ]
            for k, o in self.rows.items()
        }

    def plan_queries(self, queries, *, covered=()):
        """Resolve scoped keys and cap only distinct retrievals that add work."""
        covered = set(covered) | self.used
        planned = {}
        for q in queries:
            name, key = q.tool, q.delivery
            if (name in ("brief", "scopes")) != (key is None):
                raise Invalid("tool argument")
            if key is not None and key not in self.rows:
                matches = [k for k, o in self.rows.items() if o.ad.ad_id == key]
                if len(matches) != 1:
                    raise Invalid(
                        "ambiguous ad ID" if matches else "unauthorized tool ID"
                    )
                key = matches[0]
            if name == "peer" and self.rows[key].ad.ad_source != "peer":
                raise Invalid("not a peer")
            if (name, key) not in covered:
                planned[(name, key)] = Query(tool=name, delivery=key)
        if len(planned) > min(self.limit, 24):
            raise Invalid("tool budget")
        return list(planned.values())

    def decision_queries(
        self, queries, *, include_visual, include_peer=False, covered=()
    ):
        """Count work on distinct relevant fact deltas. Preserve invalid-input rejection."""
        available = self.availability(
            include_visual=include_visual, include_peer=include_peer
        )
        allowed = {(q.tool, q.delivery) for q in available["available"]}
        covered = set(covered) | self.used
        seen, planned, audit = set(), [], []
        for q in queries:
            name, key = q.tool, q.delivery
            if key is not None and key not in self.rows:
                matches = [k for k, o in self.rows.items() if o.ad.ad_id == key]
                if len(matches) == 1:
                    key = matches[0]
            canonical = (name, key)
            if (
                (name in ("brief", "scopes")) != (key is None)
                or key is not None
                and key not in self.rows
                or name == "peer"
                and self.rows[key].ad.ad_source != "peer"
            ):
                raise Invalid("invalid decision lookup")
            if canonical in seen:
                status = "redundant duplicate"
            elif canonical in covered:
                status = "existing evidence"
            elif (
                (
                    key is not None
                    and self.rows[key].scope.eligible is False
                    and not self.rows[key].experiments
                    and self.rows[key].ad.ad_source != "peer"
                    and key not in self.b.request.question
                    and self.rows[key].ad.ad_id not in self.b.request.question
                )
                or (not include_visual and name in ("segments", "window"))
                or (
                    key is not None
                    and self.rows[key].ad.ad_source == "peer"
                    and not include_peer
                )
            ):
                status = "irrelevant lookup"
            else:
                facts, window = self.preview(name, key)
                if any(
                    k in self.facts and self.facts[k] != v for k, v in facts.items()
                ):
                    raise Invalid("conflicting retrieval evidence")
                if facts and facts.keys() <= self.facts.keys():
                    status = "existing evidence"
                elif canonical in allowed:
                    status = "new relevant evidence"
                    planned.append(Query(tool=name, delivery=key))
                else:
                    status = (
                        "redundant duplicate"
                        if facts or window
                        else "unavailable evidence"
                    )
            seen.add(canonical)
            audit.append((name, key, status))
        if len(planned) > min(self.limit, 24):
            raise Invalid("tool budget")
        return planned, audit

    def initial(self):
        return {
            "sources": dict(self.facts),
            "index": self.index(),
            "columns": "ad scope ownership gallery_size trial segments",
            "tools": DESCRIPTIONS,
        }

    def excerpt(self, key, text):
        data = self.facts.get(key)
        if not text.strip() or data is None:
            return False

        def match(v):
            if isinstance(v, dict):
                return any(match(i) for i in v.values())
            if isinstance(v, list):
                return any(match(i) for i in v)
            return isinstance(v, str) and text in v

        return match(data)

    def fetch(self, q, *, mandatory=False):
        name, k = q.tool, q.delivery
        if name not in DESCRIPTIONS:
            raise Invalid("unknown tool")
        if (name in ("brief", "scopes")) != (k is None):
            raise Invalid("tool argument")
        if k is not None and k not in self.rows:
            raise Invalid("outside active request")
        if (name, k) in self.used:
            return
        if not mandatory:
            if self.limit <= 0:
                raise Invalid("tool budget")
            self.limit -= 1
        self.used.add((name, k))
        result, window = self.preview(name, k)
        for source, value in result.items():
            self.put(source, value)
        self.trace.append(
            {
                "tool": name,
                "arguments": {"delivery": k},
                "sources": sorted(result),
                "result": result,
                "window": window,
            }
        )

    def preview(self, name, k):
        """Resolve a tool's evidence without spending its budget or changing state."""
        b = self.b
        result = {}
        if name == "brief":
            result[b.brief.campaign_id] = b.brief.text
        elif name == "scopes":
            result = {s.scope_id: obj(s) for s in b.scopes}
        else:
            o = self.rows[k]
            if name == "peer":
                if o.ad.ad_source != "peer":
                    raise Invalid("not a peer")
                result = {k: obj(o.delivery), o.scope.scope_id: obj(o.scope)}
            elif name == "delivery":
                result = {k: obj(o.delivery)}
            elif name in ("outcomes", "secondary", "limits"):
                rows, res = {
                    "outcomes": (o.outcomes, o.primary),
                    "secondary": (o.secondary, o.guardrail),
                    "limits": (o.approvals, o.clearance),
                }[name]
                for r in rows:
                    key = r.limit_id if name == "limits" else r.report_id
                    value = obj(r)
                    if name != "limits":
                        value["selection"] = (
                            res.status if r == res.selected else "excluded"
                        )
                    result[key] = value
            elif name in ("trial", "arms"):
                for m in o.experiments:
                    # Retain every assignment under one canonical comparison ID.
                    result[m.comparison_id] = [
                        obj(r)
                        for row in b.observations
                        for r in row.experiments
                        if r.comparison_id == m.comparison_id
                    ]
            elif name in ("copy", "metadata"):
                result[o.ad.ad_id] = obj(o.ad)
            elif name in ("segments", "window"):
                result = {r.segment_report_id: obj(r) for r in o.segments}
        return result, served(o) if name == "window" else None

    def availability(self, *, include_visual=True, include_peer=True):
        groups = {
            state: [] for state in ("available", "retrieved", "unavailable", "clarify")
        }
        offered = set()
        windows = self.summary()["served_windows"]
        for name in DESCRIPTIONS:
            if not include_visual and name in ("window", "segments"):
                continue
            keys = (None,) if name in ("brief", "scopes") else sorted(self.rows)
            for key in keys:
                if key is not None:
                    row = self.rows[key]
                    if row.ad.ad_source == "peer" and not include_peer:
                        continue
                    if (
                        row.scope.eligible is False
                        and not row.experiments
                        and row.ad.ad_source != "peer"
                        and key not in self.b.request.question
                        and row.ad.ad_id not in self.b.request.question
                    ):
                        continue
                if name == "peer" and self.rows[key].ad.ad_source != "peer":
                    continue
                query = Query(tool=name, delivery=key)
                facts, window = self.preview(name, key)
                delta = {k: v for k, v in facts.items() if k not in self.facts}
                new_window = (
                    window if window is not None and key not in windows else None
                )
                if any(
                    k in self.facts and self.facts[k] != v for k, v in facts.items()
                ):
                    groups["clarify"].append(query)
                elif delta or new_window is not None:
                    signature = fingerprint(
                        [delta, [key, new_window] if new_window is not None else None]
                    )
                    if signature in offered:
                        continue
                    offered.add(signature)
                    groups["available"].append(query)
                elif facts or window is not None:
                    groups["retrieved"].append(query)
                else:
                    groups["unavailable"].append(query)
        return groups

    def plan_incremental(self, queries, *, include_visual=True, include_peer=True):
        available = {
            (q.tool, q.delivery)
            for q in self.availability(
                include_visual=include_visual, include_peer=include_peer
            )["available"]
        }
        planned = self.plan_queries(queries)
        if any((q.tool, q.delivery) not in available for q in planned):
            raise Invalid("tool request adds no offered evidence")
        return planned

    def required_queries(self):
        for o in self.b.observations:
            if not (
                o.scope.eligible or o.experiments or o.key in self.b.request.question
            ):
                continue
            for tool in ["delivery", "outcomes", "secondary", "limits", "copy"] + (
                ["arms"] if o.experiments else []
            ):
                yield tool, o.key

    def required(self):
        for tool, key in self.required_queries():
            self.fetch(Query(tool=tool, delivery=key), mandatory=True)

    def summary(self):
        return {
            "facts": self.facts,
            "tools": DESCRIPTIONS,
            "remaining": self.limit,
            "delivery_index": self.index(),
            "served_windows": {
                row["arguments"]["delivery"]: row["window"]
                for row in self.trace
                if row.get("tool") == "window"
            },
        }

    def manifest(self):
        return {k: fingerprint(v) for k, v in sorted(self.facts.items())}

    def missing(self):
        errors = []
        for o in eligible_ads(self.b):
            for res in [o.primary, o.guardrail]:
                if res.status in ("ambiguous", "unavailable"):
                    errors.append("unresolved observation " + o.key)
                elif res.selected and res.selected.report_id not in self.facts:
                    errors.append("missing evidence " + o.key)
            if o.clearance.status == "ambiguous":
                errors.append("approval conflict " + o.key)
        return errors
