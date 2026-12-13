"""Production retrieval. Never reads answer files or research metadata."""

import csv
import hashlib
import itertools
import re
import sqlite3
from contextlib import ExitStack
from pathlib import Path

from .domain import (
    Ad,
    Approval,
    CampaignBrief,
    Delivery,
    EvidenceBundle,
    MarketingRequest,
    Membership,
    Observation,
    OutcomeSnapshot,
    Scope,
    SecondarySnapshot,
    Segment,
)
from .temporal import Definition, resolve, source

TABLES = {
    "ads": Ad,
    "case_scopes": Scope,
    "delivery_report": Delivery,
    "outcome_reports": OutcomeSnapshot,
    "secondary_reports": SecondarySnapshot,
    "ad_limits": Approval,
    "video_segment_metrics": Segment,
    "ab_tests": Membership,
}


def unique(items, key):
    result = {}
    for row in items:
        k = key(row)
        if k in result:
            raise ValueError(f"duplicate source {k}")
        result[k] = row
    return result


def served(o):
    spans = sorted((s.segment_start_ms, s.segment_end_ms) for s in o.segments)
    if any(a[1] != b[0] for a, b in itertools.pairwise(spans)):
        raise ValueError("discontinuous segments")
    return (spans[0][0], spans[-1][1]) if spans else None


def eligible_ads(bundle):
    return tuple(
        o
        for o in bundle.observations
        if o.scope.eligible
        and o.ad.ad_source == "campaign"
        and o.ad.campaign_id == bundle.request.campaign_id
        and o.scope.case_id == bundle.request.case_id
    )


def compact(bundle, peers=False):
    """Visible identifiers for subsequent targeted expansion, no raw report history."""

    def item(o):
        return {
            "delivery": o.key,
            "pair": o.pair,
            "owner": o.ad.ad_source,
            "eligible": o.scope.eligible,
            "spend": str(o.delivery.spend_usd),
            "snapshots": [
                (source(r.selected) if r.selected else None, r.status)
                for r in (o.primary, o.guardrail, o.clearance)
            ],
            "comparisons": [r.comparison_id for r in o.experiments],
            "assets": o.ad.assets,
            "played_ms": served(o),
        }

    return {
        "case": bundle.request.case_id,
        "as_of": bundle.request.as_of.isoformat(),
        "records": [
            item(o) for o in bundle.observations + (bundle.peers if peers else ())
        ],
    }


DATASET = Path(__file__).resolve().parents[2] / "dataset"
DEFAULT = Definition()


class Store(ExitStack):
    def __init__(self, root=DATASET, *, sample=False):
        super().__init__()
        self.root = Path(root).resolve()
        csv_path = self.root / (
            "sample_marketing_requests.csv" if sample else "marketing_requests.csv"
        )
        briefs = sorted((self.root / "campaign_briefs").glob("*.md"))
        self.files = [csv_path, *briefs, *(self.root / (t + ".sqlite") for t in TABLES)]
        self.stamp = self._stamp()
        h = hashlib.sha256()
        for f in self.files:
            with f.open("rb") as stream:
                h.update(
                    f.name.encode() + hashlib.file_digest(stream, "sha256").digest()
                )
        self._version = h.digest()
        with csv_path.open(newline="", encoding="utf8") as stream:
            self.requests = unique(
                (
                    MarketingRequest.model_validate(
                        {k: v or None for k, v in row.items()}
                    )
                    for row in csv.DictReader(stream)
                ),
                lambda q: q.case_id,
            )

        def brief(p):
            text = p.read_text(encoding="utf8")
            return CampaignBrief(
                campaign_id=re.search(r"campaign_\d+", text)[0],
                filename=p.name,
                text=text,
            )

        self.briefs = unique(map(brief, briefs), lambda b: b.campaign_id)
        self.db = sqlite3.connect(":memory:", uri=True)
        self.callback(self.db.close)
        self.db.row_factory = sqlite3.Row
        for t in TABLES:
            self.db.execute(
                f"attach ? as db_{t}",
                ((self.root / (t + ".sqlite")).as_uri() + "?mode=ro&immutable=1",),
            )
        self.db.execute("pragma query_only=ON")
        self._cache = {}
        self._ads = unique(self._rows("ads"), lambda a: a.ad_id)
        self._peers = unique(
            self._rows("case_scopes", "case_id is null"), lambda s: s.scope_id
        )

    def _stamp(self):
        return tuple(
            (s.st_ino, s.st_ctime_ns, s.st_size) for s in map(Path.stat, self.files)
        )

    def _check(self):
        if self._stamp() != self.stamp:
            raise RuntimeError("dataset changed, reopen store")

    def _rows(self, t, where="1", values=()):
        cls = TABLES[t]
        return tuple(
            cls.model_validate(dict(r))
            for r in self.db.execute(
                f"select * from db_{t}.{t} where {where} order by 1,2,3", values
            )
        )

    def request(self, case):
        self._check()
        return self.requests[case]

    def brief(self, campaign):
        self._check()
        return self.briefs[campaign]

    def media(self, ad_id):
        self._check()
        paths = tuple(
            (self.root / p).resolve(strict=True) for p in self._ads[ad_id].assets
        )
        if any(
            not p.is_relative_to(self.root / "media") or not p.is_file() for p in paths
        ):
            raise ValueError("invalid media reference")
        return paths

    def bundle(self, case, definition=DEFAULT):
        q = self.request(case)
        if definition.activation and definition.activation > q.as_of:
            raise ValueError("use separate future planning resolver")
        key = (self._version, q.stable(), definition.stable())
        if key in self._cache:
            return self._cache[key]
        scopes = unique(
            self._rows("case_scopes", "case_id=?", (case,)), lambda s: s.scope_id
        )

        def deliveries(group):
            if not group:
                return ()
            return self._rows(
                "delivery_report",
                "delivery_date<=? and scope_id in ("
                + ",".join("?" for _ in group)
                + ")",
                (q.as_of.isoformat(), *group),
            )

        clients = deliveries(scopes)
        peers = [
            d
            for d in deliveries(self._peers)
            if self._ads[d.ad_id].campaign_id == q.campaign_id
        ]
        all_ids = unique((*clients, *peers), lambda d: d.delivery_id)
        history = {}
        for table in [
            "outcome_reports",
            "secondary_reports",
            "ab_tests",
            "video_segment_metrics",
        ]:
            rows = self._rows(
                table,
                "reported_on<=? and delivery_id in ("
                + ",".join("?" for _ in all_ids)
                + ")",
                (q.as_of.isoformat(), *all_ids),
            )
            buckets = {k: [] for k in all_ids}
            for r in rows:
                buckets[r.delivery_id].append(r)
            if table == "ab_tests":
                unique(rows, lambda r: (r.comparison_id, r.delivery_id))
            elif table == "video_segment_metrics":
                unique(rows, lambda r: r.segment_report_id)
            else:
                unique(rows, source)
            history[table] = buckets

        def build(d, peer=False):
            a = self._ads[d.ad_id]
            if a.campaign_id != q.campaign_id or peer != (a.ad_source == "peer"):
                raise ValueError("ownership")
            s = (self._peers if peer else scopes)[d.scope_id]
            primary, secondary, trial, segments = (
                tuple(history[t][d.delivery_id]) for t in history
            )
            limits = self._rows(
                "ad_limits",
                "scope_id=? and ad_id=? and reported_on<=?",
                (s.scope_id, a.ad_id, q.as_of.isoformat()),
            )
            unique(limits, source)
            o = Observation(
                ad=a,
                delivery=d,
                scope=s,
                outcomes=primary,
                secondary=secondary,
                approvals=limits,
                experiments=trial,
                segments=segments,
                primary=resolve(primary, q, d, definition),
                guardrail=resolve(secondary, q, d, definition),
                clearance=resolve(limits, q, d, definition),
            )
            served(o)
            return o

        b = EvidenceBundle(
            request=q,
            brief=self.brief(q.campaign_id),
            scopes=tuple(scopes.values()),
            observations=tuple(map(build, clients)),
            peers=tuple(build(d, True) for d in peers),
        )
        self._check()
        self._cache[key] = b
        return b
