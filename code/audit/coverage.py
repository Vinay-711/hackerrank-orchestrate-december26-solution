"""Offline scanner. Never solves a scored request. No answer file or research imports."""

from collections import Counter

from campaign import verify
from campaign.constraints import compile_problem, economic, interpret
from campaign.evidence import Store, compact, eligible_ads
from campaign.experiments import comparisons
from campaign.metrics import measure
from campaign.quotes import future, price_floor, scheduled


def audit_history(db, b, counts):
    """Independent audit queries omit the production WHERE cutoff, compare exact identities."""
    q = b.request
    seen = set()
    for o in b.observations:
        for table, key, visible in [
            ("outcome_reports", "report_id", o.outcomes),
            ("secondary_reports", "report_id", o.secondary),
            ("ad_limits", "limit_id", o.approvals),
        ]:
            if table == "ad_limits":
                sql = "select limit_id,reported_on,effective_on from ad_limits where ad_id=? and scope_id=?"
                args = (o.ad.ad_id, o.scope.scope_id)
            else:
                sql = f"select report_id,reported_on,null from {table} where delivery_id=?"
                args = (o.key,)
            expected = set()
            for uid, published, effective in db.execute(sql, args):
                if published <= q.as_of.isoformat():
                    expected.add(uid)
                if (table, uid) in seen:
                    continue
                seen.add((table, uid))
                if published > q.as_of.isoformat():
                    counts["hidden " + table] += 1
                    if uid in b.ids:
                        raise ValueError("future report in bundle")
                elif effective and effective > q.as_of.isoformat():
                    counts["later effective"] += 1
                    if o.clearance.selected and o.clearance.selected.limit_id == uid:
                        raise ValueError("premature approval")
            if expected != {getattr(r, key) for r in visible}:
                raise ValueError("snapshot set mismatch")


def scan(sample=False):
    counts = Counter()
    cases = {}
    trials = []
    unique = set()
    with Store(sample=sample) as db:
        counts["loaded"] = len(db.requests)
        for ad in db._ads:
            unique.update(db.media(ad))
        counts["media"] = len(unique)
        for case, q in db.requests.items():
            b = db.bundle(case)
            if not b.observations or not b.scopes:
                raise ValueError("missing scope evidence")
            counts["bundles"] += 1
            counts["scopes"] += len(b.scopes)
            counts["eligible scopes"] += sum(bool(s.eligible) for s in b.scopes)
            counts["peer views"] += len(b.peers)
            counts["compact"] += len(compact(b)["records"])
            counts["null scopes"] += sum(
                bool(s.eligible) and s.max_spend_usd is None for s in b.scopes
            )
            counts["zero scopes"] += sum(
                bool(s.eligible) and s.max_spend_usd == 0 for s in b.scopes
            )
            caps = [s.max_spend_usd for s in b.scopes if s.eligible]
            if None in caps:
                counts["null cases"] += 1
            elif sum(caps) < q.budget_usd:
                counts["insufficient"] += 1
            audit_history(db.db, b, counts)
            checks = [verify.sources(b)]
            spec = interpret(b)
            problem = compile_problem(b, spec)
            c = spec.constraints
            counts["compiled"] += 1
            counts["approval IDs"] += len(
                {
                    o.clearance.selected.limit_id
                    for o in b.observations
                    if o.clearance.selected
                }
            )
            counts["eligible pairs"] += len({o.pair for o in eligible_ads(b)})
            counts["eligible observations"] += len(eligible_ads(b))
            counts["options"] += len(problem.options)
            available = sum(not r.blocked for r in problem.options)
            counts["supported options"] += available
            counts["has options"] += bool(available)
            counts["shared"] += bool(c.shared)
            counts["minimum"] += bool(c.minimum_count)
            counts["quotes"] += bool(c.quotes)
            counts["fixed"] += c.fixed
            counts["economics"] += bool(c.economics)
            counts["bounds"] += len(c.bounds)
            counts[q.objective] += 1
            counts["unresolved"] += bool(problem.unresolved)
            manual = any(
                "multiple deliveries" in r or "unpriced" in r or "unsupported" in r
                for r in problem.unresolved
            )
            counts["without options"] += not available
            for o in b.observations:
                counts["observations"] += 1
                counts["missing secondary"] += not o.secondary
                counts["eligible missing secondary"] += bool(
                    o.scope.eligible and not o.secondary
                )
                counts["primary " + o.primary.status] += 1
                counts["guard " + o.guardrail.status] += 1
                if o.primary.selected and o.primary.selected.count == 0:
                    counts["settled zeros"] += 1
                if o.clearance.selected:
                    counts["clearance"] += 1
                if any(
                    r.reason == "operational definition" for r in o.primary.rejected
                ):
                    counts["dashboard"] += 1
                if o.guardrail.status == "pending" and any(
                    r.metric == q.secondary_metric and r.numerator is not None
                    for r in o.secondary
                ):
                    counts["superseding pending"] += 1
                m = measure(q, o, economic(q, o, c))
                counts["primary numeric"] += m.primary.value is not None
                counts["missing margin"] += (
                    q.objective == "net_value"
                    and m.primary.value is None
                    and o.primary.status == "confirmed"
                )
                counts["eligible missing margin"] += (
                    q.objective == "net_value"
                    and m.primary.value is None
                    and o.primary.status == "confirmed"
                    and o.scope.eligible
                )
                counts["secondary numeric"] += m.secondary.value is not None
                counts["yield numeric"] += m.yield_per_usd.value is not None
                checks.append(verify.arithmetic(b, spec, [o], m))
            price = price_floor(q)
            counts["direct prices"] += price is not None
            if price:
                counts["direct fees"] += price.fee > 0
            slots = scheduled(b)
            counts["scheduled cases"] += bool(slots)
            counts["slots"] += len(slots)
            for slot in slots:
                # Zero rollout is a verification fixture only. Do not claim affordability.
                result = future(q, slot.quote, 0)
                checks.append(verify.experiment(q, slot.quote, 0, result))
                counts["timely slots"] += result.on_time
                counts["sufficient slots"] += result.enough_supply
            comparisons_for_case = comparisons(b)
            for t in comparisons_for_case:
                verdict = verify.comparison(b, spec, t)
                checks.append(verdict)
                counts["comparisons"] += 1
                counts["arms"] += len(t.arms)
                counts["randomized"] += t.randomized
                counts["trial review"] += verdict.status == "REVIEW"
                counts["pending primary trials"] += "primary pending" in t.unresolved
                counts["pending secondary trials"] += (
                    "secondary pending" in t.unresolved
                )
                counts["memberships"] += sum(len(a.deliveries) for a in t.arms)
                counts["grade " + t.interpretation] += 1
                for arm in t.arms:
                    counts["calculated arms"] += arm.metrics is not None
                    counts["pool " + arm.pooling] += 1
                    if len(arm.deliveries) > 1:
                        trials.append(
                            (
                                t.comparison_id,
                                arm.arm_id,
                                ", ".join(arm.deliveries),
                                arm.pooling,
                                ", ".join(t.unresolved) or "no additional flag",
                            )
                        )
                        if arm.pooling != "reconciled roster":
                            manual = True
            counts["manual"] += manual
            counts["source " + checks[0].status] += 1
            counts["metric checks"] += len(b.observations)
            for result in checks:
                if result.status == "FAIL":
                    raise ArithmeticError((case, result.failures))
            cases[case] = {
                "options": available,
                "manual": manual,
                "reviews": problem.unresolved,
                "trials": len(comparisons_for_case),
                "checked": len(b.observations),
                "pairs": len({o.pair for o in eligible_ads(b)}),
            }
    return counts, cases, trials


if __name__ == "__main__":
    for sample in (False, True):
        counts, _, _ = scan(sample)
        print("sample" if sample else "scored", dict(counts))
