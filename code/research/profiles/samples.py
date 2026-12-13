"""Sample-only reconstruction. Freeze source findings for all examples before opening the key."""
from source import *
from fractions import Fraction as F
from extra import diagnostics
def audit(x):
    assert x in s
    budget=D(x['budget_usd'])
    rows={}
    for d in dd(x):
        t=ds[d]
        u=scope[t['scope_id']]
        a=ad[t['ad_id']]
        o=latest(outcomes(d,x),x)
        b=latest(second(d,x),x)
        l=latest(limit(d),x,True)
        spend=dec(t['spend_usd'])
        n=o['count']
        assert n and state(o,x,'count')=='confirmed'
        value=D(x['outcome_value_usd'] or '0')-D(x['incentive_cost_usd'] or '0')
        p={'cost_per_outcome':spend/n,'max_confirmed_outcomes':D(n),'net_value':n*value-spend}[x['objective']]
        st=state(b,x,'numerator')
        rate=pct(b['numerator'],b['denominator']) if st=='confirmed' else None
        passed=test(rate,x)
        cap=dec(u['max_spend_usd'] or 0)
        if l.get('max_spend_usd') is not None:cap=min(cap,dec(l['max_spend_usd']))
        reasons=[]
        if not u['eligible']:reasons.append('excluded scope')
        elif not u['max_spend_usd']:reasons.append('zero scope room')
        if l.get('max_spend_usd')==0:reasons.append('ad blocked')
        if not passed:reasons.append(st if passed==None else 'secondary violation')
        if not budget:reasons.append('no budget')
        rows[d]=dict(delivery=t,ad=a,scope=u,outcome=o,funnel=[r for r in seen(out[d],x) if r['stage']=='funnel'],
                     secondary=b,visible_secondary_history=seen(sec[d],x),active_limit=l,primary=p,primary_status='confirmed',
                     secondary_pct=rate,status=st,meets_limit=passed,individual_ceiling=min(budget,cap) if not reasons else D(0),
                     reasons=reasons,segments=seen(seg[d],x),comparison=seen(ab[d],x),
                     excluded_later_report_ids=[r.get('report_id',r.get('limit_id')) for r in out[d]+sec[d]+limit(d) if r['reported_on']>x['as_of'] or r.get('effective_on','')>x['as_of']])
    # For independent disjoint scope ceilings, permutations generate the maximal vertices.
    candidates=[d for d,r in rows.items() if r['individual_ceiling']]
    assert len(candidates)<=8
    def rate(d):
        r=rows[d]
        return F(r['primary'] if x['objective']=='net_value' else r['outcome']['count'])/F(dec(ds[d]['spend_usd']))
    alternatives={}
    for order in itertools.permutations(candidates):
        room={u['scope_id']:dec(u['max_spend_usd'] or 0) for u in scopes[x['case_id']]}
        rem=budget
        amounts={}
        for d in order:
            k=ds[d]['scope_id']
            amount=min(rem,room[k],rows[d]['individual_ceiling'])
            if amount:amounts[d]=amount
            room[k]-=amount
            rem-=amount
        key=tuple(sorted(amounts.items()))
        score=sum((F(v)*rate(d) for d,v in key),F(0))
        alternatives[key]=score
    best=max(alternatives.values())
    winners=[dict(k) for k,v in alternatives.items() if v==best]
    plan=winners[0]
    for d in candidates:
        if d not in plan:rows[d]['reasons'].append('lower return per dollar within available room' if not any(d in p for p in winners) else 'tied alternative')
        else:rows[d]['reasons'].append('funded up to binding scope, ad or budget ceiling')
    # Alternative ordering by raw historical volume without normalizing spend.
    raw=dict(max(alternatives,key=lambda k:sum(v*rows[d]['outcome']['count'] for d,v in k)))
    path=brief[x['campaign_id']]
    return dict(case_id=x['case_id'],request=x,brief=path.name,brief_text=path.read_text(),scopes=scopes[x['case_id']],records=rows,
                maximal_vertices=[dict(amounts=dict(k),relative_index=str(v)) for k,v in alternatives.items()],
                independent_plan=plan,supplementary=diagnostics(x,rows,plan,budget-sum(plan.values())),ties=len(winners),raw_volume_plan=raw,residual=budget-sum(plan.values()),
                residual_reason='budget exhausted or already assigned' if budget==sum(plan.values()) else 'no eligible and cleared room' if not plan else 'all supported scope or ad ceilings exhausted',
                sources=[x['case_id'],x['campaign_id']]+[u['scope_id'] for u in scopes[x['case_id']]]+list(dict.fromkeys(v for d,r in rows.items() for v in [d,ds[d]['ad_id'],r['outcome']['report_id'],r['secondary']['report_id'],r['active_limit'].get('limit_id')]+[o['report_id'] for o in r['funnel']]+[j['segment_report_id'] for j in r['segments']]+[j['comparison_id'] for j in r['comparison']] if v)))
def compare(data):
    answers=index(read('sample_output.csv'),'case_id')
    for z in data:
        x=z['request']
        w={k:json.loads(v,parse_float=D) if k.endswith('_json') else v for k,v in answers[z['case_id']].items()}
        records=z['records']
        pairs={(r['ad']['ad_id'],r['scope']['scope_id']):d for d,r in records.items()}
        def lookup(a):return pairs[a['ad_variant_id'],a['scope']['scope_id']]
        plan={lookup(a):a['allocation_usd'] for a in w['allocations_json']}
        issues=[]
        deltas=[]
        if plan!=z['independent_plan'] or D(w['unallocated_budget_usd'])!=z['residual']:issues.append('allocation or remainder differs')
        for a in w['decision_metrics_json']:
            d=lookup(a)
            r=records[d]
            for k,v in [('primary',r['primary']),('secondary',r['secondary_pct'])]:
                u=a[k]['value']
                if u!=v:
                    deltas.append(dict(delivery=d,metric=k,computed=v,worked=u,worked_minus_computed=None if None in (u,v) else D(u)-v))
            b=a['secondary']
            checks=[(a['primary']['status'],'confirmed'),(b['status'],r['status']),(b['meets_limit'],r['meets_limit']),
                    (b['operator'],x['secondary_operator']),(b['limit'],D(x['secondary_limit_pct'])),(b['name'],x['secondary_metric']),
                    (a['primary']['name'],x['objective']),(b['unit'],'percent'),(a['primary']['unit'],'count' if x['objective']=='max_confirmed_outcomes' else 'USD')]
            for k,v in [('qualifying_outcomes',r['outcome']['count']),('spend_usd',dec(ds[d]['spend_usd']))]:
                if k in a:checks.append((a[k],v))
            for k in ['numerator','denominator']:
                if k in b:checks.append((b[k],r['secondary'][k]))
            issues.extend(f'{d} worked {j} vs computed {v}' for j,v in checks if j!=v)
        if 'test' in z['supplementary']:
            trial=z['supplementary']['test']
            cmp=next(a for a in w['comparisons_json'] if a['status']=='proposed')
            for key,field in [('cost','estimated_cost_usd'),('available','available_for_test_usd'),('fits','fits_budget')]:
                if trial[key]!=cmp[field]:issues.append('test discrepancy '+key)
        z.update(worked=w,worked_plan=plan,checks=issues,numeric_deltas=deltas,
                 refs_outside_candidate_set=[r['source_id'] for r in w['evidence_refs_json'] if r['source_id'] not in z['sources']],
                 metrics_omitted=[d for d in records if d not in {lookup(a) for a in w['decision_metrics_json']}])
    return data

# Analyst annotations keyed only to sample prompts. These do not feed the calculations.
notes="""Boston video costs 72/12 but fails 3/25 against 10%. Text costs 72/8 and its $55 cap binds before 12 units would at observed pace. Seattle video clears. The text review due June 8 misses June 7. Test moving the 3–4 s phone shot earlier (36/690 versus 14/1180 CTA events per start), keeping copy and offer fixed. Switch only for cheaper fulfilled orders under the uninstall ceiling.
Chicago delivery_20 has 30 but is outside the approved audience. Compare the two supported 19-request buys against the more expensive 13-request alternatives separately. Both city caps bind.
Chicago delivery_35 permits floor(23 × .06) = 1 late order. Four exceed it. Delivery_36 has 1/24. Twin Cities has zero room. The worked rationale omits the explicit maximum.
Seattle pending delivery_47 at 76/13 = $5.8462 would still lose to 67/17 = $3.9412. Boston has zero room.
West Midlands 2200/53 = 41.5094 claims per $100 before London 2200/77 = 28.5714. Scans are upstream.
Forms are 30 + 51, confirmed intended downloads 18 + 19. Combined cost 105/37 = $2.83784, lower local cost 51/18 before 54/19. Keep local guardrails.
Count 13 + 13 households, not lines. Transfer failures (1+1)/(14+14) = 7.14286%. Each passes separately.
Mumbai moves from 1/16 to 2/16 = 12.5%, above 9%. Delhi has a zero ceiling. Do not add the hypothetical return today.
California ad_38 asks about model and condition (59/18). New York ad_40 stresses upgrade savings (73/17 beats 58/13). A single common message is not required.
Same ad, 64/14 before 64/13. Texas can absorb 77−74 = $3 more. California is full.
Northeast delivery_169 has 20/25 = 80%, 12 points below the 92% floor. Its volume cannot override quality.
Midwest (15×26−61)/61 = 329/61 before Northeast (16×26−73)/73 = 343/73 despite lower absolute net.
Northeast settled no-show rates exceed 15%. Delivery_203 due Jan 20 would need at most 1/9 before Jan 22. Western reports due Jan 23 are too late.
Pacific delivery_227 has 20 publishes but 20/25 = 80% < 89%. Compare 17/18 and Eastern 16/17 to the same floor.
Delivery_249 has 30 opens outside the approved audience. Area A room is zero despite eligibility. Area B delivery_246 has 1/25 rejections.
58/16 then 82/18 then 73/11. First London buy consumes $30 of $75, leaving $45 there after the West Midlands buy.
Generic “near you” ad_73 can travel. Nashik-specific ad_71 has zero Parbhani clearance like ad_74. Use the faster eligible local purchase rate in each city.
West Midlands attendance 1−1/14 = 92.8571%, London 1−1/13 = 92.3077%. Do not substitute bookings for drives.
Atlanta pending delivery_303 at 54/17 = $3.1765 could beat 69/20 = $3.45 if cleared. Chicago is closed.
Delivery shares for ad_87 are 20/37 = 54.05% and 18/52 = 34.62%. Order starts alone cannot rank delivered sales.
Return cushions 10−100/17 = 4.11765 and 10−100/18 = 4.44444 points. Rank 63/16 ahead of 80/17.
Colorado install leader delivery_355 has 48, pending. Texas delivery_364 has 51 and passes but 54/10 loses to 66/17. In Colorado 52/12 narrowly beats 74/17.
Orange County delivery_379 fails at 6/31 = 19.35% versus 1/22 = 4.55%. Los Angeles has no slots.
Eastern delivery_390 has 0/30 observed. Delivery_391 has a null numerator, pending Oct 9. Only the former establishes a pass.
47/50 = 94% clears by equality. 46/50 = 92% would fail. The Northeast has no room.
Florida 72/16 up to $25 then California 82/17 up to $87 then Florida 64/9. The Florida subtotal is $75 of $105.
16×42−52 = $620 and 14×42−52 = $536. Reversing one in each lowers each by $42 to $578 and $494.
Both 1/21 become 2/21 = 9.52381%, above 9%. This is sensitivity only.
Mexico City delivery_481 has 27 but is excluded. Texas delivery_470 passes 15/16. New York is capped at zero.
Contrasting qualifying ads by market, not a randomized copy effect. Test “Run the starter tests before submitting your review” versus existing wording with placement and task fixed. Require cheaper passing reviews and failure ≤16%.
52/17 = $3.05882 versus 60/16 = $3.75. West Coast has $79−72 = $7 headroom.
Equal $36 buys, one oolong versus two matcha cups. 18−12 = 6 pickups, 50% over 12. Flavor changed too. Test only cup count on oolong, fixed caption and placement, require lower cost and cancellations ≤8%.
Meesho ad_91 bundles free delivery with up to 35% off, COD and returns. Hyderabad delivery_736 ran Nov 12 versus Nov 6 on delivery_519. Flight and offer confound attribution. Test approved delivery wording only under the same offer and audience, require lower cost and failures ≤10%.
No new budget. CTA clicks per 100 starts are 700/980 = 0.71429 at 0–3 s and 2900/549 = 5.28233 at 4–7.8 s. Test moving the selector earlier with the rest fixed. Switch only for better fulfilled-order cost and ≤10% uninstalls.
45/15 = $3 route closed. 60/12 = $5 route allows $50. Seek $20 reopening on the cheaper route before adding any dollars.
$60 remaining vs 2×$25 = $50 leaves $10 headroom. Test explicit expected-output verification versus “Run the assigned steps and check the result in your practice organization.” Randomize the same audience and hold workflow fixed. Require lower cost and ≤6% verification failures.
$30 remaining permits $15 per arm, $20 short in total. Defer the same controlled expected-output copy contrast until feasible. Require lower cost and ≤6% verification failures.""".splitlines()
def main():
    assert len(notes)==len(s)==37
    data=compare([audit(x) for x in s])
    lines=['# Worked decisions reconstructed from source records','',
    '**EMPIRICALLY OBSERVED** · [Structured regression evidence](sample_reconstruction.json) · [Reproduce](profiles/samples.py). Every sample joins its own brief, scopes, ads, deliveries, report snapshots and dated limits. The script builds all 37 numerical reconstructions before loading the key. Analyst commentary was reviewed with the key available. This is an in-sample reconstruction, not a blind prediction experiment.',
    '', '**PROPOSED classification.** Fully reconstructed means the allocation, residual, reported metrics and statuses reconcile and the material reasoning can be explained from evidence. Partial means some necessary support could not be reconstructed. Ambiguous means materially distinct interpretations remain for the worked decision. Apparent inconsistency means a conflict with the inputs. Counts below concern reconstructibility, not completeness of the worked prose.',
    '', '**Method.** See [optimization families](optimization_families.md). Eligibility, local caps and reported guardrails filter alternatives. For divisible buys compare maximal vertices by observed qualifying outcomes per dollar, or net per dollar. This is a sample-compatible ranking hypothesis. The JSON includes alternatives, exact fractional ranking indices, binding constraints, every exclusion, the request, source records, citations, full worked fields and signed numeric differences (worked minus computed). Decimal values are strings where precision matters. Zero and smaller feasible spends are implicit. No held-out evaluation.',
    '', '**EMPIRICALLY OBSERVED** · 526 deliveries, 270 eligible-scope metric objects, 256 excluded-scope deliveries omitted in the key. All 306 nonzero value differences reconcile to two-place half-even display, maximum 0.005. Use raw fractions for decisions. The key has 752 citations. Case 01 omits outcome-report_08 from citations despite a metric for that delivery. Case 03 leaves the tolerance calculation implicit. Replicate evidence standards, not omissions. No claim of word-for-word reproduction.',
    '', '## Index','',*header(['Sample','Brief','Budget','Rollout by delivery (USD)','Balance','Vertices','Classification'])]
    details=[]
    for z,note in zip(data,notes):
        x=z['request']
        z['analysis']=note
        if 'Meesho' in x['question']:
            z['peer_context']=[dict(delivery=ds[d],scope=scope[ds[d]['scope_id']],creative=ad[ds[d]['ad_id']],reports=seen(out[d],x)) for d in delivery[None] if ad[ds[d]['ad_id']]['campaign_id']==x['campaign_id'] and ds[d]['delivery_date']<=x['as_of']]
        discrepancy=z['checks'] or any(round(v['computed'],2)!=v['worked'] for v in z['numeric_deltas'])
        z['classification']='APPARENT INCONSISTENCY' if discrepancy else 'AMBIGUOUS' if z['ties']>1 else 'FULLY RECONSTRUCTED'
        plan=', '.join(d+' $'+fmt(v) for d,v in z['independent_plan'].items()) or 'None'
        lines.append(tab([x['case_id'],z['brief'][:-3],x['budget_usd'],plan,z['residual'],len(z['maximal_vertices']),z['classification']]))
        details.extend(['',f"## {x['case_id']} · {z['brief'][:-3]}",'',x['question'],'',f"{x['as_of']} → {x['decision_deadline']} · {x['objective']} on {x['success_event']} · {x['secondary_metric']} {x['secondary_operator']} {x['secondary_limit_pct']}%. [Brief](../../dataset/campaign_briefs/{z['brief']})",'',note,'',f"**{plan}**. Balance ${fmt(z['residual'])} — {z['residual_reason']}.",'',*header(['Delivery / ad / scope','Market','Spend / outcomes','Primary','Secondary counts → %','Individual ceiling','Disposition'])])
        for d,r in z['records'].items():
            b=r['secondary']
            details.append(tab([d+' / '+ds[d]['ad_id']+' / '+ds[d]['scope_id'],r['scope']['region'],f"{ds[d]['spend_usd']} / {r['outcome']['count']}",fmt(r['primary']),f"{b['numerator'] if b['numerator']!=None else 'null'}/{b['denominator']} → "+(fmt(r['secondary_pct']) if r['status']=='confirmed' else r['status']),r['individual_ceiling'],', '.join(r['reasons'])]))
    dump('sample_reconstruction.json',data)
    md('sample_reconstruction',lines+['',str(dict(C(z['classification'] for z in data)))]+details)
if __name__=='__main__':main()
