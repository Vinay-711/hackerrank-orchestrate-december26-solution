"""Historical comparisons only. Do not derive rollout recommendations."""
from taxonomy import *
from records import report
def trial(v):
    v=sorted(v,key=lambda a:(a['arm_id'],a['delivery_id']))
    ids=[r['delivery_id'] for r in v]
    x=req[cid(ids[0])]
    assert {cid(d) for d in ids}=={x['case_id']} and len(seen(v,x))==len(v)
    sc=[scope[ds[d]['scope_id']] for d in ids]
    ads=[ad[ds[d]['ad_id']] for d in ids]
    random=all('random' in r['assignment_method'].lower() for r in v)
    same_aud=all(len({u[k] for u in sc})==1 for k in ['country','region','audience','language','age_band','device','os','eligible'])
    place=all(len({u[k] for u in sc})==1 for k in ['platform','channel'])
    variants=[]
    language=any('language' in a['changed_element'].lower() for a in v)
    if len({a['ad_copy'] for a in ads})>1:
        variants.append('copy language' if language else 'opening line' if ads[-1]['ad_copy'].endswith(ads[0]['ad_copy']) else 'copy')
    if len({a['cta'] for a in ads})>1:variants.append('CTA')
    if len({a['media_path'] for a in ads})>1:variants.append('asset')
    def windows(d):
        segs=sorted(seen(seg[d],x),key=lambda r:r['segment_start_ms'])
        if not segs:return None
        assert all(a['segment_end_ms']==b['segment_start_ms'] for a,b in zip(segs,segs[1:]))
        return (segs[0]['segment_start_ms'],segs[-1]['segment_end_ms'])
    if len({windows(d) for d in ids})>1:variants.append('window')
    if 'single-cup' in x['question']:variants=['cup count','flavor']
    if 'attachment changed' in str(v):variants=['video presence']
    evidence=' '.join(r['assignment_method'] for r in v)
    conflict=next((b for a,b in [('automatic audience expansion','post-assignment targeting and unassigned replenishment'),('legacy CRM','possible household duplication and opt-in selection'),('countertop QR','repeat shoppers and unresolved cross-list receipt keys'),('unlinked roster','retry users outside first-install roster')] if a in evidence),None)
    detail=[]
    for r in v:
        d=r['delivery_id']
        a=report(x,d)
        b=latest(second(d,x),x)
        detail.append(dict(design=r,delivery=ds[d],scope=scope[ds[d]['scope_id']],ad=ad[ds[d]['ad_id']],window_ms=windows(d),
                           outcome=a,secondary=b,primary_status=state(a,x,'count'),secondary_status=state(b,x,'numerator')))
    arms={}
    for k,rows in group(detail,lambda j:j['design']['arm_id']).items():
        canpool=len(rows)==1 or (same_aud and place and not conflict)
        n=sum(r['outcome']['count'] for r in rows) if canpool and all(r['primary_status']=='confirmed' for r in rows) else None
        money=sum(dec(r['delivery']['spend_usd']) for r in rows)
        den=sum(r['secondary']['denominator'] for r in rows) if canpool else None
        num=sum(r['secondary']['numerator'] for r in rows) if canpool and all(r['secondary_status']=='confirmed' for r in rows) else None
        rate=pct(num,den)
        p=None
        if n is not None:
            if x['objective']=='cost_per_outcome':p=money/n if n else None
            elif x['objective']=='net_value':p=n*(D(x['outcome_value_usd'])-D(x['incentive_cost_usd'] or 0))-money
            else:p=n
        arms[k]=dict(deliveries=[r['delivery']['delivery_id'] for r in rows],pooling='single' if len(rows)==1 else 'reject' if not canpool else 'assigned batches, conditional on unique keys' if random else 'aligned roster',
                     spend_sum=money,count=n,primary=p,numerator=num,denominator=den,secondary_pct=rate,meets=test(rate,x))
    pending=sorted({k for r in detail for k in ['primary','secondary'] if r[k+'_status']!='confirmed'})
    served=family(x)=='served trial and retest'
    single=len(variants)==1 and not (served and 'copy language' not in variants)
    offer='documented fixed' if 'offer' in v[0]['held_fixed'].lower() else 'not explicit, verify terms'
    if conflict:grade='confounded assignment'
    elif 'primary' in pending:grade='unsettled primary'
    elif 'secondary' in pending:grade='unsettled guardrail'
    elif not random:grade='aligned, randomization unstated'
    elif single:grade='single intervention'
    else:grade='whole package'
    advice={'confounded assignment':'Repeat on mutually exclusive eligible randomized units with unique event keys.',
            'unsettled primary':'Wait for verified event reconciliation before comparing outcomes.',
            'unsettled guardrail':'Separate observed primary from unknown guardrail. Apply explicit bounds only where supplied.',
            'aligned, randomization unstated':'Report aligned contrast descriptively. Verify random assignment before causal attribution.',
            'single intervention':'Interpret the changed factor within the tested cohort only. Replicate before transferring.',
            'whole package':'Hold all other observed differences fixed in a randomized one-factor follow-up.'}[grade]
    if served:advice+=' Verify footage or copy and preserve the signed rollout cue in the requested retest.'
    return dict(comparison_id=v[0]['comparison_id'],case_id=x['case_id'],cutoff=x['as_of'],objective=x['objective'],metric=x['secondary_metric'],operator=x['secondary_operator'],limit=x['secondary_limit_pct'],
                randomized_as_recorded=random,audience_match=same_aud,placement_match=place,offer=offer,variation=variants,conflict=conflict,
                pending=pending,grade=grade,interpretation=advice,arms=arms,source_records=detail)
def main():
    data=[trial(v) for v in group(tables['ab_tests'],lambda a:a['comparison_id']).values()]
    dump('comparison_ledger.json',data)
    a=['# Experiment audit','',
    '**EMPIRICALLY OBSERVED** · 98 recorded comparisons (96 scored, two worked), 196 arms, 210 delivery memberships. [Full record-level ledger](comparison_ledger.json) generated by [trials.py](profiles/trials.py). Each entry includes assignment evidence, scopes, ad content, dates, segment bounds where present, both outcome snapshots and calculation inputs. Control is arm_01 and treatment arm_02 per supplied descriptions. Check membership before aggregating. No rollout choices here.','',
    'All comparisons share delivery date and reported secondary window length within each comparison. '+str(sum(z['randomized_as_recorded'] for z in data))+' specify random assignment across their rows. '+str(sum(z['audience_match'] for z in data))+' have matching audience and eligibility fields. '+str(sum(z['placement_match'] for z in data))+' share platform and placement. '+str(sum(z['offer']=='documented fixed' for z in data))+' explicitly mention offer in the controls. Inspect terms independently when controls are silent. Equal spend alone cannot establish exchangeability.',
    '', '**DOCUMENTED** · [Comparison requirements](../../problem_statement.md#when-to-use-an-ab-comparison) and [JSON guide](../../dataset/output_json.md). Report both arms, changes, controls, pending states, effect on plan and supporting counts. Pool only when justified. A future comparison must specify a change, controls and switch rule on both metrics.','',
    '## Interpretation table','', '**PROPOSED** · mutually exclusive review classes, ordered by blocking risk. All permit describing observed records. A single intervention is a candidate for attribution under documented randomization, measurement and stable offer. A window or image swap is treated as a package until its constituent differences are verified. A language intervention tests these particular translations. No general treatment effect, significance test or transport guarantee follows.','',*header(['Review class','Count','Action'])]
    for k,v in group(data,lambda z:z['grade']).items():
        a.append(tab([k,len(v),v[0]['interpretation'].split(' Verify footage')[0]]))
    a+=['','**EMPIRICALLY OBSERVED** · 14 treatment arms have two deliveries. Six mention independent post-flight roster reconciliation. A separate signed return correction is already net of reversals. A publisher migration has unresolved primary outcomes. Four refill designs have population or identity conflicts. Two Marathi trials explicitly assign multiple deliveries to one randomized treatment. **UNRESOLVED** · the latter two lack raw user keys, so combine as an assigned-arm summary with that caveat. Do not pool the four conflicted batches or silently cherry-pick a favorable subset. Reconciled roster membership alone does not prove randomization.','',*header(['Trial','Treatment IDs','Pooling / concern','Assignment excerpt'])]
    for z in data:
        if len(z['source_records'])==3:a.append(tab([z['comparison_id'],', '.join(z['arms']['arm_02']['deliveries']),z['conflict'] or z['arms']['arm_02']['pooling'],z['source_records'][-1]['design']['assignment_method']]))
    a+=['','## Arm arithmetic','',
    'Amounts and rates describe observations, never projected bookings. Columns show delivery IDs, sum of spend, qualifying count → primary value, then numerator/denominator → percent and guardrail pass. A dash or None denotes unavailable, unpooled or pending values as identified by class. Spend sums on excluded batches are accounting totals only. See ledger for full precision, English control text, translated treatments, offer and window checks.','',*header(['Trial / case','Change','Control','Treatment','Review class'])]
    for z in data:
        def show(r):return ','.join(r['deliveries'])+f" · {r['spend_sum']} / {fmt(r['count'])} → {fmt(r['primary'])} · {fmt(r['numerator'])}/{fmt(r['denominator'])} → {fmt(r['secondary_pct'])}% ({r['meets']})"
        a.append(tab([z['comparison_id']+' / '+z['case_id'],', '.join(z['variation']),*[show(z['arms'][k]) for k in ('arm_01','arm_02')],z['grade']]))
    a+=['','## Proposed experiments','',
    '**DOCUMENTED** · a proposed comparison uses null ID, named control and alternative, varied and held-fixed lists and a decision_rule. Isolate the requested edit with eligible random split, same placement, offer, exposure and other content unless that is the tested change. Keep the approved cue, destination and CTA when mandated. Compare settled qualifying outcomes under the client objective and guardrail. Defer or retain control when evidence is inadequate. Never let a speculative test consume today’s rollout balance.','',
    '**EMPIRICALLY OBSERVED** · 14 directly priced requests, six signed timing/inventory requests and two priced samples. Six directly priced requests specify a one-time fee. The two January New York quotes also mention setup. Date math for the six scheduled requests uses day zero and full delivery days plus full reporting days. Two Postman requests present mutually exclusive standard versus accelerated slots with total prices. See source terms below.','',
    '**PROPOSED** · compute per-arm delivery days as ceil(required / daily capacity), require enough distinct supply in each arm, use the slower arm for simultaneous delivery, add review lag to the approved start. Check cost against rollout balance, date against the requested result date, and supply separately. Do not treat the decision deadline as a result deadline. Compare the largest feasible sample only if requested.','',*header(['Case','Price or timing source']) ]
    for x in q+s:
        if 'test feasibility' in classify(x)['decision_families']:
            a.append(tab([x['case_id'],snippets(x) if family(x)=='slot feasibility' else next(t for t in x['question'].split('. ') if '$' in t and 'arm' in t)]))
    md('ab_test_analysis',a)
if __name__=='__main__':main()
