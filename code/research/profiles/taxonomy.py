"""Release-specific descriptive coding. Never predicts amounts or chooses scored ads."""
from source import *
rules=[
('signed unit terms','Calculate value using'),('deck attribution','latest performance deck'),('variant efficiency','Which creative earns'),
('element attribution','credits a single'),('minimum evidence','Require at least'),('peer inspiration','Suggest one idea from the peer'),
('archive benchmark','reference extract'),('segment breakdown','Explain which breakdown'),('fixed volume','No partial blocks'),
('fixed economics','full-budget alternatives'),('zero-trigger test','settled count of zero'),('placement cue','Which existing ad'),
('local capacity','Which additional'),('funnel reconciliation','The client asks why'),('served trial and retest','Report both completed'),
('audit floor','The audited rate'),('shared cap and draft','shared cap'),('trial transfer','A/B report'),
('priced test','Specify the comparison'),('market split and draft','Give the current rollout'),
('signed reconciliation','signed seven-day'),('fixed portfolio','fixed booking options'),('original brief','new still-image'),
('bounded audit','worst-case rate'),('render authorization','Panchvati, Nashik Amul'),('translation trial','Telugu version')]
def family(x):
    if x['case_id'] not in scored:return 'sample'
    for a,b in rules:
        if b in x['question']:return a
    if sum(bool(ab[d]) for d in dd(x))==3:return 'assignment audit'
    if 'day zero' in snippets(x):return 'slot feasibility'
    if snippets(x).strip():return 'signed placement'
    raise ValueError(x['case_id'])
def media(d):return ad[ds[d]['ad_id']]['media_path'].splitlines()
def classify(x):
    text=x['question']
    a=family(x)
    i=x['case_id']
    ids=dd(x)
    eligible=[u for u in scopes[i] if u['eligible']]
    live=[d for d in ids if scope[ds[d]['scope_id']]['eligible']]
    terms=snippets(x)
    trials=[d for d in ids if seen(ab[d],x)]
    tags=[]
    def label(tag,cond=True):
        if cond:tags.append(tag)
    def has(pattern):return re.search(pattern,text,re.I)
    def in_family(*names):return a in names
    sample=a=='sample'
    label('geography and audience')
    label('placement eligibility')
    label('maturity review')
    label('multi-ad choice',len({ds[d]['ad_id'] for d in live})>1)
    label('single scope selection',len(eligible)==1)
    label('multiple scope allocation',len(eligible)>1)
    label('one ad or option mandate',in_family('fixed economics','fixed volume','signed unit terms','signed placement','placement cue','served trial and retest','render authorization') or (sample and has('one .*buy left|pick.*ad and|one-cup|existing \\$40|today.s \\$70')))
    label('within-scope split review',any(len({ds[d]['ad_id'] for d in live if ds[d]['scope_id']==u['scope_id']})>1 for u in eligible) and any(limit(d) for d in live) and 'one ad or option mandate' not in tags)
    label('closed scope',any(u['max_spend_usd']==0 for u in eligible))
    label('ad limits',any(seen(limit(d),x) for d in ids))
    label('dated limit revision',any(len(seen(limit(d),x))>1 for d in ids))
    label('local fulfillment',a=='local capacity' or (sample and any(limit(d) for d in ids) and has('stock|dealer|London|Boston')))
    label('shared ceiling',a=='shared cap and draft')
    label('overlapping menu',a=='fixed portfolio')
    label('indivisible',in_family('fixed portfolio','fixed economics','fixed volume'))
    label('partial spend exposure',any(0<dec(u['max_spend_usd'] or 0)<D(x['budget_usd']) for u in eligible) or any(0<dec(latest(limit(d),x,True).get('max_spend_usd') or 0)<D(x['budget_usd']) for d in live) or 'indivisible' in tags)
    label('explicit abstention clause',has('leave the budget unallocated|already assigned'))
    label('unspecified scope ceiling',any(u['max_spend_usd'] is None for u in eligible))
    label('structural shortfall',all(u['max_spend_usd'] is not None for u in eligible) and sum(dec(u['max_spend_usd'] or 0) for u in eligible)<D(x['budget_usd']))
    label('abstention review',a in ('placement cue','signed placement','render authorization','served trial and retest','assignment audit','fixed economics','fixed volume','minimum evidence','bounded audit','zero-trigger test') or has('blocked|can be committed today|already assigned'))
    label('delayed primary',any(r['count']==None for d in ids for r in outcomes(d,x)))
    label('pending primary now',any(state(latest(outcomes(d,x),x),x,'count')=='pending' for d in ids))
    label('delayed secondary',any(r['numerator']==None for d in ids for r in second(d,x)))
    label('visible primary revision',any(len(outcomes(d,x))>1 for d in ids))
    label('visible secondary revision',any(len(second(d,x))>1 for d in ids))
    label('missing secondary archive',any(not sec[d] for d in ids))
    label('settled zero',any(r['count']==0 for d in ids for r in outcomes(d,x)))
    label('threshold volume',a=='minimum evidence')
    label('fixed cohort bounds',a=='bounded audit')
    label('stress test',has('one additional|one of the currently|one credited|second substitution|could tolerate|worst-case'))
    label('forecast','indivisible' in tags)
    label('financial contribution',x['objective']=='net_value')
    label('per-unit incentive',bool(x['incentive_cost_usd']))
    label('credits embedded',has('already reflect'))
    label('secondary floor',x['secondary_operator']=='>=')
    label('pooled counts',a=='fixed portfolio' or len(trials)>2 or (sample and has('combined|one cost-per-download')))
    label('completed experiment',trials)
    label('multi-delivery arm',len(trials)>2)
    label('language check',any('language' in r['changed_element'].lower() for d in trials for r in ab[d]))
    label('proposed or conditional test',in_family('zero-trigger test','market split and draft','shared cap and draft','priced test','slot feasibility','served trial and retest','assignment audit') or has('future test|single opening-shot|specify a follow-up|testable sentence|delivery-message test|experiment at|copy experiment|later test|test this placement later'))
    label('test feasibility',in_family('priced test','slot feasibility') or (sample and has('each arm|per-arm')))
    label('one-time fee',has('one-time') or 'setup is $' in terms)
    label('test result date',a=='slot feasibility')
    label('exclusive test slots','mutually exclusive' in terms)
    label('benchmark extract',has('reference extract'))
    label('peer creative',in_family('peer inspiration','original brief') or has('Meesho|peer creative'))
    label('creative approval',in_family('signed placement','placement cue','served trial and retest','render authorization') or 'storefront photo' in terms or (sample and has('parlour')))
    label('copy inspection',trials or 'creative approval' in tags or 'proposed or conditional test' in tags or 'peer creative' in tags or has('actual copy'))
    label('new creative brief',a=='original brief')
    label('CTA variation',len({ad[ds[d]['ad_id']]['cta'] for d in trials})>1)
    label('segment rate',has('segment report|per 100 playbacks'))
    label('opening cue',has('opening|first seconds|first scene|first shot|first-flavor shot') or re.search('opening|first second',terms,re.I))
    label('silent presentation',has('without sound') or 'silent graphic' in terms)
    label('gallery review',('creative approval' in tags or a=='priced test') and any(len(media(d))>1 for d in live))
    label('crop review',has('crop') or 'top 76%' in terms)
    refs=re.findall(r'delivery_\d+',text)
    peers=[]
    if 'peer creative' in tags:
        peers=[k for k,v in ad.items() if v['ad_source']=='peer' and v['campaign_id']==x['campaign_id'] and v['brand'].lower() in text.lower()]
        peers+= [ds[d]['ad_id'] for d in refs if not cid(d)]
        if not peers:peers=[k for k,v in ad.items() if v['ad_source']=='peer' and v['campaign_id']==x['campaign_id']]
    # Triage footage by requested task, not by mere presence of media in a campaign.
    hard=in_family('served trial and retest','signed placement','render authorization','original brief') or 'storefront photo' in terms or has('actual footage|single-cup|single opening-shot|per 100 playbacks|without sound|larger product crop')
    if 'caption-only placement' in terms or (a=='served trial and retest' and 'language check' in tags):hard=False
    review=hard or (in_family('shared cap and draft','market split and draft') and has('shot|montage|show|appear|moving|earlier')) or has('video experiment') or a=='placement cue' or 'peer creative' in tags or ('gallery review' in tags)
    candidates=trials if trials and a!='original brief' else live
    if sample and has('Meesho'):candidates=[]
    assets=sorted(set([p for d in candidates for p in media(d) if review]+[p for k in peers for p in ad[k]['media_path'].splitlines()]))
    label('image review',any(p.endswith('.jpg') for p in assets))
    label('video review',any(p.endswith('.mp4') for p in assets))
    label('served window',bool(trials) and any(seg[d] for d in trials))

    visual='priority' if hard and assets else 'verify if material' if assets else 'text and records first'
    needs=['question','campaign brief','scopes','deliveries','ad source','qualifying and secondary snapshots']
    for tag,e in [('ad limits','limit terms and dates'),('completed experiment','assignment and controls'),('copy inspection','catalog copy and CTA'),('peer creative','peer catalog'),('benchmark extract','reference cohort and measurement definitions'),('video review','original footage'),('image review','original stills'),('served window','segment intervals'),('segment rate','segment counts')]:
        if tag in tags:needs.append(e)
    calc=[x['objective'],x['success_event'],x['secondary_metric']+' '+x['secondary_operator']+' '+x['secondary_limit_pct']+'%', 'scope and budget reconciliation']
    calc+=sorted(set(tags)&set('pooled counts|forecast|per-unit incentive|fixed cohort bounds|test feasibility|test result date|local fulfillment|shared ceiling|overlapping menu|threshold volume|segment rate|indivisible|credits embedded|one-time fee|exclusive test slots'.split('|')))
    creative=[v for v in tags if v in ['creative approval','copy inspection','opening cue','language check','silent presentation','peer creative','new creative brief','video review','image review','served window','gallery review','crop review','CTA variation']]
    comparisons=[v for v in tags if v in ['completed experiment','multi-delivery arm','proposed or conditional test','benchmark extract','peer creative','test feasibility','exclusive test slots','test result date','CTA variation']]
    dimensions=[k for k in ('country','region','audience','platform','channel','device','os','language','age_band') if len({u[k] for u in eligible})>1]
    specific={
        'signed unit terms':'match dated per-product value to retained units, credits already included',
        'deck attribution':'reconcile actual delivery ad against planning credit by market',
        'variant efficiency':'compare within authorized audience, check qualifying event and revisions',
        'element attribution':'distinguish isolated edit from joint CTA or asset change',
        'minimum evidence':'extract required confirmed minimum for unproven option',
        'archive benchmark':'check population, full reporting window and event comparability',
        'peer inspiration':'check reference metric and exposure, isolate transferable peer cue',
        'segment breakdown':'compare eligible segments and report decisive dimension',
        'fixed volume':'floor price × historical outcomes / historical spend, one whole block',
        'zero-trigger test':'distinguish settled zero from dashboard zero and pending',
        'fixed economics':'floor projected volume × unit margin less full booking cost, require positive value',
        'placement cue':'match required cue to supplied creative and guardrail',
        'local capacity':'reconstruct local approved spend and capacity, no transfers',
        'funnel reconciliation':'contrast upstream stage with qualifying totals',
        'served trial and retest':'reconstruct both arms, approved presentation and single edit',
        'audit floor':'match audit population and denominator including nonconverters where specified',
        'shared cap and draft':'compare dated joint ceilings and rollout sums across named ads',
        'trial transfer':'compare trial outcomes and secondary maturity before transfer',
        'priced test':'sum per-arm minima plus one-time setup after rollout',
        'market split and draft':'reconcile allocation across scopes independently of draft',
        'signed reconciliation':'resolve signed seven-day totals versus operational dashboard',
        'fixed portfolio':'fixed menu conflicts, pooled projected denominator and any market restriction',
        'original brief':'separate new asset concept from supported current spend',
        'bounded audit':'fixed denominator best and worst rates and extra event tolerance',
        'render authorization':'distinguish tested image from permitted rollout render',
        'translation trial':'check copy language, audience locale and CTA change',
        'assignment audit':'reconcile roster membership and disjoint cohorts before pooling',
        'slot feasibility':'check unique supply, both arm prices, full delivery and reporting days',
        'signed placement':'apply signed conditions to actual asset, destination and CTA'
    }
    if not sample:calc.append(specific[a])
    risk=sorted(set(tags)&set('visible primary revision|visible secondary revision|multi-delivery arm|delayed primary|delayed secondary|language check|creative approval|missing secondary archive|local fulfillment|benchmark extract|CTA variation|test result date|overlapping menu|shared ceiling|fixed cohort bounds|dated limit revision|indivisible'.split('|')))
    return dict(case_id=i,campaign_id=x['campaign_id'],objective_family=x['objective'],primary_task=a,eligible_scope_differences=dimensions,decision_families=tags,required_evidence_types=needs,calculation_requirements=calc,creative_requirements=creative,comparison_requirements=comparisons,potential_ambiguity=risk or ['verify event definition and support for extrapolation'],complexity='high' if len(risk)>=3 or hard or 'indivisible' in tags or 'multi-delivery arm' in tags else 'moderate' if risk or comparisons or len(eligible)>1 else 'baseline',visual_triage=visual,candidate_assets=assets,peer_ads=sorted(set(peers)),reference_deliveries=refs,source_scope_ids=[u['scope_id'] for u in scopes[i]],comparison_ids=sorted(set(a['comparison_id'] for d in trials for a in ab[d])),active_limit_ids=sorted(set(latest(limit(d),x,True)['limit_id'] for d in ids if seen(limit(d),x,True))))


# Closest worked skill analogues, manually mapped after the independent reconstruction.
analogues={'variant efficiency':'04 08 09 19 21 22 23','segment breakdown':'02 09 10 15 29','local capacity':'01 16 26 35','element attribution':'01 32','served trial and retest':'01 32','peer inspiration':'33','trial transfer':'01 32','market split and draft':'01 30','priced test':'636 637','funnel reconciliation':'06 07 14 18 20 22 31','signed placement':'17','placement cue':'17','audit floor':'11 14 25 29'}
def main():
    rows=[classify(x) for x in q]
    sam=[classify(x) for x in s]
    assert len(rows)==len(set(r['case_id'] for r in rows))==500
    dump('request_inventory.json',rows)
    fam=group(rows,lambda a:a['primary_task'])
    lines=['# Request distribution and coverage','',
    '**EMPIRICALLY OBSERVED** · [500-row inventory](request_inventory.json) from [taxonomy.py](profiles/taxonomy.py). Each row points to the named request in marketing_requests.csv, scopes, signed limits and comparisons. No recommendations. Each family below has a distinct question pattern or evidence structure. The labels and triage are **PROPOSED** research annotations, not official classes.','',
    '## Primary tasks','', 'Each scored request has one main task. The last column lists sample numbers with directly relevant subskills by analyst review, not exact template matches. A dash means no close worked exercise of the defining complication. Mechanism overlap is measured separately below.','',*header(['Task','Total','Cost','Net','Count','Campaigns','Worked analogues'])]
    for k,v in sorted(fam.items(),key=lambda t:-len(t[1])):
        lines.append(tab([k,len(v),*[sum(r['objective_family'].startswith(l) for r in v) for l in 'cnm'],len(set(r['campaign_id'] for r in v)),analogues.get(k,'—')]))
    tags=sorted(set(t for r in rows+sam for t in r['decision_families']))
    def ids(data,t):return set(r['case_id'] for r in data if t in r['decision_families'])
    lines+=['','### Further splits found in source records','',
    '**EMPIRICALLY OBSERVED** · 329 distinct scored question strings. Of 44 segment-breakdown tasks, 20 have no varying eligible scope dimensions, 18 vary device and OS, two region and OS, two region alone, and two region, device, OS and locale. Inspect eligibility differences before pooling. Of 57 named reference extracts, 40 are client archives and 17 peers. The 19 peer-inspiration questions include two client extracts. A peer request alone does not define the source of the named delivery. Ten floor questions use five audit populations. Six equal-spend signed unit questions already include credits. Another ten use per-order incentives and full reservations. See [finance](optimization_families.md), [metric populations](metric_definitions.md) and [assignment differences](ab_test_analysis.md).',
    '','## Multi-label census','',
    'Tags include exposure to a decision, not its outcome. Scope multiplicity counts eligible scope flags including closed inventory. A positive ceiling below budget or an indivisible booking flags partial-spend exposure. Structural shortfall means even the sum of eligible scope ceilings is below budget. Abstention review flags strict support/approval families, explicit abstention uses literal release language. No number here estimates actual abstentions. Pending primary now uses latest matching published status. Delayed primary includes visible pending history since settled. Multi-ad choice counts distinct eligible-scope ads. One-ad mandate is a conservative reading of single-slot families. Within-scope split review screens multi-ad scopes with limit records and no identified mandate. Proposed includes conditional reruns, not every possible follow-up. Financial tags use explicit request terms. See [media triage](creative_evidence_map.md) for visual criteria.',
    '',*header(['Tag','Scored','Worked','Scored with same tag in a different sample campaign'])]
    matrix={}
    for t in tags:
        a,b=ids(rows,t),ids(sam,t)
        other=sum(any(req[j]['campaign_id']!=req[i]['campaign_id'] for j in b) for i in a)
        lines.append(tab([t,len(a),len(b),other]))
        matrix[t]={u:[len(a&ids(rows,u)),len(b&ids(sam,u))] for u in tags}
    dump('family_overlap.json',matrix)
    lines+=['','[All pairwise overlaps](family_overlap.json) give [scored, worked] for each pair, diagonal included. **EMPIRICALLY OBSERVED** complexity counts '+str(dict(C(r['complexity'] for r in rows)))+'. **PROPOSED** high means ≥3 risk flags, priority visual task, multi-delivery arm or indivisible choice. Moderate means remaining cases with flagged ambiguity, comparison or multiple eligible scopes. These are review priorities only.','',
    '## Rare intersections','', 'All disjoint primary families with four or fewer requests, plus intersections of interest. Recreate synthetic perturbations for each.','',*header(['Combination','Scored cases'])]
    for k,v in fam.items():
        if len(v)<=4:lines.append(tab([k,', '.join(r['case_id'] for r in v)]))
    for a,b in [('language check','CTA variation'),('language check','multi-delivery arm'),('multi-delivery arm','pending primary now'),('served window','CTA variation'),('test result date','exclusive test slots'),('secondary floor','visible secondary revision'),('crop review','multi-delivery arm')]:
        lines.append(tab([a+' + '+b,', '.join(sorted(ids(rows,a)&ids(rows,b))) or 'none']))
    lines+=['','## Grouped coverage audit','',
    'Holding out each sample campaign, count its remaining worked analogues by tag. No learned model or quality estimate. The uncovered column counts held-out sample × tag pairs with no other sample campaign exercising that tag.','',*header(['Campaign','Held examples','Other examples','Uncovered pairs'])]
    for k,v in sorted(group(sam,lambda a:a['campaign_id']).items()):
        left=set(t for r in sam if r['campaign_id']!=k for t in r['decision_families'])
        lines.append(tab([k,len(v),len(sam)-len(v),sum(len(set(r['decision_families'])-left) for r in v)]))
    md('request_taxonomy',lines)
if __name__=='__main__':main()
