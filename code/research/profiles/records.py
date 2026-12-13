"""Schema, date audit and metric cohorts. No selections of scored allocations."""
from source import *
from datetime import date
def report(x,d):
    os=outcomes(d,x)
    signed=[r for r in os if (r['measurement_definition'] or '').startswith('Signed seven-day')]
    return (signed or os or [{}])[-1]
def dictionary():
    a=['# Release dictionary','', '**DOCUMENTED** · [Inputs and joins](../../problem_statement.md#files-provided), [output shapes](../../dataset/output_json.md) and [requirements](requirements.md). All source paths below are relative to dataset/. **EMPIRICALLY OBSERVED** from [records.py](profiles/records.py). Counts are across the archive unless stated. Empty strings are counted separately from SQLite nulls.','','## Files','']
    for p in sorted(DATA.glob('*.csv')):
        # Inspect headers only here. Sample key contents stay in samples.py.
        with p.open() as f:a.append('- '+p.name+' — '+', '.join(next(csv.reader(f))))
    a+=['','marketing_requests and sample_marketing_requests have 500 and 37 disjoint case IDs. Each decision is independent. Read question as contractual prose alongside structured objective, success event, dates, budget, value, incentive, secondary metric, operator and percentage. Brief files hold goals, audience, count definitions, campaign totals, testing allowances and timing. Match embedded campaign ID, never filenames alone. The output template has just the header. See [media mapping](creative_evidence_map.md) for the linked assets.','',
    '## Cardinality and semantics','',
    'One request → case_scopes → delivery_report → ads. Keep ineligible scopes for historical explanations. Null case IDs are peer contexts. Match referenced extracts directly by delivery ID, including peers. Match limits by both ad and scope. Keep reports and A/B memberships in separate lists before combining, avoiding Cartesian multiplication. Each of 537 requests has deliveries. 1,584 deliveries belong to scored requests, 526 to samples and 45 to peers.','']
    meanings={
    'case_scopes':'Scope ID identifies a case-specific market, audience, channel and device segment. Eligible is a booking flag. 658 scored eligible scopes include 80 null ceilings and 20 explicit zeros. Three excluded scopes have no delivery.',
    'ads':'Ad ID identifies a catalog variant. Source separates campaign and peer. Copy, CTA and ordered newline-separated media references comprise the catalog payload. Empty media path is possible.',
    'delivery_report':'Delivery ID identifies one observed run in a scope. Spend is historical USD. Impressions, clicks, interactions and video starts describe funnel activity.',
    'ad_limits':'Limit ID identifies one version of a scope × ad term. Read reason even for numeric caps. It can contain signed prices, supply, slot timing or mandatory creative terms. Remaining capacity uses local operational units.',
    'outcome_reports':'Report ID identifies one stage/event snapshot for a delivery. Measurement definition can override apparent dashboard meaning. Count can be null while expected. Do not sum revisions.',
    'secondary_reports':'Report ID identifies metric counts on a defined review population. Denominator is the reviewed base, window_days the duration. Separate populations even on the same delivery.',
    'ab_tests':'A row is a delivery membership. Key by comparison, arm and delivery. Arm names recur. Assignment, varied factors and controls are narrative evidence.',
    'video_segment_metrics':'Segment report ID identifies delivery-linked original video millisecond bounds and playback/CTA counts. Starts here mean playbacks reaching that segment.'}
    for t,rs in tables.items():
        a+=['### '+t+'.sqlite · '+str(len(rs))+' rows','',meanings[t],'',*header(['Column','SQLite type','Distinct non-null','Null','Empty text'])]
        for f in db.execute('pragma table_info('+t+')'):
            k=f['name']
            a.append(tab([k,f['type'],len({r[k] for r in rs if r[k]!=None}),sum(r[k]==None for r in rs),sum(r[k]=='' for r in rs)]))
        a.append('')
    md('data_dictionary',a)
def temporal():
    ledger=[]
    for name,keys in [('outcome_reports',['delivery_id','event','stage']),('secondary_reports',['delivery_id','metric','window_days']),('ad_limits',['scope_id','ad_id'])]:
        for g,rs in group(tables[name],lambda r:tuple(r[k] for k in keys)).items():
            i=scope[g[0]]['case_id'] if name=='ad_limits' else cid(g[0])
            if i not in scored:continue
            x=req[i]
            for r in sorted(rs,key=lambda r:r['reported_on']):
                cutoff=x['as_of']
                effective=r.get('effective_on')
                settled=r.get('settles_on')
                status='hidden' if r['reported_on']>cutoff else 'future effective' if effective and effective>cutoff else 'expected later' if settled and settled>cutoff else 'visible'
                if len(rs)>1 or status!='visible':
                    ledger.append(dict(case_id=i,source=name,series=g,id=r.get('report_id',r.get('limit_id')),cutoff=cutoff,deadline=x['decision_deadline'],published=r['reported_on'],effective=effective,settles=settled,category=status))
    dump('date_audit.json',ledger)
    a=['# Temporal semantics','', '**DOCUMENTED** · [Problem, A/B comparison](../../problem_statement.md#when-to-use-an-ab-comparison), [AGENTS](../../AGENTS.md) and [status guide](../../dataset/output_json.md). Base current spending on evidence available by as_of. Later test results cannot change today’s booking.','',
    '**EMPIRICALLY OBSERVED** · [Row-level date audit](date_audit.json) covers every repeated scored series and every later publication, activation or settlement. Hidden rows appear only for leakage testing. Their contents cannot establish a decision at the earlier date. Counts exclude the separate sample and unkeyed peer populations.','',*header(['Source','Category','Rows','Cases','Published by decision deadline','Example ID'])]
    for (t,k),v in sorted(group(ledger,lambda a:(a['source'],a['category'])).items()):
        if k!='visible':a.append(tab([t,k,len(v),len({r['case_id'] for r in v}),sum(r['published']<=r['deadline'] for r in v),v[0]['id']]))
    a+=['','The 54 hidden outcome rows include 30 final unique counts and two sandbox reconciliations after the deadline, plus 21 signed reviews and one signed seven-day count by the deadline. Of 11 hidden secondary rows one is published by the deadline. All 116 later-published limits become effective by the deadline. All 68 already published future limits start after it. None of those 184 terms defines current clearance. No scored delivery, comparison record or segment publication postdates its own cutoff.','',
    '## Field interpretation and decision table','',
    'delivery_date dates the run, not each conversion. reported_on dates availability for outcomes, secondary reports, comparisons, segments and limits. settles_on indicates expected maturation. A scheduled date does not create an observed result. window_days is explicit for secondary reports. Primary windows and reporting intervals also occur in definitions and briefs. effective_on dates a limit. Separate event timestamps, approval signatures, expirations and rollout dates are not general columns. Use wording in reason, question and brief, e.g. Cadbury promotion close and future slot clearance. as_of is inclusive. decision_deadline is a planning constraint. A result due date is a separate requirement.','',
    '**PROPOSED** · filter on availability first, then on meaning, applicability and authority, then chronology. Preserve excluded IDs separately for audit.','',*header(['Condition and source','Interpretation','Behavior'])]
    for row in [
    ('Delivery or publication after cutoff, e.g. outcome-report_1669','Unobservable','Exclude even if available before decision deadline. Re-filter referenced peer records under requesting cutoff.'),
    ('Published, starts later, e.g. ad-limit_139','Observable only','No rollout spend under it today. A future quote can inform planning only if explicitly applicable on the scheduled date.'),
    ('ad_limits series','Current vs expired or superseded','Match scope and ad, parse coverage and authority. Use in-force signed version over provisional for same obligation. Keep independent restrictions together.'),
    ('delivery_923, case_164','Different definitions','Latest visible signed seven-day replaces prior signed results. Newer operational 14-day dashboard is a different series.'),
    ('delivery_2083, case_216','Same-day final attribution','Final assigned-cohort count replaces preliminary count. Do not sum.'),
    ('delivery_947, case_189','Superseding pending audit','Match the requested audit, not verification failure. Latest published pending state replaces stale pass under explicit request.'),
    ('delivery_04, sample 01','Pending','Published schedule is visible, later count is not. No pass inferred from a blank.'),
    ('delivery_717, case_433','Partial archive','Session numerator and denominator are separate funnel events, not qualifying downloads.'),
    ('delivery_20, sample 02','Ineligible','History can explain a rejected suggestion without authorizing spend.'),
    ('Different units or equally authoritative conflicts','UNRESOLVED','Do not blend. Flag both, request clarification or qualify/withhold unsupported spending.')]:a.append(tab(row))
    a+=['','## Snapshot populations','',
    '**EMPIRICALLY OBSERVED** · across the whole archive, grouping outcomes by delivery × event × stage yields 165 pairs and two triples. 62 pairs move from null to a number. The other 103 end in 60 final pilot counts, 42 signed replacements and one return adjustment. The two triples require definition separation. Secondary delivery × metric has 75 pairs and one triple, with 69 pending-to-numeric pairs, four numeric revisions plus one further numeric pair and one repeated pending pair. The triple changes from numeric to pending to numeric. Sorting by date matters. Limits have 174 triples and 20 pairs across 424 scope-ad keys.','',
    '**PROPOSED** · add population, definition lineage and observation window to those keys where available. A new event, date interval, measurement unit or audit is a separate observation. Preserve the original cohort when corrections explicitly replace earlier totals. Treat coincident dates without authority as unresolved. Track eligibility separately from visibility and status.','',
    '**UNRESOLVED** · no generic expiration or row-level deduplication ledger exists. No evidence that a longer dashboard window overrides a signed reconciliation. Future scheduled rollout and test timing must be interpreted independently.']
    md('temporal_semantics',a)
def missing():
    a=['# Incomplete observations and uncertainty','',
    '**EMPIRICALLY OBSERVED** · all 42 campaign deliveries with no secondary rows are scored, marked ineligible and contain only funnel observations. 40 are explicit reference extracts, two are other archive contexts. No eligible-scope campaign delivery lacks the requested metric series. Another ten ineligible deliveries have other metrics only. Peers separately have 17 absent secondary series. See [records.py](profiles/records.py).','',
    '**DOCUMENTED** · [JSON statuses](../../dataset/output_json.md) distinguish absence, expected results, partial windows and confirmed zeros. [Problem statement](../../problem_statement.md) requires comparable peer goal, audience and window.','',
    '**PROPOSED** · mark the requested guardrail unavailable and pass unknown for every row below. Do not transfer clearance from an eligible sibling or infer pending without a schedule. No rollout at these historical scopes. Other deliveries in the case need their own checks. A documented partial export may describe engagement with partial_window, never replace a qualifying outcome. **UNRESOLVED** · the publisher does not supply a causal explanation for missing reports. Funnel-only extract is an inference from content.','',*header(['Case','Delivery','Explicit reference','Available evidence by cutoff','Other eligible deliveries with target series'])]
    for d in ds:
        if cid(d) and not sec[d]:
            x=req[cid(d)]
            assert not scope[ds[d]['scope_id']]['eligible'] and all(r['stage']=='funnel' for r in out[d])
            a.append(tab([cid(d),d,d in x['question'],' / '.join(r['report_id']+' '+r['event'] for r in seen(out[d],x)),', '.join(k for k in dd(x) if scope[ds[k]['scope_id']]['eligible'] and second(k,x))]))
    a+=['','## What can be bounded','',
    '**EMPIRICALLY OBSERVED** · for 1,584 scoped scored deliveries, the latest authoritative primary count has 1,510 observed (including measured zeros), 32 pending and 42 unavailable. Requested secondary series have 1,520 observed, 12 pending and 52 unavailable. The archive overall has 77 null secondary numerators with settlement dates and zero zero-denominator rows. See [metric tables](metric_definitions.md) for event-level maturity.','',
    '**DOCUMENTED** · the two Stripe worst-case requests provide a fixed N, adjudicated adverse count a and u unresolved with at most one adverse event each. Bounds in percent are 100a/N and 100(a+u)/N. Maximum extra tolerated before breach is floor(NL/100) − a at ceiling L. Report negative slack as already breached, and distinguish tolerance from min(u, nonnegative slack). Use the upper bound for authorization, retain pending status for the actual final count. Do not reveal later values. Forty questions set an explicit minimum of confirmed outcomes for unproven options. Apply only the requested threshold.','',
    '**PROPOSED** · check nulls before zeros. A confirmed zero permits the specified creative trigger, leaves cost per result undefined and cannot establish productivity. Missing outcomes require independent evidence or deferral. Keep any allowed spend within independently justified alternatives. Timing sensitivity can compare scheduled settlement against a deadline without using the later result. For fixed bookings use only stated projections and whole-count rounding. Without signed ranges, show scenario changes rather than asserting forecast coverage.','',
    '**UNRESOLVED** · no required confidence level, priors, variance model or independent unit samples are supplied. If independent binary assignment and a requested level are later established, a Wilson interval for a single proportion or a design-aware difference interval could be diagnostic. Neither replaces contractual limits. Repeated exposure, clustered households and incomplete follow-up can invalidate simple binomial assumptions. Do not invent statistical gates or extrapolate unbounded missing counts.']
    md('uncertainty_analysis',a)

def metric():
    a=['# Metric definitions and reporting bases','',
    '**DOCUMENTED** · [Problem statement](../../problem_statement.md), [JSON guide](../../dataset/output_json.md), case objective, success_event, secondary fields, question and campaign briefs. **EMPIRICALLY OBSERVED** from [records.py](profiles/records.py). Each row below inherits its matching formula, grouping, maturity, zero and uncertainty rule here.','',
    '## Calculation rules','',
    '- cost_per_outcome (418 scored) minimizes historical delivery_report.spend_usd / qualifying count in USD. max_confirmed_outcomes (30) maximizes qualifying count in event units. net_value (52) maximizes USD contribution, normally count × applicable net unit contribution − aligned spend. For comparison use the decision basis the question specifies, including net per historical dollar when inventory is divisible. Never mix projected spend with observed totals.',
    '- Match outcome_reports.delivery_id, stage=outcome and event=success_event. Read measurement_definition before resolving revisions. Count fulfilled, retained or verified units in the brief, not funnel events or people when units differ. [Date audit](temporal_semantics.md) governs every table. A settled count of zero is 0. The resulting cost ratio is null/unavailable. A pending count is null/pending. Missing evidence is null/unavailable. Forecasts are projected. A zero result does not erase incurred spend.',
    '- For every secondary name, percentage points = 100 × secondary_reports.numerator / secondary_reports.denominator on the specified delivery, metric and review cohort. Numerator counts the named event or pass condition, denominator is the reviewed population supplied in that row. Never reconstruct it from the primary total. Compare exactly with the inclusive request operator and secondary_limit_pct. Ceiling constrains adverse rates, floor constrains desirable rates. These are gates, not a substitute objective. Null numerator with future settlement stays pending. Zero numerator with positive denominator gives 0%. Missing or zero denominator gives null/unavailable. Unestablished pass is null. See [bounds](uncertainty_analysis.md).',
    '- Aggregate disjoint compatible delivery batches within a requested arm, market or combined summary by summing dollars and counts before dividing. Do not average percentages. Apply pooled constraints only where specified. A local cap or guardrail remains local even if another market compensates. For segment CTA per 100 use 100 × cta_clicks/playbacks_at_start. A segment end audience is not its starting base. For requested stage conversion use confirmed count / aligned starting stage. For attendance use 100 minus reviewed no-show percentage where complementary. Rates, points and relative lifts differ.',
    '- Six signed-unit questions supply net-of-credit values in prose, ten economic reservations supply pre-incentive contribution in current limit reasons and incentive_cost_usd in the request, and 36 other net requests have numeric outcome_value_usd. For the ten, subtract incentive per projected order once, then subtract media once. For full bookings floor quoted spend × historical qualifying count / historical spend where instructed. For the two fixed menus use supplied counts without prorating. Sales, discount copy, face price, revenue and net contribution are distinct. No general revenue or incremental-lift objective is specified. Do not subtract a return, refund or discount twice.',
    '- **PROPOSED** · use decimal strings for USD and exact ratios or cross-products for comparisons. Avoid binary rounding. Preserve provided cents. Round only requested whole outcomes down. No universal output precision rule is documented. Two-place half-even matches worked metrics. Historical rates describe observed cohorts, not automatically marginal effects. Explicit projections, fixed menus or like-for-like descriptive ranking are separate from causal claims.',
    '', '## Primary cohorts','',
    'Counts by delivery using case-keyed rows, scored and worked. C/P/U = confirmed / pending / unavailable at cutoff. A confirmed zero is included in C. The linked brief specifies event population, attribution, returns and deduplication.','',*header(['Event','Brief','Qualifying unit per brief','C/P/U','Zero'])]
    for event,v in sorted(group(q+s,lambda x:x['success_event']).items()):
        p=brief[v[0]['campaign_id']]
        definition=next(t.split('**Qualifying outcome**')[-1].strip() for t in p.read_text().splitlines() if '**Qualifying outcome**' in t)
        pairs=[(x,report(x,d)) for x in v for d in dd(x)]
        c=C(state(r,x,'count') for x,r in pairs)
        a.append(tab([event,f'[{p.stem}](../../dataset/campaign_briefs/{p.name})',definition,'/'.join(str(c[k]) for k in ('confirmed','pending','unavailable')),sum(r.get('count')==0 for x,r in pairs)]))
    a+=['','## Secondary cohorts','', 'All client metric names, including worked-only vocabulary. Each operator is taken from its own requests. Window values in days. Counts use matching series only. The example report locates the actual numerator and denominator.', '',*header(['Metric','Op','Days','Scored / sample requests','C/P/U deliveries','Example report'])]
    for k,v in sorted(group(q+s,lambda x:x['secondary_metric']).items()):
        pairs=[(x,latest(second(d,x),x)) for x in v for d in dd(x)]
        c=C(state(r,x,'numerator') for x,r in pairs)
        a.append(tab([k,','.join(sorted({x['secondary_operator'] for x in v})),sorted(set(r['window_days'] for x,r in pairs if r)),f"{sum(x in q for x in v)} / {sum(x in s for x in v)}",'/'.join(str(c[k]) for k in ('confirmed','pending','unavailable')),next(r['report_id'] for x,r in pairs if r)]))
    a+=['','### Audited floors','']
    for m,vs in group([x for x in q if x['secondary_operator']=='>='],lambda r:r['secondary_metric']).items():
        v=next(x for x in vs if 'Divide ' in x['question'])
        a.append('- '+m+' ('+v['case_id']+') — '+v['question'].split('Divide ')[1].split('.')[0]+'.')
    a+=['','### Non-target series','',
    'Peer labels below use the same count and percentage arithmetic when comparable. They have no independent client limit or optimization direction. Never transfer a client threshold to a different population.','']
    for key,v in group([r for d in delivery[None] for r in sec[d]],lambda r:r['metric']).items():
        a.append('- '+key+' — '+str(len(v))+' reports, windows '+str(sorted({r['window_days'] for r in v}))+' days, e.g. '+v[0]['report_id']+'.')
    a+=['','Peer outcome events (counts, no separate client objective) — '+', '.join(sorted({r['event'] for d in delivery[None] for r in out[d] if r['stage']=='outcome'}))+'.',
    '', '**UNRESOLVED** · many reviewed populations lack raw membership keys. The exact denominator in the report is authoritative for that series, but independence across overlapping cohorts cannot be recovered from counts alone.']
    md('metric_definitions',a)
if __name__=='__main__':
    dictionary()
    temporal()
    missing()
    metric()
