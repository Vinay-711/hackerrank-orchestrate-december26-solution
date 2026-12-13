"""Additional arithmetic for requested sample diagnostics, using only the independent record set."""
from source import D,dec,pct,test,re
def diagnostics(x,rows,plan,residual):
    text=x['question'].lower()
    threshold=D(x['secondary_limit_pct'])
    details={}
    for d,r in rows.items():
        if not r['scope']['eligible']:continue
        b=r['secondary']
        n=r['outcome']['count']
        a=b['numerator']
        base=b['denominator']
        spend=dec(r['delivery']['spend_usd'])
        rate=r['secondary_pct']
        same_scope=sum(v for k,v in plan.items() if rows[k]['scope']['scope_id']==r['scope']['scope_id'])
        t={'yield_per_dollar':D(n)/spend,'observed_cost_per_result':spend/n,
           'scope_headroom_after_plan':dec(r['scope']['max_spend_usd'])-same_scope}
        if x['objective']=='net_value':
            t.update(net_per_dollar=r['primary']/spend,net_after_one_reversal=r['primary']-D(x['outcome_value_usd']))
        if 'per $100' in text:t['claims_per_100_usd']=pct(n,spend)
        if 'order starts' in text:t['delivered_per_100_starts']=pct(n,r['funnel'][0]['count'])
        if rate is not None:
            t['guardrail_slack_pp']=threshold-rate if x['secondary_operator']=='<=' else rate-threshold
            if 'late orders' in text:t['allowed_late']=int(threshold*base/100)
            if 'attendance rates' in text:t['attendance_pct']=100-rate
            if any(word in text for word in ('one additional','second substitution','one of the currently')):
                revised=pct(a+(1 if x['secondary_operator']=='<=' else -1),base)
                t.update(stress_pct=revised,stress_pass=test(revised,x))
        else:
            t['expected_by_decision']=bool(b.get('settles_on') and b['settles_on']<=x['decision_deadline'])
            t['pass_unproven']=True
        if r['segments']:t['clicks_per_100_at_start']={u['segment_report_id']:pct(u['cta_clicks'],u['playbacks_at_start']) for u in r['segments']}
        details[d]=t
    result={'local':details}
    if any(t in text for t in ['combined historical','one cost-per-download']):
        n=sum(rows[d]['outcome']['count'] for d in plan)
        spend=sum(dec(rows[d]['delivery']['spend_usd']) for d in plan)
        result['booked_history']=dict(spend=spend,outcomes=n,cost=spend/n,secondary_pct=pct(sum(rows[d]['secondary']['numerator'] for d in plan),sum(rows[d]['secondary']['denominator'] for d in plan)))
    if 'single-cup' in text:
        counts=[rows[d]['outcome']['count'] for d in sorted(rows)]
        result['whole_image_contrast']=dict(difference=counts[0]-counts[1],lift_pct=pct(counts[0]-counts[1],counts[1]))
    price=re.search(r'\$(\d+)(?: of media for each arm|-per-arm)',text)
    if price:
        total=2*D(price[1])
        result['test']=dict(cost=total,available=residual,margin=residual-total,per_arm=residual/2,fits=residual>=total)
    return result
