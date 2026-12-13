"""Cross-file invariants, sample formulations and independent sample feasibility checks."""
from source import *
def load(name):return json.loads((R/(name+'.json')).read_text())
def norm(plan):return {k:dec(v) for k,v in plan.items()}
def main():
    records=load('sample_reconstruction')
    assert len(records)==37 and set(index(records,'case_id'))==set(index(s,'case_id'))
    different=[]
    differences=[]
    for r in records:
        p=norm(r['independent_plan'])
        assert p==norm(r['worked_plan']) and not r['checks']
        assert r['classification']=='FULLY RECONSTRUCTED'
        if norm(r['raw_volume_plan'])!=p:different.append(r['case_id'])
        differences+=r['numeric_deltas']
        req0=r['request']
        budget=dec(req0['budget_usd'])
        assert budget==sum(p.values())+dec(r['residual'])
        for vertex in r['maximal_vertices']:
            v=norm(vertex['amounts'])
            assert sum(v.values())<=budget
            rooms=C()
            for d,amt in v.items():
                t=ds[d]
                sc=scope[t['scope_id']]
                assert sc['eligible'] and cid(d)==r['case_id'] and t['delivery_date']<=req0['as_of']
                b=max((j for j in sec[d] if j['metric']==req0['secondary_metric'] and j['reported_on']<=req0['as_of']),key=lambda j:j['reported_on'])
                assert b['numerator']!=None and not b['settles_on'] and b['denominator']>0
                delta=100*b['numerator']-b['denominator']*dec(req0['secondary_limit_pct'])
                assert delta<=0 if req0['secondary_operator']=='<=' else delta>=0
                rooms[t['scope_id']]+=amt
                assert 0<amt and rooms[t['scope_id']]<=dec(sc['max_spend_usd'])
                for l in limit(d):
                    if max(l['effective_on'],l['reported_on'])<=req0['as_of']:assert amt<=dec(l['max_spend_usd'])
        assert all(round(dec(v['computed']),2)==dec(v['worked']) for v in r['numeric_deltas'])
        assert all(d['scope']['eligible']==0 for k,d in r['records'].items() if k in r['metrics_omitted'])
    print('sample vertices',sum(len(r['maximal_vertices']) for r in records),'raw-volume disagreements',different)
    print('rounding',len(differences),max(abs(dec(r['worked_minus_computed'])) for r in differences))
    inventory=load('request_inventory')
    assert len(inventory)==500 and set(index(inventory,'case_id'))==scored
    assert all(not (set(x)&{'allocations_json','plan','winner','prediction','answer'}) for x in inventory)
    print('tags',len(load('family_overlap')),'no worked tag',sum(m[k][0]>0 and m[k][1]==0 for k,m in load('family_overlap').items()))
    assert len(load('comparison_ledger'))==98
    assert sorted(r['delivery']['delivery_id'] for z in load('comparison_ledger') for r in z['source_records'])==sorted(a['delivery_id'] for a in tables['ab_tests'])
    for z in load('comparison_ledger'):
        for r in z['source_records']:
            assert max(r[k]['reported_on'] for k in ('secondary','outcome','design'))<=z['cutoff']
    assert C((a['category'],a['source']) for a in load('date_audit') if a['category'] in ('hidden','future effective'))=={('hidden','ad_limits'):116,('future effective','ad_limits'):68,('hidden','outcome_reports'):54,('hidden','secondary_reports'):11}
    m=load('media_inventory')
    assert len(m['paths'])==88 and len(m['ads'])==221 and all(v['ad_positions'] for v in m['paths'].values())
    assert all(hashlib.sha256((DATA/p).read_bytes()).hexdigest()==v['sha256'] for p,v in m['paths'].items())
    for f in R.glob('*.md'):
        body=f.read_text()
        for link in re.findall(r'\]\(([^)]+)\)',body):
            if not link.startswith(('https:','#')):assert (R/link.split('#')[0]).exists(),(f.name,link)
        last=None
        for line in body.splitlines():
            if line.startswith('|'):
                if last is not None: assert line.count('|')==last,(f.name,line[:60])
                last=line.count('|')
            else:last=None
    print('research invariants passed')
if __name__=='__main__':main()
