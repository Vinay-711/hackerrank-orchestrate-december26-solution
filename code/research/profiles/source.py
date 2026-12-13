"""Research only. Immutable SQLite sources. Never opens sample_output."""
import csv,json,re,sqlite3,hashlib,itertools
from collections import Counter as C, defaultdict
from decimal import Decimal as D
from pathlib import Path
R=Path(__file__).resolve().parents[1]
DATA=R.parents[1]/'dataset'
def read(name):
    with (DATA/name).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
def dump(name,x):
    (R/name).write_text(json.dumps(x,indent=2,default=str,ensure_ascii=False,allow_nan=False)+'\n')
def md(name,parts):
    (R/(name+'.md')).write_text('\n'.join(parts)+'\n')
def group(xs,key):
    out=defaultdict(list)
    for x in xs: out[key(x)].append(x)
    return out
def index(xs,k):return {r[k]:r for r in xs}
def dec(x):return D(str(x))
def fmt(n):return '—' if n is None else format(round(dec(n),5),'f').rstrip('0').rstrip('.') if '.' in format(round(dec(n),5),'f') else str(n)
q=read('marketing_requests.csv')
s=read('sample_marketing_requests.csv')
req=index(q+s,'case_id')
scored=set(index(q,'case_id'))
brief={re.search(r'campaign_\d+',p.read_text())[0]:p for p in (DATA/'campaign_briefs').glob('*.md')}
db=sqlite3.connect(':memory:',uri=True)
db.row_factory=sqlite3.Row
tables={}
for p in sorted(DATA.glob('*.sqlite')):
    db.execute('attach ? as '+p.stem+'_db',(p.as_uri()+'?mode=ro&immutable=1',))
    tables[p.stem]=[dict(r) for r in db.execute('select * from '+p.stem)]
db.execute('pragma query_only=ON')
ad=index(tables['ads'],'ad_id')
scope=index(tables['case_scopes'],'scope_id')
ds=index(tables['delivery_report'],'delivery_id')
def cid(d):return scope[ds[d]['scope_id']]['case_id']
delivery=group(ds,cid)
scopes=group(scope.values(),lambda r:r['case_id'])
def bydid(t):return group(tables[t],lambda r:r['delivery_id'])
out=bydid('outcome_reports')
sec=bydid('secondary_reports')
seg=bydid('video_segment_metrics')
ab=bydid('ab_tests')
limits=group(tables['ad_limits'],lambda r:(r['scope_id'],r['ad_id']))
def limit(d):return limits[ds[d]['scope_id'],ds[d]['ad_id']]
def seen(rows,x,active=False):
    return sorted([r for r in rows if r['reported_on']<=x['as_of'] and (not active or r['effective_on']<=x['as_of'])],key=lambda r:(r.get('effective_on',''),r['reported_on']))
def latest(rows,x,active=False):
    return (seen(rows,x,active) or [{}])[-1]
def outcomes(d,x):
    return [r for r in seen(out[d],x) if r['stage']=='outcome' and r['event']==x['success_event']]
def second(d,x):
    return [r for r in seen(sec[d],x) if r['metric']==x['secondary_metric']]
def state(r,x,k):
    if not r:return 'unavailable'
    if (r.get('settles_on') or '')>x['as_of']:return 'pending'
    if r[k] is None or (k=='numerator' and not r['denominator']):return 'unavailable'
    return 'confirmed'
def dd(x):return delivery[x['case_id']]
def snippets(x):
    return ' '.join(dict.fromkeys(latest(limit(d),x,True).get('reason','') for d in dd(x)))
def pct(n,b):return dec(n)*100/dec(b) if b and n!=None else None
def test(v,x):
    if v is None:return None
    return v<=D(x['secondary_limit_pct']) if x['secondary_operator']=='<=' else v>=D(x['secondary_limit_pct'])
def tab(a):return '| '+' | '.join(str(v).replace('|','/').replace('\n',' ') for v in a)+' |'
def header(a):return [tab(a),tab(['---']*len(a))]
