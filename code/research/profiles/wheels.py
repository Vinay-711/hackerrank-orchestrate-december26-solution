"""Optional metadata refresh only. Uses packaging bundled with existing pip, no installs or wheel downloads."""
import json,subprocess,concurrent.futures
from pathlib import Path
from pip._vendor.packaging.tags import cpython_tags,compatible_tags,mac_platforms
from pip._vendor.packaging.utils import parse_wheel_filename
from pip._vendor.packaging.specifiers import SpecifierSet
versions=['3.9.6','3.11.14','3.12.12','3.13.11','3.14.7','3.15.2']
platforms=list(mac_platforms(version=(27,0),arch='arm64'))
tags={}
for v in versions:
    n=tuple(map(int,v.split('.')[:2]))
    ident='cp%d%d'%n
    tags[v]=set(cpython_tags(n,[ident],platforms))|set(compatible_tags(n,ident,platforms))
def fetch(p):
    url=f'https://pypi.org/pypi/{p}/json'
    j=json.loads(subprocess.check_output(['curl','--max-time','45','--retry','2','-fsSL',url]))
    result=dict(url=url,version=j['info']['version'],requires=j['info']['requires_python'],matches={})
    for v in versions:
        result['matches'][v]=next((a['filename'] for a in j['urls'] if a['filename'].endswith('.whl') and not a['yanked'] and v in SpecifierSet(a['requires_python'] or result['requires'] or '') and tags[v]&parse_wheel_filename(a['filename'])[-1]),None)
    return p,result
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        records=dict(pool.map(fetch,'numpy scipy pillow opencv-python mlx mlx-metal torch torchvision highspy ortools pulp openai anthropic google-genai pydantic-core'.split()))
    Path(__file__).resolve().parents[1].joinpath('wheel_snapshot.json').write_text(json.dumps(records,indent=2)+'\n')
    for p,r in records.items():print(p,r['version'],[v for v,k in r['matches'].items() if k])
