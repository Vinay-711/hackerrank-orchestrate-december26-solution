"""Hash linked media and locate source intervals. Uses local FFprobe only."""
from taxonomy import *
import subprocess
def main():
    assets={}
    for p in sorted(DATA.glob('media/**/*')):
        if not p.is_file():continue
        name=str(p.relative_to(DATA))
        meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,width,height,codec_type:format=duration','-of','json',str(p)]))
        assets[name]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,metadata=meta,ad_positions=[(k,n+1) for k,v in ad.items() for n,path in enumerate(v['media_path'].splitlines()) if path==name])
    rows=[classify(x) for x in q+s]
    details=[]
    for z in rows:
        x=req[z['case_id']]
        refs=[]
        for d in dd(x):
            a=ds[d]['ad_id']
            sc=scope[ds[d]['scope_id']]
            refs.append(dict(delivery=d,ad=a,scope=sc['scope_id'],language=sc['language'],channel=sc['channel'],eligible=sc['eligible'],visible_intervals=seen(seg[d],x),applicable_term=latest(limit(d),x,True)))
        details.append(dict(case_id=z['case_id'],triage=z['visual_triage'],creative_checks=z['creative_requirements'],peer_ads=z['peer_ads'],candidates=z['candidate_assets'],deliveries=refs))
    dump('media_inventory.json',dict(paths=assets,ads=ad,request_joins=details,peer_deliveries=[dict(delivery=ds[d],scope=scope[ds[d]['scope_id']]) for d in delivery[None]]))
    def counts(paths):
        paths=set(paths)
        return [len(paths)]+[len({assets[p]['sha256'] for p in paths if p.endswith(ext)}) for ext in ('jpg','mp4')]
    a=['# Creative evidence and cache boundaries','',
    '**EMPIRICALLY OBSERVED** · [Hash inventory](media_inventory.json), [request joins](request_inventory.json), [FFprobe profile](profiles/media.py). 221 variants (207 campaign, 14 peer). Eight empty paths, 207 single assets, six ordered galleries (three of eight, three of three). 60 JPG and 28 MP4 files. The 594 segment rows are delivery-specific. Text, CTA and audience language remain separate even where visual bytes are identical.','',
    '**DOCUMENTED** · [Problem statement](../../problem_statement.md#how-to-use-creatives-and-peer-ads) requires original video timestamps, window bounds when material, exact copy or image detail, and comparable peer evidence. [JSON guide](../../dataset/output_json.md) requires evidence citations.','',
    '## Workload','',*header(['Scope','Cases','Paths','Image hashes','Video hashes'])]
    a.append(tab(['Full catalog','—',*counts(assets)]))
    for t in ('priority','verify if material','text and records first','all candidates'):
        zz=[z for z in rows if z['case_id'] in scored and (z['visual_triage']==t or t=='all candidates')]
        a.append(tab([t,len(zz),*counts(p for z in zz for p in z['candidate_assets'])]))
    a+=['','**PROPOSED** · priority includes served visual trials, signed visual approvals, storefront conflicts, a new image brief, footage or crop-specific design. Text-only clearance and catalog-language contrasts can start from copy and attachment metadata. Conditional review includes placement cues, peer inspiration, storyboard changes and gallery checks. Text and records first means no specific visual task detected, not a prohibition on further inspection. Candidate sets include alternatives. Counts estimate cold-cache distinct originals, not mandatory model calls or a proven minimum.','',
    'Cache decoded originals by SHA-256. Key observations by hash, actual crop, gallery position and millisecond interval. Rejoin the correct delivery, cutoff, channel, copy, language, CTA, offer and clearance every time. Never cache a recommendation across cases. A page of screenshots cannot establish a silent requirement or an audio claim. For sound-off approval check visual legibility with audio disabled. Verify spoken content separately if it becomes material.','',
    '### Duplicate paths','']
    for h,paths in group(assets,lambda k:assets[k]['sha256']).items():
        if len(paths)>1:a.append('- '+h[:12]+' — '+', '.join(paths))
    a+=['','## Local observations','',
    '**EMPIRICALLY OBSERVED** · FFmpeg inspection of ad_13 at one frame/s (fps=1, scale width 140, tile 5×2) showed “Coffee break?”, a phone and “Order ahead in the app” near 3.5 s, a time selector in the 4–7.8 s interval and “Download the app and join” near the end. Sampling cannot locate exact transitions. Deliveries 03 and 520 have different engagement counts for the same creative. Segment rates do not imply causal lift.',
    '', 'At 350 px preview height ad_102 shows one oolong cup and ad_101 two matcha cups. ad_91 shows a red and white/gold outfit. The 35% incentive is in its catalog copy. At 400 px height ad_71 has address text near the lower edge under “NOW CLOSER TO YOU.” The printed location includes Waluj Mahanagar. Check the bottom text against the authorized top 76% or full render in each placement. ad_212 shows a tilted dresser and open drawers, ad_213 shows the headline “Anchoring furniture keeps homes safer” above a woman holding a drill. These are asset observations only.',
    '', '**UNRESOLVED** · no full video semantics, audio transcription or exhaustive visual adjudication was performed. Gallery order comes from newline order in media_path. Identify which cards are authorized before choosing a detail. A requested larger product crop is a proposed edit, distinct from explicit clearance.','',
    '## Observed playback windows','',
    'Exact half-open notation in ms is a processing convention. Each source interval is retained. For placement trials use the recorded served window. For general segment evidence these are measured intervals, not proof of an exclusive cut. Inspect the linked original at actual time, especially opening, demo, offer and CTA boundaries.','',*header(['Request','Delivery','Ad','Hash','Start–end ranges (ms)'])]
    unique=set()
    for z in details:
        for r in z['deliveries']:
            v=r['visible_intervals']
            if not v or z['triage']=='text and records first' or not r['eligible']:continue
            p=ad[r['ad']]['media_path']
            h=assets[p]['sha256']
            ranges=sorted((u['segment_start_ms'],u['segment_end_ms']) for u in v)
            a.append(tab([z['case_id'],r['delivery'],r['ad'],h[:12],', '.join(f'{l}–{u}' for l,u in ranges)]))
            if z['case_id'] in scored and 'served window' in z['creative_checks']:unique.add((h,min(ranges)[0],max(ranges)[1]))
    a+=['',f'**EMPIRICALLY OBSERVED** · {len(unique)} distinct hash × start × end combinations across the scored served-window trials. Reuse frame observations but recompute engagement per delivery.','',
    '## Scored inspection queue','', 'Use request text and active reason together. Signs, legibility, button, language and delivery-specific restrictions are not interchangeable. Exact disclosures below are release terms. Full source in the linked ledger.', '',*header(['Case','Triage','Checks','Current terms or task excerpt'])]
    for z in rows:
        if z['case_id'] not in scored or (z['visual_triage']=='text and records first' and 'creative approval' not in z['decision_families']):continue
        x=req[z['case_id']]
        terms=snippets(x).strip()
        if len(terms)<75:terms=x['question'].split('Count ')[0]
        a.append(tab([z['case_id'],z['visual_triage'],', '.join(z['creative_requirements']),terms]))
    md('creative_evidence_map',a)
if __name__=='__main__':main()
