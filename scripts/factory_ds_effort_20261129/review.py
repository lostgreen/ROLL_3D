"""Export compact, paired review material without request payloads or private server configuration."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
import zipfile
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(sys.argv[1])
OUT = ROOT / 'review'
OUT.mkdir(exist_ok=True)
protocol = json.loads((ROOT/'protocol.json').read_text())


def percentile(values, q):
    if not values:
        return None
    if len(values)==1:
        return values[0]
    return round(statistics.quantiles(values,n=100,method='inclusive')[q-1],1)


def summary(status):
    records = status['records']
    lens = [r['reasoning_tokens'] for r in records if isinstance(r['reasoning_tokens'],int)]
    known = len(lens)==len(records) and bool(records)
    return dict(case=status['case'], effort=status['effort'], requested_decisions=len(records),
                executed_decisions=sum(bool(r.get('tool')) for r in records), termination=status['termination'],
                finish=status['termination']=='finish', cot_coverage=[len(lens),len(records)],
                total_reasoning_tokens=sum(lens) if known else None, median_reasoning_tokens=statistics.median(lens) if lens else None,
                p95_reasoning_tokens=percentile(lens,95), max_reasoning_tokens=max(lens,default=None),
                total_output_tokens=sum(r['output_tokens'] for r in records) if records and all(
                    isinstance(r['output_tokens'],int) for r in records) else None,
                generation_seconds=round(sum(r['seconds'] for r in records),1),
                wall_seconds=round(status['ended_at']-status['started_at']+status.get('prefix_runtime_seconds',0),1),
                first_geometry=next((r['step'] for r in records if r.get('objects',0)>0),None),
                tools=dict(Counter(r.get('tool') for r in records if r.get('tool'))),
                reported_errors=sum(r.get('error') is not None for r in records),
                truncated=sum(r['finish_reason']=='length' for r in records),
                final_image_step=status.get('final_image_step'), final_image_label=status.get('final_image_label'),
                model=sorted({r['response_model'] for r in records if r.get('response_model')}),
                steps=records)


metrics=[]
rows=[]
for t in protocol['tasks']:
    case=t['id']
    ref=next((ROOT/'inputs'/case).glob('reference_0.*'))
    panels=[('Reference', ref)]
    flip=hashlib.sha256(('factory-effort-blind-v1/'+case).encode()).digest()[0]%2
    arms=['low','high'][::(-1 if flip else 1)]
    for label,arm in zip(('A','B'),arms):
        run=ROOT/'runs_v2'/case/arm
        st=run/'status.json'
        if st.exists():
            status=json.loads(st.read_text())
            if status.get('phase')=='terminal':
                metrics.append(dict(summary(status), blind_label=label))
        panels.append((label,run/'final.png'))
    card=Image.new('RGB',(1080,288),'white')
    draw=ImageDraw.Draw(card)
    for i,(label,path) in enumerate(panels):
        draw.text((360*i+8,5),case+'  |  '+label,fill='black')
        if path.exists():
            with Image.open(path) as img:
                thumb=ImageOps.contain(img.convert('RGB'),(350,255))
                card.paste(thumb,(360*i+(360-thumb.width)//2,24+(255-thumb.height)//2))
        else:
            draw.text((360*i+75,120),'No final render available',fill='black')
    rows.append(card)
    card.save(OUT/(case+'.jpg'),quality=92)
sheet=Image.new('RGB',(1080,len(rows)*288),'white')
for index,row in enumerate(rows):
    sheet.paste(row,(0,288*index))
sheet.save(OUT/'blind_comparison.jpg',quality=91)
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
with zipfile.ZipFile(ROOT/'factory5_review.zip','w',zipfile.ZIP_DEFLATED) as archive:
    archive.write(ROOT/'preflight_v2.json','preflight.json')
    for p in sorted(OUT.glob('*')):
        if p.is_file():archive.write(p,'review/'+p.name)
    for t in protocol['tasks']:
        case=t['id']
        for p in sorted((ROOT/'inputs'/case).glob('*')):
            if p.is_file():archive.write(p,'cases/'+case+'/'+p.name)
        for arm in ['low','high']:
            path=ROOT/'runs_v2'/case/arm/'final.png'
            if path.exists():archive.write(path,'cases/'+case+'/'+arm+'.png')
print(json.dumps({'terminal_episodes':len(metrics),'complete_pairs':len({m['case'] for m in metrics
     if sum(x['case']==m['case'] for x in metrics)==2})}))
