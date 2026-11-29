"""Bounded review intake; never print raw history or full teacher reasoning."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'artifacts/raw_cot_short_full_20261124'
REVIEW=BASE/'review60'

def load(sid):
    n=sid.replace(':','_');p=json.load(gzip.open(REVIEW/'packages'/n/'step_context_pack.json.gz','rt'))
    f=REVIEW/'selected_outputs'/n/'rewrite_output.json'
    return p,json.loads(f.read_text()) if f.exists() else None

def state(p):return json.loads(p['student_messages'][-1]['content'].split(': ',1)[1])['public_scene_state']

def inspect(sid,args):
    p,o=load(sid);s=state(p);fn=p['current_action'][0]['function'];code=fn['arguments'].get('code','')
    out=dict(id=sid,route=p['route_type'])
    if args.mode=='cot':
        out.update(cot=o.get('short_cot') if o else None,flag=o['audit_sidecar'].get('flag_reason') if o else 'contract-exhausted',
            tool=fn['name'],code_lines=len(code.splitlines()),args={k:v for k,v in fn['arguments'].items() if k!='code'},
            images=[dict(id=x['image_id'],label=x.get('label'),step=x.get('generated_step'),camera=x.get('camera_id')) for x in p['images']])
    elif args.mode=='code':
        matches=[dict(line=i,text=line) for i,line in enumerate(code.splitlines(),1) if re.search(args.pattern,line,re.I)]
        out.update(total_matches=len(matches),lines=matches[:args.limit])
    elif args.mode=='state':
        objects=s.get('objects',[]);matches=[x for x in objects if re.search(args.pattern,x.get('name',''),re.I)]
        out.update(state_keys=list(s),object_count=len(objects),objects=matches[:args.limit])
    elif args.mode=='history':
        hits=[]
        for i,m in enumerate(p['student_messages']):
            content=m.get('content');text=content if isinstance(content,str) else json.dumps(content,ensure_ascii=False)
            if args.pattern:
                for match in re.finditer(args.pattern,text,re.I):
                    hits.append(dict(msg=i,role=m['role'],excerpt=text[max(0,match.start()-100):min(len(text),match.end()+230)]))
            elif m['role'] in ['assistant','tool']:
                hits.append(dict(msg=i,role=m['role'],tool_calls=m.get('tool_calls'),content_excerpt=text[:350]))
        out.update(total_matches=len(hits),history=hits[-args.limit:])
    elif args.mode=='sidecar':out.update(sidecar=o['audit_sidecar'] if o else None)
    return out

def sheet(ids,dest):
    from PIL import Image,ImageDraw,ImageFont,ImageOps
    font=ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',14)
    w=320;h=250;gutter=8;cols=5;canvas=Image.new('RGB',(cols*(w+gutter)+gutter,len(ids)*(h+gutter)+gutter),'#ededed');draw=ImageDraw.Draw(canvas)
    for row,sid in enumerate(ids):
        p,_=load(sid)
        for col,x in enumerate(p['images']):
            files=list((REVIEW/'agent_review/images').glob(x['sha256']+'.*'));assert len(files)==1
            with Image.open(files[0]) as im:
                pic=ImageOps.contain(im.convert('RGB'),(w,h-45))
            left=gutter+col*(w+gutter);top=gutter+row*(h+gutter)
            draw.text((left,top),sid+' '+x['image_id'],font=font,fill='black')
            draw.text((left,top+18),str(x.get('label'))[:35],font=font,fill='black')
            canvas.paste(pic,(left+(w-pic.width)//2,top+42))
    Path(dest).parent.mkdir(parents=True,exist_ok=True);canvas.save(dest)
    print(json.dumps(dict(sheet=str(Path(dest).resolve()),rows=len(ids),size=canvas.size)))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--ids',required=True);parser.add_argument('--mode',default='cot',choices=['cot','code','state','history','sidecar']);parser.add_argument('--pattern',default='');parser.add_argument('--limit',type=int,default=8);parser.add_argument('--sheet');args=parser.parse_args();ids=args.ids.split(',')
    if args.sheet:sheet(ids,args.sheet)
    else:
        result=[inspect(sid,args) for sid in ids];text=json.dumps(result,ensure_ascii=False)
        assert len(text)<=11000, 'Intake too large; narrow IDs/pattern/limit'
        print(text)
