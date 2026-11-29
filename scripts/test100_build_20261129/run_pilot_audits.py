#!/usr/bin/env python3
"""Bounded CPU Blender audit queue, with per-file evidence and compact status."""
import argparse
from collections import Counter
import json
import io
import mmap
import os
from pathlib import Path
import signal
import subprocess
import struct
import time

from PIL import Image, ImageDraw, ImageOps


def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def texture_payloads(path):
    checked=[]
    with path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        assert data[:4]==b'glTF';length,kind=struct.unpack_from('<II',data,12);assert kind==0x4E4F534A
        doc=json.loads(data[20:20+length].rstrip(b'\0 '));offset=20+length
        bin_length,bin_kind=struct.unpack_from('<II',data,offset);assert bin_kind==0x004E4942;bin_start=offset+8
        wanted={t['source'] for t in doc.get('textures',[]) if 'source' in t}
        for t in doc.get('textures',[]):
            for ext in t.get('extensions',{}).values():
                if isinstance(ext,dict) and 'source' in ext:wanted.add(ext['source'])
        for i,image in enumerate(doc.get('images',[])):
            if i not in wanted:continue
            row=dict(index=i,mime=image.get('mimeType'),status='unknown')
            payload=None
            if 'bufferView' in image:
                view=doc['bufferViews'][image['bufferView']];start=bin_start+view.get('byteOffset',0);payload=data[start:start+view['byteLength']]
                row['embedded']=True
            elif 'uri' in image:
                uri=image['uri'];p=path.parent/uri
                if uri.startswith('data:'):
                    import base64
                    payload=base64.b64decode(uri.split(',',1)[1]);row['embedded']=True
                elif p.is_file():payload=p.read_bytes();row['embedded']=False
                else:row['status']='external_missing'
            if payload is not None:
                try:
                    with Image.open(io.BytesIO(payload)) as img:row['size']=list(img.size);img.verify()
                    row['status']='verified_image_payload'
                except Exception as e:
                    row['status']='unsupported_codec' if image.get('mimeType') in ['image/ktx2','image/vnd-ms.dds'] else 'invalid_image_payload'
                    row['error']=type(e).__name__
            checked.append(row)
    return dict(referenced_images=len(checked),statuses=dict(Counter(x['status'] for x in checked)),images=checked,
        missing_or_invalid=sum(x['status'] in ['external_missing','invalid_image_payload'] for x in checked),
        method='GLB referenced image buffer extraction + Pillow.verify; unsupported codecs retained as unknown')


def main(root,blender):
    pilot=root/'pilot';deadline=time.monotonic()+900
    while not (pilot/'case_inputs.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('bounded_wait_for_pilot_download')
        pid=int((root/'pilot_download.pid').read_text());stat=Path(f'/proc/{pid}/stat')
        if not stat.exists() or stat.read_text().split()[2]=='Z':raise RuntimeError('pilot_download_exited_without_case_inputs')
        dump(pilot/'audit_status.json',dict(complete=False,state='waiting_for_verified_pilot_download'))
        time.sleep(5)
    cases=json.loads((pilot/'case_inputs.json').read_text());results=[]
    for case in cases:
        casepath=pilot/(case['candidate_id']+'.json');dump(casepath,case)
        glbs=[x for x in case['local_assets'] if x['path'].endswith('.glb')]
        for asset in glbs:
            folder=pilot/'audits'/case['candidate_id']/Path(asset['path']).stem;folder.mkdir(parents=True,exist_ok=True)
            receipt=folder/'audit.json'
            if receipt.exists() and json.loads(receipt.read_text()).get('audit_version')!='pilot_v2_bbox_framing_and_packed_texture_presence':
                receipt.rename(folder/'audit.initial_diagnostic.json')
            dump(pilot/'audit_status.json',dict(complete=False,current_case=case['candidate_id'],current_asset=asset['path'],completed_assets=len(results)))
            if not receipt.exists():
                cmd=[str(blender),'--disable-autoexec','-b','-t','4','--python-exit-code','3','--python',str(root/'blender_pilot_audit.py'),'--',
                    '--case',str(casepath),'--asset',asset['local_path'],'--out',str(folder)]
                with (folder/'blender.log').open('w') as log:
                    proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try:code=proc.wait(timeout=600)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                        code=124
                if not receipt.exists():
                    lines=(folder/'blender.log').read_text(errors='replace').splitlines()
                    error=next((x[:220] for x in reversed(lines) if any(k in x for k in ['Error:','Exception:','RuntimeError:','ValueError:','AssertionError:'])),'timeout' if code==124 else 'missing_audit_receipt')
                    dump(folder/'failure.json',dict(case_id=case['candidate_id'],asset=asset['path'],exit_code=code,error=error))
                    results.append(dict(case_id=case['candidate_id'],source=case['source'],asset=asset['path'],status='failed',error=error));continue
            d=json.loads(receipt.read_text());d['texture_payload_audit']=texture_payloads(Path(asset['local_path']))
            d['missing_images']=d['texture_payload_audit']['missing_or_invalid'];dump(receipt,d)
            row=dict(case_id=case['candidate_id'],source=case['source'],asset=asset['path'],status='audited',
                audit_path=str(receipt),faces=d['faces'],components=d['raw_connected_components'],materials=d['material_count'],missing_images=d['missing_images'],
                render_pass=d['pilot_render_pass'],renders=d['renders'],duration_s=d['duration_s'])
            row['texture_payload_statuses']=d['texture_payload_audit']['statuses']
            for k in ['eye_level_camera_count','mesh_bbox_centers_in_region']:row[k]=d.get(k)
            if case['source']=='3DCodeData':row.update(selected_seed_geo_loc=case['selected_seed_geo_loc'],selected_seed_loc_grade=case['selected_seed_loc_grade'],family_proxy_grade=case['proxy_difficulty'])
            if case['source']=='Objaverse-XL':row.update(category=case['category'],category_label=case['category_label'])
            results.append(row);dump(pilot/'audit_results.json',results)
    # These are empirical ranks within this tiny pilot, not frozen benchmark labels.
    objects=[x for x in results if x['source']=='Objaverse-XL' and x['status']=='audited']
    for i,x in enumerate(sorted(objects,key=lambda x:(x['faces'],x['components'] or 0))):x['pilot_mesh_complexity_rank']=i+1
    dump(pilot/'audit_results.json',results)
    # Review sheet: one first view per audited GLB, plus a second HSSD view if present.
    cards=[]
    for x in results:
        for r in x.get('renders',[]):
            image=Image.open(r['path']).convert('RGB');image.thumbnail((360,300))
            card=Image.new('RGB',(384,360),'#edf1f4');card.paste(image,((384-image.width)//2,6));draw=ImageDraw.Draw(card)
            draw.text((10,310),x['source']+' / '+Path(x['asset']).stem[:35],fill='#203040')
            draw.text((10,328),f"faces={x['faces']:,}  comps={x['components']}  render={x['render_pass']}",fill='#203040');cards.append(card)
    if cards:
        columns=3;sheet=Image.new('RGB',(384*columns,360*((len(cards)+columns-1)//columns)),'white')
        for i,card in enumerate(cards):sheet.paste(card,((i%columns)*384,(i//columns)*360))
        sheet.save(pilot/'pilot_contact_sheet.jpg',quality=90)
    summary=dict(complete=True,cases=len(cases),asset_variants=len(results),status_counts=dict(Counter(x['status'] for x in results)),
        render_pass=sum(x.get('render_pass',False) for x in results),missing_texture_assets=sum(x.get('missing_images',0)>0 for x in results),
        source_counts=dict(Counter(x['source'] for x in results)),results=[{k:v for k,v in x.items() if k!='renders'} for x in results],
        final_test_frozen=False,full_candidate_download_started=False,cpu_only=True)
    dump(pilot/'audit_summary.json',summary);dump(pilot/'audit_status.json',dict(complete=True,completed_assets=len(results)))
    print(json.dumps({k:v for k,v in summary.items() if k!='results'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--blender',type=Path,required=True)
    a=p.parse_args();main(a.root,a.blender)
