#!/usr/bin/env python3
"""Bounded existing-asset diagnostic, static source inspection, review package."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import struct
import zipfile

from PIL import Image, ImageDraw


def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def script_materials(path):
    text=path.read_text();tree=ast.parse(text);lines=text.splitlines()
    hits=[]
    needles=['materials.new','Principled BSDF','ShaderNode','materials.append','material_slots','export_materials','use_nodes','diffuse_color']
    for i,line in enumerate(lines):
        if any(n in line for n in needles):hits.append(dict(line=i+1,text=line.strip()[:240]))
    calls=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Call):
            func=ast.unparse(node.func)
            if func.endswith('materials.new') or func.endswith('materials.append') or func.endswith('export_scene.gltf'):
                calls.append(dict(line=node.lineno,func=func,keywords={k.arg:ast.unparse(k.value)[:120] for k in node.keywords}))
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),static_only=True,code_executed=False,
        material_or_export_calls=sorted(calls,key=lambda x:x['line']),material_excerpt_lines=hits)


def glb_metadata(path):
    with path.open('rb') as f:
        assert f.read(4)==b'glTF';f.read(8);length,kind=struct.unpack('<II',f.read(8));assert kind==0x4E4F534A
        doc=json.loads(f.read(length).rstrip(b'\0 '))
    primitives=[p for m in doc.get('meshes',[]) for p in m['primitives']]
    return dict(materials=len(doc.get('materials',[])),textures=len(doc.get('textures',[])),images=len(doc.get('images',[])),
        mesh_count=len(doc.get('meshes',[])),primitives=len(primitives),material_bound_primitives=sum('material' in p for p in primitives),
        extensions_used=doc.get('extensionsUsed',[]))


def contact(panels,path,columns=3):
    sheet=Image.new('RGB',(384*columns,340*((len(panels)+columns-1)//columns)),'#edf1f4')
    for i,(imagepath,label) in enumerate(panels):
        im=Image.open(imagepath).convert('RGB');im.thumbnail((360,300))
        x=(i%columns)*384;y=(i//columns)*340;sheet.paste(im,(x+(384-im.width)//2,y+4));ImageDraw.Draw(sheet).text((x+8,y+311),label,fill='#223344')
    sheet.save(path,quality=92)


def main(root,blender,extra=False):
    out=root/'pilot/reviewer_followup';out.mkdir(exist_ok=True)
    cases=json.loads((root/'pilot/case_inputs.json').read_text());audits=json.loads((root/'pilot/audit_results.json').read_text())
    code=[]
    for case in cases:
        if case['source']!='3DCodeData':continue
        full=next(x for x in case['local_assets'] if x['path'].endswith('.py') and not x['path'].endswith('_geo.py'))
        row=dict(case_id=case['candidate_id'],instance=Path(full['path']).stem,script=script_materials(Path(full['local_path'])),glbs=[])
        for x in case['local_assets']:
            if x['path'].endswith('.glb'):row['glbs'].append(dict(path=x['path'],sha256=x['sha256'],**glb_metadata(Path(x['local_path']))))
        panels=[(x['local_path'],'Official / '+Path(x['path']).name) for x in case['local_assets'] if x['path'].endswith('.webp')]
        panels += [(x['renders'][0]['path'],'Imported / '+Path(x['asset']).stem) for x in audits if x['case_id']==case['candidate_id']]
        contact(panels,out/(row['instance']+'_reference_glb.jpg'));code.append(row)
    dump(out/'codedata_material_pairing.json',code)
    surface=out/'hssd_surface';surface.mkdir(exist_ok=True)
    cmd=[str(blender),'--disable-autoexec','-b','-t','4','--python-exit-code','3','--python',str(root/'hssd_surface_diagnostic.py'),'--','--root',str(root),'--out',str(surface)]
    result=None
    if not (surface/'surface_diagnostic.json').exists():
        with (out/'hssd_diagnostic.log').open('w') as log:
            try:result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=600)
            except subprocess.TimeoutExpired:dump(out/'failure.json',dict(error='hssd_diagnostic_timeout'));raise
    if result is not None and result.returncode:
        lines=(out/'hssd_diagnostic.log').read_text(errors='replace').splitlines()
        fingerprint=next((x[:240] for x in reversed(lines) if any(k in x for k in ['Error:','Exception:','AttributeError:','RuntimeError:','ValueError:'])),'no_filtered_fingerprint')
        dump(out/'failure.json',dict(exit_code=result.returncode,fingerprint=fingerprint));raise RuntimeError(fingerprint)
    d=json.loads((surface/'surface_diagnostic.json').read_text())
    contact([(p,label) for label,p in d['renders'].items()],out/'hssd_intervention_contact.jpg')
    if extra:
        dest=out/'extra';dest.mkdir(exist_ok=True)
        cmd=[str(blender),'--disable-autoexec','-b','-t','4','--python-exit-code','3','--python',str(root/'reviewer_followup_extra.py'),'--','--root',str(root),'--out',str(dest)]
        with (out/'extra_diagnostic.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=600,check=True)
        e=json.loads((dest/'extra_diagnostic.json').read_text())
        contact([(d['renders']['baseline'],'baseline')]+[(v['path'],k) for k,v in e['arms'].items()]+[(d['renders']['weld_dedupe_only'],'weld_dedupe_only')],out/'hssd_ablation_contact.jpg')
        for turn in e['turntables']:
            contact([(v['path'],'azimuth '+str(v['degree'])) for v in turn['views']],out/(turn['instance']+'_turntable.jpg'),columns=2)
        import numpy as np
        metrics={}
        comparisons=dict(d['renders']);comparisons.update({k:v['path'] for k,v in e['arms'].items()})
        for label,path in comparisons.items():
            im=np.asarray(Image.open(path).convert('RGB'),dtype=float)/255
            metrics[label]={}
            for door,box in [('left',[.15,.08,.46,.58]),('right',[.54,.1,.75,.55])]:
                x0,y0,x1,y1=[round(v*384) for v in box];crop=im[y0:y1,x0:x1]
                metrics[label][door]=dict(black_fraction=float((crop.mean(axis=2)<.08).mean()),mean_rgb=float(crop.mean()),box_normalized_top_left=box)
        dump(out/'door_roi_metrics.json',metrics)
    files=[p for p in out.rglob('*') if p.suffix in ['.json','.jpg','.png']]
    files += [root/'pilot/diagnostics/hssd_material_contact.jpg',root/'pilot/diagnostics/rug_pair_contact.jpg']
    bundle=root/'reviewer_followup_evidence.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(root))
    receipt=dict(complete=True,files=len(files),bytes=bundle.stat().st_size,sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),bundle=str(bundle),
        downloaded_new_source_assets=False,source_files_modified=False,completed_code_instances=len(code),extra_ablation_complete=extra)
    dump(root/'reviewer_followup_receipt.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--blender',type=Path,required=True);p.add_argument('--extra',action='store_true')
    a=p.parse_args();main(a.root,a.blender,a.extra)
