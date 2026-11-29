"""Reviewed v3 metadata edits, original-processor check, paired report bundle."""
import copy
import html
import json
import os
from pathlib import Path
import shutil
import tarfile

import run_v3
run_v3.configure()
from common import OUT, BASE_OUT, MODEL, dump, read, sha, digest
from validate import validate

REPAIRED={'scene_021:001','scene_023:003','scene_064:012','scene_021:022'}
FACTUAL_ERRORS=REPAIRED-{'scene_021:022'}

NOTES={
 'scene_074:001':'Reference-1 window/tall-opening to -Y/-X assignments and reference-0 plain +Y/+X corner checked against initial camera bases and candidate projections. Culling is intended, not verified.',
 'scene_064:001':'Reference-0 opening assignment and camera basis checked. Interior 4.6x5.0 is nominal; door intended right bound 2.2 differs from actual segment edge 2.16, not a certified clear opening.',
 'scene_021:001':'Direction mapping checked. Revision faithfully discloses unclipped E/S sentinel-hole quads. Original action remains defective; its eligibility for future training needs separate source-data review.',
 'scene_023:003':'West door mapping checked. Revision separates furnished reference content from empty S0; tab assignment is a modeling choice supported by the candidate projection.',
 'scene_023:014':'Both explicit previous public-camera render results and restored-wall state checked. 5.44x4.64 denotes the floor outer footprint, not GT interior dimensions.',
 'scene_064:012':'Revision removes unsupported universal impossibility and only states retained PublicCamera0 occlusion and current limits.',
 'scene_021:024':'PublicCamera1 identity and actual prior world parameters checked; no full-energy claim. Inspection is generic wording here, not the literal tool view preset.',
 'scene_021:022':'Revision checks right/up/depth and marks candidate correspondence provisional. Independent projection with lens=38mm, sensor=36mm gives (322.249,368.292)px. Raw revision schema failure retained; sidecar-only correction follows.',
 'scene_023:001':'Crop bbox and reference binding match current action; neutral shape description avoids unsupported furniture function.',
 'scene_064:004':'Auto-camera identity remains unknown; current explicit PublicCamera0 query matches action. Cannot compare is read as missing view-aligned correspondence, not inability to make any visual comparison.',
 'scene_074:025':'Current transparent wall state, explicit PublicCamera1 binding and MAXIMUM shader wiring checked; shadow explanation remains a diagnostic hypothesis.',
}


def claim(span,kind,ids,derivation=None):
    return dict(span=span,epistemic_type=kind,evidence_ids=ids,derivation=derivation)


def annotate(sid,obj):
    text=obj['short_cot'];claims=obj['audit_sidecar']['claims']
    def add(item):
        assert item['span'] in text,(sid,item['span'])
        if not any(x['span']==item['span'] for x in claims):claims.append(item)
    if sid=='scene_074:001':
        add(claim('PublicCamera0 forward ~ (0.54,0.54,-0.65)','derived',['msg:001'],dict(
            expression='forward=-matrix_world column 2 for initial PublicCamera0',input_ids=['msg:001'],units='unit world direction',assumptions=['initial reference camera basis; not current unknown auto-camera'])))
        add(claim('window opening 1.1 m wide from sill 0.9 to 2.0 m on the -Y wall; door-size opening 0.95 m wide, 2.05 m high on the -X wall near its -Y end','derived',['action:current'],dict(
            expression='window width=(-0.45)-(-1.55)=1.1; door width=(-1.025)-(-1.975)=0.95; vertical bounds from current planned coordinates',input_ids=['action:current'],units='m',assumptions=['nominal axis-aligned planned faces; no GT measurement or rendered-success claim'])))
    if sid=='scene_021:001':
        add(claim('its opening is assigned to Wall_N at y=+2.2','planned',['action:current']))
        add(claim('its opening goes to Wall_W at x=-2.2','planned',['action:current']))
    if sid=='scene_021:024':
        add(claim('Set world Background to (0.65,0.66,0.68)','planned',['action:current']))
    if sid=='scene_021:022':
        c=claims[2];assert 'derivation_note' in c and c['derivation_note'] is None
        c.pop('derivation_note')  # Original invalid response stays immutable.
        for ids in [c['evidence_ids'],c['derivation']['input_ids']]:
            if 'action:current' not in ids:ids.append('action:current')
        add(claim('move dresser to (0.05,−1.50)','planned',['action:current']))


def paired_report(rows):
    v2=BASE_OUT/'prompt_v2';m2=read(v2/'metrics_summary.json');m3=read(OUT/'metrics_summary.json')
    status=read(OUT/'small_batch_status.json');manifest=read(OUT/'pilot_manifest.json')
    summary=dict(v2_historical_semantic_first=6,v3_first_valid_factual_pass=8,
        v2_first_api_accepted=6,v3_first_api_accepted=7,v2_first_api_contract=11,v3_first_api_contract=10,
        v3_first_valid_factual_and_spatial_pass=7,v2_A_spatial_bridges=0,v3_A_spatial_bridges=4,
        A_count=4,spatial_B_first='partial: horizontal projection only',spatial_B_final='full candidate forward projection, provisional match',
        v2_review_revision_cases=5,v3_review_revision_cases=4,v2_historical_final_accepted=10,
        v3_final_accepted=11,v3_raw_revision_contract_passed=3,v3_raw_revision_contract_failed=1,
        v3_manual_cot_edits=0,v3_sidecar_edit_cases=4,v2_initial_seconds=252.064,
        v3_initial_seconds=status['seconds'],v2_metrics=m2,v3_metrics=m3,
        limitations=['11 coverage-selected samples, not independent test data or a population estimate',
            'non-greedy one-run comparison; no statistical or student-learning claim',
            'historical final acceptance differs under updated warning rubric; do not attribute 10-to-11 solely to prompt',
            'metadata edits are distinguished from valid provider responses; schema remains closed'])
    dump(OUT/'v2_v3_comparison.json',summary)
    e=html.escape
    chunks=['<!doctype html><meta charset="utf-8"><title>v2 / v3 short CoT</title><style>body{font:15px system-ui;max-width:1500px;margin:24px auto;color:#18202b}table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbc;padding:10px;vertical-align:top}pre{white-space:pre-wrap;overflow-wrap:anywhere}img{max-width:46%;max-height:300px}section{border-top:2px solid #abb;margin-top:24px}summary{cursor:pointer}</style>',
        '<h1>同11步：v2 / v3 对照审核</h1><p>Agent review；全部固定输入与动作相同。仅当前 CoT 改写；无人工 CoT 正文编辑。首调直接接受 6→7；首个合法候选事实通过 6→8；首建空间链 0/4→4/4。v3仍有3条事实错误、1条空间推导质量项需要修订，1条修订响应需侧表修正，不能称为全首轮通过。</p>',
        '<p><a href="review/index.html">完整 v3 原始证据与轨迹</a> · <a href="../prompt_v2/review/index.html">冻结 v2 材料</a> · <a href="v2_v3_comparison.json">完整统计与限制</a></p>',
        '<table><tr><th>指标</th><th>v2</th><th>v3</th></tr><tr><td>首次 API 格式通过</td><td>11/11</td><td>10/11</td></tr><tr><td>首个合法候选事实通过</td><td>6/11</td><td>8/11</td></tr><tr><td>首次 API 直接接受</td><td>6/11</td><td>7/11</td></tr><tr><td>A 类空间依据链</td><td>0/4</td><td>4/4</td></tr><tr><td>初始 API 批次墙钟</td><td>252.064 秒</td><td>'+str(round(status['seconds'],3))+' 秒</td></tr><tr><td>审核队列修订</td><td>5</td><td>4</td></tr></table>']
    for row in rows:
        sid=row['sample_id'];name=sid.replace(':','_');p=read(OUT/'packages'/name/'step_context_pack.json')
        oldsel=read(v2/'rewrites'/name/'selection.json');old=read(Path(oldsel['attempt'])/'rewrite_output.json')
        newsel=read(OUT/'rewrites'/name/'selection.json');initial=read(Path(newsel['attempt'])/'rewrite_output.json')
        final=read(Path(row['selected_attempt'])/'rewrite_output.json')
        chunks.append('<section id="'+name+'"><h2>'+sid+' / '+p['route_type']+'</h2><p>'+e(row['review_note'])+'</p>')
        for image in p['images'][:2]:
            chunks.append('<img src="review/images/'+image['sha256']+Path(image['path']).suffix+'" alt="'+e(str(image.get('label')))+'">')
        chunks.append('<table><tr><th>v2 首个合法候选</th><th>v3 首个合法候选</th></tr><tr><td><pre>'+e(old['short_cot'])+'</pre></td><td><pre>'+e(initial['short_cot'])+'</pre></td></tr></table>')
        chunks.append('<details><summary>v3 最终 Qwen 正文与审核记录</summary><pre>'+e(final['short_cot'])+'</pre><pre>'+e(json.dumps(row,ensure_ascii=False,indent=2))+'</pre></details></section>')
    (OUT/'comparison.html').write_text('\n'.join(chunks))
    # Extend the normal review bundle with frozen provenance and paired comparison.
    files=set(p for p in OUT.glob('*') if p.is_file() and p.suffix in ['.json','.txt','.html'])
    for directory in ['review','rewrites','review_repairs','review_annotations','candidate_records','reviewed_candidate_records','source_snapshot','postprocess_source']:
        files.update(p for p in (OUT/directory).rglob('*') if p.is_file() and p.name not in ['request.json.gz','response.sse'])
    for sid in manifest['small_batch']['ids']:
        files.update(p for p in (OUT/'packages'/sid.replace(':','_')).glob('*') if p.is_file())
    with tarfile.open(str(OUT/'small_batch_review_bundle.tar.gz'),'w:gz') as t:
        for p in sorted(files):t.add(str(p),arcname=str(p.relative_to(OUT)))


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    frozen=read(OUT/'v3_frozen_receipt.json')
    assert frozen['validator_sha256']==sha(Path(__file__).with_name('validate.py'))
    dest=OUT/'postprocess_source'/Path(__file__).name;dest.parent.mkdir(exist_ok=True)
    shutil.copy2(__file__,dest)
    dump(OUT/'postprocess_source_hashes.json',{dest.name:sha(dest)})
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    rows=[]
    for sid in read(OUT/'pilot_manifest.json')['small_batch']['ids']:
        name=sid.replace(':','_');selection=read(OUT/'rewrites'/name/'selection.json')
        attempt=OUT/'review_repairs'/name/'revision_01' if sid in REPAIRED else Path(selection['attempt'])
        original=read(attempt/'rewrite_output.json');obj=copy.deepcopy(original);annotate(sid,obj)
        packet=read(OUT/'packages'/name/'step_context_pack.json');validation=validate(obj,packet,tokenizer)
        assert validation['passed'],(sid,validation['errors'])
        assert obj['short_cot']==original['short_cot'],'No manual CoT edits'
        edited=obj!=original
        if edited:
            dest=OUT/'review_annotations'/name
            dump(dest/'rewrite_output.json',obj)
            dump(dest/'annotation_receipt.json',dict(editor='main_agent',scope='sidecar only',short_cot_changed=False,
                source_attempt=str(attempt),source_sha256=digest(original),result_sha256=digest(obj),
                before=original['audit_sidecar'],after=obj['audit_sidecar'],validation_after=validation))
            attempt=dest
        row=dict(sample_id=sid,accepted=True,first_pass_accepted=sid not in REPAIRED,
            first_valid_factual_accepted=sid not in FACTUAL_ERRORS,first_valid_spatial_accepted=sid!='scene_021:022',
            repair_requested=sid in REPAIRED,revision_calls=int(sid in REPAIRED),
            selected_attempt=str(attempt),manual_cot_edit=False,sidecar_manual_edit=edited,
            cot_author='qwen3.8-max',reviewer='main_agent',review_note=NOTES[sid],
            spatial_A='pass' if packet['route_type']=='A' else None,status='accepted')
        if sid=='scene_021:001':row['source_action_quality']='known_geometry_defect_preserved'
        rows.append(row)
    assert sum(x['sidecar_manual_edit'] for x in rows)==4
    dump(OUT/'semantic_review.json',dict(review_version='semantic_and_spatial_v3_v1',reviewer='main_agent',
        accepted=11,quarantined=0,first_valid_factual_accepted=8,first_api_direct_accepted=7,
        first_valid_combined_accepted=7,same_qwen_revision_cases=4,raw_revision_contract_passed=3,
        raw_revision_contract_failed=1,manual_cot_edits=0,training_release=False,rows=rows))
    from export_review import main as export
    export()
    paired_report(rows)
    p=OUT/'small_batch_review_bundle.tar.gz';m=read(OUT/'metrics_summary.json')
    print(json.dumps(dict(v3_final_accepted=11,packing_passed=m['packing_passed'],calls=m['calls'],
        bundle_bytes=p.stat().st_size,bundle_sha256=sha(p))))


if __name__=='__main__':main()
