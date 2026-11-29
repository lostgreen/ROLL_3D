"""Fail-closed case validation; JSON is accepted as a YAML subset.

Candidates may be linted with --allow-candidate. Only exit 0 without that flag
means a case is ready for execution. Oracle content never enters output.
"""
import argparse, hashlib, json
from pathlib import Path

REQUIRED={'case_id','status','protocol_track','source_history_id','state_hash','history_hash','target','reference_type','oracle_type','tool_schema_version','system_prompt_version','allowed_actions','metric_version','public_files','evaluation_camera_hash','split','source_model','evaluated_model','metric_sanity'}
FORBIDDEN={'oracle','oracle_path','target_transform','answer_code','expected_dimensions','target_bbox','ground_truth'}

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    try:return json.loads(Path(p).read_text())
    except json.JSONDecodeError:
        import yaml
        return yaml.safe_load(Path(p).read_text())

def check(path,allow_candidate=False):
    path=Path(path);d=load(path);errors=[]
    missing=REQUIRED-d.keys()
    if missing:errors.append('missing fields: '+', '.join(sorted(missing)))
    if d.get('protocol_track') not in ['N','C']:errors.append('protocol_track must be N or C')
    if d.get('reference_type') not in ['personal_photo','public_photo','rendered']:errors.append('unknown reference_type')
    if d.get('oracle_type') not in ['frozen_2d_anchors','frozen_component_rubric','controlled_perturbation','3d_gt']:errors.append('unknown oracle_type')
    if d.get('status')!='frozen' and not allow_candidate:errors.append('case is not frozen')
    if d.get('protocol_track')=='N':
        if d.get('source_model')!=d.get('evaluated_model'):errors.append('Track N requires own model history; use transfer diagnostic or Track C')
        if not d.get('source_history_id'):errors.append('Track N requires true source history identity')
    if d.get('protocol_track')=='C' and d.get('source_history_id') is not None:errors.append('Track C must not import or invent past conversational history')
    public_root=path.parent.resolve()
    for f in public_root.rglob('*'):
        if 'private_oracle' in f.parts or f.is_symlink():errors.append('public directory contains private material or symlink')
    for f in d.get('public_files',[]):
        p=(path.parent/f['path']).resolve()
        if public_root not in p.parents:errors.append('public asset escapes case directory: '+f['path']);continue
        if not p.is_file():errors.append('missing public asset: '+f['path']);continue
        if digest(p)!=f.get('sha256'):errors.append('hash mismatch: '+f['path'])
    for k in FORBIDDEN&d.keys():errors.append('answer-bearing public metadata field: '+k)
    if not allow_candidate:
        if not d.get('public_files'):errors.append('no public files')
        if not d.get('state_hash') or not d.get('history_hash') or not d.get('evaluation_camera_hash'):errors.append('state/history/evaluation camera not frozen')
        for key in ['tool_schema_version','system_prompt_version','metric_version']:
            if not d.get(key):errors.append(key+' not frozen')
        assets={f['path']:f for f in d.get('public_files',[])}
        if 'public_state.blend' not in assets or assets['public_state.blend'].get('sha256')!=d.get('state_hash'):errors.append('state_hash must match actual public_state.blend')
        if 'history.json' not in assets or assets['history.json'].get('sha256')!=d.get('history_hash'):errors.append('history_hash must match actual history.json; Track C stores []')
        sanity=d.get('metric_sanity') or {}
        if sanity.get('status')!='passed' or sanity.get('kind')!='rendered_state_controls' or not sanity.get('evidence_sha256'):errors.append('real-state no-op/correct/worse sanity not passed')
        if not d.get('annotation_review',{}).get('approved'):errors.append('target/oracle annotation not reviewed')
    return {'case_id':d.get('case_id'),'ready':not errors and not allow_candidate,'candidate_lint':allow_candidate,'errors':errors}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('case');a.add_argument('--allow-candidate',action='store_true');args=a.parse_args();r=check(args.case,args.allow_candidate);print(json.dumps(r,ensure_ascii=False));raise SystemExit(bool(r['errors']))
