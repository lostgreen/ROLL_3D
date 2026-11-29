#!/usr/bin/env python3
"""Native queue for two-house HSSD structural checks; visual release stays off."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

AUDIT_VERSION='plan_a_hssd_v2_tolerant_attributes_full_frame'


def dump(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def last_fingerprint(log):
    if not log.exists():
        return 'missing_blender_log'
    with log.open('rb') as f:
        f.seek(0,os.SEEK_END);size=f.tell();f.seek(max(0,size-16000));lines=f.read().decode('utf-8',errors='replace').splitlines()
    return next((line.strip()[:300] for line in reversed(lines)
                 if any(key in line for key in ['Error:','Exception:','AttributeError:','RuntimeError:','ValueError:','AssertionError:'])),
                'missing_receipt_without_filtered_error')


def main(root,blender,timeout):
    folder=root/'hssd';folder.mkdir(parents=True,exist_ok=True)
    inputs=root/'ready/hssd_inputs.json'
    if not inputs.is_file():
        raise FileNotFoundError('ready/hssd_inputs.json must be prepared before starting queue')
    cases=json.loads(inputs.read_text());results=[];started=time.monotonic()
    assert len(cases)==2,'initial HSSD gate is restricted to the two downloaded houses'
    for i,case in enumerate(cases):
        caseid=case['candidate_id']
        assert re.fullmatch(r'[A-Za-z0-9_-]+',caseid),'unsafe_candidate_id'
        assert case.get('semantic_region') and case.get('local_assets'),'missing_verified_case_input'
        caseout=folder/caseid;caseout.mkdir(exist_ok=True);casepath=caseout/'input.json';dump(casepath,case)
        dump(root/'hssd_status.json',dict(complete=False,current_case=caseid,completed_cases=len(results),total_cases=len(cases),
             cpu_only=True,visual_release_authorized=False))
        receipt=caseout/'audit.json';code=0;timed_out=False
        if receipt.exists() and json.loads(receipt.read_text()).get('audit_version')!=AUDIT_VERSION:
            marker=str(time.time_ns());receipt.rename(caseout/f'audit.stale_{marker}.json')
            old_log=caseout/'blender.log'
            if old_log.exists():old_log.rename(caseout/f'blender.stale_{marker}.log')
        if not receipt.exists():
            command=[str(blender),'--disable-autoexec','-b','-t','4','--python-exit-code','3','--python',
                     str(Path(__file__).with_name('plan_a_hssd_worker.py')),'--','--case',str(casepath),'--out',str(caseout)]
            with (caseout/'blender.log').open('w') as log:
                process=subprocess.Popen(command,cwd=caseout,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    code=process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out=True;os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                    code=124
        if receipt.exists():
            data=json.loads(receipt.read_text())
            row={key:data.get(key) for key in ['candidate_id','house_id','blend_path','cleaned_meshes','unresolved_meshes',
                 'camera_gate','structural_gate_pass','visual_review_pending','duration_s','source_sha256']}
            row.update(status='audited',receipt=str(receipt),exit_code=code,visual_gate_pass=None,release_remaining_hssd=False)
        else:
            failure=caseout/'failure.json'
            detail=json.loads(failure.read_text()) if failure.exists() else {}
            row=dict(candidate_id=caseid,status='failed',exit_code=code,timed_out=timed_out,
                     fingerprint=detail.get('fingerprint','case_timeout' if timed_out else last_fingerprint(caseout/'blender.log')),
                     structural_gate_pass=False,visual_review_pending=True,visual_gate_pass=None,release_remaining_hssd=False)
        results.append(row);dump(folder/'results.json',results)
    summary=dict(complete=True,cases=len(cases),status_counts=dict(Counter(r['status'] for r in results)),
                 audit_version=AUDIT_VERSION,structural_gate_scope='whole_house; selected semantic room is used for camera selection only',
                 structural_gate_pass=sum(r['structural_gate_pass'] is True for r in results),
                 visual_review_pending=len(cases),visual_gate_pass=None,release_remaining_hssd=False,
                 source_files_modified=False,downloaded_new_hssd_houses=False,cpu_only=True,
                 final_test_frozen=False,duration_s=round(time.monotonic()-started,2))
    dump(folder/'summary.json',summary);dump(root/'hssd_status.json',summary);print(json.dumps(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--blender',type=Path,required=True)
    parser.add_argument('--case-timeout-s',type=int,default=900)
    args=parser.parse_args();main(args.root.resolve(),args.blender,args.case_timeout_s)
