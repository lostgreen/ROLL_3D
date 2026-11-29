"""Final views and existing result mirror for the independent native test20."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/tmp/agentic3d_vllm_gate_20261123/test20_native0171graph')
SOURCE=Path('/tmp/agentic3d_eval30_20261123/source')


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)


def mirror():
    with (ROOT/'mirror.log').open('a') as log:
        try:
            result=subprocess.run(['python3',str(SOURCE/'finalize.py'),'--root',str(ROOT),'--mirror-only'],
                stdout=log,stderr=subprocess.STDOUT,timeout=180)
            return dict(passed=result.returncode==0,exit_code=result.returncode,at=time.time())
        except Exception as exc:
            return dict(passed=False,error_type=type(exc).__name__,message=str(exc)[:180],at=time.time())


def main():
    cfg=read(ROOT/'config.json')
    assert cfg['backend']=='vllm_native0171_cuda_graph' and len(cfg['rows'])==20
    rendered={}
    last_mirror={}
    dump(ROOT/'postprocess_status.json',dict(stage='watching',pid=os.getpid(),started_at=time.time()))
    while True:
        driver=read(ROOT/'driver_status.json')
        rows=[]
        changed=False
        for selected in cfg['rows']:
            sid=selected['id'];directory=ROOT/'runs/sft_step309'/sid
            state=read(directory/'status.json');metrics=read(directory/'metrics.json') or []
            if state.get('state')=='complete' and sid not in rendered:
                out=ROOT/'exports/sft_step309'/sid;out.mkdir(parents=True,exist_ok=True)
                try:
                    with (out/'render.log').open('w') as log:
                        code=subprocess.run([cfg['blender'],'--background','--threads','4','--python',str(SOURCE/'render_final.py'),
                            '--','--root',str(ROOT),'--variant','sft_step309','--id',sid,'--threads','4'],
                            stdout=log,stderr=subprocess.STDOUT,timeout=900,
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4')).returncode
                    receipt=read(out/'receipt.json')
                    rendered[sid]=dict(passed=code==0 and receipt.get('geometry_unchanged') is True and
                        receipt.get('source_unchanged') is True and len(receipt.get('views',[]))==5,exit_code=code)
                except Exception as exc:
                    rendered[sid]=dict(passed=False,error_type=type(exc).__name__,message=str(exc)[:180])
                changed=True
            tokens=sum(x['generation']['generated_tokens'] for x in metrics)
            seconds=sum(x['generation']['generation_seconds'] for x in metrics)
            rows.append(dict(id=sid,state=state.get('state','pending'),step=state.get('step'),
                termination_reason=state.get('termination_reason'),
                tool_errors=sum(x.get('error_type')=='tool_error' for x in metrics),
                invalid_actions=sum(x.get('error_type')=='invalid_action' for x in metrics),
                error_counts=dict(Counter(x['error_type'] for x in metrics if x.get('error_type'))),
                output_limit_hits=sum(bool(x['generation'].get('hit_output_limit')) for x in metrics),
                error_type=state.get('error_type'),message=state.get('message'),
                generated_tokens=tokens,generation_seconds=seconds,tokens_per_second=tokens/seconds if seconds else None,
                render=rendered.get(sid)))
        summary=dict(backend=cfg['backend'],cohort='SFT test20',total=20,
                     states=dict(Counter(x['state'] for x in rows)),rows=rows,at=time.time(),old_hf_results_mixed=False)
        dump(ROOT/'summary.json',summary)
        finished=driver.get('stage') in {'complete','failed'}
        if changed or finished:
            last_mirror=mirror()
        if finished:
            expected={r['id'] for r in rows if r['state']=='complete'}
            render_ok=expected==set(rendered) and all(x['passed'] for x in rendered.values())
            dump(ROOT/'postprocess_status.json',dict(stage='complete' if render_ok and last_mirror.get('passed') else 'partial_failure',
                 driver_stage=driver['stage'],rendered=rendered,mirror=last_mirror,
                 case_failures=sum(r['state'] in {'failed','context_budget_exceeded'} for r in rows),at=time.time()))
            mirror()
            return
        dump(ROOT/'postprocess_status.json',dict(stage='watching',pid=os.getpid(),rendered=len(rendered),mirror=last_mirror,at=time.time()))
        time.sleep(30)


if __name__=='__main__':
    main()
