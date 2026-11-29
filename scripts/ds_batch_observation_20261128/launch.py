"""Freeze and run Teacher5 with batch inspection. Exactly one paid trajectory/task."""
from pathlib import Path
import argparse
import collections
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path('/m2v_intern/xuboshen/zgw/experiments/ds_batch_observation_20261128')
OLD = Path('/data/zgw/teacher_comparison_20261128')
REPO = Path('/m2v_intern/xuboshen/zgw/ROLL')
PYTHON = '/m2v_intern/xuboshen/zgw/venvs/roll3d_native_20261113/bin/python'
IDS = ['scene_001', 'scene_081', 'scene_171', 'scene_021', 'scene_131']
POLICY = 'latest_render_and_transient_tool_v1'


def read(path):
    return json.loads(path.read_text())


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError('Runner patch precondition failed: ' + before[:80])
    return source.replace(before, after, 1)


def prepare():
    if (ROOT / 'prepared.json').exists():
        raise RuntimeError('Preparation already exists; do not overwrite a run')
    if (ROOT / 'runs').exists() and any((ROOT / 'runs').iterdir()):
        raise RuntimeError('Existing trajectory data; preparation cannot overwrite it')
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = read(OLD / 'ds/config.json')
    frozen = read(OLD / 'frozen_tasks.json')
    assert cfg['model'] == 'deepseek-v4-1-flash-261017' and cfg['max_steps'] == 25
    assert cfg['max_output_tokens'] == 32768
    assert {row['id'] for row in cfg['rows']} == set(IDS)
    verified = []
    for item in frozen['rows']:
        if item['id'] not in IDS:
            continue
        task = read(Path(item['task_path']))
        assert sha(Path(item['task_path'])) == item['task_sha256']
        assert sha(Path(task['initial_blend'])) == item['initial_blend_sha256']
        assert [sha(Path(r['image'])) for r in task['references']] == item['reference_sha256']
        assert len(task['references']) == 2
        verified.append(item)
    assert len(verified) == 5
    (ROOT / 'source').mkdir(exist_ok=True)
    shutil.copytree(REPO / 'v2s_integration', ROOT / 'source/v2s_integration',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'legacy', 'data', 'docs'),
                    dirs_exist_ok=True)
    (ROOT / 'code').mkdir(exist_ok=True)
    (ROOT / 'runs').mkdir(exist_ok=True)
    for link, target in [(ROOT / 'source/roll', REPO / 'roll'),
                         (ROOT / 'public', OLD / 'ds/public'),
                         (ROOT / 'cpu_runtime', OLD / 'ds/cpu_runtime')]:
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
    shutil.copy2(OLD / 'code/nonstream_transport.py', ROOT / 'code/original_nonstream_transport.py')
    shutil.copy2(Path(__file__).with_name('guarded_transport.py'), ROOT / 'code/nonstream_transport.py')
    runner = (OLD / 'code/base_runner.py').read_text()
    if 'from provider_transport import invoke' in runner:
        runner = replace_once(runner, 'from provider_transport import invoke', 'from nonstream_transport import invoke')
    runner = replace_once(runner,
        "ALLOWED = {'execute_blender_code', 'reference.crop', 'scene.list_objects',",
        "ALLOWED = {'execute_blender_code', 'reference.crop', 'reference.inspect_batch', 'scene.list_objects',")
    runner = replace_once(runner, 'Use only the five supplied native tools.', 'Use only the six supplied native tools.')
    runner = replace_once(runner, 'ctx = APIContext(env, system_prompt=env.system_prompt)',
        "ctx = APIContext(env, system_prompt=env.system_prompt)\n        ctx.environment = env\n"
        "        assert ctx.observation_policy == '" + POLICY + "'")
    runner = replace_once(runner, 'api_payload(ctx.messages, tools,',
                          'api_payload(ctx.request_messages(ctx.environment), tools,')
    runner = replace_once(runner, 'max_images=64', 'max_images=5')
    runner = replace_once(runner, "history_policy='append_only_no_checkpoint_or_lossy_compression'",
                          "history_policy='" + POLICY + "_no_text_checkpoint'")
    assert 'from nonstream_transport import invoke' in runner
    (ROOT / 'code/base_runner.py').write_text(runner)
    hashes = {str(p.relative_to(ROOT / 'source')): sha(p)
              for p in (ROOT / 'source/v2s_integration').rglob('*')
              if p.is_file() and p.suffix in {'.py', '.txt', '.json'}}
    cfg.update(root=str(ROOT), repo=str(ROOT / 'source'), concurrency=2, max_steps=25,
               max_transport_attempts=1, code_hashes=hashes,
               history_policy=POLICY + '_no_text_checkpoint')
    dump(ROOT / 'config.json', cfg)
    dump(ROOT / 'frozen_tasks.json', {'rows': verified, 'same_public_inputs': True})
    dump(ROOT / 'protocol.json', {
        'model': cfg['model'], 'parameters': cfg['parameters'], 'max_steps': 25,
        'max_http_requests_per_scene': 25, 'max_output_tokens': 32768,
        'max_episode_seconds': cfg['max_episode_seconds'], 'concurrency': 2,
        'max_images': 5, 'observation_policy': POLICY,
        'text_history': 'native reasoning and tool exchanges retained without text checkpoint',
        'transport': 'same native Chat nonstream; one attempt per decision; no auto resampling',
        'wire_images': 'same baseline JPEG quality90 transport conversion',
        'renderer': 'same baseline Blender CPU Cycles,640x480,12samples,4threads',
        'new_features': ['reference.inspect_batch', 'bounded transient observation images'],
        'baseline_root': str(OLD / 'ds'), 'runner_sha256': sha(ROOT / 'code/base_runner.py'),
        'source_manifest': hashes, 'purpose': 'train_teacher_diagnostic',
        'occupancy': False, 'new_qwen_or_factory_runs': False})
    dump(ROOT / 'prepared.json', {'status': 'prepared', 'scenes': IDS, 'reference_and_s0_hashes_match': True,
                                  'runner_sha256': sha(ROOT / 'code/base_runner.py'), 'at': time.time()})
    print(json.dumps({'prepared': len(verified), 'max_steps': 25, 'concurrency': 2, 'max_images': 5}))


def load_runner():
    cfg = read(ROOT / 'config.json')
    assert cfg['max_steps'] == 25 and cfg['max_transport_attempts'] == 1
    sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'source')]
    for rel, expected in cfg['code_hashes'].items():
        assert sha(ROOT / 'source' / rel) == expected, rel
    import base_runner
    return cfg, base_runner


def snapshot():
    rows = []
    for sid in IDS:
        path = ROOT / 'runs' / sid / 'status.json'
        state = read(path) if path.exists() else {}
        records = state.get('records', [])
        counter = ROOT / 'runs' / sid / 'request_budget.json'
        rows.append({'id': sid, 'status': state.get('status', 'queued'), 'phase': state.get('phase'),
                     'steps': state.get('steps', 0), 'current_step': state.get('current_step'),
                     'http_requests': read(counter)['attempts'] if counter.exists() else 0,
                     'tools': dict(collections.Counter(r.get('tool') for r in records if r.get('tool'))),
                     'tool_errors': sum(bool(r.get('tool_error')) for r in records),
                     'response_models': sorted({r['response_model'] for r in records if r.get('response_model')}),
                     'reasoning_tokens': sum(r.get('reasoning_tokens') or 0 for r in records),
                     'termination_reason': state.get('termination_reason'), 'error': state.get('error'),
                     'updated_at': state.get('updated_at')})
    return rows


def controller():
    with (ROOT / 'controller.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, runner = load_runner()
        gate = ROOT / 'preflight/scene_001/status.json'
        if not gate.exists():
            result = runner.episode(cfg, 'scene_001', preflight=True)
            if result.get('termination_reason') != 'engineering_preflight_no_API':
                dump(ROOT / 'queue_status.json', {'state': 'preflight_failed', 'detail': result.get('error')})
                return
        elif read(gate).get('termination_reason') != 'engineering_preflight_no_API':
            raise RuntimeError('Unsuccessful existing preflight; no automatic repeat')
        pending, active, done = list(IDS), {}, []
        while pending or active:
            while pending and len(active) < 2 and not (ROOT / 'STOP').exists():
                sid = pending.pop(0)
                if (ROOT / 'runs' / sid).exists():
                    raise RuntimeError('Existing trajectory: no automatic resample: ' + sid)
                log = (ROOT / (sid + '.worker.log')).open('ab')
                worker = subprocess.Popen([PYTHON, str(Path(__file__).resolve()), 'worker', sid],
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                log.close()
                active[sid] = worker
            for sid, process in list(active.items()):
                if process.poll() is not None:
                    done.append({'id': sid, 'exit_code': process.returncode})
                    del active[sid]
            rows = snapshot()
            fatal = any(r['status'] == 'failed' and not r['steps'] for r in rows)
            if fatal:
                (ROOT / 'STOP').touch()
            state = 'engineering_failure' if fatal else 'running' if active or pending else 'complete'
            dump(ROOT / 'queue_status.json', {'state': state, 'controller_pid': os.getpid(),
                'active': {sid: p.pid for sid, p in active.items()}, 'pending': pending,
                'completed_workers': done, 'rows': rows, 'updated_at': time.time()})
            if not active and ((ROOT / 'STOP').exists() or not pending):
                break
            time.sleep(5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'run', 'worker', 'status'])
    parser.add_argument('scene', nargs='?', choices=IDS)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
                      PYTHONDONTWRITEBYTECODE='1')
    if args.mode == 'prepare':
        prepare()
    elif args.mode == 'run':
        controller()
    elif args.mode == 'status':
        print(json.dumps({'queue': read(ROOT / 'queue_status.json') if (ROOT / 'queue_status.json').exists() else {},
                          'rows': snapshot()}, ensure_ascii=False))
    else:
        if args.scene is None:
            parser.error('worker requires a scene')
        cfg, runner = load_runner()
        result = runner.episode(cfg, args.scene)
        print(json.dumps({k: result.get(k) for k in ['id', 'status', 'steps', 'termination_reason', 'error']}))
        sys.exit(1 if result.get('status') == 'failed' else 0)


if __name__ == '__main__':
    main()
