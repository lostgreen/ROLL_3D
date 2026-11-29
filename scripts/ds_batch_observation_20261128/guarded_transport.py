"""Persistent upper bound of25 actual attempts/task, bound to the existing DS route."""
import fcntl
import json
from pathlib import Path
import time

from original_nonstream_transport import invoke as original_invoke

ROOT = Path('/m2v_intern/xuboshen/zgw/experiments/ds_batch_observation_20261128')


def invoke(base_url, key, payload, folder, timeout=900):
    folder = Path(folder)
    run = folder.parents[1]
    if not run.is_relative_to(ROOT / 'runs'):
        raise RuntimeError('Request path is outside this experiment')
    cfg = json.loads((ROOT / 'config.json').read_text())
    if payload['model'] != cfg['model'] or base_url != cfg['base_url']:
        raise RuntimeError('DS model/endpoint binding mismatch')
    with (run / 'request_budget.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        counter = run / 'request_budget.json'
        old = json.loads(counter.read_text()) if counter.exists() else {'attempts': 0}
        if (ROOT / 'STOP').exists() or old['attempts'] >= 25:
            raise RuntimeError('Request budget or STOP: no upstream request issued')
        number = old['attempts'] + 1
        temporary = counter.with_suffix('.tmp')
        temporary.write_text(json.dumps({'attempts': number, 'hard_cap': 25, 'updated_at': time.time()}))
        temporary.replace(counter)
    message, record = original_invoke(base_url, key, payload, folder, timeout=timeout)
    if record.get('response_model') != 'deepseek-v4.1-flash-1017':
        raise RuntimeError('Unexpected response model; paid response preserved, no automatic retry')
    record['guarded_request_number'] = number
    return message, record
