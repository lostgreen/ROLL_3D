"""Compact status only; never read prompts, model text, or logs."""
from collections import Counter
import json
from pathlib import Path

ROOT = Path('/tmp/agentic3d_vllm_gate_20261123/test20_native0171graph')


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def main():
    config = read(ROOT/'config.json')
    driver = read(ROOT/'driver_status.json')
    cases = []
    tokens = 0
    seconds = 0.0
    errors = Counter()
    caps = 0
    for row in config.get('rows', []):
        folder = ROOT/'runs/sft_step309'/row['id']
        state = read(folder/'status.json')
        metrics = read(folder/'metrics.json') or []
        cases.append(dict(id=row['id'], state=state.get('state', 'pending'), step=state.get('step')))
        for step in metrics:
            generation = step.get('generation', {})
            tokens += generation.get('generated_tokens', 0)
            seconds += generation.get('generation_seconds', 0)
            caps += bool(generation.get('hit_output_limit'))
            if step.get('error_type'):
                errors[step['error_type']] += 1
    servers = []
    for gpu in (0, 1):
        state = read(ROOT/('servers/gpu'+str(gpu))/'status.json')
        servers.append(dict(gpu=gpu, **{key: state.get(key) for key in
            ('pid', 'stage', 'ready', 'completed', 'failed', 'error_type')}))
    print(json.dumps(dict(root=str(ROOT), driver_stage=driver.get('stage'),
        driver_pid=driver.get('pid'), servers=servers,
        states=dict(Counter(case['state'] for case in cases)),
        active=[case for case in cases if case['state'] not in
                {'pending', 'complete', 'failed', 'cancelled', 'context_budget_exceeded'}],
        generated_tokens=tokens, generation_seconds=seconds,
        tokens_per_second=tokens/seconds if seconds else None,
        output_limit_hits=caps, action_errors=dict(errors),
        postprocess_stage=read(ROOT/'postprocess_status.json').get('stage'))))


if __name__ == '__main__':
    main()
