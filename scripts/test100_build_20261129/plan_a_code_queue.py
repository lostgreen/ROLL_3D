#!/usr/bin/env python3
"""Sequential, resumable raw-script build queue; source120s and render budgets."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def actual_script_metrics(path):
    data = Path(path).read_bytes()
    text = data.decode('utf-8-sig')
    loc = sum(bool(line.strip()) and not line.lstrip().startswith('#') for line in text.splitlines())
    return dict(actual_script_loc=loc, difficulty='L1' if loc <= 250 else 'L2' if loc <= 600 else 'L3',
                actual_script_sha256=hashlib.sha256(data).hexdigest())


def migrate_result_grades(results, inputs):
    """Retain prior successes, but recompute grade from their actual full.py."""
    sources = {item['candidate_id']: item['local_script_path'] for item in inputs}
    migrated = 0
    warnings = []
    for row in results:
        row.setdefault('family_proxy_difficulty', row.get('proxy_difficulty'))
        source = row.get('source') or sources.get(row['candidate_id'])
        if source and not Path(source).is_file():
            source = sources.get(row['candidate_id'], source)
        try:
            metrics = actual_script_metrics(source)
            migrated += row.get('proxy_difficulty') != metrics['difficulty']
            row.update(metrics, proxy_difficulty=metrics['difficulty'])
            row.pop('actual_grade_migration_error', None)
            if row.get('source_sha256') and row['source_sha256'] != metrics['actual_script_sha256']:
                warnings.append(dict(candidate_id=row['candidate_id'], issue='grading_source_hash_differs_from_execution'))
        except (OSError, TypeError, UnicodeError) as error:
            # Keep the accepted result and its blend, but never label the old
            # family proxy as a verified actual-file grade when source is gone.
            row.update(actual_script_loc=None, difficulty=None, proxy_difficulty=None,
                       actual_grade_migration_error=type(error).__name__)
            warnings.append(dict(candidate_id=row['candidate_id'], issue='actual_source_grade_unavailable'))
    return dict(regraded_results=migrated, warnings=warnings,
                preserved_prior_successes=sum(bool(row.get('accepted')) for row in results))


def run_stage(blender, worker, stage, work, source, sha, timeout, pydeps):
    command = [str(blender), '--factory-startup', '--disable-autoexec', '--python-use-system-env', '-b', '-t', '4',
               '--python-exit-code', '3', '--python', str(worker), '--', '--stage', stage,
               '--work', str(work)]
    if stage == 'build':
        command += ['--script', str(source), '--sha256', sha]
    env = dict(os.environ)
    # Use each unchanged script's own seed default, not the directory seed and
    # not a SEED value inherited from unrelated jobs on the shared machine.
    env.pop('SEED', None)
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1',
               TMPDIR=str(work), TMP=str(work), TEMP=str(work),
               BLENDER_USER_CONFIG=str(work / 'blender_user_config'),
               BLENDER_USER_SCRIPTS=str(work / 'blender_user_scripts'),
               MPLCONFIGDIR=str(work / 'matplotlib_config'),
               XDG_CACHE_HOME=str(work / 'cache'), MPLBACKEND='Agg',
               PYTHONPATH=str(Path(pydeps).resolve()), PYTHONNOUSERSITE='1')
    log_path = work / (stage + '.log')
    start = time.monotonic()
    with log_path.open('w') as log:
        process = subprocess.Popen(command, cwd=work, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124
    elapsed = round(time.monotonic() - start, 3)
    if code == 124:
        fingerprint = stage + '_hard_timeout_' + str(timeout) + 's'
    elif (work / (stage + '_failure.json')).exists():
        fingerprint = json.loads((work / (stage + '_failure.json')).read_text())['fingerprint']
    else:
        fingerprint = None if code == 0 else stage + '_exit_' + str(code)
    return dict(exit_code=code, elapsed_s=elapsed, timeout_s=timeout,
                failure_fingerprint=fingerprint, log=str(log_path),
                seed_env_policy='inherited SEED removed; original source default retained')


def main(root, blender):
    root = root.resolve()
    blender = blender.resolve()
    inputs = json.loads((root / 'ready/codedata_inputs.json').read_text())
    policy = json.loads((root / 'plan_a_policy.json').read_text())
    quotas = policy.get('codedata_quota', {'L1': 6, 'L2': 8, 'L3': 7})
    render_timeout = int(policy.get('codedata_render_timeout_s', 240))
    output = root / 'codedata'
    output.mkdir(exist_ok=True)
    status = root / 'codedata_status.json'
    worker = Path(__file__).with_name('plan_a_code_worker.py').resolve()
    spec = importlib.util.spec_from_file_location('plan_a_code_safety', worker.with_name('plan_a_code_safety.py'))
    safety = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(safety)
    results = json.loads((output / 'results.json').read_text()) if (output / 'results.json').exists() else []
    migration = migrate_result_grades(results, inputs)
    if results:
        dump(output / 'results.json', results)
    prior = {x['candidate_id']: x for x in results}
    accepted = Counter(x['difficulty'] for x in results if x.get('accepted') and x.get('difficulty') in quotas)
    used_generators = {x['generator'] for x in results if x.get('accepted')}
    started = time.monotonic()

    def progress(current=None):
        dump(status, dict(complete=False, current=current, attempts=len(results),
                         accepted_by_difficulty=dict(accepted), quota=quotas,
                         grading_scope='actual executed full.py nonblank/noncomment LoC',
                         retained_prior_over_quota={d: max(0, accepted[d] - n) for d, n in quotas.items()},
                         grade_migration=migration,
                         remaining={d: max(0, n - accepted[d]) for d, n in quotas.items()}))

    progress()
    for item in inputs:
        if all(accepted[d] >= n for d, n in quotas.items()):
            break
        identifier = item['candidate_id']
        if identifier in prior:
            continue
        source = Path(item['local_script_path']).resolve()
        metrics = actual_script_metrics(source)
        difficulty = metrics['difficulty']
        if difficulty not in quotas or accepted[difficulty] >= quotas[difficulty]:
            continue
        generator = item['generator']
        if generator in used_generators:
            continue
        folder = output / 'cases' / identifier
        folder.mkdir(parents=True, exist_ok=True)
        progress(identifier)
        row = {k: item.get(k) for k in ['candidate_id', 'source_id', 'generator', 'seed',
                                      'proxy_difficulty', 'from_initial_pool']}
        row.update(metrics, family_proxy_difficulty=item.get('family_proxy_difficulty', item['proxy_difficulty']),
                   proxy_difficulty=difficulty, accepted=False, source=str(source), source_modified=False,
                   upstream_glb_or_reference_used=False)
        try:
            scan = safety.scan_source(source)
            dump(folder / 'safety.json', scan)
            row['source_sha256'] = scan['sha256']
            if scan['sha256'] != item['script_sha256']:
                raise ValueError('source_sha256_mismatch')
            if not scan['passed']:
                row.update(status='static_rejected', failure_fingerprint='static:' + scan['violations'][0]['rule'],
                           safety_violations=scan['violations'])
            else:
                with tempfile.TemporaryDirectory(prefix='build_tmp_', dir=folder) as temporary:
                    work = Path(temporary)
                    source_copy = work / 'source.py'
                    shutil.copy2(source, source_copy)
                    build = run_stage(blender, worker, 'build', work, source_copy, scan['sha256'], 120,
                                      root / 'blender_pydeps')
                    row['build'] = build
                    if build['exit_code'] == 0 and (work / 'build_receipt.json').exists():
                        receipt = json.loads((work / 'build_receipt.json').read_text())
                        if not receipt.get('success'):
                            raise ValueError('build_receipt_not_successful')
                        rendered = run_stage(blender, worker, 'render', work, source_copy,
                                             scan['sha256'], render_timeout, root / 'blender_pydeps')
                        row['render'] = rendered
                        if rendered['exit_code'] == 0 and (work / 'render_receipt.json').exists():
                            render_receipt = json.loads((work / 'render_receipt.json').read_text())
                            row['accepted'] = bool(render_receipt.get('success'))
                            row['renders'] = render_receipt.get('renders', [])
                            row['bound_material_count'] = receipt['bound_material_count']
                            row['faces'] = receipt['faces']
                            row['vertices'] = receipt['vertices']
                            row['bbox_min'] = receipt['bbox_min']
                            row['bbox_max'] = receipt['bbox_max']
                    row['status'] = 'accepted' if row['accepted'] else 'build_failed' if build['exit_code'] else 'render_failed'
                    if not row['accepted']:
                        row['failure_fingerprint'] = row.get('render', build).get('failure_fingerprint') or 'missing_or_failed_receipt'
                    # Keep final output paths stable after the temporary build
                    # directory is removed; rejected large blend files are dropped.
                    for artifact in work.iterdir():
                        if artifact.suffix in {'.log', '.json', '.png'} or (row['accepted'] and artifact.name == 'truth.blend'):
                            shutil.move(str(artifact), folder / artifact.name)
                    if row['accepted']:
                        row['truth_blend'] = str(folder / 'truth.blend')
                        row['truth_blend_bytes'] = (folder / 'truth.blend').stat().st_size
                        for image in row.get('renders', []):
                            image['path'] = str(folder / Path(image['path']).name)
                    for stage in ['build', 'render']:
                        if stage in row:
                            row[stage]['log'] = str(folder / (stage + '.log'))
                    # All per-stage receipt paths must follow the moved files.
                    for name in ['build_receipt.json', 'render_receipt.json']:
                        file = folder / name
                        if file.exists():
                            value = json.loads(file.read_text())
                            for key in ['blend', 'truth_blend']:
                                if key in value:
                                    if key == 'truth_blend' and row['accepted']:
                                        value[key] = str(folder / 'truth.blend')
                                    else:
                                        value[key] = None
                            for image in value.get('renders', []):
                                image['path'] = str(folder / Path(image['path']).name)
                            dump(file, value)
        except Exception as error:
            row.update(status='queue_exception', failure_fingerprint=(type(error).__name__ + ':' + str(error))[:360])
        if row.get('accepted'):
            accepted[difficulty] += 1
            used_generators.add(generator)
        row['receipt_dir'] = str(folder)
        results.append(row)
        prior[identifier] = row
        dump(output / 'results.json', results)
        progress()
    failures = Counter(x.get('failure_fingerprint', x['status']) for x in results if not x.get('accepted'))
    summary = dict(complete=True, attempted=len(results), accepted=sum(bool(x.get('accepted')) for x in results),
                   accepted_by_difficulty=dict(accepted), quota=quotas,
                   grading_scope='actual executed full.py nonblank/noncomment LoC; <=250 /251..600 />=601',
                   grade_migration=migration,
                   retained_prior_over_quota={d: max(0, accepted[d] - n) for d, n in quotas.items()},
                   retained_ungraded_accepted=sum(bool(x.get('accepted')) and x.get('difficulty') not in quotas for x in results),
                   over_quota_policy='prior successful truth artifacts retained; no final subset frozen',
                   shortfalls={d: max(0, n - accepted[d]) for d, n in quotas.items()},
                   initial_pool_attempts=sum(bool(x.get('from_initial_pool')) for x in results),
                   reserve_attempts=sum(not bool(x.get('from_initial_pool')) for x in results),
                   failure_counts=dict(failures), elapsed_this_session_s=round(time.monotonic() - started, 3),
                   source_build_hard_timeout_s=120, render_hard_timeout_s=render_timeout,
                   cpu_only=True, final_test_frozen=False, original_sources_modified=False,
                   safety_scope='Static policy plus Python audit guard; not an OS sandbox',
                   results_path=str(output / 'results.json'))
    dump(output / 'summary.json', summary)
    dump(status, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'failure_counts'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--blender', type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.blender)
