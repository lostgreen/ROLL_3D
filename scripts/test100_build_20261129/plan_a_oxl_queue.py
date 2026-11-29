#!/usr/bin/env python3
"""CPU audit queue for pinned local Objaverse assets; no network or GPU work."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw


VERSION = 'plan_a_oxl_v1_actual_alpha_bbox_or_gate'
QUOTA = {'L1': 13, 'L2': 19, 'L3': 8}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_texture_checker(folder):
    spec = importlib.util.spec_from_file_location('plan_a_oxl_texture_helpers', folder / 'run_pilot_audits.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.texture_payloads


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def failure_fingerprint(log, timeout=False):
    if timeout:
        return 'blender_audit_timeout_600s'
    # Scan file as an artifact, retaining only the last compact relevant line.
    latest = 'blender_exited_without_valid_receipt'
    with log.open(errors='replace') as stream:
        for line in stream:
            if any(key in line for key in ['Error:', 'Exception:', 'RuntimeError:', 'ValueError:', 'AssertionError:', 'MemoryError:']):
                latest = line.strip()[:220]
    return latest


def statistics(values):
    values = [float(value) for value in values if value is not None and math.isfinite(value)]
    if not values:
        return {'count': 0}
    result = {'count': len(values)}
    for name, fraction in [('p0', 0), ('p25', 25), ('p50', 50), ('p75', 75), ('p95', 95), ('max', 100)]:
        result[name] = float(np.percentile(values, fraction))
    return result


def make_difficulty(rows):
    eligible = [row for row in rows if row.get('audit_gate_pass') and row.get('welded_components_diagnostic') is not None]
    for row in eligible:
        # Face count is dominant; welded connectivity contributes 20% of its
        # logarithmic magnitude. Materials remain a separate reported axis.
        row['mesh_complexity_score'] = math.log1p(row['faces']) + .2 * math.log1p(row['welded_components_diagnostic'])
    eligible.sort(key=lambda row: (row['mesh_complexity_score'], str(row['uid'])))
    count = len(eligible)
    if count == 40:
        boundaries = [13, 32]
        allocation = dict(QUOTA)
    else:
        # Provisional empirical bands for the observed valid subset only.
        # Never claim that the requested 40-case quota was filled.
        first = math.floor(count * QUOTA['L1'] / 40)
        third = math.floor(count * QUOTA['L3'] / 40)
        allocation = {'L1': first, 'L2': count - first - third, 'L3': third}
        boundaries = [allocation['L1'], allocation['L1'] + allocation['L2']]
    for index, row in enumerate(eligible):
        row['candidate_difficulty'] = 'L1' if index < boundaries[0] else ('L2' if index < boundaries[1] else 'L3')
        row['empirical_complexity_rank'] = index + 1
    table = []
    for row in rows:
        table.append({key: row.get(key) for key in ['candidate_id', 'uid', 'category', 'category_label', 'audit_gate_pass',
                     'faces', 'welded_components_diagnostic', 'material_count', 'mesh_complexity_score',
                     'empirical_complexity_rank', 'candidate_difficulty', 'failure_fingerprint']})
    table.sort(key=lambda row: (row['empirical_complexity_rank'] is None, row['empirical_complexity_rank'] or 0, str(row['uid'])))
    bands = {}
    for grade in QUOTA:
        selected = [row for row in eligible if row['candidate_difficulty'] == grade]
        bands[grade] = dict(count=len(selected), face_range=[min(row['faces'] for row in selected), max(row['faces'] for row in selected)] if selected else None,
                            welded_components_range=[min(row['welded_components_diagnostic'] for row in selected), max(row['welded_components_diagnostic'] for row in selected)] if selected else None,
                            score_range=[selected[0]['mesh_complexity_score'], selected[-1]['mesh_complexity_score']] if selected else None)
    policy = dict(formula='ln(1+faces) + 0.2*ln(1+welded_components_diagnostic)',
                  materials='separate reported axis; not used for scalar ranking', raw_components='diagnostic only; not used for ranking',
                  ties='ascending stable UID', requested_40_candidate_quota=QUOTA,
                  actual_candidate_quota=allocation, quota_shortfall={grade: QUOTA[grade] - allocation[grade] for grade in QUOTA},
                  rankable_valid_assets=count, empirical_bands=bands, labels_are_provisional=True,
                  independent_absolute_thresholds=False, final15_selected=False, final_test_frozen=False,
                  subset_rule='When rankable valid count <40, proportional provisional allocation; report original quota deficits')
    return table, policy


def contact_sheet(rows, path, view_index=0):
    cards = []
    for row in sorted(rows, key=lambda item: (item.get('empirical_complexity_rank') is None, item.get('empirical_complexity_rank') or 0, str(item.get('uid')))):
        renders = row.get('renders', [])
        if len(renders) <= view_index:
            continue
        first = Path(renders[view_index]['path'])
        if not first.is_file():
            continue
        image = Image.open(first).convert('RGBA')
        background = Image.new('RGBA', image.size, '#dce4eb')
        image = Image.alpha_composite(background, image).convert('RGB')
        image.thumbnail((270, 265))
        card = Image.new('RGB', (288, 320), '#f2f5f7')
        card.paste(image, ((288 - image.width) // 2, 4))
        draw = ImageDraw.Draw(card)
        draw.text((8, 274), str(row['uid'])[:32], fill='#203040')
        draw.text((8, 289), f"{row.get('candidate_difficulty') or 'ungraded'} faces={row.get('faces')} weld={row.get('welded_components_diagnostic')}", fill='#203040')
        draw.text((8, 304), f"view={view_index} gate={row['audit_gate_pass']} mat={row.get('material_count')}", fill='#203040')
        cards.append(card)
    if cards:
        columns = 5
        sheet = Image.new('RGB', (288 * columns, 320 * ((len(cards) + columns - 1) // columns)), 'white')
        for index, card in enumerate(cards):
            sheet.paste(card, ((index % columns) * 288, (index // columns) * 320))
        sheet.save(path, quality=90)


def main(root, blender, helpers, timeout=600):
    started = time.monotonic()
    cases = json.loads((root / 'ready/oxl_inputs.json').read_text())
    assert isinstance(cases, list) and len({case['candidate_id'] for case in cases}) == len(cases)
    assert len({case.get('objaverse_uid', case.get('source_id', case['candidate_id'])) for case in cases}) == len(cases), 'duplicate_objaverse_uid'
    out = root / 'oxl'
    out.mkdir(exist_ok=True)
    checker = load_texture_checker(helpers)
    rows = []
    for index, case in enumerate(cases):
        identifier = case['candidate_id']
        assert Path(identifier).name == identifier and identifier not in ['', '.', '..']
        folder = out / identifier
        folder.mkdir(exist_ok=True)
        case_path = folder / 'case.json'
        dump(case_path, case)
        status = dict(complete=False, completed_cases=len(rows), total_cases=len(cases), current_case=identifier,
                      cpu_only=True, source_downloads=False, final_test_frozen=False)
        dump(root / 'oxl_status.json', status)
        row = dict(candidate_id=identifier, uid=case.get('objaverse_uid', case.get('source_id', identifier)),
                   category=case.get('category'), category_label=case.get('category_label'), audit_gate_pass=False)
        try:
            assets = [asset for asset in case['local_assets'] if asset['local_path'].lower().endswith('.glb')]
            if len(assets) != 1:
                raise ValueError('expected_exactly_one_local_glb')
            asset = assets[0]
            asset_path = Path(asset['local_path']).resolve(strict=True)
            expected_sha = asset.get('sha256') or asset.get('lfs_sha256')
            if expected_sha is None:
                raise ValueError('source_sha256_missing')
            actual_sha = sha256(asset_path)
            if actual_sha != expected_sha:
                raise ValueError('local_source_sha256_mismatch')
            texture = checker(asset_path)
            texture_complete = all(key == 'verified_image_payload' for key in texture['statuses'])
            dump(folder / 'texture_payload_audit.json', texture)
            receipt_path = folder / 'audit.json'
            reuse = False
            if receipt_path.exists():
                prior = json.loads(receipt_path.read_text())
                reuse = prior.get('audit_version') == VERSION and prior.get('source_sha256') == actual_sha and all(Path(view['path']).is_file() for view in prior.get('renders', []))
            if not reuse:
                command = [str(blender), '--disable-autoexec', '-b', '-t', '4', '--python-exit-code', '3', '--python',
                           str(Path(__file__).with_name('plan_a_oxl_worker.py')), '--', '--case', str(case_path), '--asset', str(asset_path),
                           '--out', str(folder), '--helpers', str(helpers)]
                log_path = folder / 'blender.log'
                timed_out = False
                with log_path.open('w') as log:
                    proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '4'})
                    try:
                        exit_code = proc.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                        exit_code = 124
                if exit_code != 0 or not receipt_path.exists():
                    row.update(status='blender_failed', exit_code=exit_code, failure_fingerprint=failure_fingerprint(log_path, timed_out))
                    dump(folder / 'result.json', row)
                    rows.append(row)
                    dump(out / 'results.json', rows)
                    continue
            audit = json.loads(receipt_path.read_text())
            audit['source_sha256'] = actual_sha
            audit['source_sha256_after_audit'] = sha256(asset_path)
            if audit['source_sha256_after_audit'] != actual_sha:
                raise ValueError('source_asset_changed_during_audit')
            dump(receipt_path, audit)
            row.update(audit)
            row.update(status='audited', category=case.get('category'), category_label=case.get('category_label'),
                       texture_payload_statuses=texture['statuses'], missing_or_invalid_images=texture['missing_or_invalid'],
                       unsupported_or_unknown_texture_images=sum(count for key, count in texture['statuses'].items() if key != 'verified_image_payload'),
                       texture_gate_pass=bool(texture_complete and texture['missing_or_invalid'] == 0), source_sha256=actual_sha)
            row['audit_gate_pass'] = bool(audit['render_gate_pass'] and row['texture_gate_pass'] and audit['nonempty_mesh'] and audit['bbox_finite'])
            if not row['audit_gate_pass']:
                reasons = []
                if not audit['render_gate_pass']:
                    reasons.append('render_gate')
                if not row['texture_gate_pass']:
                    reasons.append('texture_payload_gate')
                row['failure_fingerprint'] = '+'.join(reasons)
        except Exception as error:
            row.update(status='preflight_failed', failure_fingerprint=type(error).__name__ + ':' + str(error)[:190])
        dump(folder / 'result.json', row)
        rows.append(row)
        dump(out / 'results.json', rows)
    table, policy = make_difficulty(rows)
    dump(out / 'difficulty_table.json', table)
    dump(out / 'difficulty_policy.json', policy)
    with (out / 'difficulty_table.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]) if table else ['candidate_id', 'candidate_difficulty'])
        writer.writeheader()
        writer.writerows(table)
    dump(out / 'results.json', rows)
    distribution = dict(scope='audited assets; separate all-audited and gate-passing populations', component_semantics='not semantic parts')
    for label, population in [('all_audited', [row for row in rows if row['status'] == 'audited']),
                              ('gate_passing', [row for row in rows if row['audit_gate_pass']])]:
        distribution[label] = {key: statistics(row.get(key) for row in population) for key in ['faces', 'welded_components_diagnostic', 'material_count']}
    dump(out / 'distributions.json', distribution)
    contact_sheet(rows, out / 'contact_sheet.jpg')
    for view_index in [1, 2]:
        contact_sheet(rows, out / f'contact_sheet_view_{view_index}.jpg', view_index)
    summary = dict(complete=True, requested_cases=len(cases), expected_cases=40, input_count_matches_40=len(cases) == 40,
                   processed_cases=len(rows), status_counts=dict(Counter(row['status'] for row in rows)),
                   audit_gate_pass=sum(row['audit_gate_pass'] for row in rows),
                   unrankable_components=sum(row['audit_gate_pass'] and row.get('welded_components_diagnostic') is None for row in rows),
                   failure_categories=dict(Counter(row.get('failure_fingerprint') for row in rows if not row['audit_gate_pass'])),
                   candidate_difficulty_counts=dict(Counter(row.get('candidate_difficulty') for row in rows if row.get('candidate_difficulty'))),
                   candidate_grade_category_cross={grade: dict(Counter(row['category'] for row in rows if row.get('candidate_difficulty') == grade)) for grade in QUOTA},
                   candidate_quota_shortfall=policy['quota_shortfall'], category_counts=dict(Counter(row['category'] for row in rows)),
                   seconds=round(time.monotonic() - started, 3), final15_selected=False, final_test_frozen=False,
                   source_assets_modified=False, downloaded_source_assets=False, source_scripts_executed=False, cpu_only=True,
                   visual_review_status='pending_main_agent_contact_sheet_review', render_views_per_asset=3,
                   framing_rule='actual PNG alpha area>=10% OR actual foreground bbox long edge>=55%; all three views')
    dump(out / 'summary.json', summary)
    dump(root / 'oxl_status.json', {**summary, 'current_case': None})
    print(json.dumps({key: summary[key] for key in ['complete', 'processed_cases', 'audit_gate_pass', 'candidate_difficulty_counts', 'candidate_quota_shortfall', 'seconds']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--blender', type=Path, required=True)
    parser.add_argument('--helper-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--timeout', type=int, default=600)
    args = parser.parse_args()
    main(args.root.resolve(), args.blender.resolve(), args.helper_dir.resolve(), args.timeout)
