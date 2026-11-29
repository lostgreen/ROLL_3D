"""Isolated v3 experiment; the default common.py/v2 artifacts stay unchanged."""
import argparse
import copy
from pathlib import Path
import shutil
import sys

import common

EXPECTED_SYSTEM_SHA = 'b5f813040f4296c09b4bd91e7c6236552b12a3853cb63f0c7aeb082e76f96b7f'
RUBRIC = {
    'version': 'semantic_and_spatial_v3_v1',
    'blocking_factual': ['input_action_mismatch', 'future_or_private_leak',
        'action_relevant_direction_number_object_error', 'unseen_render_result_as_fact',
        'unknown_state_or_camera_as_fact', 'false_geometry_derivation'],
    'important_quality': ['missing_needed_reference_camera_assignment_bridge',
        'unsupported_spatial_bridge', 'critical_premise_removed'],
    'nonblocking': ['irrelevant_ambiguous_background_name', 'redundant_wording',
        'locally_repairable_sidecar_link_or_layout'],
    'spatial_gate': 'For each A and spatial B: reference+visible feature, actual camera orientation, action assignment; explicitly provisional when ambiguous. Do not certify visibility from camera basis alone.',
    'first_pass_denominator': 11,
    'repair_budget_per_item': 1,
    'reviewer': 'main_agent; not human review',
    'compare_v2': 'Keep historical v2 decisions immutable; report factual acceptance and spatial quality separately under this rubric. Do not attribute rubric changes to model improvement.',
}


def configure():
    prompt = common.ROOT/'artifacts/raw_cot_short_plan_design_20261123/prompt_v3_review/system_prompt_v3_draft.txt'
    assert common.sha(prompt) == EXPECTED_SYSTEM_SHA, 'Reviewed v3 draft changed'
    baseline = copy.deepcopy(common.CONFIG)
    common.OUT = common.BASE_OUT/'prompt_v3'
    common.SYSTEM = prompt.read_text()
    common.CONFIG = dict(baseline, prompt_version='short_cot_prompt_v3',
        system_sha256=EXPECTED_SYSTEM_SHA)
    assert {k:v for k,v in baseline.items() if k not in ['prompt_version','system_sha256']} == {
        k:v for k,v in common.CONFIG.items() if k not in ['prompt_version','system_sha256']}
    return baseline


def initialize(baseline):
    out = common.OUT; out.mkdir(parents=True, exist_ok=True)
    parent = common.BASE_OUT/'prompt_v2'
    original = common.read(parent/'pilot_manifest.json')
    assert original['config_sha256'] == common.digest(baseline)
    packages = out/'packages'
    if not packages.exists(): packages.symlink_to('../packages', target_is_directory=True)
    assert packages.resolve() == (common.BASE_OUT/'packages').resolve()
    receipt = dict(prompt_version='short_cot_prompt_v3', source_manifest_sha256=common.sha(parent/'pilot_manifest.json'),
        source_config_sha256=common.digest(baseline), config_sha256=common.digest(common.CONFIG),
        system_sha256=EXPECTED_SYSTEM_SHA, validator_sha256=common.sha(Path(__file__).with_name('validate.py')),
        rubric=RUBRIC, rubric_sha256=common.digest(RUBRIC), ids=original['small_batch']['ids'],
        images_messages_actions_unchanged=True, camera_audit_not_added_to_api=True,
        complete_76_api_rewrite_authorized_by_this_entrypoint=False, training_release=False)
    for row in original['small_batch']['rows']:
        packet=common.read(packages/row['sample_id'].replace(':','_')/'step_context_pack.json')
        assert common.digest(packet)==row['packet_sha256']
    frozen=out/'v3_frozen_receipt.json'
    if frozen.exists():assert common.read(frozen)==receipt, 'Experiment receipt is immutable'
    else:common.dump(frozen,receipt)
    manifest=copy.deepcopy(original)
    manifest.update(config_sha256=common.digest(common.CONFIG),parent_manifest_sha256=receipt['source_manifest_sha256'],
        prompt_version='short_cot_prompt_v3',packages_shared_readonly=True,
        comparison_rubric_sha256=common.digest(RUBRIC))
    for name,value in [('pilot_manifest.json',manifest),('rewrite_config.json',common.CONFIG),('comparison_rubric.json',RUBRIC)]:
        path=out/name
        if path.exists():assert common.read(path)==value
        else:common.dump(path,value)
    system=out/'rewrite_system.txt'
    if system.exists():assert system.read_text()==common.SYSTEM
    else:system.write_text(common.SYSTEM)
    snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
    hashes={}
    for src in sorted(Path(__file__).parent.glob('*.py')):
        dst=snapshot/src.name
        if dst.exists():assert common.sha(dst)==common.sha(src), 'Source snapshot changed: '+src.name
        else:shutil.copy2(src,dst)
        hashes[src.name]=common.sha(src)
    common.dump(out/'source_snapshot_hashes.json',hashes)
    print(__import__('json').dumps(dict(stage='v3_frozen',samples=len(receipt['ids']),
        system_sha256=EXPECTED_SYSTEM_SHA,validator_sha256=receipt['validator_sha256'],student_inputs_unchanged=True)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['init','rewrite','export','review-repair'])
    parser.add_argument('remaining',nargs=argparse.REMAINDER);args=parser.parse_args()
    baseline=configure()
    if args.stage=='init':initialize(baseline);return
    frozen=common.read(common.OUT/'v3_frozen_receipt.json')
    assert frozen['config_sha256']==common.digest(common.CONFIG)
    assert frozen['validator_sha256']==common.sha(Path(__file__).with_name('validate.py'))
    sys.argv=[sys.argv[0]]+args.remaining
    module=__import__({'rewrite':'rewrite','export':'export_review','review-repair':'review_repair'}[args.stage])
    module.main()


if __name__=='__main__':main()
