"""Freeze a target-only filter after Agent review; never rewrite a label."""
from collections import Counter
import gzip
import hashlib
import html
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'artifacts/raw_cot_short_full_20261124'
AUDIT = BASE / 'agent_audit'
OUT = BASE / 'reviewed'
REMOTE = '/data/zgw/roll3d_short_cot_full_20261124'


def read(p):
    return json.loads(p.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


# Each lead is a diagnostic recovery. Its earlier immutable tool call, rather
# than the diagnostic's assertion alone, supplies the source-action evidence.
SCOPE = [
    ('scene_049:010', 'scene_049:011', 'exclude',
     'Y轴±90度旋转后仍按宽4/高2.6缩放，东西墙实际Y2.6/Z4，墙顶越界且墙长不足。'),
    ('scene_056:001', 'scene_056:002', 'exclude',
     '首建东西墙Y轴旋转，scale仍用(4.8,2.5)，实际Y2.5/Z4.8，穿地并越过墙顶。'),
    ('scene_063:011', 'scene_063:012', 'exclude',
     'wall_segments对X墙沿用(su,sz)缩放，局部X旋至世界Z，门窗分段宽高互换。'),
    ('scene_077:001', 'scene_077:002', 'exclude',
     'bmesh单位边长cube却按跨度/2缩放，全部box家具与房壳缩半，墙片悬空分离。'),
    ('scene_095:007', 'scene_095:008', 'exclude',
     'Y轴旋转的东西墙、前室和墙饰平面宽高互换；西墙实际Z范围-1.885到4.635。'),
    ('scene_158:005', 'scene_158:006', 'exclude',
     'size=2平面Y轴旋转后用scale(3,1.35)，东西墙实际Z6/Y2.7，穿地并越过墙顶。'),
    ('scene_065:001', 'scene_065:002', 'exclude',
     'bmesh.create_cube(size=1)却按半跨度缩放，房壳和主要box家具均缩半、互相分离。'),
    ('scene_153:002', 'scene_153:003', 'exclude',
     '座面作为join活动对象，合并后将对象原点Z归零，使六把椅子大幅穿地；Chair0世界下界-.4543。'),
    ('scene_117:010', 'scene_117:011', 'accept_warning',
     '装饰画横纵比例不佳，但短CoT忠实保留局部scale且明确比例待渲染；按轻微源噪声保留。'),
    ('scene_117:012', 'scene_117:013', 'accept_warning',
     '装饰画圆盘比例轴仍反了；局部缩放描述忠实、形状待验证，不影响房壳和主体家具，按轻微源噪声保留。'),
    ('scene_134:002', 'scene_134:003', 'keep_excluded',
     'join后椅子原点归零导致穿地，但本步原已因合同重试失败剔除，本轮不重复扣减。'),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    decisions = read(AUDIT / 'decisions.json')
    manifest = read(BASE / 'final/manifest.json')
    source = {x['sample_id']: x for x in manifest['rows']}
    idxpath = BASE / 'final/candidate_eligible_index.jsonl'
    original_lines = idxpath.read_bytes().splitlines(keepends=True)
    candidates = [json.loads(x) for x in original_lines]
    candidate_ids = {x['sample_id'] for x in candidates}
    expected = []
    for sid, lead, verdict, reason in SCOPE:
        name = lead.replace(':', '_')
        path = BASE / 'geometry_scope' / name / 'step_context_pack.json.gz'
        if not path.exists():
            path = BASE / 'review60/packages' / name / 'step_context_pack.json.gz'
        packet = json.load(gzip.open(path, 'rt'))
        past = [m['tool_calls'] for m in packet['student_messages']
                if m['role'] == 'assistant' and m.get('tool_calls')]
        assert len(past) == packet['step'] - 1, lead
        action = past[int(sid.split(':')[1]) - 1]
        normalized = json.loads(json.dumps(action))
        for call in normalized:
            a = call['function']['arguments']
            if isinstance(a, str):
                call['function']['arguments'] = json.loads(a)
        code = normalized[0]['function']['arguments']['code']
        codehash = digest(code.encode())
        evidence = AUDIT / 'source_action_evidence' / (sid.replace(':', '_') + '.json')
        dump(evidence, dict(sample_id=sid, diagnostic_lead=lead,
                            action=normalized, code_sha256=codehash,
                            note='Audit evidence only; never appended to a training prefix.'))
        decisions[sid] = dict(verdict=verdict, group='targeted', reason=reason,
                             evidence=[str(evidence.relative_to(ROOT)), lead + ' pre-decision state'],
                             source_action_code_sha256=codehash)
        expected.append(dict(sample_id=sid, code_sha256=codehash))
    dump(AUDIT / 'remote_action_checks_expected.json', expected)
    frozen = read(BASE / 'final/agent_review_sampling.json')
    assert all(s in decisions for s in frozen['random_ids'] + frozen['risk_ids'])
    removed = {s for s, d in decisions.items() if d['verdict'] == 'exclude'}
    assert removed <= candidate_ids
    kept_lines = [line for row, line in zip(candidates, original_lines) if row['sample_id'] not in removed]
    reviewed_index = OUT / 'reviewed_eligible_index.jsonl'
    reviewed_index.write_bytes(b''.join(kept_lines))
    kept = [json.loads(x) for x in kept_lines]
    assert len(kept) == len({x['sample_id'] for x in kept})
    # Exact original bytes of every retained row: no changes to record paths,
    # prompts, image ordering, labels, actions, packing metrics, or mask checks.
    assert len(kept) == len(candidates) - len(removed)
    counts = {g: dict(Counter(d['verdict'] for d in decisions.values() if d['group'] == g))
              for g in ('random', 'risk', 'targeted')}
    baseline = read(BASE / 'final/exclusion_manifest.json')
    exclusions = baseline['items'] + [dict(sample_id=s, reason='agent_confirmed_severe_source_action_geometry',
                                          evidence=decisions[s]) for s in sorted(removed)]
    assert len(exclusions) == len({x['sample_id'] for x in exclusions})
    assert len(kept) + len(exclusions) == baseline['source_count']
    cot = sorted(x['cot_tokens'] for x in kept)
    old = sum(source[x['sample_id']]['raw_cot_tokens'] for x in kept)
    stats = dict(mean=round(statistics.mean(cot), 1), median=statistics.median(cot),
                 p95=cot[(95 * (len(cot)-1)) // 100], max=max(cot),
                 short_total=sum(cot), original_total_same_ids=old,
                 reduction_pct=round(100*(1-sum(cot)/old), 2))
    summary = dict(date='2026-11-24', review_completed=True, counts=counts,
                   original_candidate_count=len(candidates), additional_excluded=len(removed),
                   retained=len(kept), scenes=len({x['scene_id'] for x in kept}),
                   excluded=len(exclusions), source_count=baseline['source_count'],
                   removed_ids=sorted(removed), cot_tokens=stats,
                   original_index_sha256=digest(idxpath.read_bytes()),
                   reviewed_index_sha256=digest(reviewed_index.read_bytes()),
                   config_sha256=manifest['config_sha256'],
                   source_manifest_hash=manifest['source_manifest_hash'],
                   no_api_checker=True, no_semantic_repair=True, no_raw_fallback=True,
                   targets_only=True, later_true_history_preserved=True,
                   candidate_records_unchanged=True, training_started=False,
                   training_release=False,
                   quality_scope='55 frozen stratified random +5 separate risk +11 source-action targets traced from diagnostic leads; not an exhaustive semantic audit.')
    dump(AUDIT / 'decisions.json', decisions)
    dump(OUT / 'quality_review_summary.json', summary)
    dump(OUT / 'exclusion_manifest.json', dict(source_count=baseline['source_count'], retained=len(kept),
         excluded=len(exclusions), items=exclusions, targets_only=True,
         discarded_steps_preserved_in_later_history=True, no_raw_fallback=True))
    dump(OUT / 'agent_review_decisions.json', {
        s: dict(exclude=d['verdict']=='exclude', **d) for s, d in decisions.items()})
    dump(OUT / 'reviewed_training_manifest.json', dict(**summary,
         index_path=REMOTE + '/reviewed/reviewed_eligible_index.jsonl',
         inherited_cpu_packing_checks='Every retained record previously passed source prefix/images/action/body/parser/loss-mask checks; review only removes index rows.',
         semantic_review='Stratified sample plus targeted source-action review, not all rows.'))
    dump(OUT / 'CURRENT_REVIEWED_INDEX.json', dict(
        index_path=REMOTE + '/reviewed/reviewed_eligible_index.jsonl',
        index_sha256=summary['reviewed_index_sha256'], retained=len(kept),
        preferred_over=REMOTE + '/candidate_eligible_index.jsonl',
        review_summary=REMOTE + '/reviewed/quality_review_summary.json',
        training_started=False, training_release=False))
    page = (BASE / 'review60/agent_review/index.html').read_text()
    page = page.replace('Agent review pending.', 'Agent review completed; see verdict in each section.')
    for sid in frozen['random_ids'] + frozen['risk_ids']:
        d = decisions[sid]
        panel = '<aside style="padding:12px;background:#eef3ff"><b>Agent: ' + html.escape(d['verdict']) + '</b><p>' + html.escape(d['reason']) + '</p><pre>' + html.escape('\n'.join(d['evidence'])) + '</pre></aside>'
        tag = '<section id="' + sid.replace(':','_') + '">'
        assert page.count(tag) == 1
        page = page.replace(tag, tag + panel)
    page = page.replace('src="images/', 'src="../review60/agent_review/images/')
    page = page.replace('../packages/', '../review60/packages/')
    page += '<h2>Additional targeted source-action review</h2>'
    for sid, _, _, _ in SCOPE:
        d = decisions[sid]
        page += '<section><h3>' + html.escape(sid + ' / ' + d['verdict']) + '</h3><p>' + html.escape(d['reason']) + '</p><pre>' + html.escape('\n'.join(d['evidence'])) + '</pre></section>'
    (AUDIT / 'review_with_verdicts.html').write_text(page)
    print(json.dumps({k: summary[k] for k in ['counts','retained','excluded','additional_excluded','scenes','cot_tokens','reviewed_index_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
