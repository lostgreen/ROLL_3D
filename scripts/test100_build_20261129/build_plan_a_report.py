#!/usr/bin/env python3
"""Render compact Plan A receipts without reading build/render logs."""
import argparse
import html
import json
from pathlib import Path


def main(root, markdown):
    review = root / 'review'
    data = json.loads((review / 'evidence_summary.json').read_text())
    manual_path = review / 'manual_review.json'
    manual = json.loads(manual_path.read_text()) if manual_path.exists() else {}
    code, oxl, hssd = (data.get(k) or {} for k in ['codedata', 'oxl', 'hssd'])
    rows = [
        '# Plan A 三源验通结果 · 2026-11-29',
        '',
        '最终 100 题尚未冻结。24 条局部编辑候选仍是派生配方，尚未成为已验收任务。',
        '',
        '| 数据源 | 本轮结果 | 后续状态 |',
        '| --- | --- | --- |',
        f"| 3DCodeData | 尝试 {code.get('attempted', code.get('attempts', 0))}；自建真值通过 {code.get('accepted', sum(code.get('accepted_by_difficulty', {}).values()))} | 实际档位 {code.get('accepted_by_difficulty', {})}；缺额 {code.get('shortfalls', code.get('remaining', {}))} |",
        f"| HSSD | 已体检 {hssd.get('cases', hssd.get('completed_cases', 0))}/2 套；全屋结构通过 {hssd.get('structural_gate_pass', 0)} | 其余住宅下载仍被门禁拦截 |",
        f"| Objaverse-XL | 体检 {oxl.get('processed_cases', 0)}/40；自动门禁通过 {oxl.get('audit_gate_pass', 0)} | 暂定档位 {oxl.get('candidate_difficulty_counts', {})}；最终15例未选定 |",
        '',
        '## 3DCodeData：完整脚本重建',
        '',
        '仅使用未经修改的完整源脚本，Blender 4.5.12 CPU 构建；单例构建硬超时120秒，渲染另计。每例独立临时目录，静态限制具体危险 API 与写入路径，并运行 Python audit guard；这不是操作系统沙箱。源脚本构建、非空有限网格、已绑定的有效材质与多视角取景共同决定自动门禁。',
        '',
        '上游 GLB 与官方图不作为真值。完整脚本自身的非空非注释行数按≤250 /251–600 /≥601分档；旧 seed0_geo 代理标签另存。脚本保留自身默认随机种子，移除继承的 SEED。',
        '',
        f"主要失败指纹：`{json.dumps(data.get('codedata_failure_top', []), ensure_ascii=False)}`。环境依赖失败的早期记录已另存，不当作源数据缺陷。",
        '',
        '## HSSD：局部去重与室内机位',
        '',
        '反向重合面检测和局部焊接采用世界坐标0.1 mm；UV/颜色/材质及双侧几何检查仍有效。材质名称不能唯一定位源索引时，只有所有候选的 doubleSided/alphaMode 完全一致才确认属性值，源索引歧义仍记录。清洗门禁覆盖全屋；语义房间只限制相机范围。',
        '',
    ]
    for case in data.get('hssd_cases', []):
        rows += [f"- `{case.get('house_id')}`：清洗 {case.get('cleaned_meshes')} 个 mesh，未解 {case.get('unresolved_meshes')}；原因 {case.get('unresolved_reasons', {})}；属性冲突 {case.get('conflict_reasons', {})}；机位门禁 {case.get('camera_gate')}。"]
    rows += ['', '相机眼高1.5 m，角点及沿墙位移候选，16–24 mm镜头；全画面与边缘射线检查0.5/1 m前景遮挡。数值通过不能替代视觉验收。', '',
             '## Objaverse-XL：实测几何分档', '',
             '每例3个标准视角，实际PNG前景面积≥10%或前景bbox长边≥55%，每张均需通过。复杂度分数为 ln(1+面数)+0.2×ln(1+welded_components_diagnostic)；材质数独立展示。连通分量是几何诊断量，不能直接解释为语义部件数。档位是这40例的相对排序。', '',
             '| 档位 | 候选数 | 面数范围 | 焊接连通分量范围 | 分数范围 |', '| --- | --- | --- | --- | --- |']
    for grade, values in (data.get('oxl_difficulty_policy') or {}).get('empirical_bands', {}).items():
        rows.append(f"| {grade} | {values['count']} | {values['face_range']} | {values['welded_components_range']} | {values['score_range']} |")
    rows += ['', '## 人工复核', '', '```json', json.dumps(manual, ensure_ascii=False, indent=2), '```', '',
             '证据入口：同目录 index.html 与 evidence_summary.json；单例审计、难度表和渲染图保留在证据包中。原始资产、完整 .blend 与日志保留在 A800。']
    text = '\n'.join(rows) + '\n'
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(text)
    cards = []
    for pattern in ['hssd_camera_contact.jpg', 'hssd_side_contact.jpg', 'codedata_contact_*.jpg', 'oxl_contact_*.jpg']:
        for image in sorted(review.glob(pattern)):
            cards.append(f'<figure><figcaption>{html.escape(image.name)}</figcaption><a href="{image.name}"><img loading="lazy" src="{image.name}"></a></figure>')
    (review / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Plan A 三源验通</title><style>body{max-width:1250px;margin:32px auto;background:#f5f7fa;color:#203040;font:16px/1.6 system-ui;padding:20px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:24px;border-radius:10px}img{max-width:100%;height:auto}figure{margin:30px 0}figcaption{font-weight:600}</style><pre>' + html.escape(text) + '</pre>' + ''.join(cards))
    print(json.dumps({'markdown': str(markdown), 'html': str(review / 'index.html'), 'final_test_frozen': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--markdown', type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.markdown)
