#!/usr/bin/env python3
"""Small review artifacts from pilot receipts, excluding original asset payloads."""
import argparse
from html import escape
import json
from pathlib import Path


def main(root,remote_root,markdown):
    summary=json.loads((root/'v2_summary.json').read_text())
    download=json.loads((root/'pilot/download_status.json').read_text())
    audit=json.loads((root/'pilot/audit_summary.json').read_text())
    results=json.loads((root/'pilot/audit_results.json').read_text())
    review=json.loads((root/'pilot/manual_review.json').read_text())
    lines=['# MultiDomain v2：小批资产试验','',
        f"v2 已选 {summary['candidates']} 条候选，六桶缺额全部为 0。去重后清单所列外部源文件预计下载 {summary['expected_asset_gb']:.3f}GB，其中 HSSD {summary['hssd_gb']:.3f}GB。HSSD 权限探针返回 HTTP{summary['hssd_access']['status']}。这些是源文件体积，不是整个数据集落盘体积；既有 FRONT 资产、后续派生 .blend、图像和中间文件需另记磁盘占用。",'',
        '候选配额：FRONT 剖切 18、自然视角 18，HSSD 26，CodeData 21，Objaverse 40，局部编辑配方 24。FRONT 两桶 house_id 互斥、各覆盖 4 类房型、卧室占比均为 33.3%，各桶 L2/L3 的 non_convex 比例均落在 30%–50%。编辑配方仅为待构造记录。','',
        f"本次仅实际下载 {download['case_count']} 例、{download['verified_files']} 个文件、{download['verified_bytes']/1e6:.1f}MB；全部校验上游内容哈希。未下载完整候选池，未冻结最终 100 题，也未构造局部编辑题。",'',
        f"Blender CPU 体检共 {audit['asset_variants']} 个 GLB 变体，状态：{audit['status_counts']}；自动预览门槛通过 {audit['render_pass']} 个。小样优先选择体积较小的资产用于验通流程，不能外推总体质量或复杂度分布。",'',
        '**自动预览门槛只检查数值、非黑屏、图像变化与取景占比，不是样本质量验收。当前没有冻结任何正式题目。**','',
        '## 人工核查发现','',
        '| 来源 | 已核实的现象 | 处理建议 |','| --- | --- | --- |']
    for finding in review['findings']:
        lines.append(f"| {finding['source']} | {finding['observation']} | {finding['next_action']} |")
    lines+=['','## 逐资产实测','',
        '| 来源 | 资产 | 面数 | 原始连通分量 | 材质数 | 缺失/无效图片载荷 | 自动预览门槛 |',
        '| --- | --- | ---: | ---: | ---: | ---: | --- |']
    cards=[]
    for x in results:
        name=Path(x['asset']).stem
        lines.append(f"| {x['source']} | {name} | {x.get('faces','—')} | {x.get('components','—')} | {x.get('materials','—')} | {x.get('missing_images','—')} | {x.get('render_pass',False)} |")
        images=''
        for r in x.get('renders',[]):
            relative=Path(r['path']).relative_to(remote_root)
            images+=f'<img loading="lazy" src="{escape(str(relative))}" alt="{escape(name)}">'
        detail={k:v for k,v in x.items() if k not in ['renders','audit_path']}
        cards.append('<article><h2>'+escape(x['source']+' / '+name)+'</h2>'+images+'<pre>'+escape(json.dumps(detail,ensure_ascii=False,indent=2))+'</pre></article>')
    lines+=['','## 解释与局限','',
        '- 连通分量是网格拓扑测量，材质切分、UV 接缝、顶点复制会影响结果；另保存位置焊接后的诊断值，均不等于“语义部件数”。',
        '- HSSD 的区域计数是导入后 mesh 对象包围盒中心的数量，不直接当成家具实例数；场景节点粒度需要另行核实。',
        '- 表中 HSSD 面数与连通分量统计的是整套住宅 GLB，不是选中区域的几何复杂度，不能据此给房间定档。',
        '- HSSD 正常室内视角可能被墙面填满，不套用单物体的透明背景占比门槛。机位搜索只作为诊断，不代表最终相机协议已验收。',
        '- CodeData 使用所选 seed 自己的几何脚本重新统计 LoC；源脚本没有执行，GLB 和脚本的对应关系仍需检查。',
        '- LoC 只作脚本文本难度代理，不保证网格面数或可见几何复杂度单调递增。该小样中 L3 Cabinet 的面数低于 L2 LiteDoor。',
        '- 贴图检查从 GLB 中提取被引用的图片载荷并用 Pillow.verify 校验；内嵌图片延迟加载的 has_data=False 不记作缺失。载荷存在不代表材质和渲染效果正确。',
        '- Objaverse 暂只记录实测值和这 5 例之间的复杂度排序；不把极小样本分位数直接升级为完整基准的固定难度阈值。','',
        '## 所选 seed 的脚本复核','',
        '| 实例 | seed000 家族代理档 | 实际 seed 几何 LoC | 实际文本档 |','| --- | --- | ---: | --- |']
    seen=set()
    for x in results:
        if x['source']=='3DCodeData' and x['case_id'] not in seen and x['status']=='audited':
            seen.add(x['case_id']);lines.append(f"| {Path(x['asset']).stem.removesuffix('_geo')} | {x['family_proxy_grade']} | {x['selected_seed_geo_loc']} | {x['selected_seed_loc_grade']} |")
    lines+=['','## 建议的下一步','',
        '1. 保留 v2 的候选规则；继续小批抽检，暂不将 0 候选缺额解释为 0 资产缺陷。',
        '2. HSSD 先确定可信的材质渲染与室内机位协议；CodeData 增加参考图、完整/几何脚本和 GLB 的实例一致性门禁。',
        '3. Objaverse 在完整 40 例体检后再切分难度；细长主体使用带告警的专门取景判据，避免把低面积占比直接判作残模。',
        '4. 两类室内母本通过体检后，再派生局部编辑题。','',
        '远端根目录：`'+str(remote_root)+'`。完整自动证据见 `pilot/audit_results.json`、人工判定见 `pilot/manual_review.json`。']
    markdown.parent.mkdir(parents=True,exist_ok=True);markdown.write_text('\n'.join(lines)+'\n')
    finding_html=''.join('<li><strong>'+escape(x['source'])+'</strong>：'+escape(x['observation'])+' '+escape(x['next_action'])+'</li>' for x in review['findings'])
    diagnostics='<article><h2>配对与材质诊断</h2><p>中性材质仅用于定位异常，不能充当原材质已经修好的证明。</p><img src="pilot/diagnostics/rug_pair_contact.jpg" alt="Rug 官方参考与两个 GLB 对照"><img src="pilot/diagnostics/hssd_material_contact.jpg" alt="HSSD 原材质与中性材质对照"></article>'
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>v2 小批资产体检</title><style>body{font:15px/1.6 system-ui;background:#f2f5f7;color:#21313e;margin:0}main{max-width:1160px;margin:auto;padding:24px}article{background:white;border:1px solid #dbe3e8;border-radius:10px;padding:18px;margin:20px 0}h1{font-size:26px}h2{font-size:18px}img{max-width:46%;height:auto;margin:8px;background:#dfe5ea}pre{font:12px/1.5 monospace;white-space:pre-wrap;overflow-wrap:anywhere}p{max-width:900px}</style><main><h1>v2 小批资产体检</h1><p>147 条候选 / 0 缺额；实际仅下载 10 例。此页为导入与渲染诊断，不是最终测试集。</p><p>自动体检 '+str(audit['asset_variants'])+' 个 GLB 变体，预览门槛通过 '+str(audit['render_pass'])+' 个。连通分量不等于语义部件；HSSD 区域 mesh 计数不等于家具实例数。</p><article><h2>人工核查：不能直接入库的问题</h2><ul>'+finding_html+'</ul></article>'+diagnostics+''.join(cards)+'</main></html>'
    (root/'pilot_report.html').write_text(page)
    print(json.dumps({'report':str(markdown),'html':str(root/'pilot_report.html'),'asset_variants':len(results)},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--remote-root',type=Path,required=True);p.add_argument('--markdown',type=Path,required=True)
    a=p.parse_args();main(a.root,a.remote_root,a.markdown)
