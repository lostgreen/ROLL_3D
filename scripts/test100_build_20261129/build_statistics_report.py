#!/usr/bin/env python3
"""Render a small, standalone planning report from aggregated source metadata."""
import argparse
from html import escape
import json
from pathlib import Path


def main(datafile,out,markdown):
    d=json.loads(datafile.read_text());f=d['front'];h=d['hssd'];c=d['codedata'];o=d['objaverse']
    sensitivity=f['test_geometry']['threshold_sensitivity']
    matrix=sensitivity[1]['room_counts'];geo=c['geo_script_loc_quantiles']
    text=f'''# 多域数据复杂度统计：用于重新制定配额

2026-11-29。本轮按用户最新要求转为统计，不继续下载资产、构造编辑任务或冻结 Test100。统计只使用现有索引、已有 3D-FRONT 布局和轻量公开类别/文件元数据。

## 先看结论

1. **3D-FRONT 的家具数量普遍较少，原 21 件家具门槛不适用。** test537 的物体数中位数 {f['test']['object_count_quantiles']['median']:g}、P95 {f['test']['object_count_quantiles']['p95']:g}、最大 {f['test']['object_count_quantiles']['maximum']:g}。没有一间达到 21 件。按 2% 地板面积缺口代理将非凸房型归 L3 时，L1/L2/L3 为 {matrix.get('L1',0)}/{matrix.get('L2',0)}/{matrix.get('L3',0)}；中档反而只有 {matrix.get('L2',0)} 间。此前候选选择的分配顺序不是最优解，不能拿某桶已选数量当作全池可行上限。
2. **HSSD 的主要限制是整套住宅资产大小，而非区域总数。** {h['regions']} 个区域中，只有 {h['non_sparse_regions']} 个满足至少 5 个对象原点；180MB 上限只留下 10 套不同住宅。若只按数量计算，至少容纳 20 / 28 套住宅的单套上限分别需约 {h['minimum_cap_for_20_houses_mb']:.1f} / {h['minimum_cap_for_28_houses_mb']:.1f} MB；这还没有保证每档、每房型配额。
3. **3DCodeData 可以做文本代理分层，但不能宣称测出了真实几何难度。** 212 类代表性几何脚本的 LoC 中位数 {geo['median']:g}、P95 {geo['p95']:g}、范围 {geo['minimum']:g}–{geo['maximum']:g}。按 ≤250 / 251–600 / ≥601 行得到 {c['geo_proxy_bands'].get('L1',0)}/{c['geo_proxy_bands'].get('L2',0)}/{c['geo_proxy_bands'].get('L3',0)} 类；每类仅测 seed000，不等于 12,720 个实例均已测量。
4. **Objaverse 当前无法可靠分 L1/L2/L3。** 798,438 条记录中 {o['metadata_coverage'].get('empty',0):,} 条没有标题等元数据；全池没有可直接用的面数或连通组件数。补充官方 Objaverse-LVIS 类别映射后，已取得 {o['selected_candidate_count']} 个允许协议、尺寸合格的候选，但难度仍全部未知。文件大小不是几何难度。

## 3D-FRONT：物体数与房壳拓扑分开看

| 来源池 | 房间数 | 独立住宅数 | 物体数中位数 | P95 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
'''
    for split in ['train','dev','test']:
        x=f[split];q=x['object_count_quantiles'];text+=f"| {split} | {x['rooms']} | {x['houses']} | {q['median']:g} | {q['p95']:g} | {q['maximum']:g} |\n"
    text+='''
test537 的非凸性代理：地板三角形总面积 / 凸包面积的缺口超过阈值，即视为非凸；不是视觉复杂度真值。小凹口也可能触发该规则。尚未核对墙洞、遮挡或正常室内相机可用性。

| 面积缺口阈值 | L1 房间 | L2 房间 | L3 房间 | L2 独立住宅 |
| --- | ---: | ---: | ---: | ---: |
'''
    for x in sensitivity:
        r=x['room_counts'];text+=f"| {x['concavity_deficit_threshold']:.0%} | {r.get('L1',0)} | {r.get('L2',0)} | {r.get('L3',0)} | {x['unique_houses_by_level'].get('L2',0)} |\n"
    text+='\n| test537 房型 | 房间数 | 物体数中位数 | P95 | 非凸代理 >2% |\n| --- | ---: | ---: | ---: | ---: |\n'
    for name,x in f['test_room_type_cross'].items():
        text+=f"| {name} | {x['rooms']} | {x['objects']['median']:g} | {x['objects']['p95']:g} | {x['concave_at_2pct']} |\n"
    text+='''
## HSSD：预算上限与住宅去重后的供给

区域对象数来自对象原点在区域多边形内的位置近似计数；不是网格中心、支撑层级或可见家具数。下面的每档住宅集合可能重叠，不能把各档住宅数相加。

| 单套 GLB 上限 MB | 独立住宅 | 非稀疏区域 | L1 可提供住宅 | L2 可提供住宅 | L3 可提供住宅 |
| --- | ---: | ---: | ---: | ---: | ---: |
'''
    for x in h['size_cap_sensitivity']:
        if x['cap_mb'] not in [180,200,250,300,320,350,400,500]:continue
        q=x['houses_by_level'];text+=f"| {x['cap_mb']} | {x['unique_houses']} | {x['regions']} | {q.get('L1',0)} | {q.get('L2',0)} | {q.get('L3',0)} |\n"
    text+=f'''
统计包含源库全部语义区域，含室外和其他区域；“非稀疏”不等于已通过室内房型筛选。非稀疏区域的对象原点数：中位数 {h['object_origin_count_quantiles_nonsparse']['median']:g}，P95 {h['object_origin_count_quantiles_nonsparse']['p95']:g}，最大 {h['object_origin_count_quantiles_nonsparse']['maximum']:g}。整套住宅 GLB 大小中位数 {h['scene_glb_mb_quantiles']['median']:.1f}MB，P95 {h['scene_glb_mb_quantiles']['p95']:.1f}MB。源库权限、真实网格区域包含关系、相机可用性还需后续体检。

## 3DCodeData：代表脚本分布

| 指标 | 完整材质脚本 | 几何脚本 |
| --- | ---: | ---: |
'''
    for label,key in [('最短','minimum'),('P25','p25'),('中位数','median'),('P75','p75'),('P95','p95'),('最长','maximum')]:
        text+=f"| {label} LoC | {c['full_script_loc_quantiles'][key]:g} | {geo[key]:g} |\n"
    text+='''
LoC 只统计非空、非纯注释行；helper、材质和展开常量都可能使代码变长。官方 212 题的 generator/seed 列表已核对，候选使用 10–50 的非零 seed，精确 generator+seed 无交集；生成器本身仍与官方基准同源，不能说是类别 OOD。

## Objaverse：当前可用字段与未知项

- 可用：来源、协议、UID、GLB 内容哈希；Smithsonian 提供标题，Sketchfab 注释大部分没有标题。
- 本次仅对 LVIS 类别映射后的候选查询了文件大小；30 个候选的尺寸是有意筛选样本，不能外推全池。
- 未测：面数、独立连通组件数、材质与贴图有效性、主体可见面积、是否可程序化复刻。
- 没有把未知难度按配额平均分成三档；没有下载或导入这些 GLB。

## 当前阶段与重新定计划的依据

原计划按现有代理规则初选了 116 条候选记录，存在 23 个候选缺额；它们含重建与配对编辑记录，并非 116 个独立已验收任务。已知资产清单去重后约 1.92GB，完整 Test100 的预算仍不完整，且本轮资产下载为 0。

重新定计划时，建议先确定三项：① 将“物体数量、房壳拓扑、编辑动作复杂度”作为独立轴，避免有小凹口就整体归最高难度；② HSSD 按整体下载成本设置上限，再分住宅与房型配额；③ Objaverse 先少量实测网格，再制定组件/面数分档。这里先提供统计依据，不改动用户原配额或冻结新的测试集。

完整数值：同目录的 `complexity_statistics.json`；537 间房的几何代理表：`front_test537_floor_features.jsonl`。原始冻结 split、训练数据和评测名单均未修改。没有启动 Stage 2/3、渲染或 API 标注。
'''
    markdown.parent.mkdir(parents=True,exist_ok=True);markdown.write_text(text)
    # Small, offline threshold explorer. Only aggregated data is embedded.
    payload=json.dumps(d,ensure_ascii=False).replace('<','\\u003c')
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>多域数据复杂度统计</title><style>
body{font:15px/1.7 system-ui,-apple-system,"PingFang SC",sans-serif;background:#f4f6f8;color:#203040;margin:0}main{max-width:1120px;margin:auto;padding:30px 22px}h1{font-size:27px}h2{font-size:21px;margin:0 0 12px}.note{color:#566575}.box{background:white;border:1px solid #dce3e9;border-radius:12px;padding:22px;margin:20px 0}.cols{display:grid;grid-template-columns:1fr 1fr;gap:20px}.cols .box{margin:0}table{border-collapse:collapse;width:100%;margin:14px 0}td,th{padding:8px 10px;text-align:left;border-bottom:1px solid #e4e9ed}th{background:#eef3f6}select{font:inherit;padding:5px 10px}.barrow{display:flex;align-items:center;gap:10px;margin:10px 0}.barrow span:first-child{width:48px}.bar{height:20px;border-radius:4px;background:#39748b}.track{flex:1;background:#edf2f5}.badges{display:flex;gap:10px;flex-wrap:wrap}.badge{padding:6px 13px;border-radius:20px;background:#e4eff3}small{color:#566575}@media(max-width:750px){.cols{grid-template-columns:1fr}main{padding:18px 12px}td,th{padding:6px;font-size:13px}}</style>
<main><h1>多域数据复杂度统计</h1><p class="note">2026-11-29 · 用于重新制定计划 · 原配额保持原样</p>
<div class="badges"><span class="badge">0 资产下载</span><span class="badge">未冻结 Test100</span><span class="badge">未知项保留未知</span></div>
<section class="box"><h2>先看四个约束</h2><div id="findings"></div></section>
<div class="cols"><section class="box"><h2>3D-FRONT：非凸阈值会改变分档</h2><label>地板面积缺口阈值 <select id="floorThreshold"></select></label><div id="floorBars"></div><p id="floorNote"></p><small>三角形面积与凸包的差异是非凸性代理；不是视觉复杂度，也没有测量室内机位遮挡。</small></section>
<section class="box"><h2>HSSD：调高上限能留下多少住宅</h2><label>整套 GLB 上限 <select id="sizeThreshold"></select></label><div id="hssdTable"></div><small>1 套住宅最多取 1 个区域。各档住宅集合可重叠，不能直接相加。</small></section></div>
<section class="box"><h2>3D-FRONT：三个冻结来源池</h2><div id="frontTable"></div></section>
<section class="box"><h2>test537 房型明细</h2><div id="roomTable"></div></section>
<section class="box"><h2>3DCodeData：212 类代表几何脚本</h2><div id="codeBars"></div><div id="codeTable"></div><small>每类仅测 seed000；代码行数受 helper、材质、展开常量影响，不能代表全部 12,720 实例的网格复杂度。</small></section>
<section class="box"><h2>Objaverse：类别可补充，几何难度仍未知</h2><div id="oxlTable"></div><p>全池缺少统一面数、连通组件数。30 个按协议、类别、文件大小筛出的候选，全部保留“难度未知”。</p></section>
<section class="box"><h2>接下来讨论什么</h2><p>物体数量、房壳拓扑与编辑动作复杂度是否分轴；HSSD 用多大的单套预算；Objaverse 小样网格体检后如何定档。当前 116 条初选是诊断材料，含配对编辑记录，不是已验收的测试题。</p><p class="note">详细口径与统计表见同目录的 complexity_statistics.json 和 Markdown 报告。</p></section></main>
<script>const D=__DATA__;const $=id=>document.getElementById(id);const fmt=x=>Number(x).toLocaleString('zh-CN',{maximumFractionDigits:1});
const table=(head,rows)=>'<table><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>';
const bars=(id,obj)=>{const max=Math.max(...Object.values(obj),1);$(id).innerHTML=Object.entries(obj).map(([k,v])=>'<div class="barrow"><span>'+k+'</span><div class="track"><div class="bar" style="width:'+100*v/max+'%"></div></div><b>'+fmt(v)+'</b></div>').join('')};
const F=D.front,H=D.hssd,C=D.codedata,O=D.objaverse;
$('findings').innerHTML='<p><b>3D-FRONT：</b>test537 家具数中位数 '+fmt(F.test.object_count_quantiles.median)+'，最大 '+fmt(F.test.object_count_quantiles.maximum)+'；没有 ≥21 件的房间。</p><p><b>HSSD：</b>180MB 上限只有 10 套住宅；至少覆盖 28 套的单套上限约 '+fmt(H.minimum_cap_for_28_houses_mb)+'MB，尚未保证各档配额。</p><p><b>CodeData：</b>代表几何脚本 LoC 中位数 '+fmt(C.geo_script_loc_quantiles.median)+'，可做文本长度分层。</p><p><b>Objaverse：</b>'+fmt(O.metadata_coverage.empty)+' 条记录缺标题等元数据，不能直接从索引分几何难度。</p>';
F.test_geometry.threshold_sensitivity.forEach((x,i)=>{$('floorThreshold').add(new Option(Math.round(100*x.concavity_deficit_threshold)+'%',i))});$('floorThreshold').value=1;
const renderFloor=()=>{const x=F.test_geometry.threshold_sensitivity[$('floorThreshold').value];bars('floorBars',x.room_counts);$('floorNote').textContent='L2 可用独立住宅：'+x.unique_houses_by_level.L2+'。原室内两桶目标合计需要 14 个 L2 房间，且住宅互斥。'};$('floorThreshold').onchange=renderFloor;renderFloor();
H.size_cap_sensitivity.forEach((x,i)=>$('sizeThreshold').add(new Option(x.cap_mb+' MB',i)));const renderHssd=()=>{const x=H.size_cap_sensitivity[$('sizeThreshold').value];$('hssdTable').innerHTML=table(['指标','数量'],[['独立住宅',x.unique_houses],['非稀疏区域',x.regions],['可提供 L1 的住宅',x.houses_by_level.L1||0],['可提供 L2 的住宅',x.houses_by_level.L2||0],['可提供 L3 的住宅',x.houses_by_level.L3||0]])};$('sizeThreshold').onchange=renderHssd;renderHssd();
$('frontTable').innerHTML=table(['来源池','房间','住宅','对象数 P50','P95','最大'],['train','dev','test'].map(k=>[k,F[k].rooms,F[k].houses,fmt(F[k].object_count_quantiles.median),fmt(F[k].object_count_quantiles.p95),fmt(F[k].object_count_quantiles.maximum)]));
$('roomTable').innerHTML=table(['房型','房间','对象数 P50','P95','非凸代理 >2%'],Object.entries(F.test_room_type_cross).map(([k,x])=>[k,x.rooms,fmt(x.objects.median),fmt(x.objects.p95),x.concave_at_2pct]));
bars('codeBars',C.geo_proxy_bands);$('codeTable').innerHTML=table(['几何脚本 LoC','数值'],['minimum','p25','median','p75','p95','maximum'].map(k=>[k,fmt(C.geo_script_loc_quantiles[k])]));
$('oxlTable').innerHTML=table(['元数据指标','数量'],[['总对象',fmt(O.indexed_objects)],['空 metadata',fmt(O.metadata_coverage.empty)],['带标题',fmt(O.metadata_coverage.title_present)],['本轮尺寸合格候选',O.selected_candidate_count],['难度已知',O.selected_difficulty_known]]);
</script></html>'''.replace('__DATA__',payload)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(html)
    print(json.dumps({'html':str(out),'markdown':str(markdown),'html_bytes':out.stat().st_size},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--html',type=Path,required=True);p.add_argument('--markdown',type=Path,required=True)
    a=p.parse_args();main(a.data,a.html,a.markdown)
