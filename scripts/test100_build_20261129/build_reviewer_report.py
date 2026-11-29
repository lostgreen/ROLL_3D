#!/usr/bin/env python3
"""Local/remote review page from concise findings and existing diagnostic images."""
import argparse
from html import escape
import json
from pathlib import Path


def main(root):
    follow=root/'pilot/reviewer_followup'
    findings=json.loads((follow/'review_findings.json').read_text())
    metrics=json.loads((follow/'door_roi_metrics.json').read_text())
    table='<table><tr><th>对照分支</th><th>左门黑像素</th><th>右门黑像素</th></tr>'
    for k,row in metrics.items():table+=f'<tr><td>{escape(k)}</td><td>{row["left"]["black_fraction"]:.2%}</td><td>{row["right"]["black_fraction"]:.2%}</td></tr>'
    table+='</table>'
    def img(file,label):
        path='pilot/reviewer_followup/'+file
        assert (root/path).is_file()
        return '<figure><img loading="lazy" src="'+escape(path)+'"><figcaption>'+escape(label)+'</figcaption></figure>'
    content='<article><h2>HSSD：同一 mesh 内的反向重合面</h2><p>两扇门各含24对重合反向三角面。0.1mm局部焊接使64顶点/48面变16顶点/24面，黑三角消失；法线修复和单纯BMesh往返无效。没有隐藏对象。</p><p>只验证了一个住宅的两扇门。未做引擎间对照；额外Apply Scale分支未消除world负行列式，不能用来排除负变换参与。清理候选规则应先检测重合，再处理副本和检查材质/UV/多机位。</p>'
    content+=img('hssd_intervention_contact.jpg','原始 → 清法线并重算 → 焊点/去重；固定原机位和材质')
    content+=img('hssd_ablation_contact.jpg','补充单变量对照。Apply Scale未移除world负行列式，不计作有效负变换隔离实验。')+table+'</article>'
    content+='<article><h2>CodeData：材质未携带与源配对</h2><p>三个完整脚本都有材质创建和绑定；5个不同GLB的原始JSON中materials/textures/images均为0。具体上游导出过程仍未知。</p>'
    for name,note in [('Rug_027','确认形状错配：完整GLB矩形，geo与官方图椭圆。'),('LiteDoor_040','参考为长横推杆；GLB两面的小钮和分格不同，不能仅归因于材质缺失。'),('Cabinet_033','外壳近似；GLB无透明材质使前面不透明，内部结构对应仍未确认。')]:
        content+='<h3>'+name+'</h3><p>'+note+'</p>'+img(name+'_reference_glb.jpg','4张官方参考与导入GLB；不是配准后的同机位图')
        if name!='Rug_027':content+=img(name+'_turntable.jpg','GLB四个方位，检查正反面；相机未与官方图配准')
    content+='</article><article><h2>原始材质诊断与机器证据</h2><figure><img src="pilot/diagnostics/hssd_material_contact.jpg"><figcaption>前轮原材质/中性材质对照：替换材质不足以消除黑三角。</figcaption></figure><figure><img src="pilot/diagnostics/rug_pair_contact.jpg"><figcaption>前轮Rug配对对照。</figcaption></figure><p><a href="pilot/reviewer_followup/review_findings.json">当前结论JSON</a> · <a href="pilot/reviewer_followup/hssd_weld_topology.json">重合面证据</a> · <a href="pilot/reviewer_followup/codedata_material_pairing.json">材质静态核验</a></p></article>'
    issue_path=follow/'public_issue_review.json'
    if issue_path.exists():
        issues=json.loads(issue_path.read_text());content+='<article><h2>公开文档与Issue核查</h2>'
        for item in issues['sources']:content+='<p><a href="'+escape(item['url'],quote=True)+'">'+escape(item['title'])+'</a>：'+escape(item['finding'])+'</p>'
        content+='<p>'+escape(issues['conclusion'])+'</p></article>'
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HSSD / CodeData定位对照</title><style>body{font:15px/1.7 system-ui;background:#eef2f5;color:#20313f;margin:0}main{max-width:1180px;margin:auto;padding:24px}article{background:white;padding:22px;margin:20px 0;border-radius:10px;border:1px solid #d9e1e7}h1{font-size:28px}h2{font-size:21px}figure{margin:18px 0}img{max-width:100%;height:auto;display:block}figcaption{color:#516574;font-size:13px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid #d9e1e7;padding:8px;text-align:left}</style><main><h1>HSSD / CodeData：定位与清理对照</h1><p>2026-11-29 · A800 · Cycles CPU · 既有资产 · 原始文件未改动。此页是局部诊断，不是全库清洗验收。</p>'+content+'</main></html>'
    path=root/'reviewer_followup_report.html';path.write_text(page)
    print(json.dumps({'report':str(path),'findings_scope':findings['scope']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
