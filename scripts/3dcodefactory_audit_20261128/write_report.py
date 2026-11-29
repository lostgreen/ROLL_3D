#!/usr/bin/env python3
"""Build compact Chinese report and self-contained browser from corrected audit artifacts."""
import base64,collections,gzip,html,json,pathlib,statistics
ROOT=pathlib.Path(__file__).resolve().parents[2];R=ROOT/'artifacts/3dcodefactory_audit_20261128/results';D=ROOT/'weekly_report/1202/doc';D.mkdir(parents=True,exist_ok=True)
def load(n):return json.loads((R/n).read_text())
S=load('summary_100.json');A=load('aggregate.json');E=load('strict_error_aggregate.json');P=load('step_length_aggregate.json');C=load('compaction_aggregate.json');F=load('file_operations_100.json');FR=load('sampling_frame_and_correction.json');receipt=load('download_receipt.json');cards=load('strict_review_cards_100.json');packets=load('strict_deep_packets.json');strict=load('strict_error_stats_100.json');M=A['metrics'];N=lambda n:f'{n:,.0f}';tools=sum((collections.Counter(s['tool_names']) for s in S),collections.Counter());presence=lambda k:sum(s['tool_names'].get(k,0)>0 for s in S);tot=M['unique_text_tokens']['sum'];rat=lambda k:sum(s[k] for s in S)/tot*100
cases={
19:('环境探测后选择稳健API','容器船：查询 HydraRenderEngine.bl_idname 出现 AttributeError，随后转用场景 RNA 的 engine 枚举。该片段是能力探测与适应环境的正例，不能算建模质量失败。后续相机/船体方向推演具有任务内容；是否每段都必要仍未验证。','before-0 m28→m30','探测与恢复；无坏CoT结论'),
25:('有限假说后更换实现','晶洞：inspect.signature 无法读取内置 multi_fractal 的签名；Teacher 随后选择手工叠加 noise，明确岩洞法向与闭合表面的建模方案。这类交互减少未知API风险。下一调用是 TaskCreate，单看工具名称会漏掉此前规划的作用。','before-0 m29及后续决策','合理探索；恢复结果需后续执行确认'),
55:('长空间推演、真实代码错与简短恢复并存','马戏篷/人物场景累计超过2M文本tokens。ValueError: Too many dimensions: 4 > 3 后打印数组shape，确认多出一个维度；另一次读取参考图失败后，15-token思考识别 cwd 已改变，改回绝对工作路径并成功。长段还讨论舞台投影、人物左右侧与遮挡；观察图保留总体构图，但材质和人物造型仍有明显近似。不能据此认定所有长推演必要，也不能靠缩短CoT修复源代码。','before-0 m44→m46/m47；m63→m65/m66；m299','F7源代码缺陷有证据；cwd恢复有效；F1/F2必要性未定'),
42:('依赖探测与持久文件状态','甲壳虫汽车：scipy 不可用后采用 NumPy/PIL 路线。相同call-ID的压缩桥接副本删除了 cd /workspace/output &&，思考内容保持一致；这说明恢复依赖工作目录状态。观察图中车辆与道路构图得到重建，并保留任务要求的Monet式色块与风格化特征；应按该画风评价，不能把照片偏差直接判为错误，也无法从单张图判全部交付是否通过。','before-0 m33及后续；同call-ID桥接对照','环境适应；压缩状态改写；空间误差归因未知'),
70:('诊断工具提供信息，也会留下未解问题','吊机平台：页面准备超时后发现 b.clone is not a function，Teacher 先补抓错误stack以定位数组/Vector3不匹配。随后截图30s超时，推测2064 draw calls过高并合并静态网格；后续仍有截图超时，转向帧时间与截图行为探测。推理提出可检验假说并缩小问题，但“做过优化”不能直接当作问题已解决。','before-0 m83、m110、m113及各自后续','F7类型错误；性能恢复候选；保留未解反例'),
77:('渲染预算与代码查询共同作用','工厂流水线：Page.screenshot 超时，Teacher 记录约2.7 FPS与28s启动，提出暂停动画与优化，再查 Raycaster 实现。一次 grep 无输出并不自动是模型错误；应区分查询没命中、场景代码异常与渲染器性能。','before-0 m117及后续','性能诊断；后续非错误反馈不等于语义修复'),
90:('替代性轻量查询','食物静物：环境没有 PIL，后续用标准库 struct 读取PNG宽高并检查本地vendor，避免为取得尺寸而安装额外包。环境探测返回非零后仍产生有效推进，不能把这一段归为坏CoT。观察图能辨识主要物件，食品材质和构图保真度需另评。','before-0 m9及后续','合理环境适应；轻量替代'),
94:('文件路径恢复与离线依赖','石椅/洞口场景：不存在的 /opt/code3d/tools 路径导致 ls 非零，随后从实际 /workspace/vendor 复制依赖并获得目录反馈。后续场景观察图可辨识石椅与洞口，但不能靠文件存在推断几何或视觉已达标。','before-0 m15及后续','文件查询恢复；视觉质量仍需独立验证')}
case_lines=[]
for n,(title,body,loc,label) in cases.items():
 s=next(x for x in S if x['sample']==n);case_lines.append(f'### Case {n:03d}｜{title}\n\n{s["backend"]}，{N(s["unique_text_tokens"])} 去重文本tokens，{s["unique_calls"]}次调用。{body}\n\n证据：`{s["group"]}`，`{loc}`（消息索引从0计）。审核标签：{label}。\n')
step_labels={'code_edit_candidate':'代码编辑候选','execution_planning_other':'执行/规划/其他','read_query_candidate':'轻观察/查询候选','recovery_next_decision':'错误观测后下一决策'}
step_rows='\n'.join(f'| {step_labels[k]} | {v["n"]:,} | {v["P50"]:,} | {v["P95"]:,} | {v["max"]:,} |' for k,v in P['by_category'].items())
tool_rows='\n'.join(f'| {k} | {tools[k]:,} | {presence(k)}/100 |' for k in ['Bash','Read','Edit','Write','TaskCreate','TaskUpdate'])
errcats=sum((collections.Counter(x['categories']) for x in strict),collections.Counter())
table='\n'.join(f'| {s["sample"]:03d} | {s["backend"]} | {s["length_stratum"]} | {N(s["unique_text_tokens"])} | {s["unique_assistant_turns"]} | {s["unique_calls"]} | {s["strict_error_bearing_observations"]} |' for s in S)
report=f'''# 3DCodeFactory公开轨迹审计：修正后100例

更新：2026-11-28。实际下载并解析12个随机分片，审计60条Blender、40条Three.js主轨迹。**累计长轨迹主要包含真实多步思考与代码交互；单步CoT的中位数远低于累计长度。这些观测提示应同时研究文件编辑、诊断与状态恢复，不能把累计长简单归为冗余CoT。**

## 数据、抽样与可恢复性

官方HF revision `{receipt['hf_revision']}`，401分片共302,582,627,266字节，数据卡声明Apache-2.0。实下载 **8,888,876,210字节**（约8.89GB），12片均同时匹配LFS SHA256与官方SHA256SUMS。源代码commit `{receipt['github_commit']}`。本轮未执行数据内代码、未启动GPU训练或新语义API。

12片包含893个JSONL派生记录、193个源组，对应164个任务族（同族可含main/extra_text变体）；最终100例来自100个独立任务族。源组包括186个压缩族、6个完整无压缩主轨迹、1个子Agent片段。排除该子片段后为192个主候选；未发现主候选因分片边界缺段。最终100例为94个压缩族+6个whole，保持60/40平台配比。样本按固定seed20261128取随机分片并覆盖长度档；修正seed20261129将6个whole加入同平台短档。不同任务按源族去重，未把compact_task和recovery当独立建模任务。**这是非自加权案例样本，结论限定到本次公开发布子集，不能外推论文5,045条或未过滤Teacher总体。** 抽样ID解析与修正明细保留在sampling_frame_and_correction.json；数据卡6,414的确切计数单位尚未通过全量行清单证实。

发布顶层字段为id/messages/tools，缺独立task_id、backend、验证得分与原始尝试清单。before与recovery按call-ID连接、工具结果成对；100例均无缺失/孤立调用结果。两处桥接Bash命令只移除了cwd前缀，故可恢复操作跨度与摘要，不能宣称原始逐字rollout完全无损。

## 长在哪里

9B与官方Qwen3.8-27B tokenizer分别对字段编码，本批逐例计数一致。下面均为文本字段长度；图片base64已剥离，未估算视觉tokens，也未加入真实chat template/processor。

| 口径 | 结果 |
|---|---:|
| 去重操作轨迹文本，均值 / 中位数 | {N(M['unique_text_tokens']['mean'])} / {N(M['unique_text_tokens']['median'])} |
| 去重操作文本，最短 / 最长 | {N(M['unique_text_tokens']['min'])} / {N(M['unique_text_tokens']['max'])} |
| 含SFT重复上下文，均值 | {N(M['exported_record_text_tokens']['mean'])} |
| 原始字段中按公开mask可训候选文本，总量 | {N(M['target_text_tokens']['sum'])} |
| 单条导出记录纯消息字段峰值 | {N(A['max_record_text_tokens'])} |
| 消息字段+tools schema峰值 | {N(A['max_record_fields_plus_tool_schema_tokens'])} |
| 字段+schema已超过393,216的记录 | {A['records_fields_plus_schema_over393216']}/{A['records_total']} |
| 去重调用，均值 / 总量 | {M['unique_calls']['mean']:.1f} / {N(M['unique_calls']['sum'])} |
| 去重图片，总量 | {N(M['images_unique']['sum'])} |

文本组成：原生reasoning **{rat('reasoning_tokens'):.2f}%**，工具参数/代码 **{rat('tool_argument_tokens'):.2f}%**，工具结果正文 **{rat('tool_result_text_tokens'):.2f}%**，system/user **{rat('system_user_text_tokens'):.2f}%**，assistant普通正文 **{rat('assistant_body_tokens'):.2f}%**。全100例都有非空reasoning字段；部分决策该字段为空，不能由此推断Teacher没有思考。累计API请求的真实重复计费量、模型单次输入峰值与视觉token总量均未随发布记录提供。

### 每决策CoT

共{P['all_decisions']['n']:,}次去重assistant决策，{P['nonempty_cot_decisions']['n']:,}次非空CoT。含零值P50={P['all_decisions']['P50']:,}、P95={P['all_decisions']['P95']:,}、max={P['all_decisions']['max']:,}；仅非空CoT的P50={P['nonempty_cot_decisions']['P50']:,}。这才适合与我们的单步CoT口径对齐。

| 操作候选分组 | 决策数 | CoT P50 | P95 | max |
|---|---:|---:|---:|---:|
{step_rows}

分类优先级为错误观测后的下一决策→显式文件编辑/写入→Read/查询→其余。它们是操作候选，不是质量标签。单次调用可有多个并行工具；累计调用数与决策数不等。最长65,990-token片段涉及场景整体空间与资产规划；其后续动作含目录/资产脚本创建。它包含任务内容，但没有反事实实验能证明全部token必要。未发现逐字完全重复的非空CoT；这不能排除语义反复。

## Harness、压缩与训练段

源码真实实现了Claude Code启动与版本检查，另有OpenAI工具循环fallback；不能将其称为纯占位adapter。公开记录system提及Claude Agent SDK/FleetView，是记录特征，不能独据此确定全部采集进程和版本。源码配置393,216压缩窗口、1M上下文，并通过环境变量传入CLI；实际窗口生效与真实模型token账仍需运行日志。

最终样本含{A['record_kinds'].get('before',0)}个before、{A['record_kinds'].get('recovery',0)}个recovery、{A['record_kinds'].get('task',0)}个compact_task、{A['record_kinds'].get('whole',0)}个whole记录。compact_task重复历史但主要监督末尾摘要，应与建模动作分开。{C['recovery_records']}个恢复prefix均无图像块，摘要user文本中位{C['summary_user_text_tokens_27b']['median']:,}tokens（范围{C['summary_user_text_tokens_27b']['min']:,}–{C['summary_user_text_tokens_27b']['max']:,}）；旧图像并非全部保留在后续窗口。实际样例还会选择性回填文件文本，并明确提示过大文件需重新Read。

摘要prompt要求保留任务意图、文件与代码、错误及修复、用户消息、未完成事项和当前下一步；实际摘要模型/路由没有独立元数据。源码trajectory.py:38用JSON字符数/4估长；116起有真实压缩边界与超窗fallback两条路径。真实发布的派生格式与当前公开exporter输出格式并不相同，不能把源码配置当作所有记录的运行证明。

公开loss_mask=True表示屏蔽。以同call-ID全部副本聚合any-unmasked后，本次严格error-bearing观测对应的起始动作均存在可训副本；{E['masked_context_copy_error_observations']}条观测另有被mask的压缩桥接副本。它们不构成错误动作已整体屏蔽的证据。当前27B模板默认preserve_thinking=True，关闭后可删除last_query之前的思考；缺论文实际trainer/processor配置，因此本报告只给字段监督候选量，未复原真实labels。

## 错误、恢复与CoT质量

严格规则排除了Read源代码里出现timeout等字样造成的假阳性。100例合计{E['error_bearing_tool_observations']}条error-bearing工具观测，其中{E['explicit_nonzero_observations']}条有显式非零、{E['python_tracebacks']}条含Python traceback、{E['timeout_observations']}条超时，类别重叠；工具错误类{errcats.get('tool_error',0)}条。非零可能来自grep无匹配、路径/依赖探测，不能当作模型错误率；这些数也不是独立Teacher失败尝试数。后续非错误输出仅是恢复候选，需检查是否解决同一问题。

逐条程序扫描覆盖100例；100例有界卡片供语义筛查，下面8例加看了错误前后动作、相关CoT与首末观察图。没有逐字读完全部长CoT或重新执行全部场景。真实代码缺陷、合理环境探测、有效诊断与未解性能问题分别记录。F1/F2/F3/F4/F5/F6/F8无法仅凭短卡片给出可靠总体发生率；F7的具体实例见Case55/70。公开发布主要是筛选后轨迹，无法还原最多6次尝试/择优前的Teacher自然成功率。

{''.join(case_lines)}
## 对工具设计的参考

| 方向 | 本次观测与证据 | 候选作用与边界 |
|---|---|---|
| 文件化建模、局部Edit、按需Read | Read {presence('Read')}/100、Edit {presence('Edit')}/100、Write {presence('Write')}/100；{sum(x['same_explicit_file_written_multiple']>0 for x in F)}/100反复写同显式路径；Case55 cwd恢复 | 持久脚本、定点查询、局部patch和显式cwd/文件版本；反复读写可能对应文件变化，不直接判冗余 |
| 压缩后状态恢复 | {C['recovery_records']}次摘要恢复、prefix无旧图像；两处cwd桥接改写 | 摘要保存对象/路径/相机/当前错误与下一步；通过文件/场景查询重新取证。没有证据证明必须保留全部旧CoT |
| 渲染诊断 | {E['timeout_observations']}条超时观测；Case70优化后仍超时、Case77低FPS | 同时返回runtime异常、栈、FPS/帧时、draw calls、截图阶段状态；不能把渲染慢一律归为几何错 |
| 相机投影、空间体检 | Case55长段显式推演投影、左右侧与遮挡；观察图仍有形体近似 | 返回对象投影框、相机参数、接地/穿插测量作可检验依据；本批未量化这类工具的因果增益 |
| 视图比对 | 100例均有图像观测，累计{N(M['images_unique']['sum'])}个唯一图像；首末图可为局部裁图 | 固定参考机位与局部视图对齐，避免把末次裁图当最终成品；视觉差异不自动定位到代码根因 |

Read文本反馈占去重操作文本约{P['Read_feedback_text_tokens']/tot*100:.2f}%；Read路径反复出现于{sum(x['repeated_explicit_Read_paths']>0 for x in F)}/100（含图像）。只有显式不带offset/limit的同文本路径重复读取才计入窄候选：{P['repeated_whole_text_Read_groups']}/100；该定义偏保守，未比较每次文件版本，不能宣称这些调用无用。

## 资源与训练可行性边界

| 项目 | 已核实范围 |
|---|---|
| 论文训练 | 384K全参数SFT、1 epoch、global batch48、YaRN1.5；GPU型号/卡数与并行策略未披露 |
| 本次数据审计 | /data隔离下载8.89GB，CPU解析与双tokenizer；未使用GPU |
| 双A800现有证据 | 9B LoRA最长80,542 tokens，峰值allocated65.70/reserved71.69GiB；不能据此验收384K全参数 |
| 八H800现有证据 | 硬件与入口存在，384K尚未跑通验证 |

详见同目录3dcodefactory_hardware_context_20261128.md。{A['records_fields_plus_schema_over393216']}条仅字段+工具schema已超393,216，图像/真实模板仍未知，应以实际序列化样本实测，不用累计轨迹长度估显存。

## 交付与来源

主报告配套一个自包含[3dcodefactory_audit_browser_20261128.html](3dcodefactory_audit_browser_20261128.html)，含100行指标、有界卡片和8个代表case；完整有界时间线、TSV、manifest与校验receipt放证据包。原始完整数据只在远端/data/zgw/3dcodefactory_audit_20261128/shards，不进入模型上下文。

额外导出3个Qwen新任务：黄铜壁灯、近未来卧室、繁忙中餐厅。输入仅原始任务与首次Read关联的参考图表示，图像哈希与位置可查qwen_tasks/manifest.json。原始磁盘PNG字节未知；无独立C/S/F/现成相机，不编造。原任务Blender4.2.10声明需由执行者按实际4.5.12明确override并保存差分。公开DS输出只放独立reference_outputs，供事后比较，不进模型输入。

来源：[论文](https://arxiv.org/html/2611.28783v1)、[固定数据revision](https://huggingface.co/datasets/3DCodeFactory/3DCodeFactory/tree/{receipt['hf_revision']})、[固定代码commit](https://github.com/3DCodeFactory/3DCodeFactory/tree/{receipt['github_commit']})。模型tokenizer为Qwen/Qwen3.8-27B revision37561816e66b5b9153b1b64c10968c18c1e6f4a0；来源文件校验记录在证据包。

## 逐例100行表

error列为严格error-bearing观测，质量证据覆盖见TSV；全100均已程序扫描，8例进一步深查。

| ID | 平台 | 长度档 | 去重文本tokens | 决策 | 调用 | error观测 |
|---|---|---|---:|---:|---:|---:|
{table}
'''
path=D/'3dcodefactory_trajectory_audit_results_20261128.md';path.write_text(report)
parts=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>3DCodeFactory 100例审计</title><style>body{max-width:1180px;margin:30px auto;padding:0 18px;font:15px/1.6 system-ui;color:#203039}table{border-collapse:collapse;width:100%}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}th{background:#eef4f6;position:sticky;top:0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:12px}details{border:1px solid #dce4e7;padding:12px;margin:12px 0}img{max-width:47%;margin:1%}input{font:inherit;padding:8px;width:80%}.note{color:#53646e}</style>',f'<h1>3DCodeFactory公开轨迹 · 修正后100例</h1><p>60 Blender / 40 Three.js；94压缩轨迹+6无压缩主轨迹。均值{N(M["unique_text_tokens"]["mean"])}文本tokens，单决策CoT中位{P["all_decisions"]["P50"]}。字段统计不含视觉tokens/真实模板。非自加权案例样本。</p><p class="note">完整程序扫描100例；卡片引用有界，不能代替逐字阅读整条CoT。Error-bearing是工具观测，非坏数据率。首末观察图可能是裁图，未认证为最终渲染。</p><input id="q" placeholder="筛选ID / backend / source group" oninput="document.querySelectorAll(\'tr[data-search]\').forEach(r=>r.hidden=!r.dataset.search.includes(this.value.toLowerCase()))">','<table><tr><th>ID</th><th>平台</th><th>文本tokens</th><th>决策</th><th>调用</th><th>error观测</th></tr>']
for s in S:parts.append(f'<tr data-search="{s["sample"]:03d} {s["backend"]} {s["group"]}"><td><a href="#case{s["sample"]}">{s["sample"]:03d}</a></td><td>{s["backend"]}</td><td>{N(s["unique_text_tokens"])}</td><td>{s["unique_assistant_turns"]}</td><td>{s["unique_calls"]}</td><td>{s["strict_error_bearing_observations"]}</td></tr>')
parts.append('</table><h2>代表案例</h2>')
for n,(title,body,loc,label) in cases.items():
 s=next(x for x in S if x['sample']==n);parts.append(f'<h3>Case {n:03d} · {title}</h3><p>{body}</p><p class="note">{html.escape(s["group"])} · {html.escape(loc)} · {label}</p>')
 for im in s['images'][:1]+s['images'][-1:]:
  if im.get('thumbnail') and (R/im['thumbnail']).exists():parts.append('<img src="data:image/jpeg;base64,'+base64.b64encode((R/im['thumbnail']).read_bytes()).decode()+'">')
parts.append('<h2>100例有界语义卡片</h2>')
for c in cards:
 n=c['sample'];parts.append(f'<details id="case{n}"><summary>{n:03d} · {c["backend"]} · {html.escape(c["task"][:70])}</summary><p>{html.escape(c["task"])}</p><p>最长思考片段定位：{html.escape(str(c["longest_reasoning_locator"]))}</p><pre>'+html.escape(c['reasoning_max_excerpt']+'\n[...]\n'+c['reasoning_max_tail'])+'</pre><p class="note">仅首尾有界片段；完整语义质量未知。'+('代表case另有错误前后窗口审核。' if n in cases else '')+'</p></details>')
(D/'3dcodefactory_audit_browser_20261128.html').write_text(''.join(parts))
(R/'semantic_review_coverage.json').write_text(json.dumps({'programmatic_all_messages':100,'bounded_cards_generated':100,'bounded_card_screening':'All100 cards screened at task/topic level; cannot grade full trajectory CoT.','deep_window_cases':list(cases),'full_CoT_word_by_word_read':False,'cases':{str(k):{'title':v[0],'finding':v[1],'locator':v[2],'label':v[3]} for k,v in cases.items()}},ensure_ascii=False,indent=2))
print('WROTE',path,len(report),'browser_bytes',(D/'3dcodefactory_audit_browser_20261128.html').stat().st_size)
