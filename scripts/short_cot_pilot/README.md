# Teacher 短 CoT 小批管线

设计依据：`weekly_report/1125/doc/raw_cot_short_plan_design_review_20261123.md`。当前只授权76步输入准备及预冻结11步接口/标签验证，不提交全量改写或训练。

`prepare.py` 从3277条冻结eligible中筛选四房间76步，用原processor核prefix、图片和动作，生成输入白名单、侧表目录及路由；只读当前决策前的学生消息、图片和当前Teacher reasoning/action。当前执行过的初始prepare配置保存在远端source/；活动common配置为prompt_v2，版本间共用只读输入包。

`rewrite.py` 沿用原Qwen采集接口，最多两次内容重试、两次网络重试；只处理manifest中预选11步。每次原请求/响应保留，额外native reasoning与content分开。仅选择同版本首个通过本地合同门禁的候选，不能择优挑样本。认证不进入产物。

`validate.py` 拒绝非法/重复键JSON、错绑、越界证据ID、控制标记和超预算，有限匹配空白/句边标点，保护数字/符号/对象名。`test_contract.py` 覆盖这些边界及静态helper路由。运行 `python3 -m unittest discover -s scripts/short_cot_pilot -p test_contract.py`。

2026-11-23本地review修订：数值告警忽略输入图片标签中真实存在的`ref:N`/`reference N`编号，未知ref、负数与小数仍检查；不改旧v2收据或候选正文。7项回归通过，尚未同步远端。独立prompt_v3草稿位于`artifacts/raw_cot_short_plan_design_20261123/prompt_v3_review/system_prompt_v3_draft.txt`，未接入活动配置或运行API；完整分析见`weekly_report/1125/doc/raw_cot_short_plan_prompt_v3_review_20261123.md`。

`review_repair.py` 读取冻结审核问题，让同一 Qwen 每项最多修订一次。首轮输出不覆盖；先写调用开始凭据，网络中断也消耗该次额度。额外问题用独立 `--feedback semantic_review_feedback_supplement.json` 命名空间，不能改写已经调用的审核协议。审核者不提供替代 CoT。

`export_review.py` 对候选重算原processor prefix/parser/labels，真实调用和正常正文不改，生成可移动review及usage。独立的 `semantic_review.json` 决定候选选择及接受状态；`reviewed_index.json` 仅含接受项，`quarantine_index.json` 保留隔离项。所有候选均为 `training_release=false`。首轮 `candidate_records` 原样保留，审核后派生记录另存 `reviewed_candidate_records`。schema通过不等于内容放行。

活动产物：`artifacts/raw_cot_short_plan_pilot_20261123/prompt_v2/`。根下v1是超长D1的失败接口试验，不混入v2。包内api_text中的图片ID由rewrite.py按同一顺序补真实字节；缺图/哈希错直接失败。全部操作CPU/API，保留H800独立占用。

2026-11-23 执行：11首轮契约通过，6首轮语义接受，5同源修订；最终10接受、1隔离（scene_021:001，视觉构件类别仍过度确定）。2项侧表修订不改变CoT正文。详细见 `weekly_report/1125/doc/raw_cot_short_plan_pilot_results_20261123.md`。

远端CPU运行环境：`artifacts/raw_cot_sft_preflight_20261121/context_v2_environment/run_sft_python.sh`（Python3.10.20、Transformers5.2.0、Torch2.8.0）。processor/tokenizer来自原 context_v2 runtime 与本地 Qwen3.5-9B；不安装或更改训练/vLLM环境，不加载GPU模型。API沿用采集配置中的key_file，禁止将凭据写入命令或文档。原冻结的76输入包可重复校验，不能用活动common直接重新prepare覆盖既有manifest。


## v3 对照（2026-11-24 完成）

独立入口run_v3.py显式加载已review草稿，默认common.py继续指向v2。init只用于新目录初始化；不要对已完成实验重新init或增补原执行快照。rewrite复用相同11个冻结包，不能扩选其他ID。review-repair沿用单次队列预算；finalize_v3.py只修侧表并用原processor复核、生成comparison.html。

v3首次API格式10/11；首个合法候选事实8/11；首次API直接接受7/11；首建空间链4/4。12次初始调用（含一次格式重试）+4次审核修订；其中1次原修订响应格式失败，保留原失败后修侧表通过。最终11标签通过，4侧表编辑、0人工CoT正文编辑。source_snapshot为原调用源码，postprocess_source为最终审核导出源码。

完整结果见weekly_report/1125/doc/raw_cot_short_plan_v3_results_20261124.md；产物prompt_v3/comparison.html。scene_021:001原Teacher动作有已确认越界面片，正文忠实描述不等同于该动作正确，训练资格应单列审核。完整76步API尚未启动。
