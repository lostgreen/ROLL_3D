# 批量参考图观察

本文记录 11 月 28 日实验的工具协议。当前 Blender 工具使用 `image.inspect_batch`，可同时检查参考图和渲染图。[当前采集与兼容配置](api_rollout.md)

实现方案A：一次工具调用内批量处理，保持每个decision一个tool call。未开放多个原生调用或并行场景写入。

## 调用

模型工具名为`reference.inspect_batch`；DeepSeek Chat API中的别名为`reference_inspect_batch`。参数：

```json
{
  "items": [
    {"reference_image": "ref:0", "bbox": [0.1, 0.2, 0.5, 0.8], "label": "bed"},
    {"reference_image": "ref:1", "bbox": [0.5, 0.1, 0.9, 0.7], "label": "wardrobe"}
  ]
}
```

`items`为1–6项；bbox为对应reference_image原图上的归一化坐标[left,top,right,bottom]，原点在左上角。每侧至少8个源像素。label可省略，最多48字符，不含换行/控制字符。只接受已注册的参考图ID，不接受路径或URL。整批先校验；任何一项不合法都拒绝，不产生部分裁图。

结果包含一张带编号、参考图ID和标签的PNG contact sheet：1–4项用2列2行，5–6项用2列3行，最大边1024px；各区域等比缩放，不改变独立裁图像素。`items`返回每项的index、label、reference_image裁图ID、源图尺寸、归一化bbox、像素bbox、实际裁图尺寸和SHA256。`contact_sheet.panels`给出拼图中每格及图像的像素范围。

每张独立裁图和拼图均写入ArtifactStore。各裁图的新reference_image ID可继续用于`reference.crop`或资产生成；带标注的拼图不注册为生成输入，避免把多物体拼图误当单个资产。模型观察只接收拼图，不自动附上所有独立裁图。

## 上下文

- 学生/SFT消息选择保留最多两个最近渲染来源，以及紧邻上一工具步骤的至多一张非渲染观察图；batch拼图标为`kind=tool`，再下一步即变成历史图占位文本。工具参数、结构化结果及artifact/crop ID仍保留。
- 原生API采集新增`latest_render_and_transient_tool_v1`。当实际暴露batch工具时默认启用，最多接受两张公共参考图，总图片槽位为2参考+2渲染+1当前工具图。使用与学生相同的选图函数。
- API原始assistant、reasoning、tool_call_id、tool结果和内部历史仍按原样归档。发送时仅替换user历史观察图片，并在末尾附上当前选图。因此旧观察图附近的请求前缀会变化，不承诺整段缓存字节保持不变；固定系统/参考前缀仍保留。
- 重现实验时可在task显式指定`"api_observation_policy": "append_only_snapshot_delta_v1"`恢复原API图片历史策略；该策略不保证5图上限。
- 现有冻结Raw-CoT v1/v2 profile仍严格暴露原五工具，不自动增加batch工具，也不改既有profile或manifest。新功能用于当前原生harness/API；旧9B checkpoint的batch工具泛化效果需要另测。

单张`reference.crop`继续可用。多个顶层native tool_calls仍会整批拒绝，任何场景写入都不并行。此版本没有新增投影、取色或空间体检工具。

## 验证

2026-11-28在A800开发机100004879的现有Python3.10.20环境完成隔离及正式目录回归，各68项全部通过；8个核心代码/测试文件的本地及远端SHA256一致。回归没有加载模型或调用真实Teacher API。

离线测试覆盖1/2/4/6区域拼图、像素及manifest一致性、裁图ID的资产生成复用、无效整批零产物、DeepSeek原生别名解析，以及25步chat/responses选图、到期淘汰、原生reasoning/调用ID和结构化结果保留。外部Blender和生成后端使用测试替身；不把离线测试等同于Teacher新一轮效果评测。

```bash
python -m pytest -q v2s_integration/tests/test_reference_batch.py v2s_integration/tests/test_batch_observation_context.py
```
