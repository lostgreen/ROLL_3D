# 原生 API 轨迹采集

室内重建、局部编辑及 Factory 任务统一从同一个入口发请求。模型、协议、凭证和任务文件由运行方提供。下面是一题、最多 25 次决策的调用示例。

```bash
python -m v2s_integration.run_rollout api \
  --task tasks/ammonite.json --output runs/ammonite-low \
  --protocol chat --base-url "$API_ORIGIN" --key-file "$API_KEY_FILE" \
  --model "$TEACHER_MODEL" --effort low --max-steps 25 \
  --max-output-tokens 32768 --image-format jpeg --no-stream
```

`--base-url` 填服务根地址，采集器会追加 `/v1/chat/completions` 或 `/v1/responses`。输出目录每次新建。比较两档思考强度时复用同一份任务文件，为第二档更换 `--effort` 和输出目录；供应商专属字段通过 `--parameters` 配置。

## 任务、图片与工具

- 默认执行从空几何开始的重建。局部编辑在任务 JSON 里设 `"allow_initial_geometry": true`，或传 `--allow-initial-geometry`。两种任务都使用 `initial_blend`，由 `allow_camera_light_edits` 决定相机与灯光是否可改。
- 至少提供一张参考图。任务的 `max_images` 或 CLI 的 `--max-images` 决定可用图片数。受限观察策略先放全部参考图，余量中为紧邻的工具观察预留一张，其他位置容纳最近的渲染。需要同时观察四张参考图、一张渲染和一张裁图时可设为 6。
- 可在任务里设置 `"render_mode": {"method":"active_camera","width":640,"height":480}`。普通 Blender 任务通过 `image.inspect_batch` 查看参考或当前渲染。启用 `"perception_profile":"active_3d_v1"` 后还有相机投影、像素点选、空间与材质查询。工具名和示例随注册表生成，HTTP 使用下划线别名。显式指定工具集的历史任务可重放原裁图或相机接口。
- `--max-steps` 接受正整数。25 步是这组 Teacher 对照的实验设置；通用环境支持其他任务自行配置。

## 上下文、网络与错误

每次决策记录原始回复、工具返回和实际场景变化。新 Chat 请求默认只回传历史动作和可见正文，去掉历史 reasoning；要求回传思考字段的服务可用 `--replay-reasoning true`。Responses 按其原生协议携带后续调用所需的返回项。两种协议都保留当前步的原始回答供离线分析。

文本和 HTTP 请求体默认只计量。可选的 `--max-text-bytes` 产生告警，`--max-wire-bytes` 是操作者显式设定的本地请求体上限。超过文本阈值仍保留历史；服务端返回的 HTTP 413 可在该次请求的失败记录中查到。序列化字节数与模型 token 数分别记录。工具反馈保留完整文本；当查询结果与已发公共状态完全相同时，用对象数量及状态引用代替副本。

Teacher 的初始快照、checkpoint 和运行摘要用 `scene_state_format=named_objects_round4_v1` 标识场景表示。快照的 `objects` 按 Blender 对象名索引，后续 `scene_patch` 直接应用于该快照。例如删去“沙袋”时，对象部分只产生一条 `remove /objects/沙袋`。若名字缺失或重复，该帧保留完整列表。坐标、尺寸、包围盒和工具回执中的结构化 `scene_delta` 复用学生 v2 的四位小数规则，相机矩阵保留原精度。`scene_version` 表示可见状态的变化，运行记录中的 `scene_hash` 则基于原始公开状态。回放旧记录时，直接在该记录自带的初始快照上应用其补丁。

默认对 HTTP 429、5xx 和暂时性网络中断最多再尝试 3 次，执行指数退避并尊重 Retry-After 和任务墙钟预算。`--retry-transient 0` 可关闭重试，`--timeout` 设置单次请求超时。收到完整回复后才执行 Blender 动作。达到模型输出上限时计为一次 `output_truncated`，下一次决策能看到失败反馈。传输中断的尝试可能已被供应商计费。

每次采集的 `summary.json` 与 `api_NNN/metadata.json` 包含步数、用量和请求预算。各次 HTTP 尝试的证据在 `api_NNN/attempt_NN/`。同级的 `<output>_environment/` 保存逐步事件、观察图和终局 `scene.blend`。

## Factory 迁移与旧实验重现

已有原生任务 JSON 可以直接传给采集器。对于导出的 Factory 题包，先验证题面和参考图的 SHA-256，生成供各思考档位共用的原生任务文件。

```bash
python -m v2s_integration.ops.factory_tasks \
  --manifest /data/factory/inputs/manifest.json \
  --initial-blend /data/factory/public/empty.blend \
  --blender-bin /opt/blender/blender --output tasks
```

该预设使用给定的起始场景、可编辑相机、按首张参考图宽高比生成的预览和单集工作目录。历史 Factory 实验的逐题 S0、模型设置和旧工具名可在归档版本复现。九组短 CoT、Teacher 对照和 Factory 实验脚本以及两套退役 runtime 均保留在提交 `6757bef` 的原路径。[旧实验源码](https://github.com/lostgreen/ROLL_3D/tree/codex/archive-experiments-20261129)
