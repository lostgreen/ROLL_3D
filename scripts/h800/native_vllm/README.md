# H800 原版 vLLM 活动部署脚本

环境索引：[docs/environments](../../../docs/environments/README.md)。目标开发机100005356；这些入口在Linux开发机运行。

| 文件 | 用途 / 远端同名文件 |
|---|---|
| `run_native_python.sh` | 固定独立Python、C++ ABI、编译工具链和缓存；不修改模型源码 |
| `native_server_images5.py` | loopback文件协议适配器，官方vLLM API、5图、CUDA Graph；逐步核输入IDs |
| `start_native_test20.py` | 验收后切换独立SFT test20，精确识别旧HF进程，两卡互斥分片，自动释放模型 |
| `post_native_test20.py` | CPU固定视角最终渲染、独立汇总与既有增量镜像 |
| `status_native_test20.py` | 只聚合状态与metrics，输出两卡调用数、场景进度、错误类别和速度 |

部署根为 `/tmp/agentic3d_vllm_gate_20261123`。脚本副本与code_manifest哈希记录实际部署版本；环境、权重、数据和结果不放入本目录。

主驱动要求根下已有 `closed_loop_acceptance.json`、`migration_decision.json`，并核对已审阅产物哈希；拒绝覆盖已有新批次。它不启动Base、不重启训练、不关闭独立占用守护。当前固定测试为step309；将来更换模型需要新配置/新批次及对应验收，不能复用旧模型哈希。

```sh
python3 /tmp/agentic3d_vllm_gate_20261123/start_native_test20.py
python3 /tmp/agentic3d_vllm_gate_20261123/post_native_test20.py
```

上述两个命令是长期作业，使用KML `start-job`并各自写日志/PID文件，不在短命令通道阻塞。运行状态看新批次的 `driver_status.json`、`servers/gpu*/status.json`、`summary.json`、`postprocess_status.json`。

日常检查使用短命令 `python3 /m2v_intern/xuboshen/zgw/ROLL/scripts/h800/native_vllm/status_native_test20.py`，无需读取大日志。当前批次已经启动，不重复执行主驱动。推理环境和合并权重当前在开发机 `/tmp` 本地盘；文档、脚本和结果镜像在共享项目内，不能把本地盘目录视为可跨机器直接复用的conda环境。

CPU轨迹runner从冻结原版派生，仅将原子写入临时文件名加PID，避免两个分片同时写startup验收文件；数据、parser、prompt、工具、采样和场景预算保持原协议。历史安装试验、九点数值门禁和修复前失败产物仍在 artifacts/raw_cot_eval30_20261123/vllm_gate，不作为活动部署入口。
