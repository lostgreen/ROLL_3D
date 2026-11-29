# 100106886 专用占用

完整配置及验证见项目 `docs/environments/cluster_agenticrl_100106886_gpu_guard.md`。

- 空闲：约 41125 MiB/卡，持续满负载。
- 训练：先释放大显存，窗口外停止补载；北京时间 :55–:05 小矩阵满负载。
- 退出：由独立占用进程恢复大显存和满负载。

后续训练必须以前台命令启动：

```bash
bash /tmp/agenticrl_gpu_guard_20261128/code/run_with_guard.sh torchrun [原训练参数]
```

本目录没有通用命令 worker，也不自动启动训练。`deploy_guard.py` 和 `upgrade_idle_memory.py` 是指定进程的一次性交接工具，不应在已运行的大显存占用上重复执行。

本地检查：`python3 scripts/cluster/agenticrl_100106886/test_controller.py`。
