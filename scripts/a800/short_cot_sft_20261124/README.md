# A800 reviewed short-CoT SFT → train10/test20

Active machine: KML100004879, two A80080GB. No occupancy worker. H800 is offline.
Task root: `/data/zgw/short_cot_sft_20261124`.

`supervisor.py` owns a task-local flock. It validates the real longest-pair smoke and starts fresh-base DP2 training. Each attempt uses a fresh directory; failures resume only from a complete manifest-bound checkpoint (both rank hashes, Adam, scheduler, RNG). It allows four attempts. After step303 succeeds, it CPU-merges the final adapter, checks its tensor hash, and dispatches the frozen train10/test20 protocol on both GPUs.

Use the task-local `run_train_python.sh code/status.py` for small progress reports. Logs are artifacts; inspect only the latest relevant error on failure. Never mistake smoke step1 or historical Raw step309 for this formal303-step run.

`await_vllm.py` verifies the separate upstream0.17.1 environment after installation. `evaluate30.py` requires its real CUDA/import receipt and the CPU agent/Blender preflight receipt. No old RoPE/GDN/model patch is used. The inference wrapper borrows only the existing A800 compiler and C++ runtime, not the old Python packages.

`postprocess.py` creates final-only fixed-camera Reference/Raw/Short comparison images and a compact JSON summary, with train10/test20 separated. Full tool/CoT trajectories remain in the run directories. Render failures stay visible. Execution completion is not a reconstruction-quality judgment.

Main evidence: `prepare_receipt.json`, `smoke_receipt.json`, `adapter_export_preflight.json`, `chain_cpu_preflight.json`, `native_upstream_integrity.json`, `vllm_preflight_receipt.json`, `chain_status.json`, `final_checkpoint.json`, `eval30/summary.json`.

Environment documentation: `docs/environments/a800_short_cot_sft_20261124.md`.
