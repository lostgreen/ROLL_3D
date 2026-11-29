# Capability States v1：候选工程，尚未冻结

目前3张case卡均为 `candidate`，主入口严格拒绝直接跑Hint。已经实现：只读资产清点、case/哈希校验、2D中心/尺度/轮廓指标、匿名几何匹配、非目标保持、真实渲染控制组排序检查，以及FB受控扰动制作脚本。

```bash
python3 scripts/selftest_metrics.py
python3 scripts/validate_case.py cases/FB-01/case.yaml --allow-candidate
# 下一行当前应失败：缺真实资产、固定标签、审核及实际控制组证据
python3 scripts/validate_case.py cases/FB-01/case.yaml
```

依赖：Python、NumPy、Pillow；YAML卡采用JSON子集，不需PyYAML。`build_feedback_control.py` 在Blender4.5中运行。现有验证仅为合成算术/回归检查，不是实拍状态Bench通过。

每个公开case只放参考、扰动状态、真实history或Track C的空history、允许公开的任务描述；`private_oracle`仅由评测进程读取。不要把整个Bench根目录挂进模型执行沙盒。目录分离只是最低要求，runner还必须限制模型代码对私有路径的读取；如无法限制，应把private oracle移到另一用户/主机，不能宣称物理隔离完成。

摄像机可由模型自主调整，但客观评分必须由评测器恢复同一冻结相机进行，使用同一分辨率。`eval_2d_anchors.py` 遇相机hash不同会拒绝；不能用模型改相机后的bbox冒充几何改进。

## 指标边界

- OBS：冻结参考2D bbox/锚点，报告归一化中心误差、宽高比/log尺度误差；轮廓IoU需要真实目标mask，bbox不是mask。目标不可见记0；不得靠模型自述坐标评分。
- GEO：目前实现匿名几何中心/尺寸匹配代理，自动匹配不使用物体名。完整构件/连接rubric尚需目标结构标签与拓扑核验，**不将代理指标称为连接正确率**。
- FB：已知扰动相对注入前状态的恢复程度；注入前的教师重建不是照片3D GT。前后非目标mesh+矩阵保持单独报告，不以目标改善抵消破坏。
- `check_metric_sanity.py`要求实际RGB/mask、状态/执行receipt哈希；合成公式分数不能通过真实Bench冻结。

## FB first runnable preparation

```bash
blender -b /source/dorm_ordinary_step003.blend --python scripts/build_feedback_control.py -- \
  --out /new/fb01_controls_v1 --reference /inputs/dormitory_aisle/reference.jpg
```

选择宿舍step3右后可见床立柱（几何比与ROI投影筛选，非名称；显式PublicCamera0），保持相机，沿相机横轴注入位移；输出正确/no-op/更差三幅RGB及可见目标mask。以真实mask质心排序，并检查其他对象几何/变换不变。运行后仍是待视觉审核候选；若遮挡导致排序不成立必须换目标/调整设计并记录新版本，不能篡改原分数。

Track N主线需另外绑定真实9B/Qwen自己的history；FB受控Track C不能被报告成Track N。当前三个状态的候选/缺口详见 `artifacts/capability_week_20261107/data_bench/asset_audit_local.md`。
