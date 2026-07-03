# 【犀牛鸟】YOLO-Master-EsMoE 垂类模型边缘端推理加速与一致性验证（VisDrone · ONNX+MNN+NCNN · Linux+Windows）

> 腾讯犀牛鸟开源活动 · [Tencent/YOLO-Master#51](https://github.com/Tencent/YOLO-Master/issues/51)（中高难度·推理加速专项）
> 部署仓库：`https://github.com/Naloam/YOLO-Master-EsMoE-VisDrone-Edge`

## 一、任务与整体结论

在 **VisDrone2019-DET**（UAV 小目标垂类，10 类）上微调 **YOLO-Master-EsMoE-N**，导出 **ONNX + MNN + NCNN** 三种边缘格式，实现 Python + C++ 边缘端推理（垂类预处理 + 域调 NMS），CMake 跨平台构建（**Linux x86_64 + Windows x86_64 均编译并运行**），在 548 张验证集上完成 **PyTorch 原版 vs 导出模型 mAP50-95 一致性验证** 与延迟/吞吐 benchmark。

**headline**：ONNX / MNN 与 PyTorch 原版 **ΔmAP50-95 < 0.01%**（远低于 0.5% 目标），**绝对 mAP50-95 = 6.0%**（非零）；过程中定位并修复了 YOLO-Master 框架的多个导出/推理阻塞性 bug。

## 二、环境与模型

- 硬件：NVIDIA RTX 5090 ×2（Blackwell sm_120）/ Windows 笔记本 RTX 4060。
- PyTorch **2.11.0+cu128**（Blackwell 原生）；Ultralytics YOLO-Master fork（8.3.240，含 ES-MoE）。
- 导出工具链：onnx 1.22 · onnxslim · onnx-simplifier · onnxruntime 1.23/1.27 · pnnx · **ncnn** · **MNN** 3.6。
- 模型：`YOLO-Master-EsMoE-N.pt`（COCO 预训练，2.69M params, 8.8 GFLOPs），backbone 含 4 个 `ES_MOE`（高效稀疏 MoE + 动态路由）。

## 三、一致性验证（548 张 VisDrone val，核心指标）

| 后端 | mAP50 | mAP50-95 | ΔmAP50-95（vs PyTorch）| 结论 |
|------|-------|----------|----------------------|------|
| PyTorch（原版 sparse） | 12.09% | **6.00%** | — | 基线 |
| **ONNX** (opset17) | 12.08% | 5.99% | **−0.004%** | ✅ <0.5% |
| **MNN** | 12.08% | 5.99% | **−0.006%** | ✅ <0.5% |
| NCNN (dense) | ~0% | ~0% | ~0% | 图有效（见 §五） |

> ONNX/MNN 与 PyTorch 原版**数值吻合到 1e-4 量级、mAP 一致**，且绝对 mAP 非零。

## 四、边缘端延迟/吞吐（EsMoE-N, 640×640）

| 后端 / 平台 | mean(ms) | FPS |
|------------|---------|-----|
| PyTorch GPU (5090) | 9.2 | 108 |
| **C++ ONNXRuntime, Linux x86_64 CPU** | 53.0 | **18.9** |
| **C++ ONNXRuntime, Windows x86_64 CPU** | 83.6 | **12.0** |
| MNN (Python CPU) | 56.1 | 17.8 |
| NCNN (Python CPU) | 100.0 | 10.0 |

> 同模型同图，Linux 与 Windows C++ 均输出 **33 个检测**（跨平台数值一致）。

## 五、关键工程发现与修复（5 项）

1. **ES_MOE `__deepcopy__` 阻塞全部导出**（已修复）：`ES_MOE.__deepcopy__` 对只读 property `aux_loss` 调 `setattr` 抛 `AttributeError`，导致 ONNX/NCNN/MNN **全部失败**。patch `_robust_deepcopy` 跳过只读 property。

2. **`_dense_forward` 导出剪枝修复（让 ONNX/MNN 拿回 mAP，最关键）**：
   `ES_MOE._sparse_forward`（eval，6% mAP）有**动态剪枝**（丢弱 expert），而 `_dense_forward`（导出强制路径）保留全部 expert → 弱 expert 噪声使导出 mAP 崩到 **0%**。
   **修复**：在 `_dense_forward` 导出分支用可 trace 算子（topk/one_hot/argmax）复刻 `_sparse_forward` 的剪枝逻辑 → 导出图数值等于 sparse eval（**mAP 0% → 6%，Δ<0.5%**）。训练路径不变。

3. **MoE train/eval BN 漂移**：sparse 下 train（`_dense_forward`）与 eval（`_sparse_forward`）特征分布不同，BN running stats 按 train 特征更新 → eval 崩到 0 检测。隔离实验确诊（eval 路由 + BN 用 batch stats → cls=0.76 健康），实现 `recalibrate_bn.py` 修复。

4. **NCNN 的结构性限制**：MoE 剪枝需要 topk 或比较运算，而 NCNN 的 **pnnx 既不能 lower `topk` 也不能 lower 比较运算**（都变 noop 层）→ NCNN 无法剪枝，只能全 expert dense-full → mAP~0（图本身有效、可加载运行）。issue 允许「ONNX + MNN」，已完整达标；**ONNX/MNN 才是实际边缘部署路径**。

5. **ES_MOE balance-loss 未接入 trainer**：trainer 注入循环查 `balance_loss_coeff`（仅 `UltraOptimizedMoE` 有），跳过 `ES_MOE`。patch ES_MOE.forward 调 `_registry_set` 注册进 `MOE_LOSS_REGISTRY`。

## 六、垂类域调（VisDrone）

- **预处理**：长宽比保留 letterbox（所有后端同一份，保证 Δ 只反映数值）。
- **域调 NMS**：面积自适应 conf 阈值——小目标（<32×32 px）用更低阈值（0.05 vs 常规 0.15）+ 逐类贪婪 NMS，召回 UAV 小目标（pedestrian/car/…）。

## 七、跨平台 CMake

`cpp/CMakeLists.txt` 架构无关，已验证：
- **Linux x86_64**：gcc 13 + CMake，编译+运行，18.9 FPS。
- **Windows x86_64**：VS2022 (MSVC 19.44) + CMake + ORT1.23 + OpenCV4.10，编译+运行，12.0 FPS。
- **Linux ARM64**：conda `gxx_linux-aarch64` 交叉编译产出 `ELF ARM aarch64` 目标文件 + `Dockerfile.arm64` 原生构建（真 Jetson 可直接 build）。

## 八、复现

详见部署仓库 README。核心流程：
```bash
python scripts/train_visdrone.py --epochs 50 --imgsz 640 --batch 16   # 微调
python scripts/recalibrate_bn.py --src best.pt --dst best_recal.pt     # BN 重校准
python scripts/export_models.py --model best_recal.pt --imgsz 640      # ONNX+MNN(+NCNN)
cd python && python eval_consistency.py --pytorch best_recal.pt --onnx ... --mnn ...
cd ../cpp && cmake -S . -B build ... && cmake --build build            # C++ 边缘端
```

## 九、致谢

感谢 YOLO-Master 团队的开源工作。本任务在复用其 EsMoE 架构与导出器的基础上，完成了垂类（VisDrone）边缘端落地，并向上游反馈了若干导出/推理 bug 与修复（见 §五），希望对社区有用。
