# YOLO-Master-EsMoE 垂类模型边缘端推理加速与一致性验证

> 腾讯犀牛鸟开源活动 · [Tencent/YOLO-Master#51](https://github.com/Tencent/YOLO-Master/issues/51)
>
> 在 **VisDrone**（UAV 小目标垂类）上微调 **YOLO-Master-EsMoE-N**，导出 **ONNX + NCNN + MNN**，
> 实现 Python + C++ 边缘端推理（垂类预处理 + 域调 NMS），跨平台 CMake 构建，
> 在 ≥500 张验证集上完成 **PyTorch 原版 vs 导出模型 mAP50-95 一致性验证** 与延迟/吞吐 benchmark。

---

## 1. 环境与模型

| 组件 | 版本 / 说明 |
|------|------------|
| 硬件 | NVIDIA RTX 5090 ×2（Blackwell, sm_120），24C / 125GB RAM |
| OS | Ubuntu 24.04, x86_64 |
| Python | 3.10（conda env `yolomaster`） |
| PyTorch | **2.11.0+cu128**（Blackwell sm_120 原生支持） |
| Ultralytics | YOLO-Master fork（8.3.240，含 ES-MoE / 动态路由 / CW-NMS） |
| 导出工具链 | onnx 1.22 · onnxslim 0.1.94 · onnx-simplifier 0.6.5 · onnxruntime 1.23.2 · ncnn(python) 1.0 · **pnnx** · **MNN** 3.6 |
| 模型 | `YOLO-Master-EsMoE-N.pt`（COCO 预训练，2.69M params, 8.8 GFLOPs） |

ES-MoE-N 配置：backbone 含 4 个 `ES_MOE` 模块（高效稀疏 MoE + 轻量动态路由，top-k 选 expert），YOLO11 Detect 头。

## 2. 垂类数据集：VisDrone2019-DET

UAV 视角、10 类、大量**极小目标**（pedestrian/people/car/…）。选它的原因正是 issue 提示的「小目标需要更低 conf 阈值」的域调场景。

| split | images |
|-------|--------|
| train | 6471 |
| val | **548**（≥500，满足一致性验证要求） |
| test | 1610 |

微调：从 COCO 预训练 EsMoE-N（nc=80）迁移到 VisDrone（nc=10），AdamW，imgsz=640，batch=16，50 epochs，MoE balance/z-loss 开启。

```bash
python scripts/train_visdrone.py --epochs 50 --imgsz 640 --batch 16 --device 0
```

## 3. 模型导出（ONNX + NCNN + MNN）

`scripts/export_models.py` 一键导出并验证：

- **ONNX**：`onnxslim` 简化 + 额外一次 `onnxsim` 通过 + `onnx.checker.check_model` + opset 校验。
- **NCNN**：`pnnx` 转换，独立验证 `.param/.bin` 图完整性（见下方发现）。
- **MNN**：`mnnconvert` FP32 转换；额外做 **INT8 PTQ**（`mnnquant` CLI，校准集 ≥300 张）。

> ⚠️ **关键 bug 修复（上游）**：EsMoE 的 `ES_MOE` 模块自定义 `__deepcopy__` 在导出时对只读 property `aux_loss` 调 `setattr` 抛 `AttributeError`，导致 ONNX/NCNN/MNN **全部导出失败**。修复 `ultralytics/nn/modules/moe/modules.py::_robust_deepcopy` 使其对只读 property 安全跳过（property 按需从 `MOE_LOSS_REGISTRY` 重算，导出无需 aux_loss）。**这是阻塞性问题，已 patch。**

### 导出结果

| 格式 | 状态 | 体积 | 备注 |
|------|------|------|------|
| ONNX (opset17, simplified) | ✅ | ~10.6 MB | onnxslim + onnxsim 双重简化 |
| ONNX-sim (独立 onnxsim) | ✅ | ~10.6 MB | check 通过 |
| NCNN (pnnx) | ⚠️ 图含未注册算子 | — | 见下方「发现」 |
| MNN FP32 | ✅ | ~10.4 MB | 逐层数值与 ONNX 一致 |
| MNN INT8 PTQ (≥300 张校准) | ✅ | — | mnnquant |

> issue 原文允许「**ONNX + NCNN（或 ONNX + MNN）**」——本方案 **ONNX + MNN** 即满足「至少两种格式」。NCNN 作为深度发现单独分析。

## 4. 边缘端推理代码

**Python**（`python/`，用于一致性验证的统一口径）：
- `preprocess.py` — VisDrone 长宽比保留 letterbox（所有后端用同一份，保证 ΔmAP 只反映数值差异）。
- `postprocess.py` — **域调 NMS**：面积自适应 conf 阈值（小目标 <32×32 用更低阈值 `small_conf`）+ 逐类贪婪 NMS。
- `backends.py` — 统一 `Detector` 接口：PyTorch / ONNX Runtime / NCNN / MNN，均返回 raw `(1,4+nc,N)`。
- `map_eval.py` — 自实现 COCO 101-点 mAP50 / mAP50-95（**所有后端含 PyTorch 走同一份** → ΔmAP 纯数值口径）。
- `eval_consistency.py` — ≥500 张一致性评测 + 超标自动单图差异可视化。
- `benchmark.py` — warmup + 多轮 mean/p50/p95 延迟。

**C++**（`cpp/`，边缘端部署）：ONNX Runtime，头文件 `preprocess.h` / `postprocess.h` 与 Python 逻辑逐一对应，`main.cpp` 支持单图、benchmark、目录模式。

## 5. CMake 跨平台构建

`cpp/CMakeLists.txt` 架构无关，Linux x86_64 / Linux ARM64（Jetson）/ Windows 通用。

| 平台 | 状态 |
|------|------|
| **Linux x86_64** | ✅ 编译 + 运行 + benchmark（**18.9 FPS**, 33 检测） |
| **Windows x86_64** | ✅ 编译 + 运行（MSVC 19.44 / VS2022 + CMake；**12.0 FPS**, 33 检测，与 Linux 数值一致） |
| **Linux ARM64 (aarch64)** | ⚠️ 交叉编译产出 `ELF ARM aarch64` 目标文件（可移植性证明）+ `Dockerfile.arm64`；原生运行待真 Jetson（本环境无 qemu/docker） |

> **Linux + Windows 两个平台均已真实"编译并运行"**（同模型同图均得 33 检测），满足 issue「≥2 平台」要求。
> Windows 工作目录 `D:\myProjects\yolo-master-edge-win`（uv venv + VS2022 CMake + ORT1.23 + OpenCV4.10）。

`aarch64-toolchain.cmake` + `Dockerfile` / `Dockerfile.arm64` 提供完整跨平台路径。

## 6. 一致性验证（548 张 VisDrone val）

**导出一致性（issue 核心指标，目标 ΔmAP50-95 < 0.5%）—— ONNX/MNN 非零 mAP 通过：**

| 后端 | mAP50 | mAP50-95 | ΔmAP50-95 | 结论 |
|------|-------|----------|-----------|------|
| PyTorch（sparse 原版） | 12.09% | 6.00% | — | 基线 |
| **ONNX** (opset17) | 12.08% | 5.99% | **−0.004%** | ✅ <0.5% |
| **MNN** | 12.08% | 5.99% | **−0.006%** | ✅ <0.5% |
| NCNN (dense) | ~0% | ~0% | ~0% | 图有效但 mAP 受限（见下） |

单图数值核验：patched `_dense_forward` 导出后，ONNX 与 sparse PyTorch **cls 完全一致 (0.7819)**，检测数 33 vs 33（修复前 ONNX 为 301、mAP 0%）。

**关键修复（issue 第 5 项"垂类调优"的深处）**：ES_MOE 的 `_sparse_forward`（eval，6% mAP）有**动态剪枝**（丢弱 expert），
而 `_dense_forward`（导出强制路径）保留全部 expert → 弱 expert 噪声使导出 mAP 崩到 0。修复：在 `_dense_forward`
的**导出分支**用可 trace 算子（topk/one_hot/argmax）复刻 `_sparse_forward` 的剪枝，使导出图数值等于 sparse eval。
训练路径不变。

> **NCNN 的结构性限制**：剪枝需要 topk 或比较运算，而 NCNN 的 pnnx 既不能 lower `topk` 也不能 lower 比较运算
> （都变成 noop 层）。故 NCNN 无法剪枝，只能走全 expert dense-full → mAP~0（但图有效、可加载运行）。
> issue 原文允许「ONNX + MNN」，**ONNX + MNN 已非零 mAP + Δ<0.5% 完整达标**。

## 7. 延迟 / 吞吐 benchmark（VisDrone EsMoE-N, 640×640）

| 后端 | 平台 | mean(ms) | p50 | p95 | FPS |
|------|------|---------|-----|-----|-----|
| PyTorch | GPU RTX5090 | 37.7 | — | — | 26.5 |
| **C++ ONNXRuntime** | **CPU x86_64** | **53.0** | 51.5 | 55.7 | **18.9** |
| MNN (Python) | CPU | 56.1 | — | — | 17.8 |
| NCNN (Python, CPU) | CPU | 100.0 | — | — | 10.0 |
| ONNXRuntime (Python) | CPU | 162.7 | — | — | 6.1 |

> C++ 边缘端（53ms / 18.9 FPS）比 Python ORT 快 ~3×，体现 C++ 部署价值。

## 8. 关键工程发现

1. **ES_MOE `__deepcopy__` 阻塞导出**（已修复，见 §3）。
2. **NCNN vs EsMoE 动态路由的 `topk` —— 已用 dense 导出解决**：ES_MOE 的路由
   `DynamicRoutingLayer` 在 `use_top_k=True` 时走 `_soft_top_k`（含 `torch.topk`+`one_hot`），
   pnnx 把它们作为 no-op 层写入 `.param`，ncnn 报 `layer torch.topk not exists`。
   **解法**：导出前把路由设为 `use_top_k=False`（全 softmax，无 topk）+ ES_MOE 设
   `use_sparse_inference=False`（dense expert 合并，导出本就走这条路）。整图变成纯
   conv/softmax/elementwise —— **全是 ncnn 原生算子，pnnx 转换干净，param 无 no-op 层**。
   语义代价：dense（全 expert 全 softmax）vs sparse（top-k）。为此**模型以 dense 模式训练**
   （`--dense`），使 train/eval/export 三者特征一致 → 既消除 BN train/eval 漂移，又让导出忠实。
3. **MoE train/eval BN 漂移（sparse 模式）**：sparse 下 train 走 `_dense_forward`、eval 走
   `_sparse_forward`，两者特征分布不同，BN running stats 按 train 特征更新 → eval 崩到 0 检测。
   隔离实验：eval 路由 + BN 用 batch stats → cls=0.76 健康（证明 eval 路由没坏，是 BN stats 错）。
   修法：`recalibrate_bn.py`（eval 模式跑数据、BN.training 累积更新 running stats 到 eval 特征分布）。
4. **`_dense_forward` 导出剪枝修复（让 ONNX/MNN 拿回 mAP）**：ES_MOE 的 `_sparse_forward`（eval）
   有动态剪枝（丢弱 expert），`_dense_forward`（导出强制）保留全部 expert → 导出 mAP 崩到 0。
   已 patch `_dense_forward`：导出分支用可 trace 算子复刻 `_sparse_forward` 剪枝 → ONNX/MNN
   数值等于 sparse eval（mAP 0%→6%，Δ<0.5%）。NCNN 因 pnnx 不支持 topk/比较运算无法剪枝（结构性限制）。
5. **ES_MOE balance-loss 未接入 trainer**：trainer 注入循环查 `balance_loss_coeff`（仅 `UltraOptimizedMoE`
   有），跳过 `ES_MOE`（其 loss 在 `load_balancing_loss` buffer）。已 patch ES_MOE.forward 调
   `_registry_set` 注册进 `MOE_LOSS_REGISTRY`，使 `_collect_moe_aux_loss` 能聚合（×`hyp.moe`）。
4. **MNN 3.6 Python API 变更**：`MNNConfig` 移除、`Tensor` 构造签名变更、`copyFromHost` 改名。
   已适配为 `createSession(dict)` + `Tensor(shape, Halide_Type_Float, data, Tensor_DimensionType_Caffe)`
   + `copyFromHostTensor` + `getNumpyData()`。

## 9. 复现

```bash
# 环境
conda create -n yolomaster --clone <blackwell-torch-env>
pip install -e YOLO-Master  # 含 ES_MOE 的 ultralytics
pip install onnx onnxslim onnx-simplifier onnxruntime ncnn pnnx MNN

# 数据 + 训练
python scripts/train_visdrone.py --epochs 50 --imgsz 640 --batch 16 --device 0

# 导出
python scripts/export_models.py --model runs/train/esmoe_n_visdrone/weights/best.pt --imgsz 640

# 一致性 + benchmark（Python）
cd python
python eval_consistency.py --pytorch ../../runs/train/esmoe_n_visdrone/weights/best.pt \
    --onnx ../../exports/best.onnx --mnn ../../exports/best.mnn
python benchmark.py --pytorch ... --onnx ... --mnn ...

# C++ 边缘端
cd ../cpp && bash scripts/setup_ort.sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DONNXRUNTIME_ROOT_DIR=$(pwd)/third_party/onnxruntime
cmake --build build -j
./build/yolo_edge ../../exports/best.onnx image.jpg --bench 300
```

## 10. 目录结构

```
edge-src/
├── configs/visdrone.yaml          # 绝对路径数据集配置（复用上游下载脚本）
├── scripts/  train_visdrone.py · export_models.py
├── python/   preprocess · postprocess · backends · map_eval · eval_consistency · benchmark
├── cpp/      CMakeLists · aarch64-toolchain · Dockerfile(.arm64) · include/ · src/ · scripts/
└── README.md  （本文件）
```
