# YOLO-Master 框架 Patch（复现必读）

本部署对 [Tencent/YOLO-Master](https://github.com/Tencent/YOLO-Master) 的 `ultralytics/nn/modules/moe/modules.py` 应用了 3 个 patch。
在克隆 YOLO-Master 后、训练/导出前应用（顺序无关）。`scripts/patch_dense_forward.py` 已含其中一个；另外两个给出 diff。

## Patch 1 — `ES_MOE.__deepcopy__` 对只读 property 崩溃（阻塞全部导出）

**症状**：`model.export(format=...)` 时 `deepcopy(model)` 抛 `AttributeError: can't set attribute 'aux_loss'`，ONNX/NCNN/MNN **全部失败**。

**根因**：`_robust_deepcopy` 在 `except Exception` 分支里仍 `setattr(new_obj, k, v)`，对只读 property（`aux_loss` 从 `MOE_LOSS_REGISTRY` 取值）再次抛错。

**修复**（`ultralytics/nn/modules/moe/modules.py` 的 `_robust_deepcopy`，`except Exception` 分支）：
```python
except Exception:
    try:
        setattr(new_obj, k, v)
    except AttributeError:
        # Read-only @property (e.g. aux_loss) — recompute on access, safe to skip.
        pass
```

## Patch 2 — `ES_MOE._dense_forward` 导出剪枝（让 ONNX/MNN 拿回 mAP）★最关键

**症状**：导出（强制走 `_dense_forward`）后 mAP 从 6% 崩到 0%。

**根因**：`_sparse_forward`（eval）有动态剪枝丢弱 expert，`_dense_forward`（导出）保留全部 → 弱 expert 噪声。

**修复**：`python scripts/patch_dense_forward.py ultralytics/nn/modules/moe/modules.py`
（在 `_dense_forward` 导出分支用 topk/one_hot/argmax 复刻 `_sparse_forward` 剪枝；训练路径不变；NCNN 走全 expert dense-full 因 pnnx 不支持 topk）。

## Patch 3 — ES_MOE balance-loss 未接入 trainer

**症状**：训练日志 `Config injected into 0 MoE modules`，路由可能坍缩。

**根因**：trainer 的注入/聚合查 `balance_loss_coeff` / `MOE_LOSS_REGISTRY`（仅 `UltraOptimizedMoE` 用），`ES_MOE` 把 balance loss 存进 `load_balancing_loss` buffer 但没 `_registry_set`。

**修复**（`ES_MOE.forward`，`load_balance_loss = self._compute_load_balancing_loss(...)` 之后）：
```python
if self.training:
    _registry_set(self, load_balance_loss)   # 使 _collect_moe_aux_loss 能聚合
```

## 附：BN 重校准（独立脚本，非框架 patch）

微调后若 eval 出 0 检测（BN running stats 与 eval 特征分布不匹配），跑：
`python scripts/recalibrate_bn.py --src best.pt --dst best_recal.pt --device 0`
（eval 模式跑 ≥512 张数据、BN.training 累积更新 running stats 到 eval 特征分布）。
