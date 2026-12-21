# 仅在需要时应用的模型兼容改动

这些补丁基于 0.14.0，面向特定权重和依赖组合。默认分支未将它们应用到已有模型源码。每个补丁都改变所在检出目录内对应加载器或算子的行为，可能同时影响其他训练器。使用单独的 Git 工作树或镜像，在启动进程前应用。上游已修复时可直接省略。

```bash
git worktree add --detach ../aitk-fasth3 HEAD
cd ../aitk-fasth3
git apply --check saas/compat/fasth3-npu.patch
git apply saas/compat/fasth3-npu.patch
```

| 文件 | 作用和边界 |
| --- | --- |
| `fasth3-cuda-order.patch` | FastH3 在 CUDA 上使用原有 Triton 稀疏注意力。仅在启用 PyTorch 确定性算法时，按查询块编号排列反向索引，保留每行有效块数和选中的集合。配对复测时两端都应用这份补丁 |
| `fasth3-npu.patch` | FastH3 在 NPU 上保留原模型的池化、Top-K、前缀、有效位和门控。视频查询只收集选中的 K/V 块。要求门控存在且 Top-K 少于视频块数。验证用 `python -m saas.verify 输出目录 --require-vsa` |
| `flite.patch` | F-Lite 的 VAE 使用连续内存布局。供原有通道布局转换不兼容的版本使用 |
| `lumina2.patch` | 让旧加载器保留原始 Gemma2 文本编码器，影响该加载器中的 Gemma2 实例 |
| `yue2.patch` | 对齐 SheetSage 的可选词嵌入构造参数，验证只读旋转频率与公式相同 |
| `qwen-torch.patch` | Qwen 3.5/3.8 使用 Transformers 对应的 PyTorch 实现，按值头数扩展查询和键头 |
| `w4a8-npu.patch` | 仅在 NPU 的 W4A8 eager 解码中用查表转换 E4M3 缩放值 |
| `radiance-x0.patch` | 仅适配同时含空 `__x0__` 和 `__sequential__` 标记、patch size 为 16 的 Radiance 训练权重。校验键名并把预测转换为速度，关闭采样 |

## 可选单卡 FLUX.1 配置

这组配置使用模型的注意力处理器接口和 LoRA 模块类参数，直接在默认分支使用。限定普通线性 LoRA、rank 与 alpha 均为 16、无 dropout、BF16 激活、禁用预览。把下面的内容放在 `config.process[]` 的训练进程内。

```yaml
saas:
  flux:
    mixed_lora: true
    sdpa: bsnd
    rms: true
    rope: fp32
```

- H20 上的实测组合为 `mixed_lora: true` 和 `sdpa: flash`，移除 `rms` 和 `rope`。其他可选实现为 `efficient`、`cudnn`。
- 昇腾上的实测组合见上。其他可选实现为 `bnsd`、`rope: bf16`。
- 省略 `flux` 保留原实现。该实验只处理标准 FLUX.1 处理器的非融合投影、无掩码输入。新版本 Diffusers 若改变处理器接口，需要重新对照前向和梯度。
