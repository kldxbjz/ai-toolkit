# LoRA 训练扩展

这个分支基于 AI Toolkit 0.14.0。训练仍由 `run.py` 启动。设置 `config.process[].type: saas_diffusion_trainer` 后，扩展在每次优化器更新结束时统一处理进度、保存、预览和停止。原有 `sd_trainer` 和 `diffusion_trainer` 保留默认行为。

## 从一个双卡任务开始

先按仓库说明准备 Python 环境、对应设备的 PyTorch、Accelerate 和模型权重。昇腾还需要匹配的 CANN 和 `torch_npu`。示例按单机两张可见卡编写。先在运行环境中限定可见设备。代码不选物理卡，不设置全局 CUDA 到 NPU 的自动迁移。

从仓库根目录运行。将图片和同名的 `.txt` 描述放进 `./data/`，准备至少两个批次。模型已有本地副本时，按相应加载器要求设置 `model.name_or_path`。每次独立实验使用新的输出目录和数据库。示例默认使用未量化的模型、BF16 训练和 FP32 LoRA 导出。

```bash
export AITK_JOB_ID=demo-a
python saas/control.py ./runs/zimage.db "$AITK_JOB_ID" init
accelerate launch --config_file saas/fsdp2.yaml --main_process_port 0 run.py saas/zimage.yaml
```

另一个终端可以查看进度并请求操作。下列命令按需执行。示例只有 4 步，手动测试时可以先调大 `train.steps`。

```bash
python saas/control.py ./runs/zimage.db demo-a status
python saas/control.py ./runs/zimage.db demo-a preview
python saas/control.py ./runs/zimage.db demo-a save
python saas/control.py ./runs/zimage.db demo-a save-stop
```

- `save-stop` 在同一事务中置位保存和停止。训练器在下一次完成更新后收集权重与优化器状态，主进程写入、回读、发布，然后确认保存并停止。`stop` 单独使用时不强制存档。`requeue` 写回队列状态，重新启动需由外部进程完成。
- 这些标志是布尔位。重复提交可能合并，提交命令的返回值只表示数据库中的请求。归档结果看 `checkpoint` 事件和清单。训练器禁用采样时会记录 `preview_rejected`。加载期间的请求等到训练更新边界处理。
- `control.py init` 只创建独立测试库，不能覆盖已有数据库。接已有 UI 时使用真实的 `Job.id` 和 `sqlite_db_path`，跳过 `init`。这套命令不发送系统信号。Web 端直接发送信号、机器断连和通信卡死不具备相同的保存语义。
- [FLUX.2-dev](flux2.yaml) 可沿用上述命令，配置和数据库文件名改为 `flux2.yaml` 与 `flux2.db`。单卡任务用 `python run.py 配置文件` 启动，实际可用模型取决于显存。无需动态控制时可不设置 `AITK_JOB_ID`。
- [InstructPix2Pix](instruct_pix2pix.yaml) 是独立模型扩展。单卡运行 `python run.py saas/instruct_pix2pix.yaml`。按示例准备本地底模、同名原图与编辑目标、指令文本和预览输入。普通训练器也可以选择此 `model.arch`。

## 读结果和选择存档

在 `training_folder/config.name/` 下查看结果。

| 位置 | 含义 |
| --- | --- |
| `training-events.jsonl` | 每次实际更新的 loss、步号、运行 ID 和来源存档。双卡记录两进程等权平均。另有 `checkpoint`、`preview`、`restored` 和主动停止等事件 |
| `loss_log.db` | 开启 UI Logger 后保留的原生日志。原生步号和记录频率沿用上游语义 |
| `samples/` | 由主进程写入预览。`sample_every` 和 `save_every` 可独立设置。两种请求恰好落在同一步时各处理一次 |
| `.runner-checkpoints/step-…/` | 每次保存单独存放权重、CPU 上的 `optimizer.pt`、`manifest.json`。Wan 双阶段权重可成对存放。清单含文件大小、SHA-256、步号、架构、参数顺序、优化器和父存档 |

`max_step_saves_to_keep` 仅轮转原生输出。独立归档会持续占用磁盘。读取归档时只选已发布的 `step-*` 目录。只从可信来源恢复训练文件，文件哈希用于检测损坏。

```bash
python -m saas.verify ./runs/zimage-demo
ls -d ./runs/zimage-demo/.runner-checkpoints/step-*
```

选择一份已列出的存档。以下示例要求第 2 步仅有一份存档。多份时改为明确的目录。恢复工具拒绝覆盖已有输出目录。

```bash
python extensions/saas_trainer/checkpoints.py ./runs/zimage-demo/.runner-checkpoints/step-000000002-* --into ./resume/zimage-demo
python - <<'PY'
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path("saas/zimage.yaml").read_text())
proc = cfg["config"]["process"][0]
proc.update(training_folder="./resume", sqlite_db_path="./resume/job.db")
proc["train"]["steps"] = 6
Path("resume/continue.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
export AITK_JOB_ID=demo-b
python saas/control.py ./resume/job.db "$AITK_JOB_ID" init
accelerate launch --config_file saas/fsdp2.yaml --main_process_port 0 run.py resume/continue.yaml
python -m saas.verify ./resume/zimage-demo
```

`train.steps` 是总目标。选第 2 步并设为 6 时，预期新增第 3 到第 6 步。保持相同底模、LoRA 结构、参数顺序和优化器。扩展会在更新前重新收集 LoRA 和优化器状态，与所选存档逐项比较。跨设备迁移只复制整个选中目录，底模和数据需在目标端另行提供。未归档随机数、数据游标、完整调度器和梯度累积中间状态，恢复两类张量不保证后续轨迹逐步一致。

## 适用范围

- 这条路径面向独立、未合并的 LoRA。分片续训使用普通 AdamW 的 `step`、`exp_avg` 和 `exp_avg_sq`，示例设置 `foreach: false`。保持 `gradient_accumulation_steps: 1`。不支持 EMA、额外可训练组件或独立正则化数据加载器。
- FSDP2 需要 `low_vram: true`、预分桶数据、缓存 latent 与文本特征。语言模型路径单独处理缓存。`saas.text_embed_cache_batch` 默认 1，只影响文本缓存。`saas.load_on_cpu` 和 `saas.block_paths` 可覆盖自动检测。分片前会检查主干位置，准备后检查可训练参数是否为 DTensor。
- 在线预览要求各进程使用相同的固定提示词、输入条件与种子。仅主进程发布图片。旧式模型加载器在双卡下需要 `disable_sampling: true`。已测模型与限制见 [验证记录](verification.md)。
- 硬件和模型差异见 [模型配置](../extensions/saas_trainer/profiles.py) 与 [算子实现](../extensions/saas_trainer/npu.py)。扩展使用子类、显式模块、PyTorch 的前向或状态钩子，以及训练线程作用域内的 `TorchFunctionMode`。保留 AI Toolkit 原有 LoRA 注入机制。
- 进程间同步依赖同一个作业、可访问的目录和健康的通信组。主进程写盘失败会传给同组进程。进程被强杀或通信链路中断仍需外部超时与回收机制。

## 训练结果复核

对比两份训练实现时，应固定底模、数据顺序、种子和算子路径。逐步核对梯度、LoRA 和 AdamW 时，首次出现差异的位置比单独比较最终 loss 更容易定位问题。具体复测条件见[验证记录](verification.md)。

部分昇腾模型可在训练进程的 `saas` 段显式选择 PyTorch 数学注意力。此开关默认关闭，适合短训核对。两版需使用相同的注意力实现。

```yaml
# config.process[] 内
saas:
  reference_attention: true
```

该选项仅对 [forward.py](forward.py) 列出的架构生效。它通过目标模块的前向钩子覆盖首次前向与梯度重算，仅在训练线程的相应调用内切换 SDPA。使用 PyTorch 内部 ATen 数学接口，要求注意力 dropout 为零。会改变数值路径和显存开销。长视频的注意力矩阵较大，按头分组并在反向传播时重算。变更 PyTorch 后需重新验证该接口和梯度。

## 升级检查

默认路径仅在三个已有文件增加入口。其余代码集中在 `extensions/saas_trainer/`、`extensions/instruct_pix2pix/` 和本目录。

| 原有文件 | 升级时核对 |
| --- | --- |
| `jobs/process/BaseSDTrainProcess.py` | 模型类解析、首次主干放置、非主进程是否参与预览 |
| `toolkit/models/base_model.py` | 主进程发布预览、采样后和预测前的精度转换 |
| `toolkit/dataloader_mixins.py` | 文本缓存分批与待编码队列上限。未 opt in 时仍使用原常量 |

在新的本地分支试合并上游，保留已验证分支。按需配置名为 `upstream` 的原仓库远端。

```bash
git fetch upstream
git switch -c test/lora-upgrade feature/lora-training-runtime
git merge --no-commit --no-ff upstream/main
python -B -m unittest discover -s saas/tests -v
git apply --check saas/compat/*.patch
```

在可用设备上复测原生训练、手动预览、存档恢复和异常写盘。检查 `DiffusionTrainer.end_step_hook`、`post_save_hook`、实际优化器更新时机、模型自身的导出键转换与分片入口。这些接口可能在没有文本冲突时发生变化。

[可选兼容补丁](compat/README.md) 独立维护。普通配置不需要应用它们。
