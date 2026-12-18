# MENA 文化视觉问答（VQA）大模型微调与强化学习项目

本项目基于 Qwen-3.5 9B 多模态大模型，针对中东与北非（MENA）文化场景的视觉问答任务，进行了 SFT（监督微调）训练。最终使用官方评分脚本（`score.py`）通过 BERTScore-F1 指标进行性能评估。

## 🛠️ 环境要求

使用 AutoDL RTX 5090 实例，已验证的稳定环境如下：

- **Python**: 3.11
- **PyTorch**: 2.9.1+cu128 (必须严格匹配 CUDA 版本)
- **关键依赖**:
  - `unsloth`
  - `transformers`
  - `trl`
  - `bert-score`
  - `sacrebleu` (评测用)

## 📂 目录结构

- `SFT/`：包含监督微调脚本及多线程图像预处理逻辑。
- `score.py`：官方评测脚本（依赖 `backbone.py` 和 `sacrebleu`）。
- 
# 实验记录（MMCultureQA Task 2 · MENA en）

## 共同设定（E-001 ~ E-012 默认沿用，个别实验的覆盖项在条目内标注）

- 模型：Qwen3.5-9B，16bit 量化
- 训练方式：SFT（监督微调，E-001 ~ E-012 均为 SFT）
- 训练轮数：1 epoch
- MAX_SIDE = 1024（训练与评测均使用）
- weight_decay = 0.001
- per_device_train_batch_size = 4
- gradient_accumulation_steps = 4（有效 batch size = 16）

## E-001 · 2026-12-16 · Qwen3.5-9B

- 数据量：1000 条
- LoRA：r=64，lora_alpha=64
- 指标：
  - BERTScore-F1: 0.86022
  - BERTScore-P: 0.86511
  - BERTScore-R: 0.857265
  - BLEU: 33.5837
  - ROUGE-L: 0.518005
  - Coverage: 1.0

## E-002 · 2026-12-16 · Qwen3.5-9B

- 数据量：1000 条
- LoRA：r=32，lora_alpha=32
- 指标：
  - BERTScore-F1: 0.860066
  - BERTScore-P: 0.862465
  - BERTScore-R: 0.859647
  - BLEU: 34.0057
  - ROUGE-L: 0.516789
  - Coverage: 1.0

## E-003 · 2026-12-16 · Qwen3.5-9B

- 数据量：1000 条
- LoRA：r=32，lora_alpha=64
- 指标：
  - BERTScore-F1: 0.858142
  - BERTScore-P: 0.85933
  - BERTScore-R: 0.85893
  - BLEU: 33.283
  - ROUGE-L: 0.511747
  - Coverage: 1.0

## E-004 · 2026-12-17 · Qwen3.5-9B

- 数据量：5000 条
- LoRA：r=32，lora_alpha=32
- 指标：
  - BERTScore-F1: 0.865306
  - BERTScore-P: 0.871642
  - BERTScore-R: 0.860869
  - BLEU: 34.743
  - ROUGE-L: 0.534746
  - Coverage: 1.0

## E-005 · 2026-12-17 · Qwen3.5-9B

- 数据量：10000 条
- LoRA：r=32，lora_alpha=32
- per_device_train_batch_size = 8，gradient_accumulation_steps = 4（覆盖默认 4×4，有效 batch size = 32）
- 指标：
  - BERTScore-F1: 0.867263
  - BERTScore-P: 0.871196
  - BERTScore-R: 0.865158
  - BLEU: 35.81
  - ROUGE-L: 0.536725
  - Coverage: 1.0

## E-006 · 2026-12-17 · Qwen3.5-9B

- 数据量：5000 条
- LoRA：r=32，lora_alpha=64（覆盖默认 α=32）
- per_device_train_batch_size = 8，gradient_accumulation_steps = 4（覆盖默认 4×4，有效 batch size = 32）
- 指标：
  - BERTScore-F1: 0.864768
  - BERTScore-P: 0.871348
  - BERTScore-R: 0.860155
  - BLEU: 34.6107
  - ROUGE-L: 0.533145
  - Coverage: 1.0

## E-007 · 2026-12-17 · Qwen3.5-9B

- 数据量：5000 条
- LoRA：r=32，lora_alpha=64（覆盖默认 α=32）
- per_device_train_batch_size = 16，gradient_accumulation_steps = 1（覆盖默认 4×4，有效 batch size = 16）
- 指标：
  - BERTScore-F1: 0.865333
  - BERTScore-P: 0.870549
  - BERTScore-R: 0.862021
  - BLEU: 35.1713
  - ROUGE-L: 0.533926
  - Coverage: 1.0

## E-008 · 2026-12-17 · Qwen3.5-9B

- 数据量：5000 条
- LoRA：r=64，lora_alpha=64（覆盖默认 r=32、α=32）
- per_device_train_batch_size = 16，gradient_accumulation_steps = 1（覆盖默认 4×4，有效 batch size = 16）
- 指标：
  - BERTScore-F1: 0.866027
  - BERTScore-P: 0.872503
  - BERTScore-R: 0.861414
  - BLEU: 35.0232
  - ROUGE-L: 0.536378
  - Coverage: 1.0

## E-009 · 2026-12-17 · Qwen3.5-9B

- 数据量：10000 条
- LoRA：r=64，lora_alpha=64（覆盖默认 r=32、α=32）
- per_device_train_batch_size = 16，gradient_accumulation_steps = 1（覆盖默认 4×4，有效 batch size = 16）
- 指标：
  - BERTScore-F1: 0.868336
  - BERTScore-P: 0.87408
  - BERTScore-R: 0.864508
  - BLEU: 35.9159
  - ROUGE-L: 0.542937
  - Coverage: 1.0

## E-010 · 2026-12-17 · Qwen3.5-9B

- 数据量：10000 条
- LoRA：r=64，lora_alpha=64（覆盖默认 r=32、α=32）
- per_device_train_batch_size = 16，gradient_accumulation_steps = 1（沿用 E-009，有效 batch size = 16）
- MAX_SIDE：训练 1024，评测 1200（评测阶段覆盖项）
- 指标：
  - BERTScore-F1: 0.870512
  - BERTScore-P: 0.876092
  - BERTScore-R: 0.866782
  - BLEU: 36.445
  - ROUGE-L: 0.547706
  - Coverage: 1.0

## E-011 · 2026-12-18 · Qwen3.5-9B

- 数据量：10000 条
- LoRA：r=64，lora_alpha=128（α/r=2，覆盖默认 α=r）
- per_device_train_batch_size = 16，gradient_accumulation_steps = 1（沿用 E-009/E-010，有效 batch size = 16）
- MAX_SIDE：训练 1024，评测 1024
- 指标：
  - BERTScore-F1: 0.868835
  - BERTScore-P: 0.874399
  - BERTScore-R: 0.865047
  - BLEU: 35.8965
  - ROUGE-L: 0.542714
  - Coverage: 1.0

## E-012 · 2026-12-18 · Qwen3.5-9B

- 数据量：10000 条
- LoRA：r=32，lora_alpha=64（α/r=2，覆盖默认 α=r）
- per_device_train_batch_size = 8，gradient_accumulation_steps = 4（沿用 E-005/E-006，有效 batch size = 32）
- MAX_SIDE：训练 1024，评测 1024
- 指标：
  - BERTScore-F1: 0.868114
  - BERTScore-P: 0.874405
  - BERTScore-R: 0.863632
  - BLEU: 35.6903
  - ROUGE-L: 0.541022
  - Coverage: 1.0


