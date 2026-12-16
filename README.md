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
sft   基线   跑2轮  [{'BERTScore-F1': 0.87041, 'BERTScore-P': 0.873859, 'BERTScore-R': 0.868715, 'BLEU': 36.4159, 'ROUGE-L': 0.545492, 'Coverage': 1.0}]

sft+ LLRD + EMA  跑1轮 [{'BERTScore-F1': 0.87065, 'BERTScore-P': 0.875037, 'BERTScore-R': 0.867998, 'BLEU': 36.4542, 'ROUGE-L': 0.545982, 'Coverage': 1.0}]

sft+ LLRD + EMA  跑2轮[{'BERTScore-F1': 0.871499, 'BERTScore-P': 0.87599, 'BERTScore-R': 0.868671, 'BLEU': 36.9931, 'ROUGE-L': 0.550952, 'Coverage': 1.0}]

