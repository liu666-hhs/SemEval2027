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

### 1. SFT (监督微调) 阶段
- **核心配置**：
  - `batch_size=4`, `gradient_accumulation_steps=8`
  - `learning_rate=2e-4`, `max_seq_length=1200`
  - 微调模块：`finetune_vision_layers=True`, `finetune_language_layers=True`

奖励函数 (Reward Function)：
使用 jhu-clsp/mmBERT-base 模型计算 BERTScore F1（提取第 17 层特征）。

<img width="485" height="93" alt="image" src="https://github.com/user-attachments/assets/9b62725b-867d-4d2a-8d47-9563b91074fe" />

当前分数
<img width="656" height="22" alt="image" src="https://github.com/user-attachments/assets/3a2bd945-00f4-41fd-92c6-0c3e9ca8e461" />
错点：认不清图片文字还有文化地点

