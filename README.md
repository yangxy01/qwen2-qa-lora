# Qwen2-7B 中文问答 LoRA 微调（qwen2-qa-lora）

基于 [Qwen2-7B-Instruct](https://huggingface.co/Qwen/Qwen2-7B-Instruct) 大语言模型，使用 **QLoRA (4-bit 量化 + LoRA)** 进行指令微调，实现**只需提问即可回答**的开放域中文问答能力。

> 💡 与阅读理解型 QA 不同，微调后的模型**不需要提供参考文章**，直接输入问题即可获得答案——类似 ChatGPT 的使用体验。

---

## 技术架构

| 项目 | 说明 |
|------|------|
| 基座模型 | [Qwen2-7B-Instruct](https://huggingface.co/Qwen/Qwen2-7B-Instruct)（~7B 参数） |
| 模型类型 | Decoder-Only (Causal LM) |
| 任务类型 | 开放域问答 / 指令微调 (SFT) |
| 训练方式 | QLoRA（4-bit 量化 + 低秩适配器，仅训练 ~1.5% 参数） |
| 量化方案 | NF4 + 双重量化（Double Quantization） |
| 对话模板 | Qwen2 ChatML 格式（`<\|im_start\|>` / `<\|im_end\|>`） |
| LoRA 目标模块 | q/k/v/o_proj、gate/up/down_proj（注意力 + FFN 全覆盖） |
| 评估指标 | BLEU-1 ~ BLEU-4 |

---

## 项目结构

```
qwen2-qa-lora/
├── data/
│   ├── train.json          # 原始训练数据（阅读理解格式，约 14520 条）
│   ├── dev.json            # 原始验证数据（约 984 条）
│   ├── train_sft.jsonl     # 转换后的指令微调数据（运行 convert_data.py 生成）
│   └── dev_sft.jsonl       # 转换后的验证数据
├── output/
│   ├── qwen2_qa_lora/      # LoRA adapter 权重（最佳 checkpoint）
│   ├── qwen2_qa_merged/    # 合并后的完整模型（可独立使用）
│   └── loss_curve.png      # 训练/验证 loss 收敛曲线
├── convert_data.py         # 数据格式转换脚本
├── train.py                # QLoRA 微调训练脚本
├── predict.py              # 推理 & 交互问答 & BLEU 评估
├── requirements.txt        # Python 依赖清单
└── README.md
```

---

## 数据格式

### 原始数据（`data/train.json`、`data/dev.json`）

每行一条 JSON，阅读理解格式：

```json
{"context": "迈克尔·乔丹在NBA打了15个赛季...", "question": "乔丹打了多少个赛季", "answer": "15个", "id": 2}
```

### 转换后数据（`data/train_sft.jsonl`、`data/dev_sft.jsonl`）

运行 `convert_data.py` 后生成，多轮对话格式：

```json
{
  "messages": [
    {"role": "system", "content": "你是一个知识渊博的中文问答助手，请根据用户的问题给出简洁准确的回答。"},
    {"role": "user", "content": "乔丹打了多少个赛季"},
    {"role": "assistant", "content": "15个"}
  ]
}
```

> `convert_data.py` 支持两种模式：
> - `direct_qa`（默认）：仅保留问题和答案，训练开放域问答能力
> - `with_context`：保留参考文章，训练阅读理解能力

---

## 环境要求

- Python >= 3.8
- CUDA >= 11.8
- GPU 显存 >= 16GB（单卡最低要求，推荐 24GB+）

### 安装依赖

```bash
pip3 install -r requirements.txt
```

> ⚠️ 部分环境中 `pip` 命令不存在，请使用 `pip3`；同理 `python` 请使用 `python3`。

---

## 使用方式

### 第一步：转换数据格式

将阅读理解数据转为指令微调格式：

```bash
cd /root/qwen2-qa-lora
python3 convert_data.py --mode direct_qa
```

`convert_data.py` 支持的参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mode` | `direct_qa` | 转换模式：`direct_qa`（纯问答）或 `with_context`（带文章） |
| `--train_input` | `data/train.json` | 原始训练集路径 |
| `--dev_input` | `data/dev.json` | 原始验证集路径 |
| `--train_output` | `data/train_sft.jsonl` | 转换后训练集路径 |
| `--dev_output` | `data/dev_sft.jsonl` | 转换后验证集路径 |
| `--seed` | `42` | 随机种子（控制数据 shuffle） |

---

### 第二步：训练模型

```bash
python3 train.py
```

训练说明：
- 自动从 HuggingFace 下载 Qwen2-7B-Instruct 基座模型（约 15GB）
- 使用 **4-bit QLoRA**，仅训练约 **1.5%** 的参数，大幅节省显存
- 支持多 GPU 自动分配（`device_map="auto"`）
- 仅对 assistant 回复部分计算 loss（system 和 user 部分被 mask）
- 每个 epoch 结束后在验证集上计算 dev loss，**自动保存最佳模型**
- 训练完成后自动合并 LoRA 权重到基座模型，生成可独立使用的完整模型

#### 主要训练参数

可在 `train.py` 顶部修改：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MODEL_NAME` | `Qwen/Qwen2-7B-Instruct` | HuggingFace 基座模型名称 |
| `MAX_LENGTH` | 512 | 最大序列长度 |
| `BATCH_SIZE` | 4 | 每卡批大小 |
| `GRAD_ACCUM_STEPS` | 4 | 梯度累积步数（等效 batch = 4×4×GPU数） |
| `NUM_EPOCHS` | 3 | 训练轮数 |
| `LEARNING_RATE` | 2e-4 | 学习率 |
| `WARMUP_RATIO` | 0.05 | 预热比例 |
| `MAX_GRAD_NORM` | 1.0 | 梯度裁剪阈值 |
| `LORA_R` | 64 | LoRA 秩（越大表达能力越强，显存越高） |
| `LORA_ALPHA` | 128 | LoRA 缩放系数 |
| `LORA_DROPOUT` | 0.05 | LoRA Dropout |
| `USE_4BIT` | True | 是否启用 4-bit NF4 量化 |

---

### 第三步：推理与评估

```bash
# 使用合并后的完整模型（推荐，加载速度快）
python3 predict.py --model_path output/qwen2_qa_merged

# 跳过 BLEU 评估，直接进入交互问答
python3 predict.py --model_path output/qwen2_qa_merged --skip_eval

# 使用 LoRA 模式加载（节省磁盘空间，需要基座模型）
python3 predict.py --model_path output/qwen2_qa_lora --base_model Qwen/Qwen2-7B-Instruct --use_4bit
```

`predict.py` 支持的参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model_path` | `output/qwen2_qa_merged` | 模型路径（合并模型或 LoRA adapter） |
| `--base_model` | 无 | 基座模型名（仅 LoRA 模式需要） |
| `--use_4bit` | `False` | LoRA 模式下是否 4-bit 量化加载基座 |
| `--eval_data` | `data/dev_sft.jsonl` | 评估数据路径 |
| `--skip_eval` | `False` | 跳过 BLEU 评估 |

#### 交互示例

```
🙋 你的问题：乔丹打了多少个赛季？
🤖 回答：迈克尔·乔丹在NBA打了15个赛季。

🙋 你的问题：紫禁城占地面积有多大？
🤖 回答：约72万平方米。

🙋 你的问题：exit
再见！
```

> 直接提问即可，**不需要提供参考文章**！输入 `exit` 退出。

---

## 输出文件说明

训练完成后 `output/` 目录包含：

| 文件/目录 | 说明 |
|-----------|------|
| `qwen2_qa_lora/` | LoRA adapter 权重（最佳 dev loss 的 checkpoint） |
| `qwen2_qa_lora/adapter_config.json` | LoRA 配置 |
| `qwen2_qa_lora/adapter_model.safetensors` | LoRA 参数文件 |
| `qwen2_qa_merged/` | 合并后的完整模型（可独立使用，无需基座） |
| `loss_curve.png` | 训练集 & 验证集 loss 收敛曲线 |

---

## 与 T5 阅读理解版本的区别

| | T5 阅读理解 | Qwen2 LoRA 微调（本项目） |
|--|--|--|
| 输入 | 问题 + 参考文章 | **只需问题** |
| 模型大小 | 250M（T5-base） | 7B（Qwen2-7B） |
| 模型架构 | Encoder-Decoder | Decoder-Only |
| 训练方式 | 全参数微调 | QLoRA（仅训练 ~1.5% 参数） |
| 知识来源 | 用户提供的文章 | 训练数据 + 模型预训练知识 |
| 显存需求 | ~4GB | ~16GB（4-bit 量化） |
| 适合场景 | 文档检索问答、客服 | 开放域自由问答 |

---

## 注意事项

- **首次运行**：会从 HuggingFace 下载 Qwen2-7B 模型（约 15GB），确保网络畅通和磁盘空间充足
- **显存不足（OOM）**：减小 `BATCH_SIZE`（如 2 或 1）、减小 `MAX_LENGTH`（如 256）、或减小 `LORA_R`（如 32）
- **pip/python 命令**：请使用 `pip3` 和 `python3`
- **数据质量**：开放域 QA 的效果很大程度取决于训练数据的质量和多样性
- **模型选择**：如需更换基座模型（如 ChatGLM3、Llama3），修改 `train.py` 中的 `MODEL_NAME` 和 `LORA_TARGET_MODULES` 即可
- **数据文件**：`data/` 目录下的原始数据需自行准备，转换后的 `*_sft.jsonl` 由脚本自动生成
