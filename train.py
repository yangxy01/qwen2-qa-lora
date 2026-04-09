"""
Qwen2-7B LoRA 微调训练脚本

功能：
  - 使用 QLoRA (4-bit 量化 + LoRA) 对 Qwen2-7B 进行指令微调
  - 支持多 GPU 训练
  - 训练完成后合并 LoRA 权重并保存完整模型
"""

import json
import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from tqdm import tqdm

# ===================== 配置参数 =====================
MODEL_NAME = "Qwen/Qwen2-7B-Instruct"  # HuggingFace 模型名
TRAIN_DATA_PATH = "data/train_sft.jsonl"
DEV_DATA_PATH = "data/dev_sft.jsonl"
OUTPUT_DIR = "output/qwen2_qa_lora"
MERGED_MODEL_DIR = "output/qwen2_qa_merged"
LOSS_CURVE_PATH = "output/loss_curve.png"

# 训练超参
MAX_LENGTH = 512          # 最大序列长度
BATCH_SIZE = 4            # 每卡 batch size
GRAD_ACCUM_STEPS = 4      # 梯度累积步数（等效 batch_size = 4 * 4 * N_GPU）
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0

# LoRA 参数
LORA_R = 64               # LoRA 秩
LORA_ALPHA = 128           # LoRA alpha
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# 量化配置
USE_4BIT = True            # 启用 4-bit QLoRA 量化

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===================== 数据集 =====================
class SFTDataset(Dataset):
    """指令微调数据集，将 messages 对话格式转为 input_ids + labels"""

    def __init__(self, data_path: str, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.samples.append(json.loads(line))

        print(f"加载 {data_path}: {len(self.samples)} 条样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        messages = item["messages"]

        # 使用 tokenizer 的 chat template 构造完整对话文本
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        # tokenize
        encodings = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = encodings["input_ids"].squeeze(0)
        attention_mask = encodings["attention_mask"].squeeze(0)

        # 构造 labels：只对 assistant 回复部分计算 loss
        labels = input_ids.clone()

        # 找到 assistant 回复的起始位置，mask 掉前面的部分
        # Qwen2 chat template 中 assistant 回复前有 "<|im_start|>assistant\n"
        assistant_token = self.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        input_ids_list = input_ids.tolist()

        # 找最后一个 assistant 标记的位置
        assistant_start = -1
        for i in range(len(input_ids_list) - len(assistant_token) + 1):
            if input_ids_list[i:i + len(assistant_token)] == assistant_token:
                assistant_start = i + len(assistant_token)

        if assistant_start > 0:
            labels[:assistant_start] = -100

        # padding 部分也 mask 掉
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# ===================== 绘制 loss 曲线 =====================
def plot_loss_curve(train_losses: list, dev_losses: list, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs = list(range(1, len(train_losses) + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    plt.plot(epochs, dev_losses, marker="s", label="Dev Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Qwen2-7B QLoRA Fine-tuning Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"收敛曲线已保存至：{save_path}")


# ===================== 训练一个 epoch =====================
def train_one_epoch(model, data_loader, optimizer, scheduler, grad_accum_steps):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    progress_bar = tqdm(data_loader, desc="Training")
    for step, batch in enumerate(progress_bar):
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        labels = batch["labels"].to(DEVICE, non_blocking=True)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss / grad_accum_steps
        loss.backward()

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(data_loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += outputs.loss.item()
        progress_bar.set_postfix(loss=f"{outputs.loss.item():.4f}")

    return total_loss / len(data_loader)


# ===================== 验证一个 epoch =====================
@torch.no_grad()
def evaluate_one_epoch(model, data_loader):
    model.eval()
    total_loss = 0.0

    for batch in tqdm(data_loader, desc="Evaluating"):
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        labels = batch["labels"].to(DEVICE, non_blocking=True)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += outputs.loss.item()

    return total_loss / len(data_loader)


# ===================== 主流程 =====================
def main():
    print(f"设备：{DEVICE}，GPU 数量：{torch.cuda.device_count()}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MERGED_MODEL_DIR, exist_ok=True)

    # ---------- 1. 加载 tokenizer ----------
    print(f"\n加载 tokenizer：{MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # 生成式模型左 padding

    # ---------- 2. 加载模型（4-bit 量化）----------
    print(f"加载模型（4-bit QLoRA 量化）：{MODEL_NAME}")
    if USE_4BIT:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )

    # ---------- 3. 配置 LoRA ----------
    print("配置 LoRA 适配器...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ---------- 4. 加载数据 ----------
    print("\n加载训练数据...")
    train_dataset = SFTDataset(TRAIN_DATA_PATH, tokenizer, MAX_LENGTH)
    dev_dataset = SFTDataset(DEV_DATA_PATH, tokenizer, MAX_LENGTH)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )
    dev_loader = DataLoader(
        dev_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    effective_batch = BATCH_SIZE * GRAD_ACCUM_STEPS * max(torch.cuda.device_count(), 1)
    print(f"训练集：{len(train_dataset)} 条，验证集：{len(dev_dataset)} 条")
    print(f"Batch Size: {BATCH_SIZE} × 梯度累积 {GRAD_ACCUM_STEPS} × GPU {max(torch.cuda.device_count(), 1)} = 等效 {effective_batch}")

    # ---------- 5. 优化器 & 调度器 ----------
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = (len(train_loader) // GRAD_ACCUM_STEPS + 1) * NUM_EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # ---------- 6. 训练循环 ----------
    print(f"\n开始训练，共 {NUM_EPOCHS} 个 epoch...")
    train_losses = []
    dev_losses = []
    best_dev_loss = float("inf")

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n========== Epoch {epoch}/{NUM_EPOCHS} ==========")
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, GRAD_ACCUM_STEPS)
        dev_loss = evaluate_one_epoch(model, dev_loader)

        train_losses.append(train_loss)
        dev_losses.append(dev_loss)
        print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Dev Loss: {dev_loss:.4f}")

        # 保存最佳 LoRA 权重
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
            print(f"  ✅ 最佳模型已保存至 {OUTPUT_DIR} (Dev Loss: {dev_loss:.4f})")

    # ---------- 7. 合并 LoRA 权重到完整模型 ----------
    print("\n合并 LoRA 权重到基础模型...")
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(MERGED_MODEL_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_MODEL_DIR)
    print(f"合并后的完整模型已保存至：{MERGED_MODEL_DIR}")

    # ---------- 8. 绘制 loss 曲线 ----------
    plot_loss_curve(train_losses, dev_losses, LOSS_CURVE_PATH)

    print("\n🎉 训练完成！")
    print(f"  LoRA 权重：{OUTPUT_DIR}")
    print(f"  合并模型：{MERGED_MODEL_DIR}")
    print(f"  Loss 曲线：{LOSS_CURVE_PATH}")


if __name__ == "__main__":
    main()
