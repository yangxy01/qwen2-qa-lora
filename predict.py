"""
Qwen2-7B 微调模型推理脚本

功能：
  - 加载微调后的模型（支持 LoRA 模式和合并模型模式）
  - 交互式问答：直接输入问题，模型回答
  - 批量评估：在验证集上计算 BLEU 分数
"""

import json
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from tqdm import tqdm

try:
    from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
except ImportError:
    corpus_bleu = None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SYSTEM_PROMPT = "你是一个知识渊博的中文问答助手，请根据用户的问题给出简洁准确的回答。"


def load_model(model_path: str, base_model_name: str = None, use_4bit: bool = False):
    """
    加载模型。

    如果 base_model_name 不为空，则按 LoRA 模式加载（base + adapter）。
    否则直接加载合并后的完整模型。
    """
    print(f"加载模型：{model_path}")

    if base_model_name:
        # LoRA 模式：先加载基座，再挂 adapter
        print(f"  基座模型：{base_model_name}")
        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.float32,
            )
        model = PeftModel.from_pretrained(base_model, model_path)
    else:
        # 合并后的完整模型
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float32,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path if not base_model_name else base_model_name,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return tokenizer, model


def generate_answer(question: str, tokenizer, model, max_new_tokens: int = 128) -> str:
    """给定问题，生成回答"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,       # greedy，保证可复现
            top_p=None,
            top_k=None,
            temperature=None,
            pad_token_id=tokenizer.pad_token_id,
        )

    # 只取新生成的部分
    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return answer


def evaluate_bleu(tokenizer, model, dev_data_path: str):
    """在验证集上计算 BLEU 指标"""
    if corpus_bleu is None:
        print("⚠️ 未安装 nltk，跳过 BLEU 评估。请运行: pip3 install nltk")
        return

    references = []
    hypotheses = []

    with open(dev_data_path, "r", encoding="utf-8") as f:
        samples = [json.loads(line.strip()) for line in f if line.strip()]

    print(f"验证集共 {len(samples)} 条样本，开始预测...")

    for item in tqdm(samples, desc="BLEU Evaluation"):
        # 从 messages 中提取问题和参考答案
        user_msg = None
        ref_answer = None
        for msg in item["messages"]:
            if msg["role"] == "user":
                user_msg = msg["content"]
            elif msg["role"] == "assistant":
                ref_answer = msg["content"]

        if not user_msg or not ref_answer:
            continue

        predicted = generate_answer(user_msg, tokenizer, model)

        # 字符级分词（适合中文）
        references.append([list(ref_answer)])
        hypotheses.append(list(predicted))

    smoothing = SmoothingFunction().method1
    bleu_1 = corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0), smoothing_function=smoothing)
    bleu_2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothing)
    bleu_3 = corpus_bleu(references, hypotheses, weights=(1/3, 1/3, 1/3, 0), smoothing_function=smoothing)
    bleu_4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothing)

    print("\n========== BLEU 评估结果 ==========")
    print(f"BLEU-1: {bleu_1:.4f}")
    print(f"BLEU-2: {bleu_2:.4f}")
    print(f"BLEU-3: {bleu_3:.4f}")
    print(f"BLEU-4: {bleu_4:.4f}")


def interactive_chat(tokenizer, model):
    """交互式问答"""
    print("\n========== 交互式问答（输入 'exit' 退出）==========")
    print("直接输入你的问题，无需提供参考文章！\n")

    while True:
        question = input("🙋 你的问题：").strip()
        if question.lower() == "exit":
            print("再见！")
            break
        if not question:
            continue

        answer = generate_answer(question, tokenizer, model)
        print(f"🤖 回答：{answer}\n")


def main():
    parser = argparse.ArgumentParser(description="Qwen2 QA 推理")
    parser.add_argument("--model_path", default="output/qwen2_qa_lora",
                        help="模型路径（LoRA adapter 目录 或 合并后的模型）")
    parser.add_argument("--base_model", default="Qwen/Qwen2-7B-Instruct",
                        help="基座模型名（LoRA 模式需要，设为空字符串可直接加载合并模型）")
    parser.add_argument("--use_4bit", action="store_true", default=False,
                        help="LoRA 模式下是否用 4-bit 量化加载基座")
    parser.add_argument("--eval_data", default="data/dev_sft.jsonl", help="评估数据路径")
    parser.add_argument("--skip_eval", action="store_true", help="跳过 BLEU 评估")
    args = parser.parse_args()

    base = args.base_model if args.base_model else None
    tokenizer, model = load_model(args.model_path, base, args.use_4bit)

    if not args.skip_eval:
        evaluate_bleu(tokenizer, model, args.eval_data)

    interactive_chat(tokenizer, model)


if __name__ == "__main__":
    main()
