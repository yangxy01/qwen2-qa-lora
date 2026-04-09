"""
数据格式转换：将阅读理解数据 (context+question→answer) 转为指令微调格式。

支持两种模式：
  1. with_context  — 带参考文章的问答（阅读理解）
  2. direct_qa     — 仅问题→答案（闭卷 QA / 开放域问答）

输出为 JSON Lines 格式，每行一个对话样本：
  {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}
"""

import json
import argparse
import os
import random


def convert_sample(item: dict, mode: str) -> dict:
    """将单条样本转为多轮对话格式"""
    system_msg = "你是一个知识渊博的中文问答助手，请根据用户的问题给出简洁准确的回答。"

    if mode == "with_context":
        user_msg = f"参考文章：{item['context']}\n\n问题：{item['question']}"
    else:  # direct_qa
        user_msg = item["question"]

    assistant_msg = item["answer"]

    return {
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
    }


def convert_file(input_path: str, output_path: str, mode: str):
    """转换整个文件"""
    samples = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            samples.append(convert_sample(item, mode))

    random.shuffle(samples)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"[{mode}] {input_path} → {output_path}  ({len(samples)} 条样本)")


def main():
    parser = argparse.ArgumentParser(description="转换 QA 数据为指令微调格式")
    parser.add_argument("--mode", choices=["with_context", "direct_qa"], default="direct_qa",
                        help="转换模式：with_context(带文章) 或 direct_qa(仅问答，默认)")
    parser.add_argument("--train_input", default="data/train.json")
    parser.add_argument("--dev_input", default="data/dev.json")
    parser.add_argument("--train_output", default="data/train_sft.jsonl")
    parser.add_argument("--dev_output", default="data/dev_sft.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    convert_file(args.train_input, args.train_output, args.mode)
    convert_file(args.dev_input, args.dev_output, args.mode)

    # 打印样例
    with open(args.train_output, "r", encoding="utf-8") as f:
        sample = json.loads(f.readline())
    print("\n===== 样例 =====")
    for msg in sample["messages"]:
        print(f"[{msg['role']}]: {msg['content'][:100]}...")


if __name__ == "__main__":
    main()
