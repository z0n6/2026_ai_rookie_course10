"""
Lab 2 — Step 2：打 Teacher API 生成推理資料（40 min）🔑🔑🔑
這是整個課程的高潮。
學生第一次體驗：「我在用大模型的能力來訓練小模型。」

Teacher 選擇（擇一設定）：
  方案 A — GPT-4o-mini：品質高、穩定，500 題 ≈ $0.10
  方案 B — DeepSeek（推薦）：便宜 + MIT license，500 題 ≈ $0.05
"""

from datasets import load_dataset
from openai import OpenAI
import re
import random
import json
import time
from tqdm import tqdm

random.seed(42)

# ============================================
#  選擇 Teacher（請取消註解你要用的方案）
# ============================================

# --- 方案 A：GPT-4o-mini ---
# 合規注意：OpenAI ToS 3(c) 禁止用 output 訓練 competing model → 帶出課堂討論
client = OpenAI(api_key="YOUR_API_KEY_HERE")
TEACHER_MODEL = "gpt-4o-mini"

# --- 方案 B：DeepSeek（推薦，便宜 + MIT license） ---
# client = OpenAI(api_key="YOUR_API_KEY_HERE", base_url="https://api.deepseek.com")
# TEACHER_MODEL = "deepseek-chat"

print(f"Teacher: {TEACHER_MODEL}")

# ============================================
#  Prompt 設計
# ============================================

REASONING_PROMPT = """Please solve the following math problem step by step.

Requirements:
1. Think through each step carefully
2. Show all calculations explicitly
3. Explain your reasoning at each step
4. End with: "The answer is [number]"

Problem:
{question}"""

# ============================================
#  載入 GSM8K 題目
# ============================================

gsm8k = load_dataset("openai/gsm8k", "main")
gsm8k_train = gsm8k["train"]


def extract_gt_answer(answer_text):
    return answer_text.split("####")[-1].strip().replace(",", "")


seed_questions = gsm8k_train.shuffle(seed=42).select(range(300))
# 300 題 × ~300 output tokens ≈ 90K tokens ≈ $0.05 (GPT-4o-mini)

# ============================================
#  批量生成
# ============================================

synthetic_reasoning_data = []
errors = 0

print(f"開始生成推理資料：{len(seed_questions)} 題")
print(f"Teacher: {TEACHER_MODEL}")
print()

for i, item in enumerate(tqdm(seed_questions, desc="打 Teacher API")):
    question = item["question"]
    gt_answer = extract_gt_answer(item["answer"])

    try:
        response = client.chat.completions.create(
            model=TEACHER_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": REASONING_PROMPT.format(question=question),
                }
            ],
            temperature=0.7,
            max_tokens=1024,
        )

        teacher_reasoning = response.choices[0].message.content.strip()
        usage = response.usage

        synthetic_reasoning_data.append(
            {
                "question": question,
                "gt_answer": gt_answer,
                "teacher_reasoning": teacher_reasoning,
                "teacher_model": TEACHER_MODEL,
                "input_tokens": usage.prompt_tokens if usage else 0,
                "output_tokens": usage.completion_tokens if usage else 0,
            }
        )

        if (i + 1) % 50 == 0:
            total_out = sum(d["output_tokens"] for d in synthetic_reasoning_data)
            print(f"  已生成 {i + 1} 題, 累計 output tokens: {total_out:,}")

        time.sleep(0.1)

    except Exception as e:
        errors += 1
        print(f"  ⚠️ 第 {i} 題失敗: {e}")
        continue

print(
    f"\n✅ 生成完成: {len(synthetic_reasoning_data)} 筆成功, {errors} 筆失敗"
)

# ============================================
#  成本統計
# ============================================

total_input = sum(d["input_tokens"] for d in synthetic_reasoning_data)
total_output = sum(d["output_tokens"] for d in synthetic_reasoning_data)
cost = (total_input * 0.15 + total_output * 0.60) / 1_000_000  # GPT-4o-mini 價格
print(f"總 input tokens:  {total_input:,}")
print(f"總 output tokens: {total_output:,}")
print(f"預估成本（GPT-4o-mini 定價）: ${cost:.4f}")

# ============================================
#  儲存原始生成結果
# ============================================

with open("synthetic_reasoning_raw.jsonl", "w", encoding="utf-8") as f:
    for item in synthetic_reasoning_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"\n已儲存 synthetic_reasoning_raw.jsonl ({len(synthetic_reasoning_data)} 筆)")
