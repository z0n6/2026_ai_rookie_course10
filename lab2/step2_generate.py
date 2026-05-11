"""
Lab 2 — Step 2：打 Teacher API 生成推理資料（40 min）🔑🔑🔑
這是整個課程的高潮。
學生第一次體驗：「我在用大模型的能力來訓練小模型。」

Teacher 選擇（擇一設定）：
  方案 A — GPT-4o-mini：品質高、穩定，500 題 ≈ $0.10
  方案 B — DeepSeek（推薦）：便宜 + MIT license，500 題 ≈ $0.05
"""

from datasets import load_dataset
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm as atqdm
import asyncio
import random
import json

random.seed(42)

# ============================================
#  選擇 Teacher（請取消註解你要用的方案）
# ============================================

# --- 方案 A：GPT-4o-mini ---
# 合規注意：OpenAI ToS 3(c) 禁止用 output 訓練 competing model → 帶出課堂討論
client = OpenAI(api_key="YOUR_API_KEY_HERE")
TEACHER_MODEL = "gpt-4o-mini"

# --- 方案 B：DeepSeek（推薦，便宜 + MIT license） ---
# client = AsyncOpenAI(api_key="YOUR_API_KEY_HERE", base_url="https://api.deepseek.com")
# TEACHER_MODEL = "deepseek-chat"

CONCURRENCY = 20  # 同時發出的 API requests 數量

# ============================================
#  Prompt 設計（強化版）
# ============================================

REASONING_PROMPT = """You are an expert math tutor. Solve the following elementary school math problem with a clear, detailed reasoning chain that a student can follow and learn from.

Instructions:
1. Identify all quantities and define variables explicitly at the start
2. Break the solution into numbered steps — one logical operation per step
3. For EVERY arithmetic operation, write the full equation with numbers:
   e.g. "16 - 3 - 4 = 9" or "9 × $2 = $18"
4. After each calculation, state in plain English what the result represents
5. End with a one-sentence summary of the solution path
6. Final line must be exactly: "The answer is [number]"
   (integer or decimal, no units, no commas, no extra text)

Problem:
{question}"""

# ============================================
#  載入 GSM8K 題目
# ============================================

gsm8k = load_dataset("openai/gsm8k", "main")
gsm8k_train = gsm8k["train"]


def extract_gt_answer(answer_text):
    return answer_text.split("####")[-1].strip().replace(",", "")


seed_questions = gsm8k_train.shuffle(seed=42).select(range(1000))

# ============================================
#  非同步並行生成
# ============================================


async def call_api(semaphore: asyncio.Semaphore, item: dict, idx: int):
    question = item["question"]
    gt_answer = extract_gt_answer(item["answer"])

    async with semaphore:
        try:
            response = await client.chat.completions.create(
                model=TEACHER_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": REASONING_PROMPT.format(question=question),
                    }
                ],
                temperature=0.7,
                max_tokens=2048,
            )
            teacher_reasoning = response.choices[0].message.content.strip()
            usage = response.usage
            return {
                "question": question,
                "gt_answer": gt_answer,
                "teacher_reasoning": teacher_reasoning,
                "teacher_model": TEACHER_MODEL,
                "input_tokens": usage.prompt_tokens if usage else 0,
                "output_tokens": usage.completion_tokens if usage else 0,
            }
        except Exception as e:
            print(f"\n  ⚠️ 第 {idx} 題失敗: {e}")
            return None


async def main():
    semaphore = asyncio.Semaphore(CONCURRENCY)
    tasks = [
        call_api(semaphore, item, i) for i, item in enumerate(seed_questions)
    ]

    print(f"Teacher: {TEACHER_MODEL}")
    print(f"並行度: {CONCURRENCY}")
    print(f"開始生成推理資料：{len(tasks)} 題")
    print()

    # gather 全部，tqdm 顯示進度
    raw_results = await atqdm.gather(*tasks, desc="打 Teacher API")

    results = [r for r in raw_results if r is not None]
    errors = len(tasks) - len(results)
    print(f"\n✅ 生成完成: {len(results)} 筆成功, {errors} 筆失敗")
    return results


synthetic_reasoning_data = asyncio.run(main())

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
