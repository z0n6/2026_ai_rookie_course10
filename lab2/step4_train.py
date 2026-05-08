"""
Lab 2 — Step 4：格式化 + 訓練 Student（50 min）
把 Teacher 生成的推理過程作為 label，訓練 Student 學會 step-by-step reasoning。
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
import torch
import numpy as np
import json

# ============================================
#  載入過濾後的推理資料
# ============================================

correct_data = []
with open("synthetic_reasoning_verified.jsonl", encoding="utf-8") as f:
    for line in f:
        correct_data.append(json.loads(line))

print(f"載入 {len(correct_data)} 筆已驗證的推理資料")

# ============================================
#  載入 Student + 加上 LoRA
# ============================================

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

lora_config = LoraConfig(
    r=32,  # 推理任務用較高 rank
    lora_alpha=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0,
)
model = get_peft_model(model, lora_config)
model.enable_input_require_grads()
model.gradient_checkpointing_enable()

# ============================================
#  格式化訓練資料
# ============================================


def format_reasoning_chat(item):
    messages = [
        {
            "role": "user",
            "content": f"Solve this math problem step by step.\n\n{item['question']}",
        },
        {"role": "assistant", "content": item["teacher_reasoning"]},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}


ds_reasoning = Dataset.from_list(correct_data).map(format_reasoning_chat)

print(f"\n=== 訓練資料範例 ===")
print(ds_reasoning[0]["text"][:500])
print("...")

token_lens = [len(tokenizer.encode(t)) for t in ds_reasoning["text"][:50]]
print(
    f"\n訓練樣本 token 長度: mean={np.mean(token_lens):.0f}, "
    f"max={np.max(token_lens)}, median={np.median(token_lens):.0f}"
)

# ============================================
#  訓練
# ============================================

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=ds_reasoning,
    args=SFTConfig(
        per_device_train_batch_size=2,  # CoT 長，batch 小
        gradient_accumulation_steps=8,
        warmup_steps=20,
        max_steps=300,  # 約 40-50 分鐘
        learning_rate=2e-4,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=10,
        output_dir="outputs_lab2_reasoning",
        dataset_text_field="text",
        max_seq_length=4096,
    ),
)

trainer.train()

# ============================================
#  儲存 adapter
# ============================================

model.save_pretrained("lab2_reasoning_adapter")
print("\n✅ 訓練完成，adapter 已儲存至 lab2_reasoning_adapter/")
