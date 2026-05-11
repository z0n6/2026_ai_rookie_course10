"""
Lab 1 — Step 4：SFT 訓練（40 min）
用 QLoRA + TRL 對 Qwen2.5-1.5B 做 SFT 微調。
訓練資料取 3,000 筆子集（16GB VRAM 限制）。
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
import torch
import json

# ============================================
#  載入資料集 + 切割 indices
# ============================================

ds = load_dataset(
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
    split="train",
)

with open("split_indices.json") as f:
    split_info = json.load(f)

ds_train = ds.select(split_info["train_indices"])
print(f"訓練集大小: {len(ds_train)}")

# ============================================
#  載入模型 + 加上 LoRA adapter
# ============================================

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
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

SYSTEM_PROMPT = (
    "You are a helpful customer support agent. "
    "Be concise, professional, and empathetic."
)


def format_chat(example):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}


ds_sft = ds_train.shuffle(seed=42).select(range(6000))
ds_sft = ds_sft.map(format_chat)

print(f"訓練子集大小: {len(ds_sft)}")
print(f"\n=== 訓練資料範例 ===")
print(ds_sft[0]["text"][:500])

# ============================================
#  訓練
# ============================================

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=ds_sft,
    args=SFTConfig(
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        save_strategy="epoch",
        max_steps=600,
        learning_rate=2e-4,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=10,
        output_dir="outputs_lab1",
        dataset_text_field="text",
        max_length=2048,
    ),
)

trainer.train()

# ============================================
#  儲存 adapter
# ============================================

model.save_pretrained("lab1_customer_support_adapter")
print("\n✅ 訓練完成，adapter 已儲存至 lab1_customer_support_adapter/")
