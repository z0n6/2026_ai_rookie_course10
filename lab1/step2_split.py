"""
Lab 1 — Step 2：切出評估集（10 min）
按意圖做分層抽樣，確保每個意圖在測試集中都有樣本。
評估集在訓練之前就切好、鎖死，後續不能碰。
"""

from datasets import load_dataset
from collections import Counter, defaultdict
import random
import json

random.seed(42)

# ============================================
#  載入資料集
# ============================================

ds = load_dataset(
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
    split="train",
)

# ============================================
#  分層抽樣：每個 intent 取 10% 做 test
# ============================================

intent_groups = defaultdict(list)
for i, item in enumerate(ds):
    intent_groups[item["intent"]].append(i)

train_indices = []
test_indices = []

for intent, indices in intent_groups.items():
    random.shuffle(indices)
    n_test = max(5, int(len(indices) * 0.1))
    test_indices.extend(indices[:n_test])
    train_indices.extend(indices[n_test:])

ds_train = ds.select(train_indices)
ds_test = ds.select(test_indices)

print(f"訓練集: {len(ds_train)}")
print(f"測試集: {len(ds_test)}")

# ============================================
#  驗證分層結果
# ============================================

test_intents = Counter(ds_test["intent"])
print(f"測試集涵蓋 {len(test_intents)} 個意圖")

# ============================================
#  儲存切割好的 indices（供後續 step 使用）
# ============================================

split_info = {
    "train_indices": train_indices,
    "test_indices": test_indices,
    "train_size": len(ds_train),
    "test_size": len(ds_test),
    "n_intents_in_test": len(test_intents),
}
with open("split_indices.json", "w") as f:
    json.dump(split_info, f, indent=2)

print("\n已儲存 split_indices.json，供後續 step 載入使用。")
