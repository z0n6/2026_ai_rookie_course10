# Lab 1：SFT 客服模型（約 2 小時）

## 情境

你拿到一份現成的客服對話資料集，要用它微調一個本地小模型。
任務很明確：**先量化 base model 有多爛，再訓練，再量化它進步了多少。**

## 資料集

[`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

- 27 個意圖（cancel_order, track_order, payment_issue...）
- 10 個大類
- 約 26,000 筆 instruction-response pairs
- 每個意圖約 1,000 筆樣本

## 操作流程

請在 `lab1/` 資料夾下，按順序執行以下步驟：

```bash
cd lab1
```

---

### Step 1：環境 + 資料探索（20 min）

```bash
uv run python step1_explore.py
```

**你會學到：**
- 載入 HuggingFace 資料集
- 觀察資料的欄位結構（category / intent / instruction / response）
- 分析意圖分布與回答長度

**觀察重點：**
- 資料集有幾種意圖？分布是否均勻？
- 回答的平均長度是多少？

---

### Step 2：切出評估集（10 min）

```bash
uv run python step2_split.py
```

**你會學到：**
- 為什麼評估集必須在訓練前切好、鎖死
- 分層抽樣（stratified sampling）的概念：確保每個意圖在測試集都有樣本

**產出檔案：** `split_indices.json`（後續 step 會讀取）

---

### Step 3：訓練前評估 — Before（25 min）🔑

```bash
uv run python step3_eval_before.py
```

> **這是整個 Lab 最重要的環節之一。** 沒有 before 數據，after 的數字毫無意義。

**評估指標：**

| 指標 | 測什麼 | 怎麼算 |
|------|--------|--------|
| ROUGE-L | 回答與 ground truth 的文字重疊度 | 自動計算，客觀 |
| 回答長度比 | 模型是否廢話太多或太簡短 | `len(pred) / len(ref)` |
| 人工品質打分 | 回答是否真的有用 | 學生互評 1-5 分（抽 10 題） |

**你要做的事：**
1. 觀察 base model 的 ROUGE-L 分數
2. 觀察哪些意圖表現最差、哪些最好
3. **人工打分：** 程式會印出 10 題，請記錄你的 1-5 分評分

**產出檔案：** `eval_before.json`、`manual_eval_questions.json`

---

### Step 4：SFT 訓練（40 min）

```bash
uv run python step4_train.py
```

**你會學到：**
- 用 Transformers 載入 BF16 模型
- 用 PEFT 加上 LoRA adapter（r=16）
- 用 TRL 的 SFTTrainer 進行 supervised fine-tuning
- 觀察 training loss 下降曲線

**關鍵設定：**
- 訓練子集：3,000 筆（受 VRAM 限制）
- LoRA rank：16
- Max steps：200
- Learning rate：2e-4

**產出檔案：** `lab1_customer_support_adapter/`（LoRA adapter 權重）

**如果遇到 OOM：**
- 降 `per_device_train_batch_size` 到 2
- 降 LoRA `r` 到 8

---

### Step 5：訓練後評估 — After（20 min）🔑

```bash
uv run python step5_eval_after.py
```

**你要做的事：**
1. 觀察 after 的 ROUGE-L 分數
2. **人工打分：** 程式會印出同樣的 10 題（before vs after），請記錄 after 的 1-5 分評分

**產出檔案：** `eval_after.json`

---

### Step 6：Before vs After 對比 + 討論（5 min）

```bash
uv run python step6_compare.py
```

**討論問題：**

1. ROUGE-L 提升了多少？這個數字有意義嗎？ROUGE 的 limitation 是什麼？
2. 哪些 intent 進步最大、哪些最小？為什麼？
3. 你的人工打分和 ROUGE 分數一致嗎？什麼情況下不一致？
4. 這份資料集的 label 是人寫的，如果是 GPT-4 生成的，你預期結果會不同嗎？

> **→ 最後一個問題直接引入 Lab 2**
