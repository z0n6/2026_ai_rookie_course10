# Lab 2：Reasoning KD — 打 API 合成推理資料（約 3 小時）

## 情境

Lab 1 的 label 是人類寫的。現在你要做的是**真正的知識蒸餾**：
用一個強大的 Teacher 模型（GPT-4o-mini 或 DeepSeek）生成訓練資料——
而且不只生成答案，是生成**完整的推理過程**。

題目來源：GSM8K（小學數學），有標準答案可以客觀驗證。

## 為什麼這個設計好？

- **Teacher 是你自己打 API 叫來的** → 這才是 Black-box KD
- **推理資料 = CoT** → 直接對應投影片路線 2
- **GSM8K 有答案可以比對** → 不用人工評估，正確率一目了然
- **訓練前後差異巨大** → 1.5B 模型裸跑 GSM8K 通常不到 30%，蒸餾後可到 50%+

## 前置準備

你需要一組 API key（擇一）：

| Teacher | 優點 | 成本 | 合規 |
|---------|------|------|------|
| GPT-4o-mini | 品質高、穩定 | 300 題 ≈ $0.05-$0.10 | OpenAI ToS 3(c) 有限制 → 帶出討論 |
| DeepSeek（推薦）| 便宜 + MIT license | 300 題 ≈ $0.05 | MIT，無限制 |

## 操作流程

請在 `lab2/` 資料夾下，按順序執行以下步驟：

```bash
cd lab2
```

---

### Step 1：載入題庫 + 訓練前評估 — Before（30 min）🔑

```bash
uv run python step1_eval_before.py
```

**你會學到：**
- GSM8K 資料集的結構（question + 多步驟推理 + `#### 最終數字`）
- 如何從模型回答中提取最終答案（正則表達式多策略 fallback）
- Base model（1.5B）在數學推理上有多弱

**觀察重點：**
- Base model 的正確率大約多少？（預期 20-35%）
- 錯誤案例中，模型是「完全不會推理」還是「推理過程對但算錯」？

**產出檔案：** `gsm8k_before.json`

---

### Step 2：打 Teacher API 生成推理資料（40 min）🔑🔑🔑

> **這是整個課程的高潮。**
> 你第一次體驗：「用大模型的能力來訓練小模型。」

```bash
uv run python step2_generate.py
```

**⚠️ 執行前請先設定 API key：**

打開 `step2_generate.py`，找到 Teacher 設定區塊，填入你的 API key 並選擇方案 A 或 B。

**你會學到：**
- Black-box KD 的「介面」：你只能控制 input prompt，看到 text output，無法碰 Teacher 的 logit 或 weight
- Prompt 設計對生成品質的影響
- API 成本追蹤的重要性

**思考：**
- 這個 prompt 為什麼要求 "End with: The answer is [number]"？（方便後續自動驗證）
- temperature 設 0.7 而非 0.0，你預期有什麼差異？

**產出檔案：** `synthetic_reasoning_raw.jsonl`

---

### Step 3：驗證 + 過濾 Teacher 的回答（20 min）

> Teacher 也會算錯！這一步讓你看到「大模型不是神」。

```bash
uv run python step3_verify.py
```

**你會學到：**
- 為什麼業界的 KD pipeline 一定要有驗證環節
- GPT-4o-mini 在小學數學上大約 93-95% 正確率，所以 300 題會有 15-20 題算錯
- 只用答對的資料來訓練（data quality > quantity）

**討論：**
- 如果不做這步驗證，把錯誤答案也拿去訓練 Student，會怎樣？
- 這就是為什麼 Open-R1 專案要用 Math-Verify 工具自動驗證答案

**產出檔案：** `synthetic_reasoning_verified.jsonl`、`verification_stats.json`

---

### Step 4：格式化 + 訓練 Student（50 min）

```bash
uv run python step4_train.py
```

**你會學到：**
- 如何把 Teacher 的推理過程格式化為 SFT 訓練資料
- CoT 資料較長，需要更大的 `max_seq_length` 和更小的 batch size
- 推理任務用較高的 LoRA rank（r=32 vs Lab 1 的 r=16）

**關鍵設定：**
- 訓練資料：~250 筆（過濾後的高品質 CoT）
- LoRA rank：32
- Max steps：300
- max_seq_length：4096

**如果遇到 OOM：**
1. 降 `max_seq_length=2048`（犧牲長 CoT）
2. 降 `per_device_train_batch_size=1`
3. 降 LoRA `r=16`

**產出檔案：** `lab2_reasoning_adapter/`

---

### Step 5：訓練後評估 — After（20 min）🔑

```bash
uv run python step5_eval_after.py
```

**觀察重點：**
- 正確率從 Before 的 ~25% 提升到多少？（預期可到 50%+）
- 相比 Lab 1，只用 ~250 筆資料就能有這麼大的提升，說明了什麼？

**產出檔案：** `gsm8k_after.json`

---

### Step 6：綜合對比 + 討論（20 min）

```bash
uv run python step6_compare.py
```

**程式會產出：**
- Before vs After 正確率對比
- Student 達到 Teacher 幾成功力
- Before 錯 → After 對的題目質性分析
- 三方對比表（請填寫空白處）

**討論問題：**

**關於 Black-box KD 本身：**
1. Lab 2 的資料量遠小於 Lab 1（~250 vs 3,000），但效果可能更明顯，為什麼？
2. Teacher 也會算錯（你看到了），如果不做 Step 3 的驗證會怎樣？
3. 生成推理資料時 temperature 設 0.7 vs 0.0，你預期結果會不同嗎？

**關於 ToS（合規）：**
4. 我們剛才用 GPT-4o-mini 生成了推理資料來訓練模型。打開 OpenAI 的 Terms of Service，這違反了哪一條？
5. 如果改用 DeepSeek（MIT License），合規風險有何不同？
6. 如果你把 Teacher 的 output 先給人類校正過，再拿去訓練，算不算「用 output 訓練」？

**前沿思考：**
7. DeepSeek-R1 用了 800K 筆推理資料蒸餾出 6 個模型。我們只用了 ~250 筆就看到效果了。你覺得 scaling 的甜蜜點在哪裡？
8. 我們只蒸餾了數學推理能力，如果要蒸餾寫程式的推理能力，pipeline 需要改什麼？

## 教師 Checklist

- [ ] 事先測試 API 連線（教室網路是否擋 api.openai.com / api.deepseek.com）
- [ ] 準備共用 API key + 設定 spending limit（$10 足夠全班用）
- [ ] 或者讓學生自己註冊 DeepSeek（免費 5M tokens）
- [ ] 事先跑過一次完整 pipeline，記錄 baseline 數字供參考
- [ ] 準備離線 fallback：事先生成好 300 筆推理資料的 `.jsonl` 檔，萬一 API 不通直接用
- [ ] 列印 OpenAI ToS Section 3(c) + DeepSeek MIT License 的對照表
- [ ] 準備 GSM8K 的幾道中文翻譯版題目，課堂上展示讓學生有感覺
