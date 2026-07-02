# 🛡️ 專業保險諮詢與推薦系統 (Insurance RAG Agent)

## 🚩 部署網址：[https://raginsurancebroker-2qvj3p9ccqxwksambxxvyp.streamlit.app/](https://raginsurancebroker-2qvj3p9ccqxwksambxxvyp.streamlit.app/#c1ebf84c)
這是 **RAG** 技術的智能保險諮詢系統。它結合了 **Streamlit** 的互動介面、 **FAISS** 向量資料庫以及使用 **Groq (LLM)**，能夠根據內部的保險條款文件，提供精確的問答與商品推薦。

## ✨ 主要功能

1.  **💬 線上保險諮詢 (AI Chatbot)**
    * 使用者可用自然語言提問（例如：「理賠需要哪些文件？」）。
    * 系統會透過 RAG 技術檢索相關條款，避免 AI 產生幻覺 (Hallucination)。
    * 具備「工程師模式 (Debug Mode)」，可查看 AI 實際參考了哪些文件來源。

2.  **📋 智能保險推薦**
    * 透過表單輸入個人條件（年齡、職業、預算、需求）。
    * AI 綜合分析後，推薦適合的險種與商品，並說明推薦理由。
    * 支援情境式推薦（例如：日本旅遊險、意外險規劃）。

3.  **🚀 自動化資料庫部署**
    * 由於Faiss資料庫容量太大，因此直接使用雲端，系統啟動時自動從 Google Drive 下載最新的向量資料庫 (`faiss_db_mini.zip`)。

## 🛠️ 技術架構

* **Frontend**: [Streamlit](https://streamlit.io/)
* **LLM (推論引擎)**: [Groq API](https://groq.com/) (Model: `llama-3.3-70b-versatile` / `llama-3.1-8b-instant`)
* **Orchestration**: [LangChain](https://www.langchain.com/)
* **Vector Database**: [FAISS](https://github.com/facebookresearch/faiss) (CPU version)
* **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace)
* **Deployment**: Streamlit Cloud

---

## 📝 本機實驗進度（Local Experiment Log）

以下記錄在本機環境上做的一系列實驗與改造，原始雲端部署版本（上方說明）未受影響。

### 環境

- 虛擬環境：`venv/`（`python -m venv venv`，已安裝 `requirements.txt` 全部依賴）
- LLM 改用本機 **Ollama**（取代原本的 Groq API，不需要 API Key）
  - Model: `llama3.1:8b`
  - Base URL: `http://[::1]:11434`（注意：本機 Ollama 只監聽 IPv6 loopback `::1`，預設 `localhost`/`127.0.0.1` 連線會失敗，需明確指定 `[::1]`）
- GPU：偵測到 **NVIDIA GeForce RTX 5090 Laptop GPU**，已安裝 CUDA 版 PyTorch (`torch 2.11.0+cu128`)，embedding 計算已改用 `device="cuda"`
- Embedding 模型已下載到本機 `models/` 資料夾自行管理（不依賴系統全域 HuggingFace 快取）：
  - `models/all-MiniLM-L6-v2/`（原版模型，384 維）
  - `models/bge-m3/`（`BAAI/bge-m3`，1024 維，中文語義表現優於 MiniLM）

### 資料來源

- 原始 `faiss_db_mini.zip`（Google Drive，136MB）已下載並解壓驗證
- 額外使用 `doc/` 資料夾內的 3 份 xlsx 作為測試資料來源：
  - `1150430新題庫01.xlsx`：FAQ 問答型資料（482 筆），適合語義 RAG
  - `單品活動_20260429.xlsx`、`販促活動_20260429.xlsx`：促銷活動表格資料，結構化、含日期/價格等可篩選欄位

### 各版本檔案說明

四個 `app*.py` 是**同一個系統的四個演進版本**，UI 架構相同（Tab1 線上諮詢 + Tab2 智能推薦），差異只在「檢索層」怎麼做。每一版都用本機 **Ollama**（`llama3.1:8b`）取代原本 Groq，且都會在啟動時自動用 `gdown` 從 Google Drive 下載 `faiss_db_mini.zip`（僅在對應的 `DB_FOLDER` 不存在時才觸發，本機已用 `build_index*.py` 重建索引則會跳過下載）。

| 檔案 | Embedding 模型 | 檢索方式 | 向量索引資料夾 | 建索引腳本 | 建議啟動 Port |
|---|---|---|---|---|---|
| `app.py`（原版，已改本機化） | `models/all-MiniLM-L6-v2`（GPU） | 純向量 FAISS（Tab1 `k=10`／Tab2 MMR `k=6, fetch_k=1000`） | `faiss_db_checkpoint_rebuilt` | `build_index.py` | 8501 |
| `app_bge-m3.py` | `models/bge-m3`（GPU，1024 維） | 純向量 FAISS，架構與 `app.py` 完全相同，僅換 embedding 模型 | `faiss_db_checkpoint_bge-m3` | `build_index_bge-m3.py` | 8502 |
| `app_hybrid.py` | `models/bge-m3`（GPU） | **BM25（關鍵字）+ FAISS（語義）**，用 `EnsembleRetriever`（`langchain_classic.retrievers`）做 50/50 RRF 融合，中文用 `jieba.cut_for_search` 斷詞；BM25 索引在啟動時直接從 FAISS 的 `docstore._dict` 取出全部文件現場建立 | `faiss_db_checkpoint_bge-m3`（與 `app_bge-m3.py` 共用） | `build_index_bge-m3.py` | 8503 |
| `app_hybrid_switch.py` | `models/bge-m3`（GPU） | **Router 分流**：先用 `llm_router`（temperature=0）判斷問題屬於 `SQL_TABLE` 或 `RAG_FAQ`，`RAG_FAQ` 走 Hybrid（BM25+FAISS，同 `app_hybrid.py`），`SQL_TABLE` 走 LLM 生成 SQL → 執行 SQLite → 回填自然語言 | `faiss_db_checkpoint_bge-m3_switch`（僅含 482 筆 FAQ 文件，體積小很多） | `build_index_bge-m3_switch.py` | 8504 |

四版 Tab2（智能保險推薦）內容完全一致：KYC 表單（性別/年齡/職業/生活習慣/病史/預算/需求險種）→ MMR 檢索候選商品 → 低溫（`temperature=0.2`）LLM 產出含「核保風險評估、雙方案比較、超級比一比表格」的建議書。四版之間唯一差異是 Tab2 用來檢索候選商品的向量庫（`vectorstore`）不同，邏輯與 Prompt 完全相同。

啟動指令（需在對應目錄、已啟用 `venv` 並確保 Ollama 正在跑）：

```bash
streamlit run app.py --server.port 8501
streamlit run app_bge-m3.py --server.port 8502
streamlit run app_hybrid.py --server.port 8503
streamlit run app_hybrid_switch.py --server.port 8504
```

### 建索引腳本（Ingestion）

三支 `build_index*.py` 都讀取 `doc/` 資料夾內的 xlsx，共用同一套「表格轉文字」邏輯：`find_header_row()` 找出第一個非空值比例過半的列當表頭，逐列把每個非空欄位轉成 `"欄位名稱: 值"` 拼接成一段文字，並在 `metadata` 記錄 `source`（檔名）、`sheet`、`row`。

- **`build_index.py`** — 讀取 `doc/` 全部 xlsx，整批轉文字後用 `models/all-MiniLM-L6-v2` 建 embedding，輸出至 `faiss_db_checkpoint_rebuilt/`，供 `app.py` 讀取。
- **`build_index_bge-m3.py`** — 邏輯與上者完全相同，僅改用 `models/bge-m3` 做 embedding，輸出至 `faiss_db_checkpoint_bge-m3/`，供 `app_bge-m3.py`、`app_hybrid.py` 共用讀取。
- **`build_index_bge-m3_switch.py`** — **分流建索引**，依資料性質分兩條路徑處理：
  1. `FAQ_FILES`（`1150430新題庫01.xlsx`）→ 轉 Document → `models/bge-m3` embedding → 存進 FAISS（`faiss_db_checkpoint_bge-m3_switch/`），供語義 RAG 使用。
  2. `TABLE_FILES`（`單品活動_20260429.xlsx`、`販促活動_20260429.xlsx`）→ **不做 embedding**，改用 `sanitize_table_name()` 把每個 sheet 存成 SQLite 資料表（`promo_data.db`）；並對每欄嘗試 `pd.to_numeric` 轉型（非空比例 > 0.8 才轉），避免數值欄位以字串比較造成 `"69" > "100"` 這種錯誤排序/篩選結果。

### 依賴（requirements.txt 目前落後於本機版本）

`requirements.txt` 是原始雲端部署版本（`Groq` + `all-MiniLM-L6-v2`）的依賴清單，本機實驗版本額外用到以下套件，尚未補進 `requirements.txt`：

- `langchain-ollama`（`ChatOllama`）
- `langchain-classic`（`EnsembleRetriever`，Hybrid 版用）
- `jieba`（中文分詞，Hybrid 版 BM25 用）
- `pandas`、`openpyxl`（`build_index*.py` 讀取 xlsx 用）
- `langchain-huggingface` 已在清單中，但本機版還需要 CUDA 版 `torch`（`torch 2.11.0+cu128`，需依 GPU 另外安裝，不建議寫死在 `requirements.txt` 通用清單中）

若要在新環境重現本機實驗，建議另外 `pip install langchain-ollama langchain-classic jieba pandas openpyxl`。

### Hybrid / Router 架構重點

1. **為什麼需要 BM25**：純向量搜尋對「精確關鍵字、商品代號、條款編號」等查詢不夠精準，BM25 補強字面比對能力；Hybrid 用 `EnsembleRetriever`（`langchain_classic.retrievers`）以 50/50 權重做 RRF 融合排序。
2. **為什麼需要 SQL Router**：促銷活動表格本質是「可篩選/可計算」資料，硬塞進向量庫做語義搜尋效果有限；改為讓 LLM 判斷問題類型後，對 SQL_TABLE 類問題自動生成 SQL 查詢、執行、再把結果交給 LLM 整理成自然語言回答。
3. **已知限制與修正記錄**：
   - SQL 生成 prompt 一開始用 `=` 做完整字串精確比對，常因猜不到資料庫實際儲存的完整字串而查無結果或誤配 → 已修正為強制使用 `LIKE '%關鍵字%'` 模糊比對
   - 8B 小模型生成複雜 `JOIN` 查詢時偶爾會抓錯關聯條件，建議查詢盡量限制在單一資料表
   - 促銷活動 xlsx 因合併儲存格，表格開頭幾列會有殘留空值雜訊，但實際商品資料列正確

### 待辦／可延伸方向

- [ ] 針對 SQL Router 的複雜查詢（多表 JOIN）效果待加強（可考慮換更大模型或加 few-shot 範例）
- [ ] 可加入 rerank 模型（如 `bge-reranker`）對 Hybrid 融合結果再排序一次
- [ ] 三個變體版本（MiniLM / bge-m3 / Hybrid / Hybrid+Router）尚未系統性地用同一組測試問題做 A/B 比較
