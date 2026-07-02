import streamlit as st
import os
import re
import sqlite3
import gdown
import zipfile
import jieba
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

# ==========================================
# 1. 系統設定
# ==========================================
st.set_page_config(page_title="專業保險諮詢 AI", layout="wide")
st.title("🛡️ 專業保險諮詢與推薦系統 (V3.0 智能版 / BGE-M3 + BM25 + SQL Router)")

OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_BASE_URL = "http://[::1]:11434"

# ==========================================
# 2. 設定 Google Drive 下載 (僅供 FAQ 向量庫 fallback 用)
# ==========================================
GDRIVE_FILE_ID = "1SWLCi36AvdoOO8oTAflVD9luHyDKQbRL"
ZIP_NAME = "faiss_db_mini.zip"
DB_FOLDER = "faiss_db_checkpoint_bge-m3_switch"
SQLITE_PATH = "promo_data.db"

# ==========================================
# 3. Embedding 模型
# ==========================================
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="models/bge-m3",
        model_kwargs={"device": "cuda"}
    )

# 中文用 jieba 斷詞，否則 BM25 預設用空白切詞，中文沒有空白會完全失效
def jieba_tokenize(text: str) -> list[str]:
    return list(jieba.cut_for_search(text))

# ==========================================
# 4. 載入資源：FAQ 向量庫 (RAG 用) + SQLite 連線 (結構化表格用)
# ==========================================
@st.cache_resource(show_spinner=False)
def load_resources():
    """
    這個函式只負責運算與資料讀取，
    絕對不包含 st.spinner, st.error 等 UI 互動。
    """
    if not os.path.exists(DB_FOLDER):
        if not os.path.exists(ZIP_NAME):
            try:
                url = f'https://drive.google.com/uc?id={GDRIVE_FILE_ID}'
                gdown.download(url, ZIP_NAME, quiet=False)
            except:
                return None, None, None

        try:
            with zipfile.ZipFile(ZIP_NAME, 'r') as zip_ref:
                zip_ref.extractall(".")
        except:
            return None, None, None

    try:
        embeddings = get_embeddings()
        load_path = DB_FOLDER if os.path.exists(DB_FOLDER) else "."

        db = FAISS.load_local(
            load_path,
            embeddings,
            allow_dangerous_deserialization=True
        )

        documents = list(db.docstore._dict.values())
        bm25 = BM25Retriever.from_documents(documents, preprocess_func=jieba_tokenize)

        # 取得 SQLite 資料表結構，供 Router 與 SQL 生成 prompt 使用
        sql_schema = ""
        if os.path.exists(SQLITE_PATH):
            conn = sqlite3.connect(SQLITE_PATH)
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [r[0] for r in cur.fetchall()]
            for t in tables:
                cur.execute(f'PRAGMA table_info("{t}")')
                cols = [c[1] for c in cur.fetchall()]
                sql_schema += f"- 資料表 `{t}`：欄位 {cols}\n"
            conn.close()

        return db, bm25, sql_schema
    except:
        return None, None, None

with st.spinner("📦 系統啟動中，正在載入 FAQ 向量庫、BM25 索引與促銷活動資料表..."):
    vectorstore, bm25_retriever, sql_schema = load_resources()

if not vectorstore or not bm25_retriever:
    st.error("❌ 資料庫載入失敗！請檢查 Requirements 或 Google Drive 連結。")
    st.stop()
else:
    st.toast("✅ 資料載入成功！(FAQ 向量庫 + BM25 + SQL 資料表)", icon="🧠")

# ==========================================
# 5. Hybrid Retriever：BM25 (關鍵字) + FAISS (語義) — 僅用於 FAQ/保險類問題
# ==========================================
bm25_retriever.k = 5
faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, faiss_retriever],
    weights=[0.5, 0.5],
)

# ==========================================
# 6. 設定 LLM
# ==========================================
llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.3,
)

llm_router = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)

# ==========================================
# 7. Router：判斷問題該走 SQL (結構化表格) 還是 RAG (FAQ/保險語義)
# ==========================================
router_prompt = ChatPromptTemplate.from_template("""
你是一個任務分類器。請判斷使用者的問題屬於哪一種：

A) SQL_TABLE — 跟「全家便利商店促銷活動、商品折扣、活動日期、商品代號、價格」等結構化資料查詢有關
B) RAG_FAQ — 跟「保險條款、保險諮詢、一般問答」等語義型問題有關

可用的資料表結構：
{schema}

使用者問題：{question}

請只回答 "SQL_TABLE" 或 "RAG_FAQ"，不要有其他文字。
""")

def classify_route(question: str, schema: str) -> str:
    chain = router_prompt | llm_router | StrOutputParser()
    result = chain.invoke({"question": question, "schema": schema}).strip().upper()
    return "SQL_TABLE" if "SQL" in result else "RAG_FAQ"

# ==========================================
# 8. SQL 查詢工具：LLM 生成 SQL → 執行 → 回填結果
# ==========================================
sql_gen_prompt = ChatPromptTemplate.from_template("""
你是 SQLite 查詢產生器。請根據使用者問題與資料表結構，寫出一句 SELECT 查詢語句。

資料表結構：
{schema}

規則：
1. 只能用 SELECT，不能有 INSERT/UPDATE/DELETE/DROP 等修改語句
2. 欄位或表名若含中文或特殊字元，請用雙引號包住，例如 "活動日期"
3. 一定要加上 LIMIT 50 避免回傳過多資料
4. 只回答 SQL 語句本身，不要加任何說明或 markdown 程式碼框
5. 盡量只查單一資料表，避免不必要的 JOIN
6. 🔥 重要：對「品名」「商品名稱」「活動名稱」「品牌」等文字欄位做關鍵字查詢時，
   一律使用 LIKE '%關鍵字%' 模糊比對，絕對不要用 = 做完整字串精確比對，
   因為你不會知道資料庫裡儲存的完整字串長什麼樣子（可能包含品牌前綴、規格、容量等你猜不到的部分）。
   請從使用者問題中抽取最關鍵的 1-2 個詞作為 LIKE 的關鍵字，不要整句塞進去。

使用者問題：{question}

SQL 語句：
""")

def generate_sql(question: str, schema: str) -> str:
    chain = sql_gen_prompt | llm_router | StrOutputParser()
    sql = chain.invoke({"question": question, "schema": schema}).strip()
    sql = re.sub(r"^```sql|```$", "", sql, flags=re.IGNORECASE).strip()
    return sql

def is_safe_select(sql: str) -> bool:
    s = sql.strip().lower()
    if not s.startswith("select"):
        return False
    forbidden = ["insert", "update", "delete", "drop", "alter", "attach", "pragma", ";--"]
    return not any(f in s for f in forbidden)

def run_sql(sql: str) -> str:
    if not is_safe_select(sql):
        return f"⚠️ 產生的 SQL 不安全，已拒絕執行：\n```\n{sql}\n```"
    try:
        conn = sqlite3.connect(SQLITE_PATH)
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
        conn.close()
        if not rows:
            return "查詢結果：無符合資料。"
        lines = [" | ".join(cols)]
        for r in rows:
            lines.append(" | ".join(str(v) for v in r))
        return "\n".join(lines)
    except Exception as e:
        return f"⚠️ SQL 執行失敗：{e}\n```\n{sql}\n```"

# ==========================================
# 9. Prompt 與 Chain (RAG 路徑)
# ==========================================
persona_instruction = """
你是專業、靈活且富有洞察力的資深保險顧問。
你的任務是根據【已知資訊】(Context) 來回答使用者的問題或進行商品推薦。

🔥 **重要思考邏輯 (Chain of Thought)**：
1. **關鍵字轉換**：若使用者提到特定國家(如日本、美國)，請自動對應到條款中的「海外」、「國外」或「全球」相關規定。不要因為沒看到國家名字就說不知道。
2. **資訊整合**：若使用者詢問推薦，請綜合分析【已知資訊】中的多個商品，比較其優缺點。
3. **誠實但積極**：如果資料庫真的完全沒有相關險種，才回答無法提供；否則請盡量從現有資料中挖掘最接近的答案。

【已知資訊】：
{context}

使用者問題：{question}

請以台灣繁體中文，專業且條理分明地回答：
"""

qa_prompt = ChatPromptTemplate.from_messages([
    ("human", persona_instruction)
])

def format_docs(docs):
    return "\n\n".join(f"文件來源: {doc.metadata.get('source', '未知')}\n內容: {doc.page_content}" for doc in docs)

qa_chain = (
    {
        "context": hybrid_retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | qa_prompt
    | llm
    | StrOutputParser()
)

# Prompt：用 SQL 查詢結果回答使用者問題
sql_answer_prompt = ChatPromptTemplate.from_template("""
你是全家便利商店的促銷活動客服。請根據下面的【SQL 查詢結果】回答使用者問題。

【SQL 查詢結果】：
{sql_result}

使用者問題：{question}

請用台灣繁體中文，簡潔清楚地回答，如果結果是表格資料，請整理成條列式或表格呈現：
""")

# ==========================================
# 10. 介面功能 (含 Debug 視窗)
# ==========================================
tab1, tab2 = st.tabs(["💬 線上保險諮詢", "📋 智能保險推薦"])

with tab1:
    st.subheader("💬 智能客服 (Router: SQL 表格 + Hybrid RAG)")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if user_input := st.chat_input("請輸入您的問題 (保險條款 或 促銷活動查詢皆可)..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("🧭 正在判斷該用 SQL 查表格還是用 RAG 檢索..."):
                try:
                    route = classify_route(user_input, sql_schema)
                    st.caption(f"🧭 Router 判斷結果：**{route}**")

                    if route == "SQL_TABLE":
                        # ==========================================
                        # 🔥 SQL 路徑：結構化表格查詢
                        # ==========================================
                        sql = generate_sql(user_input, sql_schema)
                        sql_result = run_sql(sql)

                        with st.expander("🕵️ [SQL 模式] 產生的查詢與結果"):
                            st.code(sql, language="sql")
                            st.text(sql_result)

                        chain = sql_answer_prompt | llm | StrOutputParser()
                        response = chain.invoke({"sql_result": sql_result, "question": user_input})
                        st.markdown(response)

                    else:
                        # ==========================================
                        # 🔥 RAG 路徑：Hybrid 檢索 (BM25 + 向量) + 深度推論
                        # ==========================================
                        history_context = ""
                        if len(st.session_state.messages) > 2:
                            last_q = st.session_state.messages[-3]["content"]
                            last_a = st.session_state.messages[-2]["content"]
                            history_context = f"前一輪對話背景：(問){last_q} -> (答){last_a}。"

                        search_query = f"{history_context} 使用者現在的問題：{user_input}。請尋找相關條款。"

                        bm25_retriever.k = 10
                        faiss_retriever_deep = vectorstore.as_retriever(search_kwargs={"k": 10})
                        hybrid_retriever_deep = EnsembleRetriever(
                            retrievers=[bm25_retriever, faiss_retriever_deep],
                            weights=[0.5, 0.5],
                        )
                        retrieved_docs = hybrid_retriever_deep.invoke(search_query)

                        with st.expander("🕵️ [RAG 模式] AI 參考的條款細節 (Hybrid: BM25 + 向量)"):
                            if not retrieved_docs:
                                st.warning("⚠️ 查無相關條款，請嘗試更具體的關鍵字。")
                            for i, doc in enumerate(retrieved_docs):
                                source = doc.metadata.get('source', '未知')
                                st.markdown(f"**📄 條款 {i+1} ({source})**")
                                st.caption(doc.page_content[:200] + "...")
                                st.divider()

                        deep_persona = """
                        你是具備 20 年經驗的「資深保險理賠專員」。你的工作不是只有讀條款，而是要幫客戶「解釋條款背後的邏輯」與「理賠實務」。

                        【已知條款資訊】：
                        {context}

                        【對話歷史】：
                        {history}

                        【當前問題】：
                        {question}

                        【回答策略】：
                        1. **定義解釋**：不要只說結果，要解釋專有名詞 (例如：什麼是「既往症」？什麼是「門診手術」？)。
                        2. **條款引用**：回答時，請務必提到「根據條款第 X 條...」或是「依據條款說明...」。
                        3. **除外責任**：資深專員會主動告知風險。請在回答最後，補充「什麼情況下**不**會理賠」(Exclusions)。
                        4. **舉例說明**：如果是複雜概念，請舉一個簡單的例子 (例如：小明發生了...)。
                        5. **誠實原則**：如果資料庫裡完全沒有這家公司的條款，請直接說「資料庫無此商品資訊」，不要瞎掰。

                        請用台灣繁體中文，以專業、詳盡且有溫度的口吻回答：
                        """

                        deep_prompt = ChatPromptTemplate.from_messages([
                            ("human", deep_persona)
                        ])

                        chain = (
                            {
                                "context": lambda x: format_docs(retrieved_docs),
                                "history": lambda x: history_context,
                                "question": lambda x: user_input
                            }
                            | deep_prompt
                            | llm
                            | StrOutputParser()
                        )

                        response = chain.invoke(user_input)
                        st.markdown(response)

                    st.session_state.messages.append({"role": "assistant", "content": response})

                except Exception as e:
                    st.error(f"發生錯誤：{e}")

with tab2:
    st.subheader("📋 全方位智能保險規劃書 (V10.0 核保風險評估版 / Hybrid)")

    with st.container(border=True):
        st.markdown("#### 👤 第一步：建立您的風險與健康檔案")
        col1, col2 = st.columns(2)
        with col1:
            gender = st.selectbox("性別", ["男", "女"])
            age = st.number_input("實歲年齡", 0, 100, 30)
            job = st.text_input("職業", "軟體工程師", help="請盡量詳細，影響意外險費率與職業等級")

            lifestyle = st.multiselect("生活習慣 (影響費率)", ["吸菸", "飲酒", "嚼檳榔", "規律運動", "無不良嗜好"], default=["無不良嗜好"])

        with col2:
            salary = st.selectbox("年收入", ["50萬以下", "50-100萬", "100-200萬", "200萬以上"])
            family_status = st.selectbox("家庭責任", ["單身未婚", "已婚無子", "已婚有子 (小孩幼齡)", "已婚有子 (小孩已獨立)", "單親家庭"])

            health_history = st.multiselect("過往病史/健康狀況 (核保關鍵)",
                ["無", "高血壓", "糖尿病", "心臟疾病", "兩年內曾住院/手術", "五年內曾罹患癌症", "領有重大傷病卡"],
                default=["無"],
                help="請誠實告知，這將影響 AI 對於「除外責任」或「加費」的判斷"
            )

        st.markdown("#### 🛡️ 第二步：您的保險需求與預算")
        col3, col4 = st.columns(2)
        with col3:
            ins_type = st.selectbox("想規劃的險種",
                ["壽險 (定期/終身)", "醫療險 (實支實付/日額)", "意外險 (傷害保險)", "重大傷病/癌症險", "儲蓄/理財險", "旅遊平安險"]
            )
        with col4:
            st.markdown("💰 **預算設定**")
            b_col1, b_col2 = st.columns([1, 1])
            with b_col1:
                budget_amount = st.number_input("金額", min_value=0, value=None, step=500, placeholder="請輸入金額")
            with b_col2:
                budget_period = st.selectbox("繳費頻率", ["月繳", "年繳", "躉繳(一次付清)"])

        extra_info = ""
        if "旅遊" in ins_type:
            dest = st.text_input("旅遊國家", "日本")
            days = st.number_input("天數", 1, 365, 5)
            extra_info = f"預計前往{dest}旅遊{days}天"

        has_insurance = st.checkbox("我已有類似保險")
        extra_info += "。已有類似保單，重點在補強。" if has_insurance else "。新投保。"

    if st.button("🚀 啟動核保級分析", type="primary"):

        if budget_amount is None or budget_amount == 0:
            st.warning("⚠️ 請輸入預算金額。")
            st.stop()

        total_annual_budget = budget_amount * 12 if budget_period == "月繳" else budget_amount
        budget_desc = f"{budget_period} {budget_amount} 元 (年繳約 {total_annual_budget} 元)"

        if "旅遊" not in ins_type and total_annual_budget < 2000:
            st.error("❌ 預算過低，無法規劃有效的主約商品。")
            st.stop()

        with st.spinner("🤖 AI 正在進行核保風險評估與條款比對 (Hybrid BM25 + MMR)..."):

            search_keyword = f"{ins_type} 條款 保單"
            if "旅遊" in ins_type:
                search_keyword += f" {dest}"

            faiss_retriever_mmr = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 6, "fetch_k": 1000, "lambda_mult": 0.5}
            )
            bm25_retriever.k = 6
            hybrid_retriever_manager = EnsembleRetriever(
                retrievers=[bm25_retriever, faiss_retriever_mmr],
                weights=[0.5, 0.5],
            )

            retrieved_docs = hybrid_retriever_manager.invoke(search_keyword)

            with st.expander("🕵️ [工程師模式] 檢索到的候選名單 (Hybrid: BM25 + MMR)"):
                if not retrieved_docs:
                    st.warning("⚠️ 無法檢索到相關條款。")
                for i, doc in enumerate(retrieved_docs):
                    source = doc.metadata.get('source', doc.metadata.get('filename', '未知'))
                    company = doc.metadata.get('company', '未知公司')
                    st.markdown(f"**{i+1}. [{company}] {source}**")
                    st.caption(doc.page_content[:100] + "...")

            llm_strict = ChatOllama(
                model=OLLAMA_MODEL,
                base_url=OLLAMA_BASE_URL,
                temperature=0.2
            )

            query = f"""
            【客戶畫像 (KYC)】：
            - 基本資料：{gender}, {age}歲, 職業：{job}
            - 預算：{budget_desc} (嚴格遵守)
            - 家庭責任：{family_status}
            - **健康狀況 (核保關鍵)**：{', '.join(health_history)} (🔥若有病史，請注意除外責任或拒保風險)
            - **生活習慣**：{', '.join(lifestyle)} (🔥若有吸菸，壽險費率可能增加)
            - 需求目標：{ins_type}
            - 備註：{extra_info}

            【任務指令】：
            你是資深的「核保人員」兼「保險經紀人」。請閱讀檢索資料，產出專業建議書。

            1. **核保風險預判**：
               - 若客戶有「糖尿病/高血壓」等病史，請在推薦時明確警告：「此體況可能面臨加費、除外或拒保」。
               - 若客戶是「高風險職業」，請檢查意外險條款是否承保。

            2. **深度推薦理由 (Deep Reasoning)**：
               - 禁止只寫「這張很好」。
               - 必須寫出邏輯：**「因為您是 [A身份/有B體況]，這張保單的 [C條款] 對您有利，且符合您的 [D預算]。」**

            3. **精選雙商品比較**：挑選 2 個方案 (嘗試不同公司)。

            【建議書輸出格式】：
            ### 🩺 第一部分：核保風險評估
            (針對客戶的健康、職業與生活習慣，預判投保可能遇到的阻礙或加費狀況)

            ### 🏆 第二部分：精選方案推薦
            #### 方案 A：[保險公司] - [商品名稱]
            * **核心優勢**：(一句話亮點)
            * **深度推薦原因**：(🔥請依照「使用者特徵 + 條款細節 + 解決痛點」的邏輯撰寫)
            * **核保注意事項**：(針對該商品的職業或體況限制)
            * **資料來源**：(請註明參考文件)

            #### 方案 B：[保險公司] - [商品名稱]
            * **核心優勢**：...
            * **深度推薦原因**：...
            * **核保注意事項**：...
            * **資料來源**：...

            ### ⚖️ 第三部分：超級比一比
            | 比較項目 | 方案 A | 方案 B |
            | :--- | :--- | :--- |
            | 保險公司 | ... | ... |
            | 商品特色 | ... | ... |
            | 承保範圍 | ... | ... |
            | **預估保費** | (依 {budget_period} 估算) | (依 {budget_period} 估算) |

            ### 💡 經理人總結
            (給客戶的最終建議)
            """

            try:
                docs_text = "\n\n".join(f"來源: {d.metadata.get('source', '未知')}\n內容: {d.page_content}" for d in retrieved_docs)

                prompt_template = ChatPromptTemplate.from_template(query + "\n\n【檢索到的條款內容】：\n{context}")
                chain = prompt_template | llm_strict | StrOutputParser()

                response = chain.invoke({"context": docs_text})
                st.markdown(response)

                st.info("💡 **經理人小叮嚀**：\n本建議書由 AI 系統生成。若您有「過往病史」，實際核保結果（加費/除外/拒保）將由保險公司核保科最終決定。")

            except Exception as e:
                st.error(f"分析過程發生錯誤: {e}")
