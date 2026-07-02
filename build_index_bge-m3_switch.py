"""
Ingestion script (Switch 版): 把 doc 資料依「資料性質」分流處理：

1. FAQ / 問答型文字（1150430新題庫01.xlsx）
   → 適合語義理解，轉成 Document 後用 BAAI/bge-m3 做 embedding，存進 FAISS。

2. 結構化表格（單品活動_20260429.xlsx、販促活動_20260429.xlsx）
   → 本質是「可篩選/可計算」的資料（日期、價格、商品代號等），
     不適合硬塞進向量庫做語義搜尋，改存成 SQLite 資料庫，
     保留原始欄位與型別，讓查詢時可以用 SQL 精確篩選。

輸出：
- faiss_db_checkpoint_bge-m3_switch/  (index.faiss + index.pkl，只含 FAQ 文件)
- promo_data.db                       (SQLite，含促銷活動表格)
"""
import glob
import os
import sqlite3

import pandas as pd
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

FAQ_FILES = ["doc/1150430新題庫01.xlsx"]
TABLE_FILES = [
    "doc/單品活動_20260429.xlsx",
    "doc/販促活動_20260429.xlsx",
]

FAISS_OUTPUT_DIR = "faiss_db_checkpoint_bge-m3_switch"
SQLITE_OUTPUT_PATH = "promo_data.db"


def find_header_row(raw: pd.DataFrame) -> int:
    """找出第一個「非空值比例過半」的列，當作表頭列。"""
    for i in range(min(5, len(raw))):
        row = raw.iloc[i]
        if row.notna().mean() > 0.5:
            return i
    return 0


# ==========================================
# 1. FAQ 文字 → Document → Embedding
# ==========================================
def sheet_to_documents(file_path: str, sheet_name: str, raw: pd.DataFrame) -> list[Document]:
    header_idx = find_header_row(raw)
    headers = raw.iloc[header_idx].ffill().tolist()
    data = raw.iloc[header_idx + 1:]

    docs = []
    for row_i, row in data.iterrows():
        if row.notna().sum() == 0:
            continue
        parts = []
        for col_i, value in enumerate(row):
            if pd.isna(value):
                continue
            header = headers[col_i] if col_i < len(headers) and pd.notna(headers[col_i]) else f"欄位{col_i}"
            parts.append(f"{header}: {value}")
        if not parts:
            continue
        text = "\n".join(parts)
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": os.path.basename(file_path),
                    "sheet": sheet_name,
                    "row": int(row_i),
                },
            )
        )
    return docs


def build_faq_index():
    documents = []
    for file_path in FAQ_FILES:
        if not os.path.exists(file_path):
            print(f"⚠️ 找不到 FAQ 檔案: {file_path}，略過")
            continue
        xl = pd.ExcelFile(file_path)
        for sheet_name in xl.sheet_names:
            raw = xl.parse(sheet_name, header=None)
            docs = sheet_to_documents(file_path, sheet_name, raw)
            print(f"[FAQ-Embedding] {file_path} [{sheet_name}] -> {len(docs)} 筆文件")
            documents.extend(docs)

    print(f"\n共讀取 {len(documents)} 筆 FAQ 文件，開始 embedding (BAAI/bge-m3)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="models/bge-m3",
        model_kwargs={"device": "cuda"},
    )
    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(FAISS_OUTPUT_DIR)
    print(f"已儲存 FAISS 索引至 ./{FAISS_OUTPUT_DIR}/ (index.faiss, index.pkl)")


# ==========================================
# 2. 結構化表格 → SQLite
# ==========================================
def sanitize_table_name(name: str) -> str:
    return name.strip().replace(" ", "_").replace("/", "_")


def build_sqlite_tables():
    if os.path.exists(SQLITE_OUTPUT_PATH):
        os.remove(SQLITE_OUTPUT_PATH)

    conn = sqlite3.connect(SQLITE_OUTPUT_PATH)
    table_count = 0

    for file_path in TABLE_FILES:
        if not os.path.exists(file_path):
            print(f"⚠️ 找不到表格檔案: {file_path}，略過")
            continue
        xl = pd.ExcelFile(file_path)
        for sheet_name in xl.sheet_names:
            raw = xl.parse(sheet_name, header=None)
            header_idx = find_header_row(raw)
            headers = raw.iloc[header_idx].tolist()

            seen = {}
            columns = []
            for i, h in enumerate(headers):
                name = str(h) if pd.notna(h) else f"col_{i}"
                if name in seen:
                    seen[name] += 1
                    name = f"{name}_{seen[name]}"
                else:
                    seen[name] = 0
                columns.append(name)

            data = raw.iloc[header_idx + 1:].reset_index(drop=True)
            data.columns = columns
            data = data.dropna(how="all")
            data = data.loc[:, ~data.columns.str.startswith("col_")]

            # 嘗試把看起來像數字的欄位轉成數值型態，
            # 否則 SQLite 會用 TEXT 比較（字串比較會讓 "69" > "100" 成立，造成查詢結果錯誤）
            for col in data.columns:
                numeric_col = pd.to_numeric(data[col], errors="coerce")
                if numeric_col.notna().mean() > 0.8:
                    data[col] = numeric_col

            table_name = sanitize_table_name(sheet_name)
            data.to_sql(table_name, conn, if_exists="replace", index=False)
            table_count += 1
            print(f"[SQL-Table] {file_path} [{sheet_name}] -> table `{table_name}` ({len(data)} 列, {len(data.columns)} 欄)")

    conn.commit()
    conn.close()
    print(f"\n已建立 {table_count} 個資料表於 ./{SQLITE_OUTPUT_PATH}")


def main():
    print("===== 1. 建立 FAQ 向量索引 =====")
    build_faq_index()
    print("\n===== 2. 建立促銷活動 SQLite 資料表 =====")
    build_sqlite_tables()


if __name__ == "__main__":
    main()
