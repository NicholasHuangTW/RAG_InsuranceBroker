"""
Ingestion script (BGE-M3 版): 讀取 doc 資料夾內的 xlsx，
用 BAAI/bge-m3 做 embedding（中文表現優於 all-MiniLM-L6-v2），
建立 FAISS 向量索引，輸出格式與專案原本載入的 faiss_db_mini 相同
（index.faiss + index.pkl），可被 app_bge-m3.py 的 FAISS.load_local 讀取。
"""
import glob
import os

import pandas as pd
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

SOURCE_DIR = "doc"
OUTPUT_DIR = "faiss_db_checkpoint_bge-m3"


def find_header_row(raw: pd.DataFrame) -> int:
    """找出第一個「非空值比例過半」的列，當作表頭列。"""
    for i in range(min(5, len(raw))):
        row = raw.iloc[i]
        if row.notna().mean() > 0.5:
            return i
    return 0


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


def load_all_documents() -> list[Document]:
    documents = []
    for file_path in glob.glob(os.path.join(SOURCE_DIR, "*.xlsx")):
        xl = pd.ExcelFile(file_path)
        for sheet_name in xl.sheet_names:
            raw = xl.parse(sheet_name, header=None)
            docs = sheet_to_documents(file_path, sheet_name, raw)
            print(f"{file_path} [{sheet_name}] -> {len(docs)} 筆文件")
            documents.extend(docs)
    return documents


def main():
    documents = load_all_documents()
    print(f"\n共讀取 {len(documents)} 筆文件，開始 embedding (BAAI/bge-m3)...")

    embeddings = HuggingFaceEmbeddings(
        model_name="models/bge-m3",
        model_kwargs={"device": "cuda"},
    )

    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(OUTPUT_DIR)
    print(f"已儲存 FAISS 索引至 ./{OUTPUT_DIR}/ (index.faiss, index.pkl)")


if __name__ == "__main__":
    main()
