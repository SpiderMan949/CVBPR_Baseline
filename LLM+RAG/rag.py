import json
import time
import numpy as np
import openai
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from evaluate import compute_metrics, print_metrics
from config import (
    OPENAI_API_KEY, OPENAI_MODEL,
    EMBEDDING_MODEL, RAG_TOP_K, RAG_SIMILARITY_THRESHOLD,
    RAG_KNOWLEDGE_BASE_PATH
)

RAG_PROMPT_TEMPLATE = """\
You are an expert bug bounty assistant.
Vendor's in-scope assets and policies: {vendor_scope}

Below are example reports retrieved from the knowledge base that are semantically \
similar to the current report. Each example includes the report content, type, and description.
Use them as reasoning references — do not classify them again.

Retrieved reference reports:
{rag_reports}

Now, determine whether the following new report is VALID (1) or INVALID (0).

Report to evaluate:
{report_text}

Output only:
1 = VALID, 0 = INVALID"""

BASELINE_PROMPT_TEMPLATE = """\
You are an expert bug bounty reviewer.
Given the following bug report, classify it strictly as:
1 = valid (valid vulnerability report), 0 = invalid (Informative, Not Applicable, Spam).

Report to evaluate:
{report_text}

Output only:
1 = VALID, 0 = INVALID"""


class TaxonomyKnowledgeBase:
    def __init__(self, kb_path: str = RAG_KNOWLEDGE_BASE_PATH):
        with open(kb_path, "r", encoding="utf-8") as f:
            self.records = json.load(f)
        print(f"[RAG] Loaded {len(self.records)} knowledge base records")

        self.embed_model = SentenceTransformer(EMBEDDING_MODEL)
        self.embeddings = self._encode([r["text"] for r in self.records])
        print(f"[RAG] Embeddings ready, shape: {self.embeddings.shape}")

    def _encode(self, texts: list) -> np.ndarray:
        embs = self.embed_model.encode(texts, normalize_embeddings=True,
                                       show_progress_bar=True, batch_size=32)
        return np.array(embs)

    def retrieve(self, query_text: str, top_k: int = RAG_TOP_K,
                 threshold: float = RAG_SIMILARITY_THRESHOLD) -> list:
        """返回语义最近的 top_k 条记录（相似度 >= threshold）"""
        q_emb = self.embed_model.encode(
            [query_text], normalize_embeddings=True
        )
        sims = cosine_similarity(q_emb, self.embeddings)[0]

        # 按相似度降序
        ranked_idx = np.argsort(sims)[::-1]
        results = []
        for idx in ranked_idx:
            if sims[idx] < threshold:
                break
            if len(results) >= top_k:
                break
            results.append({**self.records[idx], "similarity": float(sims[idx])})
        return results


def _format_rag_block(retrieved: list) -> str:
    if not retrieved:
        return "No similar reference reports found."
    parts = []
    for i, rec in enumerate(retrieved, 1):
        block = f"[Reference {i}]\n"
        block += f"Content: {rec['text'][:600]}\n"  # 截断避免超长
        if rec["label"] == 0:  # invalid 才附加 taxonomy
            block += f"Type: {rec.get('taxonomy_type', 'N/A')}\n"
            block += f"Description: {rec.get('description', 'N/A')}\n"
        parts.append(block)
    return "\n".join(parts)


def _parse_response(text: str) -> int:
    text = text.strip()
    if text.startswith("1"):
        return 1
    if text.startswith("0"):
        return 0
    if "VALID" in text.upper() and "INVALID" not in text.upper():
        return 1
    return 0


def _call_llm(client, model: str, prompt: str, max_retries: int = 3) -> int:
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0,
            )
            return _parse_response(resp.choices[0].message.content)
        except Exception as e:
            print(f"  [retry {attempt + 1}] {e}")
            time.sleep(2 ** attempt)
    return 1


def run_rag_experiment(test_df, kb: TaxonomyKnowledgeBase,
                       col_text="text", col_label="label",
                       use_rag=True, use_scope=False,
                       vendor_scope_map: dict = None) -> dict:
    client = OpenAI(api_key=OPENAI_API_KEY)
    preds, labels = [], []

    for _, row in tqdm(test_df.iterrows(), total=len(test_df),
                       desc=f"RAG={use_rag} Scope={use_scope}"):
        report_text = row[col_text]
        label = int(row[col_label])

        # --- Vendor scope ---
        scope_text = "Not available."
        if use_scope and vendor_scope_map:
            product = str(row.get("Product", ""))
            scope_text = vendor_scope_map.get(product, "Not available.")

        # --- RAG 检索 ---
        if use_rag:
            retrieved = kb.retrieve(report_text)
            rag_block = _format_rag_block(retrieved)
            prompt = RAG_PROMPT_TEMPLATE.format(
                vendor_scope=scope_text,
                rag_reports=rag_block,
                report_text=report_text,
            )
        else:
            prompt = BASELINE_PROMPT_TEMPLATE.format(report_text=report_text)

        pred = _call_llm(client, OPENAI_MODEL, prompt)
        preds.append(pred)
        labels.append(label)
        time.sleep(0.3)

    tag = f"GPT+{'RAG' if use_rag else 'Base'}+{'Scope' if use_scope else 'NoScope'}"
    metrics = compute_metrics(labels, preds)
    print_metrics(tag, metrics)
    return metrics


def run_all_rq2_settings(test_df, kb: TaxonomyKnowledgeBase,
                         vendor_scope_map: dict = None) -> dict:
    results = {}

    print("\n[RQ2] Setting (i): GPT baseline (no RAG, no Scope)")
    results["GPT_Base"] = run_rag_experiment(
        test_df, kb, use_rag=False, use_scope=False
    )

    print("\n[RQ2] Setting (ii): +Scope only")
    results["GPT_Scope"] = run_rag_experiment(
        test_df, kb, use_rag=False, use_scope=True,
        vendor_scope_map=vendor_scope_map
    )

    print("\n[RQ2] Setting (iii): +Tax-RAG")
    results["GPT_TaxRAG"] = run_rag_experiment(
        test_df, kb, use_rag=True, use_scope=False
    )

    print("\n[RQ2] Setting (iv): +Tax-RAG+Scope")
    results["GPT_TaxRAG_Scope"] = run_rag_experiment(
        test_df, kb, use_rag=True, use_scope=True,
        vendor_scope_map=vendor_scope_map
    )

    return results


def export_kb_template(train_df, output_path: str = "data/kb_template.json",
                       col_text="text", col_label="label",
                       col_product="Product", n_invalid=200):
    invalid_df = train_df[train_df[col_label] == 0].head(n_invalid)
    records = []
    for _, row in invalid_df.iterrows():
        records.append({
            "taxonomy_type": "TODO: 填写类型（参考论文 Table IV）",
            "description": "TODO: 填写该类型的简短描述",
            "label": 0,
            "title": str(row.get("title", "")),
            "text": row[col_text],
            "product": str(row.get(col_product, "")),
        })
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"[RAG] Exported {len(records)} records to {output_path}")
    print("  → 请在 JSON 中填写 taxonomy_type 和 description，")
    print("    然后将文件路径配置到 config.py 的 RAG_KNOWLEDGE_BASE_PATH")


if __name__ == "__main__":
    import os
    from data_loader import get_data

    train_df, test_df, _ = get_data()
    os.makedirs("data", exist_ok=True)

    # Step 1: 若知识库不存在，先导出模板
    if not os.path.exists(RAG_KNOWLEDGE_BASE_PATH):
        export_kb_template(train_df)
        print("\n请先填写知识库模板后重新运行！")
    else:
        kb = TaxonomyKnowledgeBase()
        results = run_all_rq2_settings(test_df, kb)
