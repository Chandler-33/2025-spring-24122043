import json
import time
import streamlit as st
import numpy as np
import pandas as pd
from config import (
    EVAL_QUESTIONS_PATH, EVAL_SAMPLE_SIZE, TOP_K,
    SEARCH_PARAMS, COLLECTION_NAME
)
from milvus_utils import search_similar_documents
from rag_core import generate_answer

def load_questions(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception as e:
        st.error(f"Failed to load questions: {e}")
        return []

def cosine_similarity(a, b):
    an = a / (np.linalg.norm(a) + 1e-8)
    bn = b / (np.linalg.norm(b) + 1e-8)
    return float(np.clip(np.dot(an, bn), -1.0, 1.0))

def _raw_ann_search(client, query, embedding_model):
    try:
        qv = embedding_model.encode([query])[0]
        params = {
            "collection_name": COLLECTION_NAME,
            "data": [qv],
            "anns_field": "embedding",
            "limit": TOP_K,
            "output_fields": ["id"]
        }
        try:
            res = client.search_with_params(**params, search_params=SEARCH_PARAMS) if hasattr(client, 'search_with_params') else client.search(**params)
        except Exception:
            res = client.search(**params, **SEARCH_PARAMS)
        if not res or not res[0]:
            return [], []
        hits = res[0]
        ids = [h['id'] for h in hits][:TOP_K]
        dists = [h.get('distance', 0.0) for h in hits][:TOP_K]
        return ids, dists
    except Exception as e:
        st.warning(f"Baseline ANN search failed: {e}")
        return [], []

def _baseline_generate(query, docs, gen_model, tokenizer):
    trimmed = []
    for d in docs:
        t = d.get('content') or d.get('abstract') or ''
        trimmed.append(t[:1200])
    context = "\n\n---\n\n".join(trimmed)
    prompt = f"""Based ONLY on the following context documents, answer the user's question.
If the answer is not found in the context, state that clearly. Do not make up information.

Context Documents:
{context}

User Question: {query}

Answer:
"""
    inputs = tokenizer(prompt, return_tensors="pt")
    import torch
    inputs = {k: v.to(gen_model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = gen_model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False
        )
    return tokenizer.decode(out[0], skip_special_tokens=True).split("Answer:")[-1].strip()

def run_evaluation(milvus_client, embedding_model, gen_model, tokenizer, id_to_doc_map, mode="optimized"):
    questions = load_questions(EVAL_QUESTIONS_PATH)
    if not questions:
        st.error("No evaluation questions found.")
        return
    sample = questions[:EVAL_SAMPLE_SIZE]
    records = []
    start = time.time()
    for i, item in enumerate(sample):
        q = item.get("question", "")
        gt = item.get("answer", "")
        if mode == "baseline":
            ids, dists = _raw_ann_search(milvus_client, q, embedding_model)
        else:
            ids, dists = search_similar_documents(milvus_client, q, embedding_model)
        docs = [id_to_doc_map[idx] for idx in ids if idx in id_to_doc_map]
        if mode == "baseline":
            ans = _baseline_generate(q, docs, gen_model, tokenizer)
        else:
            ans = generate_answer(q, docs, gen_model, tokenizer)
        vec_ans = embedding_model.encode([ans])[0]
        vec_gt = embedding_model.encode([gt])[0]
        score = cosine_similarity(vec_ans, vec_gt)
        records.append({"id": item.get("id",""), "question": q, "pred": ans, "gold": gt, "score": score, "mode": mode})
    dur = time.time() - start
    df = pd.DataFrame(records)
    st.subheader(f"评估结果（{mode}）")
    st.write(f"样本数: {len(sample)}, 耗时: {dur:.2f}s, 平均分: {df['score'].mean():.3f}")
    st.dataframe(df[["id", "question", "score"]])
    st.bar_chart(df.set_index("id")["score"])
    st.subheader("示例对比")
    for i in range(min(5, len(records))):
        r = records[i]
        with st.expander(f"{r['id']} | 分数 {r['score']:.3f}"):
            st.write("Question:", r["question"])
            st.write("Gold:", r["gold"])
            st.write("Pred:", r["pred"])
