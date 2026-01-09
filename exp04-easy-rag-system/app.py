import streamlit as st
import time
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.makedirs("./hf_cache", exist_ok=True)
os.environ["HF_HOME"] = "./hf_cache"

# Import functions and config from other modules
from config import (
    DATA_FILE, EMBEDDING_MODEL_NAME, GENERATION_MODEL_NAME, TOP_K,
    MAX_ARTICLES_TO_INDEX, MILVUS_LITE_DATA_PATH, COLLECTION_NAME,
    id_to_doc_map # Import the global map
)
from data_utils import load_data
from models import load_embedding_model, load_generation_model
# Import Milvus Lite functions
from milvus_utils import get_milvus_client, setup_milvus_collection, index_data_if_needed, search_similar_documents
from rag_core import generate_answer
from eval_utils import run_evaluation

# --- Streamlit UI 设置 ---
st.set_page_config(layout="wide")
st.title("医疗 RAG 系统")

# --- 初始化与缓存 ---
# 获取 Milvus Lite 客户端 (如果未缓存则初始化)
milvus_client = get_milvus_client()

if milvus_client:
    # 设置 collection (如果未缓存则创建/加载索引)
    collection_is_ready = setup_milvus_collection(milvus_client)

    embedding_model = load_embedding_model(EMBEDDING_MODEL_NAME)
    generation_model, tokenizer = None, None

    # 检查所有组件是否成功加载
    models_loaded = embedding_model and generation_model and tokenizer

    if collection_is_ready and embedding_model:
        # 加载数据 (未缓存)
        pubmed_data = load_data(DATA_FILE)

        # 如果需要则索引数据 (这会填充 id_to_doc_map)
        if pubmed_data:
            indexing_successful = index_data_if_needed(milvus_client, pubmed_data, embedding_model)
        else:
            st.warning(f"无法从 {DATA_FILE} 加载数据。跳过索引。")
            indexing_successful = False # 如果没有数据，则视为不成功

        tabs = st.tabs(["交互", "评估", "知识图谱"])
        with tabs[0]:
            if not indexing_successful and not id_to_doc_map:
                 st.error("数据索引失败或不完整，RAG 功能已禁用。")
            else:
                if "history" not in st.session_state:
                    st.session_state["history"] = []
                st.subheader("对话")
                for m in st.session_state["history"]:
                    if m["role"]=="user":
                        st.write(f"用户：{m['content']}")
                    else:
                        st.write(f"助手：{m['content']}")
                query = st.text_input("请输入问题", key="query_input")
                if st.button("发送", key="send_btn") and query:
                    start_time = time.time()
                    st.session_state["history"].append({"role":"user","content":query})
                    with st.spinner("正在搜索相关文档..."):
                        retrieved_ids, distances = search_similar_documents(milvus_client, query, embedding_model)
                    if not retrieved_ids:
                        st.warning("在数据库中找不到相关文档。")
                    else:
                        retrieved_docs = [id_to_doc_map[id] for id in retrieved_ids if id in id_to_doc_map]
                        if generation_model is None or tokenizer is None:
                            generation_model, tokenizer = load_generation_model(GENERATION_MODEL_NAME)
                        with st.spinner("正在根据上下文生成答案..."):
                            answer = generate_answer(query, retrieved_docs, generation_model, tokenizer, history=st.session_state["history"])
                            st.write(answer)
                        st.session_state["history"].append({"role":"assistant","content":answer})
                        st.session_state["last_docs"] = retrieved_docs
                        try:
                            from kg_utils import build_triples_from_docs, build_graphviz_from_triples
                            triples_cache, node_types_cache = build_triples_from_docs(retrieved_docs, max_terms=30)
                            dot_cache = build_graphviz_from_triples(triples_cache, node_types_cache, min_count=1)
                            st.session_state["kg_dot"] = dot_cache
                        except Exception:
                            pass
                        st.subheader("引用")
                        for i, doc in enumerate(retrieved_docs):
                            src = doc.get('source_file', '') or '未知来源'
                            dist_str = f"{distances[i]:.4f}" if distances else ""
                            st.write(f"- {doc['title'][:80]} （来源: {src}，匹配: {dist_str}）")
                    end_time = time.time()
                    st.info(f"总耗时: {end_time - start_time:.2f} 秒")
        with tabs[1]:
            col1, col2 = st.columns(2)
            with col1:
                run_opt = st.button("运行评估（优化）", key="run_eval_opt_main")
            with col2:
                run_base = st.button("运行评估（基线）", key="run_eval_base_main")
            if run_opt or run_base:
                if generation_model is None or tokenizer is None:
                    generation_model, tokenizer = load_generation_model(GENERATION_MODEL_NAME)
                run_evaluation(milvus_client, embedding_model, generation_model, tokenizer, id_to_doc_map, mode="baseline" if run_base else "optimized")
        with tabs[2]:
            from kg_utils import build_triples_from_docs, build_graphviz_from_triples, build_graph_fallback, cooccurrence_triples
            from kg_viz import build_pyvis_html
            st.subheader("知识图谱")
            max_terms = st.slider("实体数量上限", min_value=10, max_value=80, value=30, step=5)
            min_count = st.slider("边权门限（至少出现次数）", min_value=1, max_value=5, value=1, step=1)
            if "last_docs" in st.session_state and st.session_state["last_docs"]:
                triples, node_types = build_triples_from_docs(st.session_state["last_docs"], max_terms=max_terms)
                if not triples:
                    triples, node_types = cooccurrence_triples(st.session_state["last_docs"], max_terms=max_terms)
                rels = sorted(set(r for _,r,_ in triples))
                center_nodes = sorted(set([x for x,_,_ in triples] + [y for _,_,y in triples]))
                center = st.selectbox("中心实体", options=center_nodes, index=0 if center_nodes else None)
                selected_rels = st.multiselect("关系筛选", options=rels, default=rels)
                neighbor_limit = st.slider("邻居上限", min_value=5, max_value=50, value=20, step=5)
                html = build_pyvis_html(triples, node_types, center=center, rels=selected_rels, max_neighbors=neighbor_limit, directed=True)
                st.components.v1.html(html, height=680, scrolling=True)
            else:
                st.info("暂无检索上下文。请在“交互”页提问后再查看图谱。")

    else:
        st.error("加载模型或设置 Milvus Lite collection 失败。请检查日志和配置。")
else:
    st.error("初始化 Milvus Lite 客户端失败。请检查日志。")

# --- 页脚/信息侧边栏 ---
pass
