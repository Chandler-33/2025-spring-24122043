import time, os, pandas as pd, networkx as nx, numpy as np
from node2vec import Node2Vec
from sklearn.metrics.pairwise import cosine_similarity
import faiss

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 1. 读取 postings
    print("正在读取 postings...")
    postings_path = os.path.join(base_dir, "postings.csv")
    use_cols = ["job_id", "company_id", "title", "description", "skills_desc"]
    df_post = pd.read_csv(postings_path, usecols=use_cols,
                          dtype={"job_id": str, "company_id": str}).dropna(subset=["job_id", "company_id"])

    # 2. 读取 job_skills
    print("正在读取 job_skills...")
    job_skills_path = os.path.join(base_dir, "jobs", "job_skills.csv")
    skill_col = 'skill_abr'
    try:
        df_js = pd.read_csv(job_skills_path, dtype={"job_id": str})
        if skill_col not in df_js.columns:
            skill_col = 'skill_id' if 'skill_id' in df_js.columns else skill_col
    except Exception as e:
        print(f"读取 job_skills 出错: {e}")
        return
    df_js = df_js[["job_id", skill_col]].dropna()
    valid_jobs = set(df_post["job_id"])
    df_js = df_js[df_js["job_id"].isin(valid_jobs)]
    print(f"job_skills 加载完成，使用技能列名: [{skill_col}]，剩余 {len(df_js)} 条记录。")

    # 3. 技能频率剪枝
    skill_freq = df_js[skill_col].value_counts()
    TOP_K = 20
    high_freq_skills = set(skill_freq.head(TOP_K).index)
    print(f"技能总数: {len(skill_freq)}")
    print(f"剪枝 Top {TOP_K} 高频技能 (如: {list(high_freq_skills)[:5]})")
    skill_freq_dict = skill_freq.to_dict()

    # 4. 构建异构图
    G = nx.Graph()
    # 4.1 Job-Company 边
    print("添加 Job-Company 边...")
    edges_jc = [(f"job_{jid}", f"comp_{cid}", 1.0) for jid, cid in zip(df_post["job_id"], df_post["company_id"])]
    G.add_weighted_edges_from(edges_jc)

    # 4.2 Job-Skill 边（带权重）
    print("添加 Job-Skill 边...")
    df_js = df_js[~df_js[skill_col].isin(high_freq_skills)].copy()
    df_js["weight"] = 2.0 / np.sqrt(df_js[skill_col].map(skill_freq_dict).fillna(1))
    edges_js = [(f"job_{row.job_id}", f"skill_{row[1]}", row.weight) for row in df_js.itertuples(index=False)]
    G.add_weighted_edges_from(edges_js)
    print(f"图构建完成！节点数: {G.number_of_nodes()}，边数: {G.number_of_edges()}")

    # 5. 训练 Node2Vec
    print("开始训练 Node2Vec ...")
    t0 = time.time()
    node2vec_model = Node2Vec(G, dimensions=64, walk_length=10, num_walks=20,
                              workers=4, p=1, q=1, weight_key="weight")
    model = node2vec_model.fit(window=5, min_count=1)
    print(f"Node2Vec 训练完成，耗时 {time.time() - t0:.1f} 秒")
    model.save(os.path.join(base_dir, "node2vec.model"))

    # 6. ===== 追加：Word2Vec 词向量相似度 =====
    print("\n----- Word2Vec 词向量相似度 -----")
    # 6.1 训练 Word2Vec（用 job 文本）
    from gensim.models import Word2Vec
    from nltk.tokenize import word_tokenize
    import nltk, re
    nltk.download('punkt', quiet=True)

    def preprocess(text):
        return word_tokenize(re.sub(r"[^\w\s']", " ", text.lower()))

    corpus = [preprocess(t) for t in
              (df_post['title'].fillna('') + ' ' +
               df_post['description'].fillna('') + ' ' +
               df_post['skills_desc'].fillna('')).dropna()]
    w2v = Word2Vec(sentences=corpus, vector_size=100, window=5,
                   min_count=1, workers=4, seed=42)

    # 6.2 单个词 Top-N
    test_words = ["python", "sql", "excel"]
    for w in test_words:
        if w in w2v.wv:
            print(f"与 [{w}] 最相似的词（Top 5）：")
            for tok, score in w2v.wv.most_similar(w, topn=5):
                print(f"   {score:.4f}  {tok}")
            print()

    # 6.3 两词 cosine 分值
    w1, w2 = "python", "sql"
    if w1 in w2v.wv and w2 in w2v.wv:
        score = cosine_similarity(
            w2v.wv[w1].reshape(1, -1),
            w2v.wv[w2].reshape(1, -1)
        )[0, 0]
        print(f"{w1} vs {w2}  Word2Vec cosine = {score:.4f}\n")

    # 6.4 批量技能相似度（faiss）
    skill_vocab = list(set(df_js[skill_col].dropna().unique()))
    skill_vecs = np.array([w2v.wv[w] for w in skill_vocab if w in w2v.wv]).astype('float32')
    if skill_vecs.size:
        index = faiss.IndexFlatIP(skill_vecs.shape[1])
        faiss.normalize_L2(skill_vecs)
        index.add(skill_vecs)
        K = 5
        D, I = index.search(skill_vecs, K + 1)  # +1 跳过自己
        print("批量技能 Top 相似（前 10 个技能）：")
        for i, w in enumerate(skill_vocab[:10]):
            print(f"  [{w}]")
            for k in range(1, K + 1):
                print(f"     {D[i, k]:.3f}  {skill_vocab[I[i, k]]}")
            print()

    # 7. 节点相似度验证（原版已有）
    sample_jobs = df_js["job_id"].dropna().unique()
    if len(sample_jobs) > 0:
        test_id = sample_jobs[0]
        test_node = f"job_{test_id}"
        test_title = df_post[df_post["job_id"] == test_id]["title"].values
        test_title = test_title[0] if len(test_title) > 0 else "未知标题"
        print(f"\n测试职位: [{test_title}] (ID: {test_id})")
        if test_node in model.wv:
            sims = model.wv.most_similar(test_node, topn=5)
            print("最相似的 Top 5 职位:")
            count = 0
            for node, score in sims:
                if node.startswith("job_") and node != test_node:
                    orig_id = node.replace("job_", "")
                    t = df_post[df_post["job_id"] == orig_id]["title"].values
                    if len(t) > 0:
                        print(f"   [{score:.4f}] {t[0]}")
                        count += 1
                    if count >= 5:
                        break
        else:
            print("   该节点未在模型中找到。")

    print("\n全部完成，模型已保存为 node2vec.model")


if __name__ == "__main__":
    main()
