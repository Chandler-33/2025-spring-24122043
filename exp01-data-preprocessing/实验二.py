import pandas as pd
import numpy as np
import re
import networkx as nx
from node2vec import Node2Vec
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk
import faiss
nltk.download('punkt', quiet=True)

# ---------- 配置 ----------
CSV_PATH   = r"D:\数据挖掘实验一\postings(3).csv" # 你的新数据集
TAU        = 0.75           # 相似度阈值
VEC_DIM    = 100            # Word2Vec 词向量维度
NODE_DIM   = 128            # Node2Vec 节点向量维度
K          = 50             # 每个职位保留最多 K 个邻居
WALK_LEN   = 30
NUM_WALK   = 200
WORKERS    = 4
SEED       = 42

# ---------- 1. 读取 & 拼接文本 ----------
df = pd.read_csv(CSV_PATH)
df['text'] = (df['title'].fillna('') + ' ' +
              df['description'].fillna('') + ' ' +
              df['skills_desc'].fillna(''))
df = df.dropna(subset=['text']).reset_index(drop=True)

# ---------- 2. 预处理 & 训练 Word2Vec ----------
def preprocess(text):
    text = re.sub(r"[^\w\s']", " ", text.lower())
    return word_tokenize(text)

corpus = [preprocess(t) for t in df['text']]
w2v = Word2Vec(sentences=corpus, vector_size=VEC_DIM, window=5,
               min_count=1, workers=WORKERS, seed=SEED)

# ---------- 3. 生成职位向量 ----------
def doc_vec(text, model):
    tokens = preprocess(text)
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(model.vector_size)

job_vecs = np.array([doc_vec(t, w2v) for t in df['text']])
print(f'职位向量矩阵: {job_vecs.shape}')

# ---------- 4. faiss Top-K 稀疏建图 ----------
job_vecs = job_vecs.astype('float32')
dim = job_vecs.shape[1]
index = faiss.IndexFlatIP(dim)          # 内积（归一化后=cosine）
faiss.normalize_L2(job_vecs)            # 单位向量
index.add(job_vecs)                     # 建索引
D, I = index.search(job_vecs, K + 1)    # 找 K+1 个（含自己）

G = nx.Graph()
for i, job_id in enumerate(df['job_id']):
    G.add_node(job_id)
    for k in range(1, K+1):             # 跳过自己（k=0）
        j = I[i, k]
        if D[i, k] >= TAU:
            G.add_edge(job_id, df.loc[j, 'job_id'], weight=float(D[i, k]))

print(f'faiss稀疏图: {G.number_of_nodes()} 节点, {G.number_of_edges()} 边')

# ---------- 5. Node2Vec 训练 ----------
node2vec = Node2Vec(G, dimensions=NODE_DIM, walk_length=WALK_LEN,
                    num_walks=NUM_WALK, workers=WORKERS, seed=SEED)
model = node2vec.fit(window=10, min_count=1, batch_words=4)

# ---------- 6. 保存节点向量 ----------
job_vec_df = pd.DataFrame({str(node): model.wv[str(node)] for node in G.nodes()},
                          index=[f'dim_{i}' for i in range(NODE_DIM)]).T
job_vec_df.index.name = 'job_id'
job_vec_df.to_csv(r'D:\数据挖掘实验一\job_node2vec_128d.csv')
print('已保存：job_node2vec_128d.csv')
