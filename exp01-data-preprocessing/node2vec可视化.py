import os, time, numpy as np, pandas as pd, networkx as nx
from node2vec import Node2Vec

# ----------------  1. 读取数据  ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("读取 postings...")
post = pd.read_csv(os.path.join(BASE_DIR, "postings.csv"),
                   usecols=["job_id", "company_id", "title"])
post = post.dropna(subset=["job_id", "company_id"])
post["job_id"] = post["job_id"].astype(str)
post["company_id"] = post["company_id"].astype(str)

print("读取 job_skills...")
skill_col = "skill_abr"
js = pd.read_csv(os.path.join(BASE_DIR, "jobs", "job_skills.csv"))
if skill_col not in js.columns:
    skill_col = "skill_id"
js["job_id"] = js["job_id"].astype(str)
js = js[js["job_id"].isin(post["job_id"])]

# 高频剪枝
skill_freq = js[skill_col].value_counts()
TOP_K = 20
high_freq = set(skill_freq.head(TOP_K).index)
js = js[~js[skill_col].isin(high_freq)]
js["weight"] = 2.0 / np.sqrt(js[skill_col].map(skill_freq).fillna(1))

# ----------------  2. 构图  ----------------
G = nx.Graph()
# job-company
G.add_weighted_edges_from(
    [(f"job_{jid}", f"comp_{cid}", 1.0)
     for jid, cid in zip(post["job_id"], post["company_id"])]
)
# job-skill
G.add_weighted_edges_from(
    [(f"job_{row.job_id}", f"skill_{row.skill_abr}", row.weight)
     for _, row in js.iterrows()]
)
print(f"图构建完成 节点={G.number_of_nodes()} 边={G.number_of_edges()}")

# ----------------  3. Node2Vec 训练  ----------------
n2v = Node2Vec(G, dimensions=64, walk_length=10, num_walks=20,
               workers=4, p=1, q=1, weight_key="weight")
model = n2v.fit(window=5, min_count=1)
model.save(os.path.join(BASE_DIR, "node2vec.model"))

# ----------------  4. t-SNE 降维  ----------------
print("t-SNE 降维...")
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

node_ids, vectors = zip(*[(n, model.wv[n]) for n in model.wv.index_to_key])
X = np.array(vectors)

MAX_TSNE = 30000
if len(X) > MAX_TSNE:
    rng = np.random.RandomState(42)
    idx_sub = rng.choice(len(X), MAX_TSNE, replace=False)
    X_sub, node_ids_sub = X[idx_sub], [node_ids[i] for i in idx_sub]
else:
    X_sub, node_ids_sub = X, node_ids

tsne = TSNE(n_components=2, metric='cosine', perplexity=30,
            init='pca', random_state=42, max_iter=1000, n_jobs=-1)
X_2d_sub = tsne.fit_transform(X_sub)

# 剩余点 1-NN 映射
if len(X) > MAX_TSNE:
    nn = NearestNeighbors(n_neighbors=1, metric='cosine', n_jobs=-1)
    nn.fit(X_sub)
    _, idx_map = nn.kneighbors(X)
    X_2d = X_2d_sub[idx_map.squeeze()]
else:
    X_2d = X_2d_sub

# ----------------  5. 构造可视化 DataFrame  ----------------
df_viz = pd.DataFrame({"node": node_ids, "x": X_2d[:, 0], "y": X_2d[:, 1]})
df_viz["type"] = df_viz["node"].str.split("_").str[0]
df_viz["raw_id"] = df_viz["node"].str.split("_", n=1).str[1]


def get_name(row):
    if row["type"] == "job":
        t = post[post["job_id"] == row["raw_id"]]["title"]
        return t.values[0] if len(t) else "unknown"
    elif row["type"] == "comp":
        t = post[post["company_id"] == row["raw_id"]]["title"]
        return f"COMP:{t.values[0]}" if len(t) else "unknown"
    else:
        return f"SKILL:{row['raw_id']}"


df_viz["name"] = df_viz.apply(get_name, axis=1)
palette = {"job": "#1f77b4", "comp": "#ff7f0e", "skill": "#2ca02c"}
df_viz["color"] = df_viz["type"].map(palette)
df_viz.loc[df_viz["node"].isin({f"skill_{s}" for s in high_freq}), "color"] = "#d62728"

# ----------------  6. Plotly 交互图  ----------------
import plotly.graph_objects as go

fig = go.Figure()
for t in ["job", "comp", "skill"]:
    d = df_viz[df_viz["type"] == t]
    fig.add_trace(go.Scatter(x=d["x"], y=d["y"], mode="markers",
                            name=t, marker=dict(size=5 if t == "skill" else 7, color=d["color"]),
                            text=d["name"], hovertemplate='%{text}<extra></extra>'))
fig.update_layout(template="plotly_white", width=900, height=700,
                 title="Node2Vec + t-SNE (interactive)")
fig.write_html("embedding_tsne.html")
print("交互图已保存：embedding_tsne.html")

# ----------------  7. 静态图  ----------------
import matplotlib.pyplot as plt, seaborn as sns

plt.figure(figsize=(8, 6))
for t in ["job", "comp", "skill"]:
    d = df_viz[df_viz["type"] == t]
    sns.scatterplot(x="x", y="y", data=d, s=25 if t == "job" else 18,
                   color=palette[t], label=t, edgecolor=None)
plt.title("Node2Vec + t-SNE projection")
plt.legend()
plt.tight_layout()
plt.savefig("embedding_tsne.png", dpi=300)
print("静态图已保存：embedding_tsne.png")