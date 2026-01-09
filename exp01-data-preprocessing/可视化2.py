import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk, re, matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import plotly.graph_objects as go

nltk.download('punkt', quiet=True)

# ---------- 预处理 ----------
def preprocess_text(text):
    text = re.sub(r'[^\w\s]', '', text.lower())
    return word_tokenize(text)

def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    df['text'] = df.iloc[:, 1].fillna('') + ' ' + df.iloc[:, 2].fillna('')
    corpus = [preprocess_text(t) for t in df['text']]
    return corpus, df.iloc[:, 0].values, df

def train_word2vec(corpus):
    return Word2Vec(sentences=corpus, vector_size=100, window=5,
                    min_count=1, workers=4, seed=42)

def get_document_vector(text, model):
    tokens = preprocess_text(text)
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(model.vector_size)

# ---------- 可视化 ----------
def tsne_words_fast(model, topn=800, pca_dim=50, perp=25):
    words = [w for w, _ in model.wv.most_similar('good', topn=topn*2)][:topn]
    words = list(set(words))
    mat = PCA(pca_dim, random_state=0).fit_transform(np.array([model.wv[w] for w in words]))
    Y   = TSNE(2, perplexity=min(perp, len(words)-1), max_iter=400, n_jobs=-1,
               random_state=0, verbose=0).fit_transform(mat)
    plt.figure(figsize=(8, 8))
    plt.scatter(Y[:, 0], Y[:, 1], s=15, c='steelblue')
    for i, w in enumerate(words):
        plt.text(Y[i, 0], Y[i, 1], w, fontsize=7)
    plt.title('t-SNE Word2Vec (PCA→50→2)')
    plt.show()

def tsne_docs(X, y):
    # 先 PCA 再 t-SNE，2000 篇也能 10 秒完成
    X50 = PCA(50, random_state=0).fit_transform(X)
    Y   = TSNE(2, perplexity=30, max_iter=500, n_jobs=-1,
               random_state=0, verbose=0).fit_transform(X50)
    plt.figure(figsize=(8, 6))          # ▼▼▼ 这里补了 =
    plt.scatter(Y[y == 0, 0], Y[y == 0, 1], c='r', s=15, label='neg')
    plt.scatter(Y[y == 1, 0], Y[y == 1, 1], c='b', s=15, label='pos')
    plt.legend(); plt.title('t-SNE documents'); plt.show()

def tsne_docs_interactive(X, y, df):
    X50 = PCA(50, random_state=0).fit_transform(X)
    Y   = TSNE(2, random_state=0).fit_transform(X50)
    color = np.where(y, 'blue', 'red')
    fig = go.Figure(go.Scatter(
        x=Y[:, 0], y=Y[:, 1], mode='markers',
        marker=dict(color=color, size=7),
        text=df['text'].str[:50],
        hovertemplate='%{text}<extra></extra>'))
    fig.update_layout(title='Interactive t-SNE documents'); fig.show()

def tsne_joint(model, X, y, top_words=300):
    top_word_list = [w for w, _ in model.wv.most_similar('good', topn=top_words*2)][:top_words]
    w_vecs = np.array([model.wv[w] for w in top_word_list])
    all_vecs = np.vstack([w_vecs, X])
    X50 = PCA(50, random_state=0).fit_transform(np.vstack([w_vecs, X]))
    Y   = TSNE(2, perplexity=40, max_iter=500, n_jobs=-1,
               random_state=42, verbose=0).fit_transform(X50)
    plt.figure(figsize=(10, 8))
    plt.scatter(Y[:top_words, 0], Y[:top_words, 1],
                c='gray', s=20, alpha=0.5, label='words')
    for i in range(0, top_words, 10):
        plt.text(Y[i, 0], Y[i, 1],
                 model.wv.index_to_key[i], fontsize=6)
    plt.scatter(Y[top_words:][y == 0, 0], Y[top_words:][y == 0, 1],
                c='red', s=15, label='neg doc')
    plt.scatter(Y[top_words:][y == 1, 0], Y[top_words:][y == 1, 1],
                c='blue', s=15, label='pos doc')
    plt.legend(); plt.title('t-SNE words + documents'); plt.show()

# ---------- 主入口 ----------
def main():
    csv_path = r'D:\数据挖掘实验一\test.csv'
    corpus, labels, df = load_and_preprocess_data(csv_path)
    model = train_word2vec(corpus)
    model.save(r'D:\数据挖掘实验一\word2vec_sentiment.model')

    X = np.array([get_document_vector(t, model) for t in df['text']])
    y = labels
    print('文档向量形状:', X.shape, '标签形状:', y.shape)

    tsne_words_fast(model)     # 词
    tsne_docs(X, y)            # 文档
    tsne_docs_interactive(X, y, df)
    tsne_joint(model, X, y)    # 混合

if __name__ == '__main__':
    main()