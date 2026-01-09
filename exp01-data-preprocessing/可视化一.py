import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk, re, os
from sklearn.decomposition import PCA
nltk.download('punkt', quiet=True)

# ---------------- 原预处理 ----------------
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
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

# ---------------- t-SNE 可视化函数 ----------------
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import plotly.graph_objects as go

def tsne_words_fast(model, topn=1000, pca_dim=50, perplexity=30):
    """PCA 降维后再 t-SNE，秒级出图"""
    # 1. 取词
    words = [w for w, _ in model.wv.most_similar('good', topn=topn*2)][:topn]
    words = list(set(words))
    vectors = np.array([model.wv[w] for w in words])        # (n,100)

    # 2. PCA → 50 维
    vectors = PCA(n_components=pca_dim, random_state=0).fit_transform(vectors)

    # 3. t-SNE（Barnes-Hut 近似，多核）
    Y = TSNE(n_components=2,
             perplexity=min(perplexity, len(words)-1),
             n_iter=500,
             n_jobs=-1,
             random_state=0,
             verbose=1).fit_transform(vectors)

    # 4. 绘图
    plt.figure(figsize=(8, 8))
    plt.scatter(Y[:, 0], Y[:, 1], s=15, c='steelblue')
    for i, w in enumerate(words):
        plt.text(Y[i, 0], Y[i, 1], w, fontsize=6)
    plt.title('t-SNE of Word2Vec (PCA→50→2，加速版)')
    plt.tight_layout()
    plt.show()

def tsne_docs(X, y):
    """方向2：文档向量（按标签着色）"""
    Y = TSNE(n_components=2, random_state=0, perplexity=30).fit_transform(X)
    plt.figure(figsize=(8, 6))
    plt.scatter(Y[y==0, 0], Y[y==0, 1], c='r', s=15, label='neg')
    plt.scatter(Y[y==1, 0], Y[y==1, 1], c='b', s=15, label='pos')
    plt.legend()
    plt.title('t-SNE of document vectors')
    plt.show()

def tsne_docs_interactive(X, y, df):
    """方向3：交互式文档可视化"""
    Y = TSNE(n_components=2, random_state=0).fit_transform(X)
    color = np.where(y, 'blue', 'red')
    fig = go.Figure(go.Scatter(
        x=Y[:, 0], y=Y[:, 1],
        mode='markers',
        marker=dict(color=color, size=7),
        text=df['text'].str[:50],
        hovertemplate='%{text}<extra></extra>'
    ))
    fig.update_layout(title='Interactive t-SNE of documents')
    fig.show()

def tsne_joint(model, X, y, top_words=300):
    """方向4：词+文档同图"""
    words = [w for w, _ in model.wv.most_similar('good', topn=top_words*2)][:top_words]
    w_vecs = np.array([model.wv[w] for w in words])
    all_vecs = np.vstack([w_vecs, X])
    Y = TSNE(n_components=2, random_state=42, perplexity=40).fit_transform(all_vecs)
    plt.figure(figsize=(10, 8))
    plt.scatter(Y[:len(words), 0], Y[:len(words), 1],
                c='gray', s=20, alpha=0.5, label='words')
    for i, w in enumerate(words[::10]):
        plt.text(Y[i*10, 0], Y[i*10, 1], w, fontsize=6)
    plt.scatter(Y[len(words):][y==0, 0], Y[len(words):][y==0, 1],
                c='red', s=15, label='neg doc')
    plt.scatter(Y[len(words):][y==1, 0], Y[len(words):][y==1, 1],
                c='blue', s=15, label='pos doc')
    plt.legend()
    plt.title('t-SNE: words + documents')
    plt.show()

def main():
        csv_path = r'D:\数据挖掘实验一\test.csv'
        corpus, labels, df = load_and_preprocess_data(csv_path)

        model = train_word2vec(corpus)
        model.save(r'D:\数据挖掘实验一\word2vec_sentiment.model')

        X = np.array([get_document_vector(t, model) for t in df['text']])
        y = labels
        print('文档向量形状:', X.shape, '标签形状:', y.shape)
        tsne_words_fast(model)
        tsne_docs(X, y)
        tsne_docs_interactive(X, y, df)
        tsne_joint(model, X, y)

if __name__ == '__main__':
   main()

