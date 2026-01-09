import pandas as pd
import numpy as np
import re, nltk, os, warnings, sys
warnings.filterwarnings('ignore')

from nltk.tokenize import word_tokenize
nltk.download('punkt', quiet=True)

from gensim.models import Word2Vec
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px

# ========================= 1. 参数区 =========================
CSV_PATH   = r'D:\数据挖掘实验一\test.csv'          # 原始数据
MODEL_PATH = r'D:\数据挖掘实验一\word2vec_sentiment.model'  # 模型保存/读取
RANDOM     = 42
VEC_DIM    = 100

# ========================= 2. 文本预处理 =========================
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return word_tokenize(text)

def load_data(path):
    df = pd.read_csv(path)
    # 假设第 1 列是标题，第 2 列是评论，第 0 列是标签
    df['text'] = df.iloc[:, 1].fillna('') + ' ' + df.iloc[:, 2].fillna('')
    corpus = [preprocess_text(t) for t in df['text']]
    labels = df.iloc[:, 0].values
    return corpus, labels, df

# ========================= 3. 训练/加载 Word2Vec =========================
def get_model(corpus):
    if os.path.exists(MODEL_PATH):
        print('>>> 检测到已有模型，直接加载')
        return Word2Vec.load(MODEL_PATH)
    print('>>> 开始训练 Word2Vec')
    model = Word2Vec(sentences=corpus, vector_size=VEC_DIM,
                     window=5, min_count=1, workers=4, seed=RANDOM)
    model.save(MODEL_PATH)
    print('>>> 模型已保存到', MODEL_PATH)
    return model

# ========================= 4. 文档向量（平均词向量） =========================
def get_doc_vec(text, model):
    tokens = preprocess_text(text)
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(model.vector_size)

# ========================= 5. 极性词典扩展 =========================
pos_seed = {'good','great','nice','excellent','love','happy','perfect','amazing'}
neg_seed = {'bad','terrible','awful','hate','sad','horrible','worst','disgusting'}

def expand_lexicon(seed, model, topn=150):
    lex = set(seed)
    for w in seed:
        if w in model.wv:
            for sim, _ in model.wv.most_similar(w, topn=topn):
                lex.add(sim)
    return lex

# ========================= 6. 可视化函数 =========================
def plot_doc_tsne(X_2d, y):
    plt.figure(figsize=(6,5))
    sns.scatterplot(x=X_2d[:, 0], y=X_2d[:, 1], hue=y,
                    palette='Set1',  # 自动给不同标签配色
                    s=30, alpha=0.8)
    plt.title('T-SNE of whole-review vectors')
    plt.legend(title='Label', labels=['Neg','Pos'])
    plt.tight_layout()
    plt.show()

def plot_word_tsne(words, word2d, polarity):
    plt.figure(figsize=(7,5))
    sns.scatterplot(x=word2d[:,0], y=word2d[:,1],
                hue=polarity, palette={1:'#2b9c3e', -1:'#d43f3a', 0:'#cccccc'},
                s=25, alpha=0.8, edgecolor=None)
    plt.title('T-SNE of word vectors (green=pos, red=neg)')
    plt.legend(title='Polarity')
    plt.tight_layout()
    plt.show()

def plot_word_cloud(words, mask, color_map, title):
    freq = {w: float(model.wv.get_vecattr(w, 'count'))
            for w in words[mask] if w in model.wv}
    wc = WordCloud(width=500, height=350, background_color='white',
                   colormap=color_map, max_words=200).generate_from_frequencies(freq)
    plt.figure(figsize=(5,4))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off'); plt.title(title)
    plt.show()

# ========================= 7. 主流程 =========================
def main():
    corpus, y, df = load_data(CSV_PATH)
    global model
    model = get_model(corpus)

    # 7.1 文档级向量 + T-SNE
    print('>>> 计算文档向量并 T-SNE...')
    doc_vecs = np.array([get_doc_vec(t, model) for t in df['text']])
    doc2d = TSNE(n_components=2, random_state=RANDOM, perplexity=30).fit_transform(doc_vecs)
    plot_doc_tsne(doc2d, y)

    # 7.2 词级向量 + T-SNE
    print('>>> 词级 T-SNE...')
    word_vecs = model.wv.vectors
    words = np.array(model.wv.index_to_key)
    word2d = TSNE(n_components=2, random_state=RANDOM, perplexity=30).fit_transform(word_vecs)

    pos_lex = expand_lexicon(pos_seed, model)
    neg_lex = expand_lexicon(neg_seed, model)
    polarity = np.array([ 1 if w in pos_lex else -1 if w in neg_lex else 0 for w in words ])
    plot_word_tsne(words, word2d, polarity)

    # 7.3 极性词云
    print('>>> 生成极性词云...')
    plot_word_cloud(words, polarity==1, 'Greens', 'Positive Word Cloud')
    plot_word_cloud(words, polarity==-1, 'Reds', 'Negative Word Cloud')

    print('>>> 全部完成！')

if __name__ == '__main__':
    main()
