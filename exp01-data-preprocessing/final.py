import re
import os
import nltk, collections, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from gensim.models import Word2Vec
from sklearn.manifold import TSNE
from wordcloud import WordCloud
from textblob import TextBlob

# 1. 下载必要 NLTK 数据
nltk.download('punkt')
nltk.download('stopwords')
STOP = set(stopwords.words('english'))

CSV_PATH = r'D:\数据挖掘实验一\test.csv'      # 原始 csv
MODEL_PATH = r'D:\数据挖掘实验一\word2vec_sentiment.model'  # 可选：保存模型

# 2. 文本预处理 --------------------------------------------------------------
def preprocess(text: str):
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    tokens = [t for t in word_tokenize(text) if t not in STOP and len(t) > 1]
    return tokens

# 3. 读取 + 预处理 -----------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path, header=None, encoding='utf-8')
    df['text'] = df.iloc[:, 1].fillna('') + ' ' + df.iloc[:, 2].fillna('')
    corpus = [preprocess(t) for t in df['text']]
    labels = df.iloc[:, 0].values.astype(int)   # 1=neg, 2=pos
    return corpus, labels, df

# 4. 训练 Word2Vec 并生成文档向量（平均池化）-------------------------------
def train_w2v(corpus):
    model = Word2Vec(sentences=corpus,
                     vector_size=100, window=5,
                     min_count=2, workers=4, epochs=10)
    return model

def doc_vector(tokens, model):
    vecs = [model.wv[w] for w in tokens if w in model.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(model.vector_size)

# 5. 主流程：训练 + 向量 + 标签 ---------------------------------------------
def build_vectors(corpus, labels):
    model = train_w2v(corpus)
    X = np.array([doc_vector(tokens, model) for tokens in corpus])
    y = labels
    print('文档向量维度:', X.shape)
    model.save(MODEL_PATH)
    return X, y, model

# 6. T-SNE 可视化 -----------------------------------------------------------
def plot_tsne(X, y):
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_2d = tsne.fit_transform(X)
    palette = {1: '#FF5E5E', 2: '#4ECDC4'}
    plt.figure(figsize=(7,5))
    sns.scatterplot(x=X_2d[:,0], y=X_2d[:,1],
                    hue=y, palette=palette, s=25, edgecolor=None)
    plt.title('T-SNE of Word2Vec document vectors')
    plt.legend(title='label', loc='best'); plt.tight_layout(); plt.show()
    return X_2d

# 7. 词云 -------------------------------------------------------------------
def wordclouds(df):
    def join_text(label):
        text = ' '.join(df[df.iloc[:,0]==label]['text'])
        words = ' '.join([w for w in preprocess(text) if w not in STOP])
        return words
    neg_txt, pos_txt = join_text(1), join_text(2)
    wc_neg = WordCloud(width=400, height=300, background_color='white',
                       colormap='Reds').generate(neg_txt)
    wc_pos = WordCloud(width=400, height=300, background_color='white',
                       colormap='GnBu').generate(pos_txt)
    fig, ax = plt.subplots(1,2,figsize=(10,4))
    for a,wc,title in zip(ax,[wc_neg,wc_pos],['Negative','Positive']):
        a.imshow(wc, interpolation='bilinear'); a.axis('off')
        a.set_title(title + ' reviews')
    plt.tight_layout(); plt.show()

# 8. 其他辅助图 -------------------------------------------------------------
def extra_plots(df):
    # 8.1 长度分布
    df['length'] = df['text'].str.len()
    plt.figure(figsize=(6,4))
    sns.kdeplot(df[df.iloc[:,0]==1]['length'], shade=True, label='Negative', color='#FF5E5E')
    sns.kdeplot(df[df.iloc[:,0]==2]['length'], shade=True, label='Positive', color='#4ECDC4')
    plt.title('Text length distribution'); plt.xlabel('characters'); plt.legend(); plt.show()

    # 8.2 Top-N 高频词
    def top_words(texts, n=15):
        words = ' '.join([preprocess(t) for t in texts]).split()
        return collections.Counter(words).most_common(n)
    neg_top = top_words(df[df.iloc[:,0]==1]['text'])
    pos_top = top_words(df[df.iloc[:,0]==2]['text'])
    fig, ax = plt.subplots(1,2,figsize=(12,5), sharey=True)
    sns.barplot(x=[v for _,v in neg_top], y=[k for k,_ in neg_top],
                color='#FF5E5E', ax=ax[0]); ax[0].set_title('Negative Top words')
    sns.barplot(x=[v for _,v in pos_top], y=[k for k,_ in pos_top],
                color='#4ECDC4', ax=ax[1]); ax[1].set_title('Positive Top words')
    plt.tight_layout(); plt.show()

    # 8.3 TextBlob 极性分布
    df['polarity'] = df['text'].apply(lambda t: TextBlob(t).sentiment.polarity)
    plt.figure(figsize=(6,4))
    sns.kdeplot(df[df.iloc[:,0]==1]['polarity'], shade=True, label='Negative', color='#FF5E5E')
    sns.kdeplot(df[df.iloc[:,0]==2]['polarity'], shade=True, label='Positive', color='#4ECDC4')
    plt.title('TextBlob polarity distribution'); plt.xlabel('polarity'); plt.legend(); plt.show()

# 9. 主入口 ------------------------------------------------------------------
def main():
    corpus, labels, df = load_data(CSV_PATH)
    X, y, model = build_vectors(corpus, labels)
    plot_tsne(X, y)
    wordclouds(df)
    extra_plots(df)

if __name__ == '__main__':
    main()
