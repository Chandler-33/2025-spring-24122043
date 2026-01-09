import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk
import re
import matplotlib.pyplot as plt
from collections import Counter
from wordcloud import WordCloud
from sklearn.manifold import TSNE
from  wordcloud import STOPWORDS
from nltk.corpus import words as nltk_words
nltk.download('words')
nltk.download('punkt')

afinn = {}
with open("D:\数据挖掘实验一\AFINN-en-165.txt", encoding='utf-8') as f:
    for line in f:
        word, score = line.strip().split('\t')
        afinn[word] = int(score)
sent_words = set(afinn.keys())        # 白名单
# ========= 原函数不动 =========
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    tokens = word_tokenize(text)
    return tokens
def preprocess(text: str) -> list[str]:
    text = re.sub(r'[^a-zA-Z\s]', ' ', text.lower())
    tokens = word_tokenize(text)
    return [t for t in tokens if t in sent_words and len(t) >= 2]

def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    df['text'] = df.iloc[:, 1].fillna('') + ' ' + df.iloc[:, 2].fillna('')
    corpus = [preprocess_text(t) for t in df['text']]
    return corpus, df.iloc[:, 0].values, df


def train_word2vec(corpus):
    model = Word2Vec(sentences=corpus,
                     vector_size=100,
                     window=5,
                     min_count=1,
                     workers=4)
    return model


def get_document_vector(text, model):
    tokens = preprocess_text(text)
    vectors = [model.wv[t] for t in tokens if t in model.wv]
    return np.mean(vectors, axis=0) if vectors else np.zeros(model.vector_size)


# ========= 新增可视化 =========
def visualize(corpus, y, model):
    # 1. 高频词条形图
    all_tokens = [tok for sent in corpus for tok in sent]
    top20 = Counter(all_tokens).most_common(20)
    words, counts = zip(*top20)
    plt.figure(figsize=(8, 4))
    plt.barh(words, counts, color='skyblue')
    plt.xlabel('Frequency')
    plt.title('Top 20 Words')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

    # 2. 词云图（轻量）
    df = pd.read_csv(r'D:\数据挖掘实验一\test.csv')  # ←改成你的路径
    df['text'] = df.iloc[:, 1].fillna('') + ' ' + df.iloc[:, 2].fillna('')
    y = df.iloc[:, 0].values  # 1=负，2=正


    # ---------- 4. 生成情感词云 ----------
    def make_cloud(text: str, title: str):
        if not text.strip():
            print(f'{title} 无情感词，跳过词云')
            return
        wc = WordCloud(width=500, height=300,
                       background_color='white',
                       stopwords=set(),
                       max_words=150,
                       colormap='RdYlGn' if 'Pos' in title else 'Reds').generate(text)
        plt.figure(figsize=(6, 4))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.title(title)
        plt.show()

    pos_text = ' '.join(' '.join(s) for i, s in enumerate(corpus) if y[i] == 2)
    neg_text = ' '.join(' '.join(s) for i, s in enumerate(corpus) if y[i] == 1)

    make_cloud(pos_text, 'Positive Sentiment Words')
    make_cloud(neg_text, 'Negative Sentiment Words')

    # 3. 情感分布饼图
    label_counts = pd.Series(y).value_counts().sort_index()
    plt.figure(figsize=(4, 4))
    plt.pie(label_counts.values, labels=['Negative', 'Positive'], autopct='%1.1f%%')
    plt.title('Sentiment Distribution')
    plt.show()

    # 4. 评论长度直方图
    review_lengths = [len(s) for s in corpus]
    plt.figure(figsize=(5, 3))
    plt.hist(review_lengths, bins=30, color='coral', edgecolor='black')
    plt.xlabel('Review Length (tokens)')
    plt.ylabel('Count')
    plt.title('Review Length Distribution')
    plt.tight_layout()
    plt.show()

    # 5. Word2Vec降维（前500词）
    words = list(model.wv.index_to_key)[:500]
    vectors = model.wv[words]
    tsne = TSNE(n_components=2, random_state=0, perplexity=30)
    vectors_2d = tsne.fit_transform(vectors)
    plt.figure(figsize=(6, 6))
    plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], s=5)
    for i, w in enumerate(words):
        if i % 20 == 0:
            plt.text(vectors_2d[i, 0], vectors_2d[i, 1], w, fontsize=8)
    plt.title('Word2Vec t-SNE')
    plt.axis('off')
    plt.show()


# ========= 主入口 =========
def main():
    corpus, y, df = load_and_preprocess_data(r'D:\数据挖掘实验一\test.csv')
    model = train_word2vec(corpus)

    # 原逻辑：输出形状 + 保存模型
    doc_vectors = [get_document_vector(t, model) for t in df['text']]
    X = np.array(doc_vectors)
    print('文档向量形状:', X.shape)
    print('标签形状:', y.shape)
    model.save(r'D:\数据挖掘实验一\word2vec_sentiment.model')

    # 示例相似词
    if 'great' in model.wv:
        print("\n与'great'最相似的词:")
        for w, s in model.wv.most_similar('great'):
            print(f"{w}: {s:.4f}")

    # 一键可视化
    visualize(corpus, y, model)


if __name__ == '__main__':
    main()