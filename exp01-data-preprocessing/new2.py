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
from wordcloud import STOPWORDS
# from nltk.corpus import words as nltk_words          # 如需过滤拼写错误再打开

nltk.download('punkt', quiet=True)
# nltk.download('words', quiet=True)                   # 同上

# ---------- 1. 本地 AFINN 情感词典 ----------
afinn = {}
with open(r"D:\数据挖掘实验一\AFINN-en-165.txt", encoding='utf-8') as f:
    for line in f:
        word, score = line.strip().split('\t')
        afinn[word] = int(score)

POS = {w for w, s in afinn.items() if s >= 2}
NEG = {w for w, s in afinn.items() if s <= -2}
# english_words = set(nltk_words.words())            # 拼写过滤备用

# ========= 预处理 =========
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    return word_tokenize(text)

def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    df['text'] = df.iloc[:, 1].fillna('') + ' ' + df.iloc[:, 2].fillna('')
    corpus = [preprocess_text(t) for t in df['text']]
    return corpus, df.iloc[:, 0].values, df

def train_word2vec(corpus):
    return Word2Vec(sentences=corpus, vector_size=100, window=5, min_count=1, workers=4)

def get_document_vector(text, model):
    tokens = preprocess_text(text)
    vectors = [model.wv[t] for t in tokens if t in model.wv]
    return np.mean(vectors, axis=0) if vectors else np.zeros(model.vector_size)

# ========= 可视化（修复版） =========
def visualize(corpus, y, model, df):
    # 1. Top20 词频条形图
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

    # 2. 聚合所有情感词（不再按标签区分）
    def strong_emotion(text: str) -> tuple[set[str], set[str]]:
        tokens = word_tokenize(re.sub(r'[^a-zA-Z\s]', ' ', text.lower()))
        # 若打开拼写过滤：tokens = [w for w in tokens if w in english_words]
        pos_tok = {w for w in tokens if w in POS}
        neg_tok = {w for w in tokens if w in NEG}
        return pos_tok, neg_tok

    pos_words, neg_words = set(), set()
    for text in df['text']:
        pt, nt = strong_emotion(text)
        pos_words.update(pt)
        neg_words.update(nt)

    def show_cloud(words: set[str], title: str):
        if not words:
            print(f'{title} 无词，跳过')
            return
        wc = WordCloud(width=600, height=400,
                       background_color='white',
                       stopwords=set(),
                       max_words=120,
                       collocations=False,
                       colormap='Greens' if 'Pos' in title else 'Reds').generate(' '.join(words))
        plt.figure(figsize=(6, 4))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.title(title)
        plt.show()

    show_cloud(pos_words, 'Positive Emotion Words')
    show_cloud(neg_words, 'Negative Emotion Words')

    # 3. 标签分布饼图
    label_counts = pd.Series(y).value_counts().sort_index()
    plt.figure(figsize=(4, 4))
    plt.pie(label_counts.values, labels=['1星', '2星'], autopct='%1.1f%%')
    plt.title('Sentiment Distribution')
    plt.show()

    # 4. 评论长度分布
    review_lengths = [len(s) for s in corpus]
    plt.figure(figsize=(5, 3))
    plt.hist(review_lengths, bins=30, color='coral', edgecolor='black')
    plt.xlabel('Review Length (tokens)')
    plt.ylabel('Count')
    plt.title('Review Length Distribution')
    plt.tight_layout()
    plt.show()

    # 5. Word2Vec t-SNE
    words = list(model.wv.index_to_key)[:500]
    vectors = model.wv[words]
    vectors_2d = TSNE(n_components=2, random_state=0, perplexity=30).fit_transform(vectors)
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

    doc_vectors = [get_document_vector(t, model) for t in df['text']]
    X = np.array(doc_vectors)
    print('文档向量形状:', X.shape)
    print('标签形状:', y.shape)
    model.save(r'D:\数据挖掘实验一\word2vec_sentiment.model')

    if 'great' in model.wv:
        print("\n与'great'最相似的词:")
        for w, s in model.wv.most_similar('great'):
            print(f"{w}: {s:.4f}")

    visualize(corpus, y, model, df)

if __name__ == '__main__':
    main()
