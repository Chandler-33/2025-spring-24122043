import re
import os
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from nltk.tokenize import word_tokenize
import nltk, ssl

# 断网也能下 punkt
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context
nltk.download('punkt', quiet=True)

# ---------- 1. 本地 AFINN 词典 ----------
afinn_file = r'D:\数据挖掘实验一\AFINN-en-165.txt'   # ←改成你的路径
afinn = {line.strip().split('\t')[0]: int(line.strip().split('\t')[1])
         for line in open(afinn_file, encoding='utf-8')}
sent_words = set(afinn.keys())

# ---------- 2. 只保留情感词 ----------
def clean_emotion(text: str) -> str:
    if pd.isna(text):
        return ''
    text = re.sub(r'[^a-zA-Z\s]', ' ', str(text).lower())
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w in sent_words and len(w) >= 2]
    return ' '.join(tokens)

# ---------- 3. 读数据 ----------
csv_path = r'D:\数据挖掘实验一\test.csv'   # ←改成你的文件
df = pd.read_csv(csv_path)
y = df.iloc[:, 0].values                # 1=负，2=正
df['text'] = df.iloc[:, 1].fillna('') + ' ' + df.iloc[:, 2].fillna('')

# ---------- 4. 生成情感词云 ----------
pos_txt = ' '.join(df[y == 2]['text'].apply(clean_emotion))
neg_txt = ' '.join(df[y == 1]['text'].apply(clean_emotion))

def show_cloud(text: str, title: str):
    if not text.strip():
        print(f'{title} 无情感词，跳过')
        return
    wc = WordCloud(width=600, height=400,
                   background_color='white',
                   stopwords=set(),
                   max_words=120,
                   colormap='Greens' if 'Pos' in title else 'Reds').generate(text)
    plt.figure(figsize=(6, 4))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(title)
    plt.show()

show_cloud(pos_txt, 'Positive Emotion WordCloud')
show_cloud(neg_txt, 'Negative Emotion WordCloud')
