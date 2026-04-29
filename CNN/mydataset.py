import torch
import numpy as np
import pandas as pd
from gensim.models import Word2Vec, FastText

from mypreprocess import preprocess_text

# word2vec模型所在文件夹
folder = 'word2vec_model'
# 摘要所在列的列名
title_column = 'title'
# 评价所在列的列名
description_column = 'description'
word2vec_path = folder + '/' + 'all_train_word2vec.model'
word2vec_model = Word2Vec.load(word2vec_path)

title_length = 10
description_length = 50
print(word2vec_model.wv)


def text_to_vector(word_list, max_length=100):
    if not word_list or not word2vec_model:
        return np.zeros((max_length, word2vec_model.wv.vector_size)) if word2vec_model else np.empty(
            (0, 0))  # 返回一个全零的二维数组

    # 获取词向量的维度
    word_vector_dim = word2vec_model.wv.vector_size

    # 初始化一个列表来保存词向量  
    vectors = []

    # 遍历词语列表，获取词向量  
    for word in word_list[:max_length]:  # 截断或保持最大长度的单词列表  
        if word in word2vec_model.wv:
            vectors.append(word2vec_model.wv[word])
        else:
            # 如果单词不在模型中，可以用零向量代替或其他策略  
            vectors.append(np.zeros(word_vector_dim))

            # 如果列表长度小于max_length，用零向量填充
    while len(vectors) < max_length:
        vectors.append(np.zeros(word_vector_dim))

        # 将列表转换为numpy数组
    padded_vectors = np.array(vectors)

    return padded_vectors


class LazyLoadingDataset(torch.utils.data.Dataset):
    def __init__(self, data_file):
        self.data_file = data_file
        self.data = None

    def __len__(self):
        if self.data is None:
            self._load_data()
        return len(self.data)

    def __getitem__(self, idx):
        if self.data is None:
            self._load_data()
        label = 1 if self.data['label'][idx] == 1 else 0
        summary = self.data[description_column][idx]
        evaluate = self.data[title_column][idx]
        summary_vector = text_to_vector(preprocess_text(str(summary)), max_length=description_length)
        evaluate_vector = text_to_vector(preprocess_text(str(evaluate)), max_length=title_length)

        return label, summary_vector, evaluate_vector

    def _load_data(self):
        self.data = pd.read_excel(self.data_file)
