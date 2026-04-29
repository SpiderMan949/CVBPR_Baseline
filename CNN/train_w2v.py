import os
import pandas as pd
# from preprocess import preprocess_text
from mypreprocess import preprocess_text
from gensim.models import Word2Vec
import multiprocessing

# 定义顶层文件夹路径和模型保存路径
base_folder = r'Data/train'

model_save_folder = r'word2vec_model'
# 摘要所在列的列名

title = 'title'
description = 'description'

# 如果模型保存路径不存在，创建它
os.makedirs(model_save_folder, exist_ok=True)

# 遍历顶层文件夹下的所有子文件夹
for subdir, _, files in os.walk(base_folder):
    for file in files:
        if file.endswith('all_train.xlsx'):  # 只处理训练集文件
            file_path = os.path.join(subdir, file)

            # 读取训练集数据
            data = pd.read_excel(file_path)
            print(f"Processing {file_path} with {len(data)} records")

            # 生成模型保存的文件名
            model_name = f"all_train_word2vec.model"
            model_path = os.path.join(model_save_folder, model_name)

            # 如果模型文件不存在，则进行训练
            if not os.path.exists(model_path):
                # 预处理文本数据
                # data['word_list'] = data['summary_4_gemma'].astype(str).apply(preprocess_text)
                # data['word_list'] = data['summary_4_2_SelfSummary'].astype(str).apply(preprocess_text)
                data['word_list'] = data[title].astype(str).apply(preprocess_text) + data[
                    description].astype(str).apply(preprocess_text)

                # 训练 Word2Vec 模型
                model = Word2Vec(data['word_list'], vector_size=200, window=5, min_count=5,
                                 workers=multiprocessing.cpu_count(), sg=1, seed=2024)

                # 保存模型
                model.save(model_path)
                print(f"Model saved at {model_path}")
