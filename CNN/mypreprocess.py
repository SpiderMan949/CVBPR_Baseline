import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# 加载英文停止词列表
stop_words = set(stopwords.words('english'))


# 定义一个函数来去除标点符号和数字，并分词，然后去除停止词
def preprocess_text(text):
    # 去除标点符号和数字（只保留字母和空格）
    text = re.sub(r'[^\w\s]|[\d]', ' ', text)
    # print(text)
    # 分词
    tokens = word_tokenize(text)
    # 转换为小写并去除停止词
    filtered_tokens = [word.lower() for word in tokens if word.lower() not in stop_words]
    return filtered_tokens

