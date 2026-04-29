import re
from nltk import word_tokenize
from nltk.corpus import stopwords
from transformers import BertTokenizer
import torch
from torch.utils.data import Dataset, DataLoader


# nltk.download('punkt')

class BugReportPreprocessor:
    def __init__(self, model_name='bert-base-uncased', max_length=128):
        # 初始化分词器和停用词
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.stop_words = set(stopwords.words('english'))
        # 添加领域特定停用词
        self.stop_words.update(['re', 'regards', 'please', 'help', 'kindly', 'hi', 'hello'])
        self.max_length = max_length

    def clean_text(self, text):
        """清洗文本：去除不必要数据和标准化空白字符"""
        if not isinstance(text, str):
            return ''
        # 移除HTML标签
        text = re.sub(r'<[^>]+>', '', text)
        # 标准化空白字符
        text = re.sub(r'\s+', ' ', text).strip()
        # 移除特殊字符
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        return text

    def remove_stopwords(self, text):
        """移除停用词"""
        tokens = word_tokenize(text.lower())
        filtered_tokens = [token for token in tokens if token not in self.stop_words]
        return ' '.join(filtered_tokens)

    def encode_text(self, text):
        """使用BERT分词器编码文本"""
        encoded_dict = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoded_dict['input_ids'].flatten(),
            'attention_mask': encoded_dict['attention_mask'].flatten()
        }

    def preprocess_row(self, row):
        """预处理单行数据"""
        # 清洗文本特征
        title = self.clean_text(row['title'])
        description = self.clean_text(row['description'])

        # 移除停用词
        title = self.remove_stopwords(title)
        description = self.remove_stopwords(description)

        # 合并标题和描述
        combined_text = f"{title} [SEP] {description}"

        # 编码文本
        encoded = self.encode_text(combined_text)

        return {
            'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask'],
            'label': torch.tensor(int(row["label"]), dtype=torch.long)
        }

    def preprocess_dataframe(self, df):
        """预处理整个DataFrame"""
        processed_data = []
        for _, row in df.iterrows():
            processed_data.append(self.preprocess_row(row))

        # 创建数据集
        return BugReportDataset(processed_data)


class BugReportDataset(Dataset):
    """自定义数据集类"""

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# 创建dataloader
def create_data_loader(df, batch_size=32, shuffle=True):
    """创建数据加载器"""
    preprocessor = BugReportPreprocessor()
    dataset = preprocessor.preprocess_dataframe(df)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

