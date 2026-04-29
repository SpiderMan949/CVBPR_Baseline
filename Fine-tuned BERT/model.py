from transformers import BertForSequenceClassification, BertTokenizer

model_name = 'bert-base-uncased'
tokenizer = BertTokenizer.from_pretrained(model_name)

bert_model = BertForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,  # 二分类任务（有效/无效）
    output_attentions=False,
    output_hidden_states=False
)
