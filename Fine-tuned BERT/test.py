import os
import warnings
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, confusion_matrix
from tqdm import tqdm
import pandas as pd
from preprocess import create_data_loader

from model import bert_model
from train import metric
warnings.filterwarnings("ignore")
checkpoint = torch.load("bert_model.pth")

bert_model.load_state_dict(checkpoint)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
bert_model.to(device)


def test(test_df):
    test_dataloader = create_data_loader(test_df, batch_size=32, shuffle=False)
    all_logits = []
    all_labels = []
    pred_labels = []
    total_eval_loss = 0
    bert_model.eval()
    for batch in tqdm(test_dataloader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        with torch.no_grad():
            outputs = bert_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

        loss = outputs.loss
        total_eval_loss += loss.item()
        logits = outputs.logits.detach().cpu().numpy()
        preds = np.argmax(logits, axis=1)

        all_logits.append(logits)
        all_labels.append(labels.cpu().numpy())
        pred_labels.extend(preds.tolist())

    all_logits = np.concatenate(all_logits, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # 将logits转换为概率
    probs = torch.nn.functional.softmax(torch.tensor(all_logits), dim=1)[:, 1].numpy()
    # 计算 AUC
    auc = roc_auc_score(all_labels, probs)
    print("AUC:{:.3f}".format(auc))
    flat_preds = np.array(pred_labels).flatten()
    flat_labels = all_labels.flatten()
    cm = confusion_matrix(flat_labels, flat_preds)
    conf_matrix = np.array([[cm[1, 1], cm[1, 0]], [cm[0, 1], cm[0, 0]]])
    metric(conf_matrix)


if __name__ == '__main__':
    for i in os.listdir("data/test"):
        path = os.path.join("data/test", i)
        print("当前测试的文件名称:",i)
        df = pd.read_excel(path)
        test(df)
