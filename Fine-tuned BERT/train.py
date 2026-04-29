import pandas as pd
import torch
from torch.optim import AdamW
from model import bert_model
from preprocess import create_data_loader
from sklearn.metrics import roc_auc_score, confusion_matrix
import random
import numpy as np
from tqdm import tqdm


# 设置随机种子
def set_seed(seed_value=42):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)


set_seed()


def metric(matrix):
    TP = matrix[0][0]
    FP = matrix[1][0]
    TN = matrix[1][1]
    FN = matrix[0][1]

    acc = (TP + TN) / (TP + TN + FP + FN)

    recall_pos = TP / (TP + FN)

    precision_pos = TP / (TP + FP)

    f1_pos = 2 * (precision_pos * recall_pos) / (precision_pos + recall_pos)

    # print("准确率:{:.3f}".format(acc))
    # print("召回率+:{:.3f}".format(recall_pos))
    # print("精确率+:{:.3f}".format(precision_pos))
    # print("f1+:{:.3f}".format(f1_pos))

    recall_neg = TN / (TN + FP)

    precision_neg = TN / (TN + FN)

    f1_neg = 2 * (precision_neg * recall_neg) / (precision_neg + recall_neg)

    # print("召回率-:{:.3f}".format(recall_neg))
    # print("精确率-:{:.3f}".format(precision_pos))
    # print("f1-:{:.3f}".format(f1_neg))

    # 横向打印表格
    print("| 指标          | 正类(+)   | 负类(-)   |")
    print("|---------------|-----------|-----------|")
    print(f"| 准确率(Accuracy) | {acc:.3f}     | -         |")
    print(f"| 召回率(Recall)   | {recall_pos:.3f} | {recall_neg:.3f} |")
    print(f"| 精确率(Precision)| {precision_pos:.3f} | {precision_neg:.3f} |")
    print(f"| F1分数(F1)      | {f1_pos:.3f}    | {f1_neg:.3f}    |")


def train(epochs, train_df, test_df, learning_rate):
    # 设置优化器和学习率调度器
    optimizer = AdamW(bert_model.parameters(), lr=learning_rate)
    train_dataloader = create_data_loader(train_df, batch_size=32, shuffle=True)
    test_dataloader = create_data_loader(test_df, batch_size=32, shuffle=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 用来记录最大的auc，从而保存auc最大的模型
    max_auc = 0.0
    # 模型放入显卡
    bert_model.to(device)
    for epoch in range(epochs):
        print('Epoch {}/{}'.format(epoch + 1, epochs))
        print('-' * 10)
        bert_model.train()
        total_train_loss = 0
        for batch in tqdm(train_dataloader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            # 梯度归0
            optimizer.zero_grad()
            outputs = bert_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss
            total_train_loss += loss.item()
            # 反向传播
            loss.backward()
            # 更新参数
            optimizer.step()

        avg_train_loss = total_train_loss / len(train_dataloader)
        print(f'Training loss: {avg_train_loss:.4f}')
        # 切换模型为评估
        bert_model.eval()

        all_logits = []
        all_labels = []
        pred_labels = []
        total_eval_loss = 0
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

        # 合并批次
        all_logits = np.concatenate(all_logits, axis=0)  # shape: (num_samples, num_classes)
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
        if auc > max_auc:
            max_auc = auc
            print("current max auc = ", max_auc, "save best model!")
            torch.save(bert_model.state_dict(), './bert_model.pth')


if __name__ == '__main__':
    epoch = 10
    train_file_name = r"Data/train/all_train.xlsx"
    test_file_name = r"Data/train/all_test.xlsx"
    train_df = pd.read_excel(train_file_name)
    test_df = pd.read_excel(test_file_name)
    train(epoch, train_df, test_df, learning_rate=5e-5)
