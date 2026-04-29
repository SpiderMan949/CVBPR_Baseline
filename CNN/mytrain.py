import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

import mydataset
from mydataset import LazyLoadingDataset
import torch.utils.data
import os
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, \
    f1_score
import torch.nn.functional as F
import warnings
from sklearn.metrics import roc_auc_score
from torch.optim.lr_scheduler import CosineAnnealingLR

from mymodel import TextCNN

warnings.filterwarnings('ignore')
# 数据集所在文件夹
project_name = mydataset.project_name

train_dataset = 'Data/train/all_train.xlsx'
val_dataset = 'Data/test/all_test.xlsx'

title_length = mydataset.title_length

description_length = mydataset.description_length
train_data = LazyLoadingDataset(train_dataset)
val_data = LazyLoadingDataset(val_dataset)
print("数据加载完成")
batch_size = 32
save_log_path = 'log/'
save_model_path = "model/"

# 如果输出文件夹不存在，创建它
if not os.path.exists(save_log_path): os.makedirs(save_log_path)
if not os.path.exists(save_model_path): os.makedirs(save_model_path)


def save_checkpoint(model, epoch, loss, optimizer):
    model_out_path = save_model_path + "best_model.pth"
    state = {"epoch": epoch,
             "model": model,
             'loss': loss,
             'optimizer': optimizer.state_dict()}
    # 创建一个model文件夹用来保存训练好的模型
    if not os.path.exists(save_model_path):
        os.makedirs(save_model_path)
    # save model
    torch.save(state, model_out_path)
    print("Checkpoint saved to {}".format(model_out_path))


# 创建一个log文件夹用以存储训练日志
if not os.path.exists(save_log_path):
    os.makedirs(save_log_path)


def train(model, train_dataset, val_dataset, learning_rate, epochs):
    max_auc = 0
    max_f1 = 0
    max_recall = 0
    no_improvement_count = 0
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    optimizer = Adam(model.parameters(), lr=learning_rate)
    # scheduler = CosineAnnealingLR(optimizer, T_max=50)
    if use_cuda:
        model = model.cuda()
        criterion = criterion.cuda()
        print("Running on GPU:" + torch.cuda.get_device_name())
    for epoch_num in range(epochs):

        total_loss_train = 0
        output_label = []
        true_label = []
        predict_proba = []
        model.train()
        for train_labels, train_summarys, train_evaluates in tqdm(train_dataloader):

            train_labels = train_labels.to(device)
            train_summarys = train_summarys.to(device)
            train_evaluates = train_evaluates.to(device)
            output = model(train_summarys, train_evaluates)
            batch_loss = criterion(output, train_labels.long())
            total_loss_train += batch_loss.item()
            output_proba = F.softmax(output, dim=1)[:, 1].detach().cpu().numpy()
            output = output.argmax(dim=1).cpu().numpy()
            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()
            # scheduler.step()
            for o, l, p in zip(output, train_labels, output_proba):
                output_label.append(o)
                true_label.append(l.cpu().numpy())
                predict_proba.append(p)
        train_loss = total_loss_train / len(output_label)
        train_acc = accuracy_score(true_label, output_label)
        train_precision = precision_score(true_label, output_label)
        train_recall = recall_score(true_label, output_label)
        train_f1 = f1_score(true_label, output_label)
        train_auc = roc_auc_score(true_label, predict_proba)
        print(
            "epoch{}/{},train_loss:{:.3f},train_acc: {:.3f},train_precision:{:.3f},train_recall:{:.3f},train_f1:{:.3f},train_auc:{:.3f}".format(
                epoch_num + 1, epochs, train_loss, train_acc, train_precision, train_recall, train_f1, train_auc))
        # print("train_loss:{:.3f}".format(train_loss))
        report = classification_report(true_label, output_label)
        print(report)
        confusion = confusion_matrix(true_label, output_label)
        print("confusion matrix...")
        print(confusion)

        # 写入训练时的结果到日志中
        with open(save_log_path + "train_" + ".txt", mode="a+", encoding="utf-8") as f:
            f.write(
                "epoch{}/{},train_loss:{:.3f},train_acc: {:.3f},train_precision:{:.3f},train_recall:{:.3f},train_f1:{:.3f},train_auc:{:.3f}\n".format(
                    epoch_num + 1, epochs, train_loss, train_acc, train_precision, train_recall, train_f1, train_auc))
        f.close()
        total_loss_val = 0
        true_label = []
        predict_label = []
        predict_proba = []
        model.eval()
        with torch.no_grad():
            for val_labels, val_summarys, val_evaluates in tqdm(val_dataloader):
                val_labels = val_labels.to(device)
                val_summarys = val_summarys.to(device)
                val_evaluates = val_evaluates.to(device)
                output = model(val_summarys, val_evaluates)
                batch_loss = criterion(output, val_labels.long())
                total_loss_val += batch_loss.item()
                output_proba = F.softmax(output, dim=1)[:, 1].cpu().numpy()
                output = output.argmax(dim=1).cpu().numpy()
                for o, l, p in zip(output, val_labels, output_proba):
                    true_label.append(l.cpu().numpy())
                    predict_label.append(o)
                    predict_proba.append(p)
            val_loss = total_loss_val / len(true_label)
            val_acc = accuracy_score(true_label, predict_label)
            val_precision = precision_score(true_label, predict_label)
            # val_recall = recall_score(true_label, predict_label)
            # val_f1 = f1_score(true_label, predict_label)
            # val_auc = roc_auc_score(true_label, predict_proba)
            val_recall = round(recall_score(true_label, predict_label), 3)
            val_f1 = round(f1_score(true_label, predict_label), 3)
            val_auc = round(roc_auc_score(true_label, predict_proba), 3)
            print(confusion_matrix(true_label, predict_label))
            print(
                "epoch{}/{},val_loss:{:.3f},val_acc: {:.3f},val_precision:{:.3f},val_recall:{:.3f},val_f1:{:.3f},val_auc:{:.3f}".format(
                    epoch_num + 1, epochs, val_loss, val_acc, val_precision, val_recall, val_f1, val_auc))
            with open(save_log_path + "val_" + ".txt", mode="a+", encoding="utf-8") as f:
                f.write(
                    "epoch{}/{},val_loss:{:.3f},val_acc: {:.3f},val_precision:{:.3f},val_recall:{:.3f},val_f1:{:.3f},val_auc:{:.3f}\n".format(
                        epoch_num + 1, epochs, val_loss, val_acc, val_precision, val_recall, val_f1, val_auc))

            f.close()

            if max_auc < val_auc:
                save_checkpoint(model, "max_auc", criterion, optimizer)
                max_auc = val_auc
                max_f1 = val_f1
                max_recall = val_recall
                print("current max val recall = {:.3f},max val f1 = {:.3f},max val auc = {:.3f}".format(max_recall,
                                                                                                        max_f1,
                                                                                                        max_auc))
                no_improvement_count = 0
            elif max_auc == val_auc:
                if max_f1 < val_f1:
                    save_checkpoint(model, "max_auc", criterion, optimizer)
                    max_auc = val_auc
                    max_f1 = val_f1
                    max_recall = val_recall
                    print("current max val recall = {:.3f},max val f1 = {:.3f},max val auc = {:.3f}".format(max_recall,
                                                                                                            max_f1,
                                                                                                            max_auc))
                elif max_f1 == val_f1:
                    if max_recall < val_recall:
                        save_checkpoint(model, "max_auc", criterion, optimizer)
                        max_auc = val_auc
                        max_f1 = val_f1
                        max_recall = val_recall
                        print("current max val recall = {:.3f},max val f1 = {:.3f},max val auc = {:.3f}".format(
                            max_recall, max_f1, max_auc))
            else:
                # Increment the counter if there is no improvement
                no_improvement_count += 1

                # if no_improvement_count == 3:
                #     for param_group in optimizer.param_groups:
                #         param_group['lr'] *= 0.8
                #     print(f"Reducing learning rate to {optimizer.param_groups[0]['lr']:.8f}")

                # Check if the counter has reached 5
                if no_improvement_count >= 5:
                    print("Validation AUC did not improve for 5 consecutive times. Stopping training.")
                    break  # or exit the loop to stop training
    # try:
    #     save_checkpoint(model, str(epoch_num + 1), criterion, optimizer)
    # except:
    #     print("catch error")


import argparse

parser = argparse.ArgumentParser(description='TextCNN text classifier')
# 添加参数                                                              
parser.add_argument('-lr', type=float, default=0.0001, help='学习率')
parser.add_argument('-train_batch_size', type=int, default=128)
parser.add_argument('-val_batch_size', type=int, default=128)
parser.add_argument('-epoch', type=int, default=20)
parser.add_argument('-filter-num', type=int, default=128, help='卷积核的个数')

parser.add_argument('-filter-sizes-summary', type=str, default='2,3,4', help='不同卷积核大小')
parser.add_argument('-filter-sizes-evaluate', type=str, default='2,3,4', help='不同卷积核大小')

parser.add_argument('-embedding-dim', type=int, default=200, help='词向量的维度(单词尺寸)')
parser.add_argument('-dropout', type=float, default=0.5)
parser.add_argument('-label-num', type=int, default=2, help='标签个数')
parser.add_argument('-static', type=bool, default=True, help='是否使用预训练词向量')
parser.add_argument('-fine-tune', type=bool, default=True, help='预训练词向量是否要微调')
parser.add_argument('-cuda', type=bool, default=True)
parser.add_argument('-log-interval', type=int, default=1, help='经过多少iteration记录一次训练状态')
parser.add_argument('-test-interval', type=int, default=100, help='经过多少iteration对验证集进行测试')
parser.add_argument('-early-stopping', type=int, default=1000, help='早停时迭代的次数')
parser.add_argument('-save-best', type=bool, default=True, help='当得到更好的准确度是否要保存')
parser.add_argument('-save-dir', type=str, default='model_dir', help='存储训练模型位置')

args = parser.parse_args()
model = TextCNN(args)
# from mymodel import AdjustTextCNN

EPOCHS = 100
# model = AdjustTextCNN(args)
LR = 1e-5
train(model, train_data, val_data, LR, EPOCHS)
