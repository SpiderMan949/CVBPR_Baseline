import os
import torch
import torch.nn.functional as F
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
import argparse

# 确保这些文件名与你的本地文件一致
from mydataset import LazyLoadingDataset
from mymodel import TextCNN


parser = argparse.ArgumentParser(description='TextCNN Test Script')
parser.add_argument('-embedding-dim', type=int, default=200)
parser.add_argument('-dropout', type=float, default=0.5)
parser.add_argument('-label-num', type=int, default=2)
parser.add_argument('-filter-num', type=int, default=128)
# 注意：这里需要与训练时的 filter-sizes 一致
parser.add_argument('-filter-sizes-title', type=str, default='1,2,3')
parser.add_argument('-filter-sizes-content', type=str, default='2,3,4')

args, unknown = parser.parse_known_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用设备: {device}")

# 数据存放结构
TEST_DIR = os.path.join("Data", "test")
ALL_TEST_FILE = os.path.join(TEST_DIR, "all_test.xlsx")
CHECKPOINT_PATH = os.path.join("model", "best_model.pth")
OUTPUT_CSV = "all_test_results.csv"

model = TextCNN(args).to(device)

if os.path.exists(CHECKPOINT_PATH):
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    if hasattr(state_dict, 'state_dict'):
        model.load_state_dict(state_dict.state_dict())
    else:
        model.load_state_dict(state_dict)
    print(f"模型加载成功: {CHECKPOINT_PATH}")
else:
    print(f"错误：找不到模型文件 {CHECKPOINT_PATH}")
    exit()

test_files = []
if os.path.exists(ALL_TEST_FILE):
    test_files.append(ALL_TEST_FILE)  #

if os.path.exists(TEST_DIR):
    # 获取该目录下所有 xlsx，排除掉总测试集避免重复
    others = [os.path.join(TEST_DIR, f) for f in os.listdir(TEST_DIR)
              if f.endswith(".xlsx") and f != "all_test.xlsx"]
    test_files.extend(others)
else:
    print(f"错误：测试文件夹 {TEST_DIR} 不存在")
    exit()


def evaluate(test_file):
    print(f"\n>>> 正在测试: {os.path.basename(test_file)}")
    dataset = LazyLoadingDataset(test_file)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32)

    true_labels = []
    pred_labels = []
    pred_probs = []

    model.eval()
    with torch.no_grad():
        for labels, summary, evaluate in tqdm(dataloader, leave=False):
            summary, evaluate = summary.to(device), evaluate.to(device)
            outputs = model(summary, evaluate)

            probs = F.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()

            true_labels.extend(labels.tolist())
            pred_labels.extend(preds.tolist())
            pred_probs.extend(probs.tolist())

    # ===== 计算所有指标 =====
    acc = accuracy_score(true_labels, pred_labels)  # 新增准确率计算

    try:
        auc = roc_auc_score(true_labels, pred_probs)
    except ValueError:
        auc = 0.0

    # 计算 F1, Recall, Precision (正类 1)
    f1_1 = f1_score(true_labels, pred_labels, pos_label=1, zero_division=0)
    r_1 = recall_score(true_labels, pred_labels, pos_label=1, zero_division=0)
    p_1 = precision_score(true_labels, pred_labels, pos_label=1, zero_division=0)

    # 计算 F1 (负类 0)
    f1_0 = f1_score(true_labels, pred_labels, pos_label=0, zero_division=0)

    return {
        "Dataset": os.path.basename(test_file),
        "Accuracy": round(acc, 4),  # 写入结果字典
        "AUC": round(auc, 4),
        "F1_1(Valid)": round(f1_1, 4),
        "Recall_1": round(r_1, 4),
        "Precision_1": round(p_1, 4),
        "F1_0(Invalid)": round(f1_0, 4)
    }


all_results = []
for file in test_files:
    all_results.append(evaluate(file))

# 保存到 CSV
df = pd.DataFrame(all_results)
cols = ["Dataset", "Accuracy", "AUC", "F1_1(Valid)", "Recall_1", "Precision_1", "F1_0(Invalid)"]
df = df[cols]
df.to_csv("all_test_results.csv", index=False)

print("\n评估完成！结果已更新并包含 Accuracy 列。")