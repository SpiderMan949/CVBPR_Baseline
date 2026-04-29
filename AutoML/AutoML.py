import warnings, os, time, glob
import joblib
import pandas as pd
import numpy as np
import gensim.parsing.preprocessing as gpp

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")

# ========================== 配置 ==========================
DATA_PATH = "Data"
OUTPUT_DIR = "results"
MODEL_DIR = "models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42
CV_FOLDS = 10
np.random.seed(RANDOM_STATE)

print("=" * 85)
print("开始执行新训练流程：all_train → all_test → 按项目测试\n")

# ====================== 1. 加载数据 ======================
print("Step 1/5 — 加载数据 ...")

train_path = os.path.join(DATA_PATH, "all_train.xlsx")
test_path = os.path.join(DATA_PATH, "all_test.xlsx")

train_raw = pd.read_excel(train_path)
test_raw = pd.read_excel(test_path)

print(f"  all_train.xlsx 加载完成: {len(train_raw)} 行")
print(f"  all_test.xlsx  加载完成: {len(test_raw)} 行")


# ====================== 2. 数据预处理 ======================
def prepare_df(df):
    df = df.copy()
    df["labels"] = df["label"].astype(int)
    df["Summary"] = df["title"].fillna("") + " " + df["description"].fillna("")
    return df[["labels", "Summary"]]


traindf = prepare_df(train_raw)
testdf = prepare_df(test_raw)


def preprocess(text: str) -> str:
    text = str(text).lower()
    text = gpp.strip_punctuation(text)
    text = gpp.strip_multiple_whitespaces(text)
    text = gpp.remove_stopwords(text)
    text = gpp.stem_text(text)
    return text


print("\nStep 2/5 — 文本预处理 ...")
start = time.time()
traindf["Summary"] = traindf["Summary"].apply(preprocess)
testdf["Summary"] = testdf["Summary"].apply(preprocess)
print(f"  预处理完成，用时 {time.time() - start:.1f} 秒")

# ====================== 3. TF-IDF ======================
print("\nStep 3/5 — TF-IDF 向量化 ...")
tfidf = TfidfVectorizer()

X_train = tfidf.fit_transform(traindf["Summary"])
y_train = traindf["labels"].values

X_test_all = tfidf.transform(testdf["Summary"])
y_test_all = testdf["labels"].values

print(f"  训练集 TF-IDF 形状: {X_train.shape}")
print(f"  总体测试集 TF-IDF 形状: {X_test_all.shape}")

# ====================== 4. 定义模型并训练 ======================
print("\nStep 4/5 — 模型训练与评估（使用 all_test 作为 held-out）...")

voting = VotingClassifier(
    estimators=[
        ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("sgd", CalibratedClassifierCV(SGDClassifier(loss="hinge", random_state=RANDOM_STATE))),
        ("rf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
    ],
    voting="soft"
)

classifiers = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "SGDClassifier": CalibratedClassifierCV(SGDClassifier(loss="hinge", random_state=RANDOM_STATE)),
    "RandomForestClassifier": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "SVC": CalibratedClassifierCV(SVC(kernel="rbf", random_state=RANDOM_STATE, probability=True)),
    "MultinomialNB": MultinomialNB(),
    "VotingEnsemble": voting,
}


def get_score(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    elif hasattr(clf, "decision_function"):
        return clf.decision_function(X)
    return clf.predict(X).astype(float)


def compute_metrics(y_true, y_pred, y_score, name):
    return {
        "Classifier": name,
        "AUC": round(roc_auc_score(y_true, y_score), 4),
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision_1": round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "Recall_1": round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "F1_1": round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "Precision_0": round(precision_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        "Recall_0": round(recall_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        "F1_0": round(f1_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
    }


cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
results = []
best_model = None
best_name = ""
best_auc = -1

for name, clf in classifiers.items():
    print(f"  训练 → {name}")

    # 交叉验证
    cv_res = cross_validate(clf, X_train, y_train, cv=cv,
                            scoring=['roc_auc', 'accuracy'],
                            n_jobs=-1)

    mean_auc = cv_res['test_roc_auc'].mean()

    # 在全训练集上训练
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test_all)
    y_score = get_score(clf, X_test_all)

    metrics = compute_metrics(y_test_all, y_pred, y_score, name)
    results.append(metrics)

    print(f"    CV AUC: {mean_auc:.4f} | Held-out AUC: {metrics['AUC']:.4f} | Acc: {metrics['Accuracy']:.4f}")

    # 记录最佳模型（以 all_test 的 AUC 为准）
    if metrics['AUC'] > best_auc:
        best_auc = metrics['AUC']
        best_model = clf
        best_name = name

print(f"\n✅ 最优模型为: {best_name} (AUC = {best_auc:.4f})")

# 保存最优模型和 TF-IDF
model_path = os.path.join(MODEL_DIR, f"best_model_{best_name}.pkl")
joblib.dump(best_model, model_path)
joblib.dump(tfidf, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
print(f"  最优模型已保存: {model_path}")

# ====================== 5. 对 test/ 文件夹下每个项目单独测试 ======================
print("\nStep 5/5 — 对 test 文件夹下每个项目进行单独评估 ...")

test_folder = os.path.join(DATA_PATH, "test")
test_files = glob.glob(os.path.join(test_folder, "*.xlsx"))

project_results = []

for file_path in sorted(test_files):
    filename = os.path.basename(file_path)
    print(f"  测试项目: {filename}")

    df_proj = pd.read_excel(file_path)
    df_proj = prepare_df(df_proj)
    df_proj["Summary"] = df_proj["Summary"].apply(preprocess)

    X_proj = tfidf.transform(df_proj["Summary"])
    y_proj = df_proj["labels"].values

    y_pred = best_model.predict(X_proj)
    y_score = get_score(best_model, X_proj)

    metrics = compute_metrics(y_proj, y_pred, y_score, best_name)
    metrics["Project"] = filename.replace("test_", "").replace(".xlsx", "")
    project_results.append(metrics)

    print(f"    项目样本量: {len(df_proj)} | AUC: {metrics['AUC']:.4f} | "
          f"Acc: {metrics['Accuracy']:.4f} | F1(1): {metrics['F1_1']:.4f}")

# ====================== 保存所有结果 ======================
# 1. 总体测试结果
held_df = pd.DataFrame(results).set_index("Classifier")
held_path = os.path.join(OUTPUT_DIR, "overall_all_test_results.csv")
held_df.to_csv(held_path)

# 2. 每个项目的测试结果
project_df = pd.DataFrame(project_results)
project_cols = ["Project", "AUC", "Accuracy", "Precision_1", "Recall_1", "F1_1",
                "Precision_0", "Recall_0", "F1_0"]
project_df = project_df[project_cols].set_index("Project")
project_path = os.path.join(OUTPUT_DIR, "per_project_test_results.csv")
project_df.to_csv(project_path)

print("\n" + "=" * 85)
print("训练与评估完成！")
print(f"最优模型: {best_name} (AUC = {best_auc:.4f})")
print("\n文件保存情况：")
print(f"   总体性能结果 → {held_path}")
print(f"   各项目性能结果 → {project_path}")
print(f"   最优模型文件 → {model_path}")
print(f"   TF-IDF向量化器 → {os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')}")
print("=" * 85)