import warnings, os, re
import joblib

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score
)

from imblearn.combine import SMOTEENN

# ================= 配置路径 =================
DATA_DIR = "Data"
ALL_TRAIN_PATH = os.path.join(DATA_DIR, "all_train.xlsx")
ALL_TEST_PATH = os.path.join(DATA_DIR, "all_test.xlsx")
TEST_FOLDER = os.path.join(DATA_DIR, "test")

OUTPUT_DIR = "results"
MODEL_DIR = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ================= 超参数 =================
RANDOM_STATE = 42
SVD_COMPONENTS = 3000
MIN_DF = 2

np.random.seed(RANDOM_STATE)

print("=" * 60)
print("Step 1 / 6 — Downloading NLTK resources ...")
for pkg in ["punkt", "punkt_tab", "stopwords"]:
    nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
stemmer = PorterStemmer()


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\[.*?\]", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in STOP_WORDS and len(w) > 1]
    tokens = [stemmer.stem(w) for w in tokens]
    return " ".join(tokens)


def load_and_preprocess(filepath, is_train=False):
    """通用数据读取与文本清洗函数"""
    df = pd.read_excel(filepath)
    if "label" in df.columns:
        df = df.rename(columns={"label": "Status"})

    df["text"] = df.get("title", "").fillna("") + " " + df.get("description", "").fillna("")
    df["clean_text"] = df["text"].apply(clean_text)

    if is_train:
        before = len(df)
        df = df.drop_duplicates(subset="clean_text").reset_index(drop=True)
        print(f"  [Train] After dedup: {len(df)} rows (removed {before - len(df)})")

    return df


print("Step 2 / 6 — Loading overall Train & Test data ...")
train_df = load_and_preprocess(ALL_TRAIN_PATH, is_train=True)
test_df = load_and_preprocess(ALL_TEST_PATH, is_train=False)

X_train_raw = train_df["clean_text"].values
y_train_raw = train_df["Status"].values

X_test_raw = test_df["clean_text"].values
y_test = test_df["Status"].values

print("Step 3 / 6 — Feature Engineering (TF-IDF -> SMOTEENN -> TruncatedSVD) ...")

# 1. TF-IDF
tfidf = TfidfVectorizer(min_df=MIN_DF)
X_train_tfidf = tfidf.fit_transform(X_train_raw).toarray()
X_test_tfidf = tfidf.transform(X_test_raw).toarray()  # 注意：测试集只能 transform
print(f"  TF-IDF train shape: {X_train_tfidf.shape}")

# 2. SMOTEENN (仅在训练集上进行重采样)
smoteenn = SMOTEENN(random_state=RANDOM_STATE)
X_train_bal, y_train_bal = smoteenn.fit_resample(X_train_tfidf, y_train_raw)
print(f"  After SMOTEENN: {len(y_train_bal)} samples  "
      f"| Invalid(0)={(y_train_bal == 0).sum()}  Valid(1)={(y_train_bal == 1).sum()}")

# 3. TruncatedSVD
n_comp = min(SVD_COMPONENTS, X_train_bal.shape[1] - 1, X_train_bal.shape[0] - 1)
svd = TruncatedSVD(n_components=n_comp, random_state=RANDOM_STATE)
X_train_svd = svd.fit_transform(X_train_bal)
X_test_svd = svd.transform(X_test_tfidf)  # 注意：测试集只能 transform
print(f"  After SVD: train feature shape = {X_train_svd.shape}")

print("\nStep 4 / 6 — Training classifiers & Finding the best model ...")


def evaluate_metrics(clf, X_te, y_te, name: str) -> dict:
    """Evaluate fitted model and return metrics."""
    y_pred = clf.predict(X_te)

    if hasattr(clf, "predict_proba"):
        y_score = clf.predict_proba(X_te)[:, 1]
    elif hasattr(clf, "decision_function"):
        y_score = clf.decision_function(X_te)
    else:
        y_score = y_pred.astype(float)

    # 处理某些项目可能只有单类别导致的 ROC_AUC 报错
    try:
        auc_val = round(roc_auc_score(y_te, y_score), 4)
    except ValueError:
        auc_val = np.nan

    return {
        "Name": name,
        "AUC": auc_val,
        "Accuracy": round(accuracy_score(y_te, y_pred), 4),
        "Precision_1": round(precision_score(y_te, y_pred, pos_label=1, zero_division=0), 4),
        "Recall_1": round(recall_score(y_te, y_pred, pos_label=1, zero_division=0), 4),
        "F1_1": round(f1_score(y_te, y_pred, pos_label=1, zero_division=0), 4),
        "Precision_0": round(precision_score(y_te, y_pred, pos_label=0, zero_division=0), 4),
        "Recall_0": round(recall_score(y_te, y_pred, pos_label=0, zero_division=0), 4),
        "F1_0": round(f1_score(y_te, y_pred, pos_label=0, zero_division=0), 4),
    }


voting = VotingClassifier(
    estimators=[
        ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
    ],
    voting="soft",
)

classifiers = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "RandomForestClassifier": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "KNeighborsClassifier": KNeighborsClassifier(n_neighbors=5),
    "Ensemble method-voting": voting,
}

overall_results = []
best_auc = -1
best_model = None
best_model_name = ""

for name, clf in classifiers.items():
    # 训练模型
    clf.fit(X_train_svd, y_train_bal)

    # 评估总体测试集
    row = evaluate_metrics(clf, X_test_svd, y_test, name)
    overall_results.append(row)

    print(f"  [{name}] AUC: {row['AUC']} | Accuracy: {row['Accuracy']}")

    # 挑选最优模型 (以 AUC 为标准，如果全是 nan 则回退到 Accuracy)
    score_to_compare = row['AUC'] if not pd.isna(row['AUC']) else row['Accuracy']
    if score_to_compare > best_auc:
        best_auc = score_to_compare
        best_model = clf
        best_model_name = name

print(f"\n  => Best Model is [{best_model_name}] with score: {best_auc}")

print("\nStep 5 / 6 — Saving best model ...")
model_path = os.path.join(MODEL_DIR, "best_model.joblib")
joblib.dump(best_model, model_path)
print(f"  Model saved to {model_path}")

print("\nStep 6 / 6 — Evaluating individual test projects ...")
project_results = []

if os.path.exists(TEST_FOLDER):
    test_files = [f for f in os.listdir(TEST_FOLDER) if f.endswith(".xlsx")]
    for file in test_files:
        filepath = os.path.join(TEST_FOLDER, file)

        # 1. 加载单独项目
        proj_df = load_and_preprocess(filepath, is_train=False)
        if len(proj_df) == 0:
            continue

        X_proj_raw = proj_df["clean_text"].values
        y_proj = proj_df["Status"].values

        # 2. 复用拟合好的 tfidf 和 svd 进行转换
        X_proj_tfidf = tfidf.transform(X_proj_raw).toarray()
        X_proj_svd = svd.transform(X_proj_tfidf)

        # 3. 使用最优模型进行预测和评估
        row = evaluate_metrics(best_model, X_proj_svd, y_proj, file)
        project_results.append(row)
        print(f"  [{file}] Evaluated.")
else:
    print(f"  Test folder '{TEST_FOLDER}' not found. Skipping individual evaluations.")

# ================= 保存结果 =================
cols_order = [
    "Name", "AUC", "Accuracy",
    "Precision_1", "Recall_1", "F1_1",
    "Precision_0", "Recall_0", "F1_0"
]

overall_df = pd.DataFrame(overall_results)[cols_order].set_index("Name")
project_df = pd.DataFrame(project_results)[cols_order].set_index("Name") if project_results else pd.DataFrame()

out_overall_path = os.path.join(OUTPUT_DIR, "overall_performance.csv")
out_project_path = os.path.join(OUTPUT_DIR, "project_performance.csv")

overall_df.to_csv(out_overall_path)
if not project_df.empty:
    project_df.to_csv(out_project_path)

print("\n" + "=" * 60)
print("OVERALL PERFORMANCE SUMMARY:")
print(overall_df.to_string())
print("\nResults saved to:")
print(f"  - Overall metrics: {out_overall_path}")
print(f"  - Project metrics: {out_project_path}")
print("=" * 60)