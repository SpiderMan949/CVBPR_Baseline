import pandas as pd
from sklearn.model_selection import train_test_split
from config import (
    DATA_PATH, SHEET_NAME,
    COL_LABEL, COL_TITLE, COL_DESCRIPTION,
    TEST_SIZE, RANDOM_SEED
)


def load_raw(path: str = DATA_PATH, sheet=SHEET_NAME) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet)
    print(f"[data_loader] Loaded {len(df)} rows, columns: {list(df.columns)}")
    return df


def build_text(row: pd.Series) -> str:
    """将 title + description  拼成模型输入文本"""
    title = str(row.get(COL_TITLE, "")).strip()
    desc = str(row.get(COL_DESCRIPTION, "")).strip()
    parts = []
    if title:
        parts.append(f"Title: {title}")
    if desc:
        parts.append(f"Description: {desc}")
    return "\n".join(parts)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 保证 label 是 int
    df[COL_LABEL] = df[COL_LABEL].astype(int)
    # 合并文本
    df["text"] = df.apply(build_text, axis=1)
    # 去掉 text 为空的行
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    valid_cnt = (df[COL_LABEL] == 1).sum()
    invalid_cnt = (df[COL_LABEL] == 0).sum()
    print(f"[data_loader] valid={valid_cnt}, invalid={invalid_cnt}")
    return df


def split_data(df: pd.DataFrame):
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df[COL_LABEL]
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"[data_loader] train={len(train_df)}, test={len(test_df)}")
    return train_df, test_df


def get_data():
    """一步到位：返回 (train_df, test_df, full_df)"""
    df = preprocess(load_raw())
    train_df, test_df = split_data(df)
    return train_df, test_df, df
