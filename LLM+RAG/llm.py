import time
import openai
from openai import OpenAI
from tqdm import tqdm
from evaluate import compute_metrics, print_metrics
from config import (
    OPENAI_API_KEY, OPENAI_MODEL,
    DEEPSEEK_API_KEY, DEEPSEEK_MODEL, DEEPSEEK_BASE_URL
)

PROMPT_TEMPLATE = """\
You are an expert bug bounty reviewer.
Given the following bug report, classify it strictly as:
1 = valid (valid vulnerability report), 0 = invalid (Informative, Not Applicable, Spam).

Report to evaluate:
{report_text}

Output only:
1 = VALID, 0 = INVALID"""


def _parse_response(text: str) -> int:
    """从模型输出中解析 0 或 1"""
    text = text.strip()
    if text.startswith("1"):
        return 1
    if text.startswith("0"):
        return 0
    if "VALID" in text.upper() and "INVALID" not in text.upper():
        return 1
    return 0


def _call_openai(client: OpenAI, model: str, report_text: str,
                 max_retries: int = 3) -> int:
    prompt = PROMPT_TEMPLATE.format(report_text=report_text)
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0,
            )
            return _parse_response(resp.choices[0].message.content)
        except Exception as e:
            print(f"  [retry {attempt + 1}] {e}")
            time.sleep(2 ** attempt)
    return 1  # 失败时默认 valid（保守策略）


def run_gpt(test_df, col_text="text", col_label="label") -> dict:
    """运行 GPT zero-shot，返回指标字典"""
    client = OpenAI(api_key=OPENAI_API_KEY)
    preds, labels = [], []
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="GPT"):
        pred = _call_openai(client, OPENAI_MODEL, row[col_text])
        preds.append(pred)
        labels.append(int(row[col_label]))
        time.sleep(0.3)  # 避免触发速率限制

    metrics = compute_metrics(labels, preds)
    print_metrics(f"GPT ({OPENAI_MODEL}) — Zero-shot", metrics)
    return metrics


def run_deepseek(test_df, col_text="text", col_label="label") -> dict:
    """运行 DeepSeek zero-shot，返回指标字典"""
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    preds, labels = [], []
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="DeepSeek"):
        pred = _call_openai(client, DEEPSEEK_MODEL, row[col_text])
        preds.append(pred)
        labels.append(int(row[col_label]))
        time.sleep(0.3)

    metrics = compute_metrics(labels, preds)
    print_metrics(f"DeepSeek ({DEEPSEEK_MODEL}) — Zero-shot", metrics)
    return metrics


if __name__ == "__main__":
    from data_loader import get_data

    _, test_df, _ = get_data()

    # 若数据量很大，可先采样快速验证
    # test_df = test_df.sample(100, random_state=42)

    run_gpt(test_df)
    run_deepseek(test_df)
