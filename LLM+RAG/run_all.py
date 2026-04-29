import os
import argparse
import pandas as pd

from data_loader import get_data
from evaluate import save_metrics
from config import OUTPUT_DIR, RAG_KNOWLEDGE_BASE_PATH


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rq1", action="store_true", help="只运行 RQ1")
    parser.add_argument("--rq2", action="store_true", help="只运行 RQ2")
    parser.add_argument("--no-llm", action="store_true", help="RQ1 跳过 LLM，只跑 RoBERTa")
    parser.add_argument("--no-roberta", action="store_true", help="RQ1 跳过 RoBERTa")
    parser.add_argument("--sample", type=int, default=0,
                        help="测试集随机采样 N 条（0=全量）")
    return parser.parse_args()


def main():
    args = parse_args()
    run_rq1 = args.rq1 or (not args.rq1 and not args.rq2)
    run_rq2 = args.rq2 or (not args.rq1 and not args.rq2)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs("data", exist_ok=True)

    # ---------- 加载数据 ----------
    print("=" * 60)
    print("Loading data...")
    train_df, test_df, _ = get_data()

    if args.sample > 0:
        test_df = test_df.sample(min(args.sample, len(test_df)), random_state=42)
        print(f"[run_all] Sampled {len(test_df)} test rows for quick validation")

    all_results = {}

    if run_rq1:
        print("\n" + "=" * 60)
        print("RQ1: LLM Zero-shot + RoBERTa Fine-tune")
        print("=" * 60)

        if not args.no_llm:
            from llm import run_gpt, run_deepseek
            all_results["GPT_zeroshot"] = run_gpt(test_df)
            all_results["DeepSeek_zeroshot"] = run_deepseek(test_df)

        if not args.no_roberta:
            from roberta import train_roberta, evaluate_roberta
            from config import ROBERTA_OUTPUT_DIR

            if os.path.isdir(ROBERTA_OUTPUT_DIR):
                print(f"[RoBERTa] Found saved model at {ROBERTA_OUTPUT_DIR}, skipping training.")
                model, tokenizer = None, None
            else:
                model, tokenizer = train_roberta(train_df)

            all_results["RoBERTa_finetuned"] = evaluate_roberta(
                test_df, model, tokenizer
            )

    if run_rq2:
        print("\n" + "=" * 60)
        print("RQ2: Taxonomy RAG")
        print("=" * 60)

        from rag import TaxonomyKnowledgeBase, run_all_rq2_settings, export_kb_template

        if not os.path.exists(RAG_KNOWLEDGE_BASE_PATH):
            print(f"\n 知识库文件不存在: {RAG_KNOWLEDGE_BASE_PATH}")
            print("      正在导出知识库模板...")
            export_kb_template(train_df)
            print("\n️  请先填写 data/kb_template.json 中的")
            print("   taxonomy_type 和 description 字段，")
            print("   然后将路径配置到 config.py 的 RAG_KNOWLEDGE_BASE_PATH，")
            print("   再重新运行: python run_all.py --rq2")
        else:
            kb = TaxonomyKnowledgeBase()
            rq2_results = run_all_rq2_settings(test_df, kb)
            all_results.update(rq2_results)

    if all_results:
        out_path = os.path.join(OUTPUT_DIR, "results_summary.csv")
        df = save_metrics(all_results, out_path)
        print("\n" + "=" * 60)
        print("FINAL RESULTS SUMMARY")
        print("=" * 60)
        print(df.to_string(index=False))
        print(f"\nSaved to: {out_path}")
    else:
        print("[run_all] No results to save.")


if __name__ == "__main__":
    main()
