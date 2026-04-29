from sklearn.metrics import confusion_matrix
import pandas as pd


def compute_metrics(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)

    rec_val = tp / (tp + fn + 1e-9)
    rec_inv = tn / (tn + fp + 1e-9)
    pre_val = tp / (tp + fp + 1e-9)
    pre_inv = tn / (tn + fn + 1e-9)

    f1_val = 2 * pre_val * rec_val / (pre_val + rec_val + 1e-9)
    f1_inv = 2 * pre_inv * rec_inv / (pre_inv + rec_inv + 1e-9)
    macro_f1 = (f1_val + f1_inv) / 2

    return dict(
        Acc=round(acc, 3),
        Rec_val=round(rec_val, 3),
        Rec_inv=round(rec_inv, 3),
        Pre_val=round(pre_val, 3),
        Pre_inv=round(pre_inv, 3),
        F1_val=round(f1_val, 3),
        F1_inv=round(f1_inv, 3),
        Macro_F1=round(macro_f1, 3),
    )


def print_metrics(name: str, metrics: dict):
    print(f"\n{'=' * 55}")
    print(f"  {name}")
    print(f"{'=' * 55}")
    row = pd.DataFrame([metrics])
    print(row.to_string(index=False))
    print()


def save_metrics(results: dict, path: str = "outputs/results_summary.csv"):
    rows = [{"Model": k, **v} for k, v in results.items()]
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"[evaluate] Saved results to {path}")
    return df
