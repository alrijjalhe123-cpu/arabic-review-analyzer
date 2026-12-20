"""Label-noise audit: rescore both models on a test set with the checked labels fixed.

results/label_audit.csv holds the test reviews AraBERT contradicted with >= 90%
confidence, each read by a person and marked label_wrong, model_wrong or unclear.
Only label_wrong rows change: their label becomes the corrected_label.

AraBERT's per-review predictions were not exported, but every label_wrong row is
one where AraBERT predicted the corrected label, so its corrected confusion
matrix follows exactly from the saved one.
"""
import json

import numpy as np
import pandas as pd

from src.baseline import ORDER, candidates
from src.data import ROOT, load_splits

AUDIT = ROOT / "results" / "label_audit.csv"
ARABERT = ROOT / "results" / "arabert" / "arabert.json"


def load_audit() -> pd.DataFrame:
    return pd.read_csv(AUDIT, encoding="utf-8-sig")


def corrected_test(test: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    fixes = audit[audit["your_verdict"] == "label_wrong"].set_index("text")["corrected_label"]
    missing = set(fixes.index) - set(test["text"])
    if missing:
        raise ValueError(f"{len(missing)} audited reviews are not in the test split")
    out = test.copy()
    out["label"] = out["text"].map(fixes).fillna(out["label"])
    return out


def macro_f1_from_cm(cm: np.ndarray) -> float:
    tp = np.diag(cm)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(len(tp)), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros(len(tp)), where=cm.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(tp)), where=(precision + recall) > 0)
    return float(f1.mean()), dict(zip(ORDER, f1.round(4).tolist()))


def corrected_cm(cm: np.ndarray, audit: pd.DataFrame) -> np.ndarray:
    cm = cm.copy()
    for row in audit[audit["your_verdict"] == "label_wrong"].itertuples():
        old, new = ORDER.index(row.dataset_label), ORDER.index(row.corrected_label)
        assert row.model_label == row.corrected_label
        cm[old, new] -= 1
        cm[new, new] += 1
    return cm


def per_class_f1(y, pred) -> tuple:
    from sklearn.metrics import confusion_matrix
    return macro_f1_from_cm(confusion_matrix(y, pred, labels=ORDER))


def main() -> dict:
    s, audit = load_splits(), load_audit()
    test_fixed = corrected_test(s["test"], audit)

    baseline = candidates()["tfidf_linearsvc"].fit(s["train"]["clean"], s["train"]["label"])
    pred = baseline.predict(s["test"]["clean"])
    base_orig, base_orig_cls = per_class_f1(s["test"]["label"], pred)
    base_fix, base_fix_cls = per_class_f1(test_fixed["label"], pred)

    ar = json.loads(ARABERT.read_text(encoding="utf-8"))
    cm = np.array(ar["selected_model_test"]["confusion_matrix"]["matrix"])
    ar_orig, ar_orig_cls = macro_f1_from_cm(cm)
    ar_fix, ar_fix_cls = macro_f1_from_cm(corrected_cm(cm, audit))

    verdicts = audit["your_verdict"].value_counts().to_dict()
    wrong = audit[audit["your_verdict"] == "label_wrong"]
    report = {
        "flagged_reviews": len(audit),
        "verdicts": verdicts,
        "test_size": len(s["test"]),
        "confirmed_wrong_labels_share_of_test": round(len(wrong) / len(s["test"]), 4),
        "confirmed_wrong_by_dataset_label": {
            lab: {"wrong": int((wrong["dataset_label"] == lab).sum()),
                  "of": int((s["test"]["label"] == lab).sum())} for lab in ORDER},
        "macro_f1": {
            "baseline": {"original_labels": round(base_orig, 4), "corrected_labels": round(base_fix, 4)},
            "arabert": {"original_labels": round(ar_orig, 4), "corrected_labels": round(ar_fix, 4)},
        },
        "per_class_f1": {
            "baseline": {"original_labels": base_orig_cls, "corrected_labels": base_fix_cls},
            "arabert": {"original_labels": ar_orig_cls, "corrected_labels": ar_fix_cls},
        },
        "note": "Only reviews AraBERT flagged were checked, so the real share of wrong labels is at least this high.",
    }
    (ROOT / "results" / "label_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
