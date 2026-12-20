"""Classical baselines for 3-class Arabic review sentiment.

The fine-tuned AraBERT model has to beat these numbers on the same test set.
Model selection uses the validation split only; the test split is scored once.
"""
import json

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.data import ROOT, load_splits

ORDER = ["negative", "neutral", "positive"]


def features() -> FeatureUnion:
    # Char n-grams cope with dialect spelling, prefixes (ال، و، ب) and typos.
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])


def candidates() -> dict:
    return {
        "majority_class": Pipeline([("f", features()), ("clf", DummyClassifier(strategy="most_frequent"))]),
        "tfidf_logreg": Pipeline([("f", features()), ("clf", LogisticRegression(
            alpha=0.25, class_weight="balanced", max_iter=3000))]),
        "tfidf_linearsvc": Pipeline([("f", features()), ("clf", LinearSVC(
            C=0.5, class_weight="balanced"))]),
    }


def main() -> dict:
    s = load_splits()
    results = {}
    for name, model in candidates().items():
        model.fit(s["train"]["clean"], s["train"]["label"])
        pred = model.predict(s["val"]["clean"])
        results[name] = {"val_macro_f1": round(f1_score(s["val"]["label"], pred, average="macro"), 4)}
        print(f"{name:18s} val macro-F1 = {results[name]['val_macro_f1']:.4f}")

    best_name = max((n for n in results if n != "majority_class"), key=lambda n: results[n]["val_macro_f1"])
    best = candidates()[best_name]
    best.fit(s["train"]["clean"], s["train"]["label"])
    pred = best.predict(s["test"]["clean"])
    y = s["test"]["label"]

    report = {
        "best_model": best_name,
        "validation": results,
        "test": {
            "macro_f1": round(f1_score(y, pred, average="macro"), 4),
            "per_class": classification_report(y, pred, labels=ORDER, output_dict=True, zero_division=0),
            "confusion_matrix": {"labels": ORDER, "matrix": confusion_matrix(y, pred, labels=ORDER).tolist()},
        },
    }
    print(f"\nBest: {best_name} | TEST macro-F1 = {report['test']['macro_f1']:.4f}")
    print(classification_report(y, pred, labels=ORDER, zero_division=0, digits=3))
    print("confusion (rows=true, cols=pred)", ORDER)
    for lab, row in zip(ORDER, report["test"]["confusion_matrix"]["matrix"]):
        print(f"  {lab:9s}", row)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "baseline.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(best, ROOT / "models" / "baseline.joblib")
    return report


if __name__ == "__main__":
    main()
