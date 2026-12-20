"""Evaluate aspect detection and aspect sentiment on the hand-labeled gold set.

Detection methods:
  lexicon      keyword rules (src/aspects.py), written without training data
  weak_ml      TF-IDF + logistic regression per aspect, trained on the TRAIN split
               with lexicon output as (noisy) labels: can it learn beyond the keywords?
  union        an aspect is found if either method finds it

Sentiment per aspect (only gold aspects marked p or n, and found by the lexicon):
  whole_review every aspect gets the sentiment of the whole review
  clause_level each aspect gets the sentiment of the clause(s) that mention it
"""
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.aspects import ASPECTS, aspect_sentiment, detect
from src.baseline import candidates
from src.sentiment import BaselineSentiment
from src.data import ROOT, load_splits
from src.normalize import normalize

GOLD = ROOT / "data" / "gold" / "aspects_gold.csv"


def load_gold() -> pd.DataFrame:
    return pd.read_csv(GOLD, keep_default_na=False)


def prf(gold: np.ndarray, pred: np.ndarray) -> dict:
    tp = int((gold & pred).sum())
    p = tp / pred.sum() if pred.sum() else 0.0
    r = tp / gold.sum() if gold.sum() else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "support": int(gold.sum())}


def weak_ml_models(train_texts: pd.Series) -> dict:
    weak = pd.DataFrame([{a: a in detect(t) for a in ASPECTS} for t in train_texts])
    clean = train_texts.map(normalize)
    models = {}
    for a in ASPECTS:
        m = Pipeline([
            ("f", FeatureUnion([
                ("w", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
            ])),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=3000)),
        ])
        models[a] = m.fit(clean, weak[a])
    return models


def main() -> dict:
    s, gold = load_splits(), load_gold()
    gold_has = {a: (gold[a] != "").to_numpy() for a in ASPECTS}

    lex = {a: gold["text"].map(lambda t, a=a: a in detect(t)).to_numpy() for a in ASPECTS}
    ml_models = weak_ml_models(s["train"]["text"])
    gold_clean = gold["text"].map(normalize)
    ml = {a: ml_models[a].predict(gold_clean).astype(bool) for a in ASPECTS}
    union = {a: lex[a] | ml[a] for a in ASPECTS}

    detection = {}
    for name, pred in [("lexicon", lex), ("weak_ml", ml), ("union", union)]:
        per = {a: prf(gold_has[a], pred[a]) for a in ASPECTS}
        all_gold = np.concatenate([gold_has[a] for a in ASPECTS])
        all_pred = np.concatenate([pred[a] for a in ASPECTS])
        detection[name] = {"per_aspect": per,
                           "macro_f1": round(float(np.mean([per[a]["f1"] for a in ASPECTS])), 3),
                           "micro": prf(all_gold, all_pred)}

    sentiment_model = BaselineSentiment(candidates()["tfidf_linearsvc"].fit(s["train"]["clean"], s["train"]["label"]))
    whole = sentiment_model.predict(list(gold["text"]))
    rows = []
    for i, text in enumerate(gold["text"]):
        clause = aspect_sentiment(text, sentiment_model)
        for a in ASPECTS:
            if gold.at[i, a] in ("p", "n") and a in clause:
                w = {"positive": "p", "negative": "n"}.get(whole[i], "m")
                rows.append({"aspect": a, "gold": gold.at[i, a], "whole_review": w, "clause_level": clause[a]})
    sent = pd.DataFrame(rows)
    mixed_reviews = gold[[a for a in ASPECTS]].apply(lambda r: {"p", "n"} <= set(r) or "m" in set(r), axis=1)
    sentiment = {
        "pairs_scored": len(sent),
        "whole_review_accuracy": round(float((sent["whole_review"] == sent["gold"]).mean()), 3),
        "clause_level_accuracy": round(float((sent["clause_level"] == sent["gold"]).mean()), 3),
        "negative_aspects": {
            "count": int((sent["gold"] == "n").sum()),
            "whole_review_recall": round(float((sent[sent.gold == "n"]["whole_review"] == "n").mean()), 3),
            "clause_level_recall": round(float((sent[sent.gold == "n"]["clause_level"] == "n").mean()), 3),
        },
        "reviews_with_mixed_aspects": int(mixed_reviews.sum()),
    }

    report = {
        "gold_reviews": len(gold),
        "gold_reviews_with_aspect": int(np.any([gold_has[a] for a in ASPECTS], axis=0).sum()),
        "gold_counts": {a: int(gold_has[a].sum()) for a in ASPECTS},
        "detection": detection,
        "aspect_sentiment": sentiment,
    }
    (ROOT / "results" / "aspects.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"{'aspect':12s} {'lexicon':>8s} {'weak_ml':>8s} {'union':>8s}   (F1)")
    for a in ASPECTS:
        print(f"{a:12s} " + " ".join(f"{detection[m]['per_aspect'][a]['f1']:8.3f}" for m in detection))
    print(f"{'macro':12s} " + " ".join(f"{detection[m]['macro_f1']:8.3f}" for m in detection))
    print(f"{'micro':12s} " + " ".join(f"{detection[m]['micro']['f1']:8.3f}" for m in detection))
    print("\naspect sentiment:", json.dumps(sentiment, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
