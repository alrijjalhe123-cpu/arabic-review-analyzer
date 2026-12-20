"""Store-owner view: how often each aspect is praised or criticised across all reviews."""
import json

import pandas as pd

from src.aspects import ASPECTS, aspect_sentiment
from src.baseline import candidates
from src.sentiment import BaselineSentiment
from src.data import ROOT, load_clean, load_splits


def summarize(texts, sentiment_model) -> dict:
    rows = [aspect_sentiment(t, sentiment_model) for t in texts]
    out = {}
    for a in ASPECTS:
        vals = pd.Series([r[a] for r in rows if a in r])
        n = len(vals)
        out[a] = {
            "mentions": n,
            "share_of_reviews": round(n / len(rows), 3),
            "positive": round(float((vals == "p").mean()), 3) if n else 0.0,
            "negative": round(float((vals == "n").mean()), 3) if n else 0.0,
            "mixed": round(float((vals == "m").mean()), 3) if n else 0.0,
        }
    complaints = {a: round(out[a]["mentions"] * out[a]["negative"]) for a in ASPECTS}
    total = sum(complaints.values()) or 1
    return {"reviews": len(rows), "aspects": out,
            "share_of_all_complaints": {a: round(c / total, 3) for a, c in complaints.items()}}


def main() -> dict:
    s = load_splits()
    model = BaselineSentiment(candidates()["tfidf_linearsvc"].fit(s["train"]["clean"], s["train"]["label"]))
    report = summarize(load_clean()["text"], model)
    (ROOT / "results" / "aspect_insights.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"{report['reviews']} reviews")
    print(f"{'aspect':12s} {'mentioned':>9s} {'positive':>9s} {'negative':>9s} {'complaints':>11s}")
    for a in ASPECTS:
        r = report["aspects"][a]
        print(f"{a:12s} {r['share_of_reviews']:9.1%} {r['positive']:9.1%} {r['negative']:9.1%} "
              f"{report['share_of_all_complaints'][a]:11.1%}")
    return report


if __name__ == "__main__":
    main()
