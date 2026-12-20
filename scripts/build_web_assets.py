"""Write the data the browser app needs, generated from the Python sources.

docs/assets/lexicon.json   aspect stems and regex pieces (single source of truth: src/aspects.py)
docs/assets/sample.json    300 test reviews for the dashboard's sample button

Run after changing src/aspects.py:  python -m scripts.build_web_assets
"""
import json

import pandas as pd

from src import aspects
from src.data import ROOT

OUT = ROOT / "docs" / "assets"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lexicon = {
        "aspects": aspects.ASPECTS,
        "stems": aspects.LEXICON,
        "prefix": aspects._PREFIX,
        "clause_split": aspects._CLAUSE_SPLIT.pattern,
        "charging": aspects._CHARGING.pattern,
        "delivery_ambiguous": ["شحن", "شحنه", "الشحنه"],
    }
    (OUT / "lexicon.json").write_text(json.dumps(lexicon, ensure_ascii=False, indent=1), encoding="utf-8")

    test = pd.read_csv(ROOT / "data" / "splits" / "test.csv")
    sample = test["text"].astype(str).str.replace("\n", " ").head(300).tolist()
    (OUT / "sample.json").write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT / "lexicon.json", "and", OUT / "sample.json", f"({len(sample)} reviews)")


if __name__ == "__main__":
    main()
