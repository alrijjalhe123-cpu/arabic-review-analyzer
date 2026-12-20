"""Load the souq.com product reviews, clean them and make a fixed split.

The split is saved to data/splits/ so the baseline here and the AraBERT
fine-tuning in Colab are evaluated on exactly the same test reviews.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.normalize import is_mostly_arabic, normalize

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "PROD.csv"
SPLITS = ROOT / "data" / "splits"
LABELS = {-1: "negative", 0: "neutral", 1: "positive"}
SEED = 42


def load_clean(path: Path = RAW) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8")
    df["label"] = df["polarity"].map(LABELS)
    df["clean"] = df["text"].map(normalize)
    before = len(df)
    df = df[df["text"].map(is_mostly_arabic)]          # drop English-only reviews
    df = df[df["clean"].str.len() >= 2]
    df = df.drop_duplicates(subset="clean")
    df.attrs["dropped"] = before - len(df)
    return df[["text", "clean", "label"]].reset_index(drop=True)


def make_splits(df: pd.DataFrame, out: Path = SPLITS) -> dict:
    """70/15/15 stratified split, written once and then reused."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=SEED)
    out.mkdir(parents=True, exist_ok=True)
    splits = {"train": train, "val": val, "test": test}
    for name, part in splits.items():
        part.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    return splits


def load_splits(out: Path = SPLITS) -> dict:
    return {n: pd.read_csv(out / f"{n}.csv", encoding="utf-8") for n in ("train", "val", "test")}


if __name__ == "__main__":
    data = load_clean()
    print(f"{len(data)} reviews kept, {data.attrs['dropped']} dropped")
    for name, part in make_splits(data).items():
        print(name, len(part), part["label"].value_counts().to_dict())
