import collections
import os

import numpy as np
import pandas as pd
import pytest

from src.sentiment import LABELS, ArabertSentiment, BaselineSentiment


class FakePipeline:
    classes_ = np.array(["positive", "negative", "neutral"])   # deliberately not in LABELS order

    def predict(self, texts):
        return np.array(["positive"] * len(texts))

    def predict_proba(self, texts):
        return np.array([[0.7, 0.2, 0.1]] * len(texts))


def test_baseline_wrapper_reorders_probabilities():
    p = BaselineSentiment(FakePipeline()).predict_proba(["رائع"])[0]
    assert dict(zip(LABELS, p)) == {"negative": 0.2, "neutral": 0.1, "positive": 0.7}


@pytest.fixture(scope="module")
def tiny_bert(tmp_path_factory):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    d = tmp_path_factory.mktemp("tiny")
    train = pd.read_csv("data/splits/train.csv")
    words = collections.Counter(w for t in train["text"] for w in str(t).split())
    (d / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
                                           + [w for w, c in words.items() if c >= 5]))
    BertTokenizerFast(str(d / "vocab.txt")).save_pretrained(d)
    # Label ids in a different order than LABELS, to test the reordering.
    id2label = {0: "positive", 1: "negative", 2: "neutral"}
    BertForSequenceClassification(BertConfig(
        vocab_size=len(words) + 5, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, num_labels=3, id2label=id2label,
        label2id={v: k for k, v in id2label.items()})).save_pretrained(d)
    return str(d)


def test_arabert_wrapper_shapes_and_order(tiny_bert):
    m = ArabertSentiment(tiny_bert, batch_size=2)
    p = m.predict_proba(["المنتج رائع", "سيئ", "عادي"])
    assert p.shape == (3, 3) and np.allclose(p.sum(1), 1)
    assert set(m.predict(["المنتج رائع"])) <= set(LABELS)
    assert m.predict([]) == []
    assert m.order == ["positive", "negative", "neutral"]


class NoProgress:
    def tqdm(self, items, **_):
        return items


@pytest.fixture(scope="module")
def app_module():
    os.environ.pop("MODEL_ID", None)
    import app
    return app


def test_app_single_review(app_module):
    overall, html = app_module.analyze_one("الخامة ممتازة بس السعر غالي شوي")
    assert set(overall) == set(LABELS) and abs(sum(overall.values()) - 1) < 1e-6
    assert "price" in html and "quality" in html and "<table" in html
    assert app_module.analyze_one("   ")[0] == {}


def test_app_dashboard_from_pasted_text(app_module):
    pasted = "الخامة ممتازة بس السعر غالي\nالتوصيل تأخر كثير\nروعة"
    tiles, chart, table, complaints = app_module.analyze_many(None, pasted, progress=NoProgress())
    assert "Reviews analyzed" in tiles and ">3<" in tiles
    assert list(table["Aspect"]) == ["price", "delivery", "quality", "service", "description"]
    assert table.loc[table["Aspect"] == "delivery", "Mentions"].item() == 1
    assert list(complaints.columns) == ["Review", "Complaint about"]


def test_app_reads_csv_upload(app_module, tmp_path):
    f = tmp_path / "reviews.csv"
    pd.DataFrame({"id": [1, 2], "review": ["سعره حلو", "وصل متأخر"]}).to_csv(f, index=False)
    assert app_module._read_reviews(str(f), "") == ["سعره حلو", "وصل متأخر"]
