"""Sentiment models behind one interface: predict_proba(raw_texts) and predict(raw_texts).

Each model does its own preprocessing, so callers always pass raw review text.
Class order everywhere: negative, neutral, positive.
"""
import os

import numpy as np

from src.normalize import bert_clean, normalize

LABELS = ["negative", "neutral", "positive"]


class BaselineSentiment:
    """Wraps a fitted scikit-learn pipeline that expects normalize()d text."""

    name = "TF-IDF baseline"

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict(self, texts):
        return list(self.pipeline.predict([normalize(t) for t in texts]))

    def predict_proba(self, texts):
        clean = [normalize(t) for t in texts]
        if hasattr(self.pipeline, "predict_proba"):
            classes = list(self.pipeline.classes_)
            p = self.pipeline.predict_proba(clean)
            return p[:, [classes.index(c) for c in LABELS]]
        pred = self.pipeline.predict(clean)          # e.g. LinearSVC: one-hot
        return np.array([[float(p == c) for c in LABELS] for p in pred])


class ArabertSentiment:
    """The fine-tuned AraBERT model, from the Hugging Face Hub or a local folder."""

    def __init__(self, model_id: str, max_len: int = 128, batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.order = [id2label[i] for i in range(len(id2label))]
        assert sorted(self.order) == sorted(LABELS), self.order
        self.max_len, self.batch_size = max_len, batch_size
        self.name = f"AraBERT ({model_id})"

    def predict_proba(self, texts):
        texts = [bert_clean(t) for t in texts]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tokenizer(texts[i:i + self.batch_size], truncation=True,
                                     max_length=self.max_len, padding=True, return_tensors="pt")
                out.append(self.torch.softmax(self.model(**enc).logits, dim=-1).numpy())
        p = np.concatenate(out) if out else np.zeros((0, len(LABELS)))
        return p[:, [self.order.index(c) for c in LABELS]]

    def predict(self, texts):
        return [LABELS[i] for i in self.predict_proba(texts).argmax(1)] if len(texts) else []


def train_baseline_for_demo():
    """Logistic-regression baseline (has probabilities), trained on the train split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from src.baseline import features
    from src.data import load_splits

    train = load_splits()["train"]
    pipe = Pipeline([("f", features()),
                     ("clf", LogisticRegression(alpha=0.25, class_weight="balanced", max_iter=3000))])
    return BaselineSentiment(pipe.fit(train["clean"], train["label"]))


def load_sentiment(model_id: str | None = None):
    """AraBERT if MODEL_ID (or model_id) is set and loads; otherwise the baseline."""
    model_id = model_id or os.environ.get("MODEL_ID")
    if model_id:
        try:
            return ArabertSentiment(model_id)
        except Exception as err:  # network, missing repo, ...
            print(f"Could not load {model_id} ({err}); using the TF-IDF baseline instead.")
    return train_baseline_for_demo()
