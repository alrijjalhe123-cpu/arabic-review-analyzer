import numpy as np

from src.aspects import ASPECTS, aspect_sentiment, clauses, detect
from src.evaluate_aspects import load_gold, prf
from src.normalize import normalize


class KeywordSentiment:
    """Tiny stand-in for the sentiment model, so the tests do not train anything."""
    def predict(self, texts):
        out = []
        for t in map(normalize, texts):
            if any(w in t for w in ("غالي", "سيي", "متاخر", "ضعيف")):
                out.append("negative")
            elif any(w in t for w in ("ممتاز", "رايع", "سريع", "حلو")):
                out.append("positive")
            else:
                out.append("neutral")
        return out


def test_detects_each_aspect_with_dialect_and_prefixes():
    assert detect("وسعرها حلو") == ["price"]
    assert detect("التوصيل تأخر أسبوعين") == ["delivery"]
    assert detect("الخامة ممتازة") == ["quality"]
    assert detect("أنصح بالتعامل مع البائع") == ["service"]
    assert detect("مطابق للمواصفات") == ["description"]


def test_general_praise_has_no_aspect():
    assert detect("منتج رائع جدا") == []


def test_charging_is_not_shipping():
    assert "delivery" not in detect("يحمي الكاميرا اثناء الشحن والبطارية ممتازة")
    assert "delivery" in detect("الشحن كان سريع خلال يومين")


def test_clause_split_on_contrast_words():
    assert len(clauses("الخامة ممتازة بس السعر غالي")) == 2
    assert len(clauses("المنتج جيد، ولكن التوصيل متأخر")) == 2


def test_each_aspect_gets_its_own_clause_sentiment():
    out = aspect_sentiment("الخامة ممتازة بس السعر غالي", KeywordSentiment())
    assert out == {"price": "n", "quality": "p"}


def test_no_aspect_gives_empty_result():
    assert aspect_sentiment("روعة", KeywordSentiment()) == {}


def test_gold_file_is_well_formed():
    g = load_gold()
    assert len(g) == 300 and not g["test_row"].duplicated().any()
    for a in ASPECTS:
        assert set(g[a]) <= {"", "p", "n", "m"}


def test_prf():
    gold = np.array([1, 1, 0, 0], bool)
    pred = np.array([1, 0, 1, 0], bool)
    assert prf(gold, pred) == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
