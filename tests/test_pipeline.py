import pandas as pd

from src.data import load_clean, load_splits
from src.normalize import is_mostly_arabic, normalize, remove_repeated_text


def test_removes_diacritics_and_tatweel():
    assert normalize("مُمْتَـــاز") == "ممتاز"


def test_unifies_alef_ya_ta_marbuta():
    assert normalize("أحلى إضافة آمنة") == "احلي اضافه امنه"


def test_collapses_elongation_but_keeps_emphasis():
    assert normalize("مرااااااا حلوووووة") == "مراا حلووه"


def test_arabic_digits_and_urls():
    assert normalize("السعر ١٠٠ ريال https://x.com") == "السعر 100 ريال"


def test_repeated_paste_is_collapsed():
    once = "قماش لين وقوي في نفس الوقت"
    assert remove_repeated_text(once * 3) == once
    assert remove_repeated_text(once) == once


def test_non_string_is_safe():
    assert normalize(None) == ""


def test_language_filter():
    assert is_mostly_arabic("المنتج رائع")
    assert not is_mostly_arabic("Works good for months")


def test_clean_data_has_no_duplicates_or_english():
    df = load_clean()
    assert not df["clean"].duplicated().any()
    assert df["text"].map(is_mostly_arabic).all()
    assert set(df["label"]) == {"negative", "neutral", "positive"}


def test_splits_do_not_overlap_and_keep_class_ratio():
    s = load_splits()
    train, val, test = (set(s[n]["clean"]) for n in ("train", "val", "test"))
    assert not (train & test) and not (train & val) and not (val & test)
    ratio = lambda d: d["label"].value_counts(normalize=True)
    assert (ratio(s["train"]) - ratio(s["test"])).abs().max() < 0.02
