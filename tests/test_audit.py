import json

import numpy as np
from sklearn.metrics import f1_score

from src.audit import ARABERT, corrected_cm, corrected_test, load_audit, macro_f1_from_cm
from src.baseline import ORDER
from src.data import load_splits


def test_only_label_wrong_rows_change():
    test, audit = load_splits()["test"], load_audit()
    fixed = corrected_test(test, audit)
    changed = (fixed["label"] != test["label"]).sum()
    assert changed == (audit["your_verdict"] == "label_wrong").sum()
    assert len(fixed) == len(test)


def test_corrected_confusion_matrix_keeps_total_and_matches_labels():
    test, audit = load_splits()["test"], load_audit()
    cm = np.array(json.loads(ARABERT.read_text(encoding="utf-8"))["selected_model_test"]["confusion_matrix"]["matrix"])
    fixed_cm = corrected_cm(cm, audit)
    assert fixed_cm.sum() == cm.sum() == len(test)
    assert (fixed_cm >= 0).all()
    # Row totals must equal the class counts of the corrected test set.
    counts = corrected_test(test, audit)["label"].value_counts()
    assert fixed_cm.sum(1).tolist() == [counts[c] for c in ORDER]
    # Predictions do not change, so column totals stay the same.
    assert fixed_cm.sum(0).tolist() == cm.sum(0).tolist()


def test_macro_f1_from_cm_matches_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 3, 300), rng.integers(0, 3, 300)
    cm = np.zeros((3, 3), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    assert abs(macro_f1_from_cm(cm)[0] - f1_score(y, p, average="macro")) < 1e-9
