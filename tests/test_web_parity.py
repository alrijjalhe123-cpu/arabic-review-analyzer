"""The browser analyzer (docs/analyzer.js) must agree with Python on every review."""
import json
import shutil
import subprocess

import pytest

from src.aspects import aspect_sentiment, clauses, detect
from src.data import ROOT, load_clean
from src.normalize import bert_clean, normalize

NEG = ["غالي", "سيي", "متاخر", "ضعيف", "رديي", "لا انصح"]
POS = ["ممتاز", "رايع", "سريع", "حلو", "جميل", "انصح"]


class Stub:
    def predict(self, texts):
        out = []
        for t in map(normalize, texts):
            out.append("negative" if any(w in t for w in NEG) else "positive" if any(w in t for w in POS) else "neutral")
        return out


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_browser_analyzer_matches_python(tmp_path):
    texts = load_clean()["text"].tolist() + [
        "الخامة ممتازة بس السعر غالي", "يحمي الكاميرا اثناء الشحن", "مُمْتَـــاز ١٠٠ https://x.com 😍😍😍😍",
        "إلا أن التوصيل متأخر", "", "   ",
    ]
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    res = subprocess.run(["node", str(ROOT / "tests" / "web_parity.mjs"), str(cases),
                          str(ROOT / "docs" / "assets" / "lexicon.json")],
                         capture_output=True, text=True, check=True)
    js = json.loads(res.stdout)
    stub, mismatches = Stub(), []
    for text, j in zip(texts, js):
        found, shown = aspect_sentiment(text, stub, details=True)
        py = {"normalize": normalize(text), "bert_clean": bert_clean(text), "detect": detect(text),
              "clauses": clauses(text), "aspects": found, "shown": [[c, s, a] for c, s, a in shown]}
        for key in py:
            if py[key] != j[key]:
                mismatches.append((key, text[:80], py[key], j[key]))
    assert len(js) == len(texts)
    assert not mismatches, f"{len(mismatches)} mismatches, first: {mismatches[:3]}"
