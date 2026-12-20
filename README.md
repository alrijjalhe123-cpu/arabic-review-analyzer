# Arabic Customer Review Analyzer

Sentiment analysis for Arabic (including Gulf-dialect) e-commerce product reviews,
built to give online store owners insight into what their customers say.

**Status:** Steps 1 and 2 done (baseline, AraBERT fine-tuning, label-noise audit).

## Roadmap
1. ✅ Data cleaning, fixed train/val/test split, classical baseline
2. ✅ Fine-tune AraBERT on Google Colab (free GPU) and compare it with the baseline: [`notebooks/finetune_arabert.ipynb`](notebooks/finetune_arabert.ipynb)
3. ⬜ Aspect detection: price, shipping, quality, customer service
4. ⬜ FastAPI service and dashboard, with a live demo on Hugging Face Spaces

## Data
`data/raw/PROD.csv` contains 4,272 product reviews scraped from souq.com, from
ElSahar & El-Beltagy (2015), *Building Large Arabic Multi-domain Resources for Sentiment
Analysis*, CICLing 2015 ([repository](https://github.com/hadyelsahar/large-arabic-sentiment-analysis-resouces)).

The labels were assigned automatically from star ratings, so some are wrong
(e.g. "the product quality is very bad" labeled positive). This is measured as part of the project.

Cleaning (`src/normalize.py`):
- removes diacritics and tatweel
- unifies alef, ya, ta marbuta and hamza forms
- collapses stretched letters (مرااااا → مراا)
- converts Arabic digits
- removes reviews pasted several times
- drops English-only reviews and duplicates

After cleaning, 3,888 reviews remain, in a stratified 70/15/15 split (seed 42) stored in `data/splits/`.

## Results (test set, 584 reviews)

| Model | Macro-F1 | Negative F1 | Neutral F1 | Positive F1 | Accuracy |
|---|---|---|---|---|---|
| Majority class (always "positive") | 0.28 (validation) | – | – | – | 0.72 |
| TF-IDF (word + char n-grams) + Linear SVM | 0.582 | 0.655 | 0.206 | 0.886 | 0.800 |
| **AraBERT-twitter, fine-tuned** | **0.606 ± 0.002** | **0.706** | **0.226** | 0.885 | 0.789 |

AraBERT is the mean ± std of 3 seeds (0.606, 0.608, 0.603); the per-class scores are for
the seed chosen on validation (`results/arabert/`). AraBERT's main gain is on **negative reviews
(+5 F1 points)**, which matter most to a store owner. Its accuracy is slightly lower because the
class-weighted loss trades some positive recall for better minority-class recall.

![AraBERT confusion matrix](results/arabert/arabert_confusion.png)

## Label-noise audit

AraBERT contradicted the dataset label with ≥90% confidence on 43 test reviews. All 43 were
read by hand (`results/label_audit.csv`):

| Verdict | Reviews | Example |
|---|---|---|
| Dataset label wrong, model right | **26** | "سيئ جدااا" (very bad), labeled *positive* |
| Model wrong | 5 | "عيوبه بالنسبة للسعر لا توجد" (no flaws for the price), predicted *negative* |
| Unclear (mixed "good but…", or no opinion) | 12 | "جيد ولكن المشكلة في التوصيل" |

- **At least 4.5% of test labels are wrong.** This is a lower bound, since only flagged reviews were checked.
- **The neutral class is the noisiest: 12 of its 42 test reviews (29%) are clearly positive or negative.**
  This, not the model, is the main reason neutral F1 stays low.

Rescored with the 26 labels fixed (`python -m src.audit`):

| Model | Original labels | Corrected labels |
|---|---|---|
| TF-IDF + Linear SVM | 0.582 | 0.646 |
| AraBERT | 0.606 | **0.665** |

Both models gain about 6 points, so the noise was hiding real performance. The gap between
them stays about 2 points. Because only AraBERT's disagreements were checked, the corrected set
favours AraBERT slightly, yet the baseline gained a little more, so the comparison holds.

## Run it
```bash
pip install -r requirements.txt
python -m src.data        # clean + split
python -m src.baseline    # train baselines, writes results/baseline.json
python -m src.audit       # rescore on audited labels, writes results/label_audit.json
python -m pytest -q       # 12 tests
```

### Fine-tuning AraBERT (step 2)
Open `notebooks/finetune_arabert.ipynb` in Google Colab, choose a T4 GPU and click **Run all**.
The notebook:
- trains `aubmindlab/bert-base-arabertv02-twitter` with a hand-written PyTorch loop
  (class-weighted loss, mixed precision, linear warmup)
- runs 3 seeds and reports mean ± std
- picks the checkpoint on validation only
- flags test labels the model contradicts with ≥90% confidence, for a label-noise audit
