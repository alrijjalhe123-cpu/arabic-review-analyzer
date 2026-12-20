# Arabic Customer Review Analyzer

Sentiment analysis for Arabic (including Gulf-dialect) e-commerce product reviews,
built to give online store owners insight into what their customers say.

**Live demo:** https://alrijjalhe123-cpu.github.io/arabic-review-analyzer/ (AraBERT runs in your browser)  
**Model:** https://huggingface.co/Hesho-2004/arabic-review-sentiment

## Roadmap
1. ✅ Data cleaning, fixed train/val/test split, classical baseline
2. ✅ Fine-tune AraBERT on Google Colab (free GPU) and compare it with the baseline: [`notebooks/finetune_arabert.ipynb`](notebooks/finetune_arabert.ipynb)
3. ✅ Aspect detection and sentiment per aspect: price, delivery, quality, service, description
4. ✅ Live web demo and store dashboard, running AraBERT in the browser (plus a Gradio version for local use)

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

## Aspect analysis (step 3)

What a store owner wants to know is *what* customers praise or complain about. Each review is
tagged with the aspects it mentions, and each aspect gets its own sentiment:

> "الخامة ممتازة بس السعر غالي" → quality **positive**, price **negative**

### Gold set
There was no aspect-labeled Arabic e-commerce data, so 300 random **test** reviews were labeled
by hand (`data/gold/aspects_gold.csv`): 216 mention at least one aspect.

| Aspect | Covers | Reviews |
|---|---|---|
| quality | material, durability, performance, battery, ease of use, size and fit | 152 |
| price | price, value for money, deals | 49 |
| description | matches the listing or photos, original vs fake, wrong colour or item, missing parts | 37 |
| delivery | shipping speed, delays, condition and packaging on arrival | 21 |
| service | seller, store, honesty, returns, gifts | 19 |

Each aspect is marked `p` (positive), `n` (negative) or `m` (mixed). General praise with no
specific aspect ("منتج رائع") gets no aspect.

> **Disclosure:** the gold labels were drafted with an AI assistant and are being checked by the
> author. The same assistant wrote the keyword lexicon after reading these reviews, so the
> lexicon scores below may be **optimistic**. The lexicon was frozen as v1 after one scoring run,
> and further tuning needs a new, unseen review set.

### Aspect detection (F1 on the gold set)

| Aspect | Keyword lexicon | ML trained on lexicon labels | Union |
|---|---|---|---|
| price | **0.97** | 0.92 | 0.98 |
| quality | **0.83** | 0.77 | 0.83 |
| description | **0.78** | 0.70 | 0.80 |
| service | 0.78 | 0.78 | 0.77 |
| delivery | 0.68 | 0.68 | 0.67 |
| **macro** | **0.81** | 0.77 | 0.81 |

- **Keyword lexicon** (`src/aspects.py`): normalized stems that may follow the clitics و ف ب ل ك and ال.
  It has a rule for the trap "الشحن", which means *charging* as well as *shipping*.
- **ML on weak labels:** TF-IDF + logistic regression trained on the 2,721 train reviews, using the
  lexicon's output as labels. It did **not** learn beyond the keywords; it copied their errors and
  lost precision. That is a common result for weak supervision with little data.
- Main remaining errors: neutral mentions of receipt ("وصلني الكفر") counted as delivery, and
  thanks to the store ("شكرا سوق كوم") counted as service.

### Sentiment per aspect
For the 213 gold aspect mentions (positive or negative) the lexicon found:

| Method | Accuracy | Negative aspects caught |
|---|---|---|
| Whole-review sentiment for every aspect | 0.836 | 61.8% |
| **Clause-level** (split on لكن / بس / الا ان / punctuation) | **0.864** | **69.1%** |

Clause-level sentiment catches **7 points more of the complaints**, which are what matter most.
The sentiment model here is the TF-IDF baseline; step 4 will use AraBERT.

### What customers talk about (all 3,888 reviews, `python -m src.insights`)

| Aspect | Mentioned in | Positive | Negative | Share of all complaints |
|---|---|---|---|---|
| quality | 41.5% | 69.1% | 24.1% | **54.4%** |
| price | 16.7% | 73.5% | 20.5% | 18.7% |
| description | 10.3% | 74.3% | 22.8% | 12.8% |
| delivery | 9.3% | 80.9% | 15.7% | 8.0% |
| service | 9.3% | 85.3% | 12.2% | 6.2% |

Over half of all complaints are about product quality. After that, the most-criticised aspect
is products not matching their listing (22.8% negative).

## Web demo (step 4)

The live demo is a static website (`docs/`, served by GitHub Pages) where **AraBERT runs inside the visitor's
browser** with [Transformers.js](https://huggingface.co/docs/transformers.js). There's no server: it's free to host,
never sleeps, and the reviews never leave the visitor's computer.

- **Analyze a review:** overall sentiment with probabilities, the aspects mentioned, and the sentiment of each
  aspect with the clause it came from.
- **Store dashboard:** upload a CSV/TXT or paste up to 500 reviews and get headline numbers, a chart of
  positive vs negative per aspect (hover for counts), a summary table (downloadable as CSV) and the list of complaints.
- **About:** method, results and limitations.

How the browser version stays faithful to the Python pipeline:
- `docs/analyzer.js` is a port of `src/normalize.py` and `src/aspects.py`. The keyword lexicon is generated from
  the Python source (`python -m scripts.build_web_assets`), and `tests/test_web_parity.py` checks that
  JavaScript and Python give **identical** results on all 3,888 reviews.
- `src/export_onnx.py` converts the model to ONNX with 8-bit weights (211 MB instead of 516 MB). Plain 8-bit
  quantization changed **24%** of test labels, so it uses per-channel scales and keeps the classifier head and the
  12 feed-forward output projections in full precision.
- Checked on all 584 test reviews:

  | | Macro-F1 | Same label as PyTorch |
  |---|---|---|
  | PyTorch | 0.606 | – |
  | Plain 8-bit ONNX | 0.567 | 76.2% |
  | **Final 8-bit ONNX, in the browser** (Chromium, `tests/browser/`) | **0.610** | **97.1%** |

  Scoring all 584 reviews takes about 100 s in the browser on one CPU thread.

Chart colours are a red/blue diverging pair checked for colour-blind readers, in light and dark mode. Every value is
also in the table.

### Gradio version (local)
`app.py` is the same demo in Gradio, for running locally (`python app.py`). It uses AraBERT when `MODEL_ID` is set,
and otherwise the TF-IDF baseline.

*Screenshots of the live demo, running the fine-tuned AraBERT in the browser:*

![Analyze a review](docs/img/web_review.png)
![Store dashboard](docs/img/web_dashboard.png)

Hosting the Gradio version on Hugging Face Spaces (`notebooks/deploy_to_huggingface.ipynb`) now needs a paid
PRO account, which is why the live demo runs in the browser instead.

## Run it
```bash
pip install -r requirements.txt
python app.py             # web demo on http://127.0.0.1:7860 (MODEL_ID=... to use AraBERT)
python -m src.data        # clean + split
python -m src.baseline    # train baselines, writes results/baseline.json
python -m src.audit       # rescore on audited labels, writes results/label_audit.json
python -m src.evaluate_aspects   # aspect detection + aspect sentiment, writes results/aspects.json
python -m src.insights           # store-owner summary, writes results/aspect_insights.json
python -m pytest -q       # 26 tests, including JavaScript vs Python parity
```

### Fine-tuning AraBERT (step 2)
Open `notebooks/finetune_arabert.ipynb` in Google Colab, choose a T4 GPU and click **Run all**.
The notebook:
- trains `aubmindlab/bert-base-arabertv02-twitter` with a hand-written PyTorch loop
  (class-weighted loss, mixed precision, linear warmup)
- runs 3 seeds and reports mean ± std
- picks the checkpoint on validation only
- flags test labels the model contradicts with ≥90% confidence, for a label-noise audit
