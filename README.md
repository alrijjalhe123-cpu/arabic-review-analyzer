# Arabic Customer Review Analyzer

Sentiment analysis for Arabic (including Gulf-dialect) e-commerce product reviews,
built to give online store owners insight into what their customers say.

**Status:** Step 1 of 4 done; the step 2 notebook is ready to run on Colab.

## Roadmap
1. ✅ Data cleaning, fixed train/val/test split, classical baseline
2. 🔄 Fine-tune AraBERT on Google Colab (free GPU) and compare it with the baseline: [`notebooks/finetune_arabert.ipynb`](notebooks/finetune_arabert.ipynb)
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

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Majority class (always "positive") | 0.28 (validation) | 0.72 |
| TF-IDF (word + char n-grams) + Linear SVM | **0.58** | 0.80 |
| AraBERT fine-tuned | coming in step 2 | |

Per class (baseline): positive 0.89 F1, negative 0.66, neutral 0.21. The
neutral class is small (7%) and noisy, so it is the main target for improvement.

Model selection uses the validation set only; the test set is scored once.

## Run it
```bash
pip install -r requirements.txt
python -m src.data        # clean + split
python -m src.baseline    # train baselines, writes results/baseline.json
python -m pytest -q       # 9 tests
```

### Fine-tuning AraBERT (step 2)
Open `notebooks/finetune_arabert.ipynb` in Google Colab, choose a T4 GPU and click **Run all**.
The notebook:
- trains `aubmindlab/bert-base-arabertv02-twitter` with a hand-written PyTorch loop
  (class-weighted loss, mixed precision, linear warmup)
- runs 3 seeds and reports mean ± std
- picks the checkpoint on validation only
- flags test labels the model contradicts with ≥90% confidence, for a label-noise audit
