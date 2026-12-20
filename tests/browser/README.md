# Browser tests

These run the website (`docs/`) in headless Chromium with Playwright. They intercept the CDN and
Hugging Face requests and answer them with local copies of Transformers.js and a small model exported
with `src/export_onnx.py`, so they need no network.

- `e2e.js`: loads the model, analyzes a review, runs the dashboard on 150 reviews, checks tooltips and the CSV download.
- `prob_parity.js`: checks the browser's probabilities against ONNX Runtime in Python (max difference 6e-8 in our run).

Setup:
```bash
npm install @huggingface/transformers playwright      # in any folder; set NODE_MODULES to its node_modules
python -m http.server 8765 --directory docs &          # serve the site
NODE_MODULES=... MODEL_DIR=<exported model folder> node tests/browser/e2e.js
```
`tests/test_web_parity.py` (run by pytest) separately checks that `docs/analyzer.js` matches the Python
analyzer on all 3,888 reviews.
