---
title: Arabic Customer Review Analyzer
emoji: 🛍️
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: mit
short_description: Sentiment and aspects in Arabic e-commerce reviews
---

# Arabic Customer Review Analyzer · محلل مراجعات العملاء

Paste an Arabic product review (Gulf dialect welcome) and see its sentiment, the aspects it talks
about (price, delivery, quality, service, accuracy of the listing) and how the customer feels about each one.
The **Store dashboard** tab summarizes many reviews at once.

- Sentiment: fine-tuned AraBERT (twitter version), test macro-F1 0.606 ± 0.002 vs 0.582 for a TF-IDF baseline
- Aspects: Arabic keyword lexicon, macro-F1 0.81 on 300 hand-labeled reviews
- Sentiment per aspect: clause-level, catching 7 points more complaints than whole-review sentiment

Code, data, evaluation and tests: https://github.com/alrijjalhe123-cpu/arabic-review-analyzer
