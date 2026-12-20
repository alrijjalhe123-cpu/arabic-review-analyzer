"""Web demo: Arabic customer review analyzer (Gradio).

Run locally:   python app.py
Model:         set MODEL_ID to the fine-tuned AraBERT on the Hugging Face Hub
               (e.g. MODEL_ID=your-name/arabic-review-sentiment). Without it, or if it
               cannot be loaded, the app trains and uses the TF-IDF baseline.
"""
import html
import io
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.aspects import ASPECTS, aspect_sentiment  # noqa: E402
from src.sentiment import LABELS, load_sentiment  # noqa: E402

ROOT = Path(__file__).resolve().parent
MAX_REVIEWS = 500
GITHUB = "https://github.com/alrijjalhe123-cpu/arabic-review-analyzer"

# Diverging pair (validated for colour-vision deficiency, light surface) + neutral midpoint.
NEG, MIX, POS = "#ec4647", "#c9c9c9", "#257de0"
AR = {"price": "السعر", "delivery": "التوصيل", "quality": "الجودة", "service": "الخدمة",
      "description": "مطابقة الوصف"}
POLARITY = {"p": ("positive", "إيجابي", POS), "n": ("negative", "سلبي", NEG), "m": ("mixed", "مختلط", "#8a8a8a")}

MODEL = load_sentiment()
print("Sentiment model:", MODEL.name)

EXAMPLES = [
    "الخامة ممتازة بس السعر غالي شوي",
    "التوصيل تأخر أسبوعين والمنتج وصل مكسور",
    "والله منتج يجنن وسعره حلو، أنصح فيه",
    "اللون مختلف عن الصورة لكن البائع تعامله راقي",
    "عادي، لا زين ولا شين",
]


# ---------------------------------------------------------------- single review
def _chip(aspect, pol):
    en, ar, color = POLARITY[pol]
    return (f'<span class="chip" style="border-color:{color}">'
            f'<b>{AR[aspect]}</b> · {aspect} — <span style="color:{color}">●</span> {ar} / {en}</span>')


def analyze_one(text):
    text = (text or "").strip()
    if not text:
        return {}, "<p class='muted'>اكتب مراجعة أولاً · Type a review first.</p>"
    probs = MODEL.predict_proba([text])[0]
    overall = {lab: float(p) for lab, p in zip(LABELS, probs)}
    aspects, shown = aspect_sentiment(text, MODEL, details=True)

    if not aspects:
        body = ("<p class='muted'>لم يُذكر جانب محدد (سعر، توصيل، جودة، خدمة، وصف).<br>"
                "No specific aspect mentioned (price, delivery, quality, service, description).</p>")
    else:
        chips = " ".join(_chip(a, aspects[a]) for a in ASPECTS if a in aspects)
        rows = "".join(
            f"<tr><td dir='rtl'>{html.escape(part)}</td><td>{pred}</td>"
            f"<td>{', '.join(AR[a] for a in found) or '—'}</td></tr>"
            for part, pred, found in shown)
        body = (f"<div class='chips'>{chips}</div>"
                "<p class='muted'>How each part of the review was scored:</p>"
                "<table class='clauses'><tr><th>Clause</th><th>Sentiment</th><th>Aspects</th></tr>"
                f"{rows}</table>")
    return overall, body


# ---------------------------------------------------------------- dashboard
def _read_reviews(file, pasted):
    texts = []
    if file is not None:
        path = Path(file if isinstance(file, str) else file.name)
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            col = next((c for c in df.columns if str(c).lower() in ("text", "review", "reviews", "comment", "المراجعة", "التعليق")),
                       df.columns[0])
            texts += df[col].dropna().astype(str).tolist()
        else:
            texts += path.read_text(encoding="utf-8").splitlines()
    if pasted:
        texts += pasted.splitlines()
    return [t.strip() for t in texts if t.strip()][:MAX_REVIEWS]


def load_sample():
    test = pd.read_csv(ROOT / "data" / "splits" / "test.csv")
    return "\n".join(test["text"].astype(str).str.replace("\n", " ").head(300))


def _chart(summary):
    data = summary.sort_values("Mentions")
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=150)
    left = [0.0] * len(data)
    for col, color, name in [("Negative %", NEG, "Negative"), ("Mixed %", MIX, "Mixed"), ("Positive %", POS, "Positive")]:
        vals = data[col].tolist()
        ax.barh(range(len(data)), vals, left=left, height=0.55, color=color, edgecolor="white",
                linewidth=2, label=name)
        for i, (v, l) in enumerate(zip(vals, left)):
            if v >= 8:
                ax.text(l + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if color != MIX else "#191919")
        left = [l + v for l, v in zip(left, vals)]
    ax.set_yticks(range(len(data)), [f"{a}  (n={m})" for a, m in zip(data["Aspect"], data["Mentions"])], fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=8, color="#666666")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#dddddd")
    ax.tick_params(length=0)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, fontsize=8)
    ax.set_title("How customers feel about each aspect", loc="left", fontsize=10, pad=24, color="#191919")
    fig.tight_layout()
    return fig


def analyze_many(file, pasted, progress=gr.Progress()):
    texts = _read_reviews(file, pasted)
    if not texts:
        raise gr.Error("Add reviews first: upload a CSV/TXT, paste them one per line, or load the sample.")
    overall = MODEL.predict(texts)
    rows, complaints = [], []
    for text in progress.tqdm(texts, desc="Analyzing reviews"):
        found = aspect_sentiment(text, MODEL)
        rows.append(found)
        neg = [AR[a] for a in ASPECTS if found.get(a) == "n"]
        if neg:
            complaints.append({"Review": text[:200], "Complaint about": "، ".join(neg)})

    summary = []
    for a in ASPECTS:
        vals = [r[a] for r in rows if a in r]
        n = len(vals)
        pct = lambda k: round(100 * vals.count(k) / n, 1) if n else 0.0  # noqa: E731
        summary.append({"Aspect": a, "الجانب": AR[a], "Mentions": n,
                        "Positive %": pct("p"), "Negative %": pct("n"), "Mixed %": pct("m"),
                        "Complaints": vals.count("n")})
    summary = pd.DataFrame(summary)
    total_complaints = summary["Complaints"].sum()
    summary["Share of complaints %"] = (100 * summary["Complaints"] / total_complaints).round(1) if total_complaints else 0.0

    pos_share = 100 * overall.count("positive") / len(texts)
    neg_share = 100 * overall.count("negative") / len(texts)
    top = summary.sort_values("Complaints", ascending=False).iloc[0]
    top_text = (f"{top['Aspect']} ({top['الجانب']})<br><small>{top['Share of complaints %']:.0f}% of complaints</small>"
                if total_complaints else "—")
    tiles = f"""
    <div class="tiles">
      <div class="tile"><div class="label">Reviews analyzed</div><div class="value">{len(texts)}</div></div>
      <div class="tile"><div class="label">Positive overall</div><div class="value">{pos_share:.0f}%</div></div>
      <div class="tile"><div class="label">Negative overall</div><div class="value">{neg_share:.0f}%</div></div>
      <div class="tile"><div class="label">Top complaint</div><div class="value small">{top_text}</div></div>
    </div>"""
    chart = _chart(summary) if summary["Mentions"].sum() else None
    table = summary.drop(columns=["Complaints"])
    return tiles, chart, table, pd.DataFrame(complaints[:50], columns=["Review", "Complaint about"])


def download_summary(table):
    if table is None or len(table) == 0:
        raise gr.Error("Run the analysis first.")
    path = Path("aspect_summary.csv")
    pd.DataFrame(table).to_csv(path, index=False, encoding="utf-8-sig")
    return gr.File(value=str(path), visible=True)


# ---------------------------------------------------------------- layout
CSS = """
.chips {display:flex; flex-wrap:wrap; gap:8px; direction:rtl; margin-bottom:10px}
.chip {border:2px solid; border-radius:999px; padding:4px 12px; font-size:14px}
.clauses {width:100%; border-collapse:collapse; font-size:14px}
.clauses td, .clauses th {border-bottom:1px solid #e5e5e5; padding:6px 8px; text-align:left}
.clauses td[dir=rtl] {text-align:right}
.muted {color:#666666; font-size:13px}
.tiles {display:grid; grid-template-columns:repeat(4, 1fr); gap:12px}
.tile {border:1px solid #e5e5e5; border-radius:10px; padding:12px 14px}
.tile .label {color:#666666; font-size:12px}
.tile .value {font-size:28px; font-weight:600; color:#191919}
.tile .value.small {font-size:16px}
textarea {font-size:16px !important}
/* Gradio tables use a monospace font, which breaks Arabic letter joining. */
.arabic-table, .arabic-table * {font-family: "Noto Sans Arabic", "Segoe UI", Tahoma, system-ui, sans-serif !important}
.arabic-table td, .arabic-table th {unicode-bidi: plaintext}
"""

with gr.Blocks(title="Arabic Customer Review Analyzer") as demo:
    gr.Markdown(f"""
# Arabic Customer Review Analyzer · محلل مراجعات العملاء
Sentiment and aspect analysis for Arabic (including Gulf-dialect) e-commerce reviews:
*what* customers talk about (price, delivery, quality, service, accuracy of the listing) and how they feel about it.

Model: **{MODEL.name}** · [Code, data and evaluation on GitHub]({GITHUB})
""")
    with gr.Tab("Analyze a review · تحليل مراجعة"):
        with gr.Row():
            with gr.Column(scale=3):
                review = gr.Textbox(label="Review · المراجعة", lines=4, rtl=True,
                                    placeholder="اكتب مراجعة منتج هنا...")
                go = gr.Button("Analyze · حلّل", variant="primary")
                gr.Examples(EXAMPLES, inputs=review)
            with gr.Column(scale=2):
                sentiment_out = gr.Label(label="Overall sentiment", num_top_classes=3)
        aspects_out = gr.HTML()
        go.click(analyze_one, review, [sentiment_out, aspects_out])
        review.submit(analyze_one, review, [sentiment_out, aspects_out])

    with gr.Tab("Store dashboard · لوحة المتجر"):
        gr.Markdown(f"Upload a CSV (a `text` or `review` column) or a TXT file, or paste reviews one per line. "
                    f"Up to {MAX_REVIEWS} reviews.")
        with gr.Row():
            upload = gr.File(label="CSV or TXT file", file_types=[".csv", ".txt"])
            pasted = gr.Textbox(label="Or paste reviews (one per line)", lines=6, rtl=True)
        with gr.Row():
            sample = gr.Button("Load sample: 300 souq.com reviews")
            run = gr.Button("Analyze reviews", variant="primary")
        tiles = gr.HTML()
        chart = gr.Plot(label="Aspect sentiment")
        summary_table = gr.Dataframe(label="Summary by aspect", interactive=False, elem_classes="arabic-table")
        with gr.Row():
            dl = gr.Button("Download summary CSV")
            dl_file = gr.File(label="Summary CSV", visible=False)
        complaints_table = gr.Dataframe(label="Complaints (first 50)", interactive=False, wrap=True,
                                         column_widths=["75%", "25%"], elem_classes="arabic-table")
        sample.click(load_sample, None, pasted)
        run.click(analyze_many, [upload, pasted], [tiles, chart, summary_table, complaints_table])
        dl.click(download_summary, summary_table, dl_file)

    with gr.Tab("About · عن المشروع"):
        gr.Markdown(f"""
### How it works
1. **Sentiment:** AraBERT (twitter version) fine-tuned on 2,721 souq.com product reviews.
   Test macro-F1 **0.606 ± 0.002** over 3 seeds, vs 0.582 for a TF-IDF + SVM baseline; 0.665 after fixing
   26 test labels found wrong in a hand audit.
2. **Aspects:** an Arabic keyword lexicon that handles dialect and prefixes (و، ف، ب، ل، ال).
   Macro-F1 **0.81** on 300 hand-labeled reviews.
3. **Sentiment per aspect:** the review is split on لكن / بس / الا ان, and each aspect takes the sentiment of
   its own clause. This catches 7 points more complaints than using whole-review sentiment.

### Limitations
- Trained on one store's reviews (souq.com, 2014–2015); new product types or dialects may score lower.
- The neutral class is small and noisy, so neutral predictions are the least reliable.
- Aspect keywords miss unusual wording, and words like "وصلني" (it reached me) can be read as delivery without real opinion.

Full write-up, data and tests: [{GITHUB}]({GITHUB})
""")

if __name__ == "__main__":
    demo.launch(css=CSS)
