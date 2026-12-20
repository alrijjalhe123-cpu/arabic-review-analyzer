import { bertClean, createAnalyzer } from "./analyzer.js";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
const params = new URLSearchParams(location.search);
const MODEL_ID = params.get("model") || "Hesho-2004/arabic-review-sentiment";
const LABELS = ["negative", "neutral", "positive"];
const MAX_REVIEWS = 500;
const AR = { price: "السعر", delivery: "التوصيل", quality: "الجودة", service: "الخدمة", description: "مطابقة الوصف" };
const POL = { p: ["positive", "إيجابي", "pos"], n: ["negative", "سلبي", "neg"], m: ["mixed", "مختلط", "mix"] };
const EXAMPLES = [
  "الخامة ممتازة بس السعر غالي شوي",
  "التوصيل تأخر أسبوعين والمنتج وصل مكسور",
  "والله منتج يجنن وسعره حلو، أنصح فيه",
  "اللون مختلف عن الصورة لكن البائع تعامله راقي",
  "عادي، لا زين ولا شين",
];

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
let analyzer = null;
let model = null;

// ------------------------------------------------------------------ model
function setStatus(kind, text) {
  const el = $("status");
  el.className = "status " + kind;
  el.textContent = text;
}

function setProgress(id, frac) {
  const bar = $(id);
  bar.hidden = frac === null;
  if (frac !== null) bar.firstElementChild.style.width = `${Math.round(frac * 100)}%`;
}

async function loadModel() {
  const { AutoTokenizer, AutoModelForSequenceClassification, env } = await import(TRANSFORMERS_URL);
  env.allowLocalModels = false;
  if (params.get("host")) env.remoteHost = params.get("host");   // tests only: serve the model from a local server
  const files = {};
  const progress_callback = (p) => {
    if (p.status === "progress" && p.total) {
      files[p.file] = [p.loaded, p.total];
      const [l, t] = Object.values(files).reduce(([a, b], [x, y]) => [a + x, b + y], [0, 0]);
      setProgress("load-progress", l / t);
      setStatus("loading", `Downloading AraBERT… ${(l / 2 ** 20).toFixed(0)} / ${(t / 2 ** 20).toFixed(0)} MB (only the first time)`);
    }
  };
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback });
  // The 8-bit model is published when it matches the original; otherwise the full-precision one is.
  let net;
  try {
    net = await AutoModelForSequenceClassification.from_pretrained(MODEL_ID, { dtype: "q8", device: "wasm", progress_callback });
  } catch (err) {
    console.warn("8-bit model not available, loading full precision", err);
    net = await AutoModelForSequenceClassification.from_pretrained(MODEL_ID, { dtype: "fp32", device: "wasm", progress_callback });
  }
  const id2label = net.config.id2label;
  const order = LABELS.map((lab) => Number(Object.keys(id2label).find((k) => id2label[k] === lab)));
  if (order.some(Number.isNaN)) throw new Error("Unexpected labels: " + JSON.stringify(id2label));
  const cache = new Map();

  async function predictProba(texts) {
    const clean = texts.map(bertClean);
    const todo = [...new Set(clean.filter((t) => !cache.has(t)))];
    for (let i = 0; i < todo.length; i += 16) {
      const batch = todo.slice(i, i + 16);
      const inputs = tokenizer(batch, { padding: true, truncation: true, max_length: 128 });
      const { logits } = await net(inputs);
      logits.tolist().forEach((row, j) => {
        const m = Math.max(...row);
        const e = row.map((x) => Math.exp(x - m));
        const s = e.reduce((a, b) => a + b, 0);
        cache.set(batch[j], order.map((k) => e[k] / s));
      });
    }
    return clean.map((t) => cache.get(t));
  }
  return {
    predictProba,
    async predict(texts) {
      return (await predictProba(texts)).map((p) => LABELS[p.indexOf(Math.max(...p))]);
    },
  };
}

// ------------------------------------------------------------------ single review
function chip(aspect, pol) {
  const [en, ar, cls] = POL[pol];
  return `<span class="chip" style="border-color:var(--${cls})"><b lang="ar">${AR[aspect]}</b> · ${aspect} — ` +
         `<span class="dot" style="color:var(--${cls})">●</span> <span lang="ar">${ar}</span> / ${en}</span>`;
}

async function analyzeOne() {
  const text = $("review").value.trim();
  const out = $("aspect-result");
  if (!text) {
    $("overall").innerHTML = `<p class="muted">اكتب مراجعة أولاً · Type a review first.</p>`;
    out.hidden = true;
    return;
  }
  if (!model) {
    $("overall").innerHTML = `<p class="muted">The model is still loading…</p>`;
    return;
  }
  $("analyze").disabled = true;
  try {
    const [probs] = await model.predictProba([text]);
    const best = LABELS[probs.indexOf(Math.max(...probs))];
    const colors = { negative: "var(--neg)", neutral: "var(--mix)", positive: "var(--pos)" };
    $("overall").innerHTML = `<div class="big">${best}</div>` + LABELS.map((lab, i) =>
      `<div class="prob"><span>${lab}</span><div class="track"><div class="fill" style="width:${(probs[i] * 100).toFixed(1)}%;background:${colors[lab]}"></div></div>` +
      `<span class="num">${Math.round(probs[i] * 100)}%</span></div>`).join("");

    const r = await analyzer.aspectSentiment(text, model);
    out.hidden = false;
    if (!Object.keys(r.aspects).length) {
      out.innerHTML = `<p class="muted" lang="ar" dir="rtl">لم يُذكر جانب محدد (سعر، توصيل، جودة، خدمة، وصف).</p>` +
                      `<p class="muted">No specific aspect mentioned (price, delivery, quality, service, description).</p>`;
      return;
    }
    const chips = analyzer.ASPECTS.filter((a) => a in r.aspects).map((a) => chip(a, r.aspects[a])).join(" ");
    const rows = r.clauses.map((c) => `<tr><td class="rtl" lang="ar">${esc(c.text)}</td><td>${c.sentiment}</td>` +
      `<td lang="ar">${c.aspects.map((a) => AR[a]).join("، ") || "—"}</td></tr>`).join("");
    out.innerHTML = `<div class="chips">${chips}</div><p class="muted">How each part of the review was scored:</p>` +
      `<div class="table-wrap"><table><tr><th>Clause</th><th>Sentiment</th><th>Aspects</th></tr>${rows}</table></div>`;
  } finally {
    $("analyze").disabled = false;
  }
}

// ------------------------------------------------------------------ dashboard
function parseCSV(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(field); rows.push(row); row = []; field = "";
    } else field += c;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  return rows.filter((r) => r.some((f) => f.trim()));
}

export function reviewsFromCSV(text) {
  const rows = parseCSV(text.replace(/^\uFEFF/, ""));
  if (!rows.length) return [];
  const names = ["text", "review", "reviews", "comment", "المراجعة", "التعليق"];
  let col = rows[0].findIndex((h) => names.includes(h.trim().toLowerCase()));
  if (col < 0) col = 0;
  return rows.slice(1).map((r) => r[col] || "");
}

async function readReviews() {
  let texts = [];
  const file = $("file").files[0];
  if (file) {
    const content = await file.text();
    texts = texts.concat(file.name.toLowerCase().endsWith(".csv") ? reviewsFromCSV(content) : content.split(/\r?\n/));
  }
  texts = texts.concat($("pasted").value.split(/\r?\n/));
  return texts.map((t) => t.trim()).filter(Boolean).slice(0, MAX_REVIEWS);
}

let lastSummary = null;

function renderDashboard(texts, overall, results) {
  const summary = analyzer.ASPECTS.map((a) => {
    const vals = results.filter((r) => a in r.aspects).map((r) => r.aspects[a]);
    const n = vals.length;
    const count = (k) => vals.filter((v) => v === k).length;
    const pct = (k) => (n ? (100 * count(k)) / n : 0);
    return { aspect: a, ar: AR[a], mentions: n, pos: pct("p"), neg: pct("n"), mix: pct("m"), complaints: count("n") };
  });
  const totalComplaints = summary.reduce((s, r) => s + r.complaints, 0);
  summary.forEach((r) => { r.share = totalComplaints ? (100 * r.complaints) / totalComplaints : 0; });
  lastSummary = summary;

  const posShare = (100 * overall.filter((o) => o === "positive").length) / texts.length;
  const negShare = (100 * overall.filter((o) => o === "negative").length) / texts.length;
  const top = [...summary].sort((a, b) => b.complaints - a.complaints)[0];
  $("tiles").innerHTML = [
    ["Reviews analyzed", texts.length],
    ["Positive overall", `${Math.round(posShare)}%`],
    ["Negative overall", `${Math.round(negShare)}%`],
  ].map(([k, v]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("") +
    `<div class="tile"><div class="k">Top complaint</div><div class="v small">${totalComplaints
      ? `${top.aspect} (<span lang="ar">${top.ar}</span>)<br><span class="muted">${Math.round(top.share)}% of complaints</span>` : "—"}</div></div>`;

  // Diverging 100% bars: negative | mixed | positive, sorted by mentions.
  const rows = [...summary].filter((r) => r.mentions).sort((a, b) => b.mentions - a.mentions);
  $("chart").innerHTML = rows.length ? rows.map((r) => {
    const seg = (cls, v, name) => v > 0
      ? `<div class="seg ${cls}" tabindex="0" style="flex:0 0 calc(${v}% - 2px)" ` +
        `data-tip="${r.aspect} · ${name}: ${v.toFixed(1)}% (${Math.round((v * r.mentions) / 100)} of ${r.mentions} mentions)">` +
        `${v >= 8 ? Math.round(v) + "%" : ""}</div>` : "";
    return `<div class="row"><div class="ylab">${r.aspect} <small>(n=${r.mentions})</small></div>` +
      `<div class="bar">${seg("neg", r.neg, "negative")}${seg("mix", r.mix, "mixed")}${seg("pos", r.pos, "positive")}</div></div>`;
  }).join("") + `<div class="axis"><div></div><div><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div></div>`
    : `<p class="muted">No aspects were mentioned in these reviews.</p>`;

  const f = (x) => x.toFixed(1);
  $("summary").innerHTML = `<tr><th>Aspect</th><th lang="ar">الجانب</th><th class="num">Mentions</th><th class="num">Positive %</th>` +
    `<th class="num">Negative %</th><th class="num">Mixed %</th><th class="num">Share of complaints %</th></tr>` +
    summary.map((r) => `<tr><td>${r.aspect}</td><td class="rtl" lang="ar">${r.ar}</td><td class="num">${r.mentions}</td>` +
      `<td class="num">${f(r.pos)}</td><td class="num">${f(r.neg)}</td><td class="num">${f(r.mix)}</td><td class="num">${f(r.share)}</td></tr>`).join("");

  const complaints = texts.map((t, i) => [t, analyzer.ASPECTS.filter((a) => results[i].aspects[a] === "n")])
    .filter(([, neg]) => neg.length).slice(0, 50);
  $("complaints").innerHTML = `<tr><th>Review</th><th>Complaint about</th></tr>` + (complaints.length
    ? complaints.map(([t, neg]) => `<tr><td class="rtl" lang="ar">${esc(t.slice(0, 200))}</td><td lang="ar">${neg.map((a) => AR[a]).join("، ")}</td></tr>`).join("")
    : `<tr><td colspan="2" class="muted">No complaints found.</td></tr>`);
  $("dash").hidden = false;
}

async function analyzeMany() {
  if (!model) { $("dash-msg").textContent = "The model is still loading…"; return; }
  const texts = await readReviews();
  if (!texts.length) {
    $("dash-msg").textContent = "Add reviews first: upload a CSV/TXT, paste them one per line, or load the sample.";
    return;
  }
  $("run").disabled = true;
  try {
    $("dash-msg").textContent = "Scoring overall sentiment…";
    setProgress("dash-progress", 0);
    const overall = await model.predict(texts);
    const results = [];
    for (let i = 0; i < texts.length; i++) {
      results.push(await analyzer.aspectSentiment(texts[i], model));
      if (i % 5 === 0 || i === texts.length - 1) {
        setProgress("dash-progress", (i + 1) / texts.length);
        $("dash-msg").textContent = `Analyzing reviews… ${i + 1} / ${texts.length}`;
        await new Promise((r) => setTimeout(r));
      }
    }
    renderDashboard(texts, overall, results);
    $("dash-msg").textContent = `Done: ${texts.length} reviews analyzed in your browser.`;
  } finally {
    $("run").disabled = false;
    setProgress("dash-progress", null);
  }
}

function downloadSummary() {
  if (!lastSummary) return;
  const head = "aspect,aspect_ar,mentions,positive_pct,negative_pct,mixed_pct,share_of_complaints_pct";
  const lines = lastSummary.map((r) => [r.aspect, r.ar, r.mentions, r.pos.toFixed(1), r.neg.toFixed(1), r.mix.toFixed(1), r.share.toFixed(1)].join(","));
  const blob = new Blob(["\uFEFF" + [head, ...lines].join("\n")], { type: "text/csv;charset=utf-8" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "aspect_summary.csv" });
  a.click();
  URL.revokeObjectURL(a.href);
}

// ------------------------------------------------------------------ wiring
function setupTabs() {
  const tabs = document.querySelectorAll('[role="tab"]');
  tabs.forEach((tab) => tab.addEventListener("click", () => {
    tabs.forEach((t) => {
      t.setAttribute("aria-selected", String(t === tab));
      $(t.getAttribute("aria-controls")).hidden = t !== tab;
    });
  }));
}

function setupTooltip() {
  const tip = $("tip");
  const show = (e) => {
    const el = e.target.closest("[data-tip]");
    if (!el) return;
    tip.textContent = el.dataset.tip;
    tip.hidden = false;
    const r = el.getBoundingClientRect();
    tip.style.left = `${Math.min(r.left + r.width / 2 - tip.offsetWidth / 2, innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${r.top - tip.offsetHeight - 8}px`;
  };
  const hide = (e) => { if (e.target.closest("[data-tip]")) tip.hidden = true; };
  $("chart").addEventListener("mouseover", show);
  $("chart").addEventListener("focusin", show);
  $("chart").addEventListener("mouseout", hide);
  $("chart").addEventListener("focusout", hide);
}

async function main() {
  setupTabs();
  setupTooltip();
  $("examples").innerHTML = EXAMPLES.map((e, i) => `<button data-i="${i}" lang="ar">${esc(e)}</button>`).join("");
  $("examples").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) { $("review").value = EXAMPLES[b.dataset.i]; analyzeOne(); }
  });
  $("analyze").addEventListener("click", analyzeOne);
  $("review").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyzeOne(); });
  $("run").addEventListener("click", analyzeMany);
  $("download").addEventListener("click", downloadSummary);
  $("sample").addEventListener("click", async () => {
    const sample = await (await fetch("assets/sample.json")).json();
    $("pasted").value = sample.slice(0, 100).join("\n");
  });

  analyzer = createAnalyzer(await (await fetch("assets/lexicon.json")).json());
  try {
    model = await loadModel();
    if (params.has("debug")) window.__debug = { model, analyzer };   // used by the browser tests
    setProgress("load-progress", null);
    setStatus("ready", "AraBERT ready · runs in your browser");
  } catch (err) {
    console.error(err);
    setProgress("load-progress", null);
    setStatus("error", "Could not load the AraBERT model. Check your connection and reload the page.");
  }
}

main();
