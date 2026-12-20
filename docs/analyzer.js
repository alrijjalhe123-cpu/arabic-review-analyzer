// Arabic review analysis in the browser: a line-by-line port of src/normalize.py and src/aspects.py.
// tests/test_web_parity.py checks that this file gives the same results as Python on every review.

const DIACRITICS = /[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]/gu;
const TATWEEL = /\u0640/gu;
const ALEF_VARIANTS = /[إأآٱ]/gu;
const URL_RE = /https?:\/\/\S+|www\.\S+/gu;
const NON_TEXT = /[^\p{L}\p{N}_\s\u0600-\u06FF]/gu;   // Python: [^\w\s\u0600-\u06FF]
const SPACES = /\s+/gu;
const ELONGATION = /(.)\1{2,}/gu;
const ARABIC_DIGITS = { "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4", "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9" };

export function removeRepeatedText(text) {
  const t = text.trim();
  const chars = Array.from(t);            // code points, like Python's str
  const n = chars.length;
  for (let parts = 5; parts > 1; parts--) {
    const size = Math.floor(n / parts);
    if (size < 10) continue;
    const chunk = chars.slice(0, size).join("");
    if (chunk.repeat(parts) === chars.slice(0, size * parts).join("") && n - size * parts < parts) {
      return chunk.trim();
    }
  }
  return t;
}

export function normalize(text) {
  if (typeof text !== "string") return "";
  let t = removeRepeatedText(text);
  t = t.replace(URL_RE, " ");
  t = t.replace(DIACRITICS, "");
  t = t.replace(TATWEEL, "");
  t = t.replace(ALEF_VARIANTS, "ا");
  t = t.replaceAll("ى", "ي").replaceAll("ة", "ه").replaceAll("ؤ", "و").replaceAll("ئ", "ي");
  t = t.replace(/[٠-٩]/gu, (d) => ARABIC_DIGITS[d]);
  t = t.replace(NON_TEXT, " ");
  t = t.replace(ELONGATION, "$1$1");
  return t.replace(SPACES, " ").trim().toLowerCase();
}

// Same light cleanup the AraBERT model saw in training (src/normalize.py: bert_clean).
export function bertClean(text) {
  let t = removeRepeatedText(String(text));
  t = t.replace(URL_RE, " ");
  t = t.replace(DIACRITICS, "").replace(TATWEEL, "");
  t = t.replace(ELONGATION, "$1$1");
  return t.split(/\s+/u).filter(Boolean).join(" ");
}

const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export function createAnalyzer(lexicon) {
  const ASPECTS = lexicon.aspects;
  const byLength = (stems) => [...stems].sort((a, b) => b.length - a.length || stems.indexOf(a) - stems.indexOf(b));
  const pattern = (stems) => new RegExp(lexicon.prefix + "(?:" + byLength(stems).map(escapeRe).join("|") + ")", "u");
  const patterns = Object.fromEntries(ASPECTS.map((a) => [a, pattern(lexicon.stems[a])]));
  const deliveryStrict = pattern(lexicon.stems.delivery.filter((s) => !lexicon.delivery_ambiguous.includes(s)));
  const charging = new RegExp(lexicon.charging, "u");
  const clauseSplit = new RegExp(lexicon.clause_split, "gu");

  function mentions(aspect, clean) {
    if (!patterns[aspect].test(clean)) return false;
    if (aspect === "delivery" && !deliveryStrict.test(clean) && charging.test(clean)) return false;
    return true;
  }

  function detect(text) {
    const clean = normalize(text);
    return ASPECTS.filter((a) => mentions(a, clean));
  }

  function clauses(text) {
    let t = String(text).replace(/(.)\1{2,}/gu, "$1$1");
    t = t.replace(/[\u064B-\u065F\u0640]/gu, "");
    return t.split(clauseSplit).map((p) => p.trim()).filter((p) => normalize(p));
  }

  // model.predict(rawTexts) -> Promise<["negative"|"neutral"|"positive", ...]>
  async function aspectSentiment(text, model) {
    const found = detect(text);
    if (!found.length) return { aspects: {}, clauses: [] };
    let parts = clauses(text);
    if (!parts.length) parts = [String(text)];
    const preds = await model.predict([String(text), ...parts]);
    const whole = preds[0];
    const shown = parts.map((part, i) => ({
      text: part, sentiment: preds[i + 1],
      aspects: found.filter((a) => mentions(a, normalize(part))),
    }));
    const out = {};
    for (const aspect of found) {
      const polar = new Set();
      for (const c of shown) {
        if (!c.aspects.includes(aspect)) continue;
        const pred = c.sentiment === "neutral" ? whole : c.sentiment;
        if (pred !== "neutral") polar.add(pred === "positive" ? "p" : "n");
      }
      if (!polar.size && whole !== "neutral") polar.add(whole === "positive" ? "p" : "n");
      out[aspect] = polar.size === 2 ? "m" : (polar.size ? [...polar][0] : "m");
    }
    return { aspects: out, clauses: shown };
  }

  return { ASPECTS, detect, clauses, aspectSentiment, mentions };
}
