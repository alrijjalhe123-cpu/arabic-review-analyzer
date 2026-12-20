// Runs the browser analyzer on the cases written by test_web_parity.py and prints its results as JSON.
import { readFileSync } from "node:fs";
import { normalize, bertClean, createAnalyzer } from "../docs/analyzer.js";

const [casesPath, lexiconPath] = process.argv.slice(2);
const cases = JSON.parse(readFileSync(casesPath, "utf-8"));
const analyzer = createAnalyzer(JSON.parse(readFileSync(lexiconPath, "utf-8")));

// Same stand-in sentiment as the Python side: keyword rules on normalized text.
const stub = {
  async predict(texts) {
    return texts.map((t) => {
      const n = normalize(t);
      if (["غالي", "سيي", "متاخر", "ضعيف", "رديي", "لا انصح"].some((w) => n.includes(w))) return "negative";
      if (["ممتاز", "رايع", "سريع", "حلو", "جميل", "انصح"].some((w) => n.includes(w))) return "positive";
      return "neutral";
    });
  },
};

const out = [];
for (const text of cases) {
  const r = await analyzer.aspectSentiment(text, stub);
  out.push({ normalize: normalize(text), bert_clean: bertClean(text), detect: analyzer.detect(text),
             clauses: analyzer.clauses(text), aspects: r.aspects,
             shown: r.clauses.map((c) => [c.text, c.sentiment, c.aspects]) });
}
process.stdout.write(JSON.stringify(out));
