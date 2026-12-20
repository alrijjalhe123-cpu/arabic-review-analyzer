"""Aspect detection for Arabic product reviews, with sentiment per aspect.

Aspects: price, delivery, quality, service, description (does the product match its listing).

Detection: a lexicon of normalized stems. A stem must start a word, optionally after the
clitics و ف ب ل ك and the article ال; suffixes (ه، ها، ات، ...) are allowed.
Sentiment: the review is split into clauses on punctuation and contrast words
(لكن، بس، الا ان ...), and each aspect takes the sentiment of the clauses that mention it,
so "الخامه ممتازه بس السعر غالي" gives quality positive and price negative.
"""
import re
from functools import lru_cache

from src.normalize import normalize

ASPECTS = ["price", "delivery", "quality", "service", "description"]
_PREFIX = r"(?:^|(?<=\s))(?:[وفبلك]?(?:ال|لل)?)"

# Stems are written in normalized form (ا for أ/إ/آ, ه for ة, ي for ى/ئ).
LEXICON = {
    "price": [
        "سعر", "اسعار", "ثمن", "تكلف", "كلفت", "كلفه", "غالي", "غاليه", "غلا", "رخيص", "ارخص",
        "فلوس", "مبلغ", "تخفيض", "خصم", "باهظ", "مكلف", "مبالغ فيه", "يستاهل", "تستاهل",
        "يستحق السعر", "قيمته", "عرض ممتاز", "عرض رائع", "عرض حلو", "عرض جيد",
    ],
    "delivery": [
        "توصيل", "التوصيل", "وصلني", "وصلتني", "وصلت", "وصل في", "وصل بسرعه", "وصل خلال",
        "تسليم", "استلام", "استلمت", "تغليف", "مغلف", "متاخر", "تاخير", "تاخر", "تاخرت",
        "ارامكس", "الشحنه", "شحنه", "شحن", "موعد", "مواعيد", "الطرد",
    ],
    "quality": [
        "جوده", "جودت", "خامه", "خامات", "خامت", "الخام", "صناعه", "تصنيع", "مصنوع", "متين",
        "متانه", "ضعيف", "ضعيفه", "قوي", "قويه", "قوته", "رديي", "ردي", "سيي الصنع", "تلف", "يتلف",
        "عطل", "تعطل", "خرب", "مكسور", "انكسر", "تنكسر", "يتقطع", "تقطع", "بطاري", "اداء", "الاداء",
        "يعمل", "تعمل", "يشتغل", "تشتغل", "ماتشتغل", "شغال", "سهل الاستخدام", "سهله الاستخدام",
        "سهوله", "الاستخدام", "ثابت", "ثبات", "يدوم", "تدوم", "رايحه", "ريحه", "مريح", "مريحه",
        "عملي", "عمليه", "مقاس", "حجم", "حجمها", "حجمه", "خفيف", "خفيفه", "ثقيل", "صوت", "شاشه",
        "كاميرا", "تصوير", "حمايه", "يحمي", "فعال", "فعاله", "مفيد", "مفيده", "متقن", "اتقان",
        "يشحن", "تشحن", "سرعه الجهاز", "تهنيج", "يعلق", "الذاكره", "مرن", "مرونه",
    ],
    "service": [
        "بايع", "البايع", "بايعه", "تاجر", "التاجر", "خدمه العملا", "خدمات", "تعامل", "التعامل",
        "مصداقي", "امانه", "امانت", "صدق", "سوق كوم", "سوق دوت كوم", "موقع سوق", "سوق.كوم",
        "دوت كوم", "الدعم", "ضمان", "ارجاع", "استرجاع", "استبدال", "هديه",
    ],
    "description": [
        "مطابق", "مطابقه", "يطابق", "تطابق", "متوافقه مع المعروض", "مواصفات", "المواصفات", "الوصف",
        "وصف", "الصوره", "صوره", "الصور", "اصلي", "اصليه", "تقليد", "مقلد", "مزيف", "غلط",
        "ناقص", "ناقصه", "ليس كما", "كذب", "كدب", "المذكور", "مكتوب", "مخالف", "غير مطابق",
        "اللون غير", "غير اللون", "مختلف عن",
    ],
}

# "شحن" is also phone charging; skip it when the review is about charging.
_CHARGING = re.compile(r"بطاري|شاحن|كيبل|جوال|الجهاز|اثنا الشحن|اثناء الشحن|سريع الشحن|قابل للشحن")
_CLAUSE_SPLIT = re.compile(r"[.,،؛;!؟?\n\-]+|\s(?:و?لكن|و?لاكن|بس|الا ان|الا انه|اما|رغم|مع ان|غير ان)\s")


@lru_cache(maxsize=None)
def _pattern(aspect: str) -> re.Pattern:
    stems = sorted(LEXICON[aspect], key=len, reverse=True)
    return re.compile(_PREFIX + "(?:" + "|".join(map(re.escape, stems)) + ")")


def _mentions(aspect: str, clean_text: str) -> bool:
    if not _pattern(aspect).search(clean_text):
        return False
    if aspect == "delivery":
        # Drop matches that are only the ambiguous "شحن" in a charging context.
        other = [s for s in LEXICON["delivery"] if s not in ("شحن", "شحنه", "الشحنه")]
        strict = re.compile(_PREFIX + "(?:" + "|".join(map(re.escape, other)) + ")")
        if not strict.search(clean_text) and _CHARGING.search(clean_text):
            return False
    return True


def detect(text: str) -> list:
    """Aspects mentioned in a raw review, in ASPECTS order."""
    clean = normalize(text)
    return [a for a in ASPECTS if _mentions(a, clean)]


def clauses(text: str) -> list:
    """Raw clause strings of a review, split on punctuation and contrast words."""
    t = re.sub(r"(.)\1{2,}", r"\1\1", str(text))
    t = re.sub(r"[\u064B-\u065F\u0640]", "", t)
    parts = _CLAUSE_SPLIT.split(t)
    return [p.strip() for p in parts if normalize(p)]


def aspect_sentiment(text: str, sentiment_model, details: bool = False):
    """{aspect: 'p' | 'n' | 'm'} using the clause(s) that mention each aspect.

    sentiment_model: anything with .predict(list_of_raw_texts) -> negative/neutral/positive.
    A clause predicted neutral falls back to the sentiment of the whole review.
    With details=True, also returns [(clause, prediction, [aspects])] for display.
    """
    found = detect(text)
    if not found:
        return ({}, []) if details else {}
    parts = clauses(text) or [str(text)]
    preds = sentiment_model.predict([str(text)] + parts)
    whole, preds = preds[0], preds[1:]
    out, shown = {}, []
    for part, pred in zip(parts, preds):
        shown.append((part, pred, [a for a in found if _mentions(a, normalize(part))]))
    for aspect in found:
        polar = set()
        for part, pred, aspects_here in shown:
            if aspect in aspects_here:
                pred = whole if pred == "neutral" else pred
                if pred != "neutral":
                    polar.add("p" if pred == "positive" else "n")
        if not polar and whole != "neutral":
            polar.add("p" if whole == "positive" else "n")
        out[aspect] = "m" if len(polar) == 2 else (polar.pop() if polar else "m")
    return (out, shown) if details else out
