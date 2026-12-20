"""Arabic text normalization for noisy, dialectal e-commerce reviews."""
import re

# Harakat (short vowels), shadda, sukun, tanween and Quranic marks.
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_ALEF_VARIANTS = re.compile(r"[إأآٱ]")
_URL = re.compile(r"https?://\S+|www\.\S+")
_NON_TEXT = re.compile(r"[^\w\s\u0600-\u06FF]")
_SPACES = re.compile(r"\s+")
# 3+ repeats of the same char -> 2 ("مرااااا" -> "مراا"), keeps a trace of emphasis.
_ELONGATION = re.compile(r"(.)\1{2,}")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def remove_repeated_text(text: str) -> str:
    """Collapse a review pasted several times in a row into one copy."""
    t = text.strip()
    n = len(t)
    for parts in range(5, 1, -1):
        size = n // parts
        if size < 10:
            continue
        chunk = t[:size]
        if chunk * parts == t[: size * parts] and len(t) - size * parts < parts:
            return chunk.strip()
    return t


def normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = remove_repeated_text(text)
    t = _URL.sub(" ", t)
    t = _DIACRITICS.sub("", t)
    t = t.replace(_TATWEEL, "")
    t = _ALEF_VARIANTS.sub("ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = t.translate(_ARABIC_DIGITS)
    t = _NON_TEXT.sub(" ", t)
    t = _ELONGATION.sub(r"\1\1", t)
    t = _SPACES.sub(" ", t).strip().lower()
    return t


def is_mostly_arabic(text: str, threshold: float = 0.5) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    arabic = sum("\u0600" <= c <= "\u06FF" for c in letters)
    return arabic / len(letters) >= threshold


def bert_clean(text: str) -> str:
    """Light cleanup for BERT models: keep letters as written, remove only noise.

    Same steps as the Colab fine-tuning notebook, so inference matches training.
    """
    t = remove_repeated_text(str(text))
    t = _URL.sub(" ", t)
    t = _DIACRITICS.sub("", t).replace(_TATWEEL, "")
    t = _ELONGATION.sub(r"\1\1", t)
    return " ".join(t.split())
