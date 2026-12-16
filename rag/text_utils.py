"""Normalisation / tokenisation / racinisation légère de l'arabe + score d'ancrage."""
from __future__ import annotations

import re
import unicodedata

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_TOKEN = re.compile(r"[\u0621-\u064A]+|[a-zA-Z\u00C0-\u017F]+|\d+")
_SENT_SPLIT = re.compile(r"(?<=[\.\!\?؟؛])\s+|\n+")
_CITATION = re.compile(r"\[\d+(?:\s*[,،]\s*\d+)*\]")

NO_ANSWER = "لا تتوفر في الوثائق المقدمة معلومات كافية للإجابة عن هذا السؤال."


def normalize_ar(text: str, aggressive: bool = True) -> str:
    """Normalise le texte arabe (NFKC, diacritiques, tatweel, alef, ya, chiffres...)."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)          # formes de présentation -> lettres de base
    text = _DIACRITICS.sub("", text).replace("\u0640", "")
    text = re.sub("[إأآٱ]", "ا", text).replace("ى", "ي")
    if aggressive:
        text = text.replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = text.translate(_DIGITS).lower()
    return re.sub(r"[ \t\u00a0]+", " ", text).strip()


_STOP_RAW = """
في من على الى إلى عن ان أن إن أنّ كان كانت يكون تكون هذا هذه ذلك تلك هو هي هم هن هما نحن انا أنا انت أنت
التي الذي الذين اللذان اللتان اللاتي ما ماذا لا لم لن لما قد ثم او أو و كل بعض غير بين عند عندما حيث اذا إذا
اذ إذ بعد قبل خلال حتى كما كذلك ايضا أيضا فقط اي أي لكن بل مع منذ لدى لدي لهذا بما فيما عليه عليها به بها
له لها فيه فيها منه منها اليه اليها ضد وفق طبقا حسب بموجب نحو دون سوى هناك هنا قال يتم تم يمكن
le la les de des du un une et en au aux que qui dans pour par sur est sont ou ce cette ces se sa son ses
"""
_STOP = {normalize_ar(w) for w in _STOP_RAW.split()}

_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
_SUFFIXES = ("ات", "ون", "ين", "ان", "ها", "هم", "يه", "ه")


def light_stem(tok: str) -> str:
    if not tok.isascii() and len(tok) > 3:
        for p in _PREFIXES:
            if tok.startswith(p) and len(tok) - len(p) >= 3:
                tok = tok[len(p):]
                break
        for s in _SUFFIXES:
            if tok.endswith(s) and len(tok) - len(s) >= 3:
                tok = tok[: -len(s)]
                break
    return tok


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text)


def analyze_word(text: str) -> list[str]:
    """Analyseur TF-IDF (mots) : normalisation -> tokens -> sans mots vides -> racine légère."""
    out = []
    for t in tokenize(normalize_ar(text)):
        if t in _STOP or (len(t) < 2 and not t.isdigit()):
            continue
        out.append(light_stem(t))
    return out


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]


# --------------------------------------------------------------------------------------
# Nettoyage PDF : texte arabe inversé (extraction visuelle) et en-têtes répétés
# --------------------------------------------------------------------------------------
_COMMON = ("من", "في", "على", "أن", "ان", "عن", "التي", "الذي", "إلى", "الى")


def fix_reversed_arabic(text: str) -> str:
    """Détecte un texte arabe extrait à l'envers (mots/lettres inversés) et le remet à l'endroit."""
    ar = len(re.findall(r"[\u0600-\u06FF]", text))
    if ar < 80:
        return text
    words = text.split()
    straight = sum(1 for w in words if w in _COMMON)
    reverse = sum(1 for w in words if w[::-1] in _COMMON and w not in _COMMON)
    if reverse > straight * 1.5 and reverse >= 5:
        lines = [" ".join(w[::-1] for w in reversed(l.split())) for l in text.split("\n")]
        return "\n".join(lines)
    return text


def unwrap_lines(text: str, min_line: int = 50, max_len: int = 300) -> str:
    """Recolle les lignes coupées par la mise en page (≈80 car.) en pseudo-phrases d'au plus ~300 car.
    Les lignes courtes (titres, « رقم 270 », dates) restent séparées."""
    out: list[str] = []
    for line in text.split("\n"):
        l = line.strip()
        if not l:
            continue
        if out and min_line <= len(out[-1]) < max_len and not re.search(r"[\.\!\?؟؛:]$", out[-1]):
            out[-1] += " " + l
        else:
            out.append(l)
    return "\n".join(out)


def strip_repeated_lines(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Supprime en-têtes/pieds de page répétés et numéros de page isolés."""
    if len(pages) >= 4:
        from collections import Counter

        cnt = Counter()
        for _, t in pages:
            for l in {x.strip() for x in t.split("\n") if x.strip()}:
                cnt[l] += 1
        repeated = {l for l, c in cnt.items() if c >= max(3, 0.4 * len(pages)) and len(l) < 120}
    else:
        repeated = set()
    out = []
    for p, t in pages:
        lines = [l for l in t.split("\n") if l.strip() and l.strip() not in repeated
                 and not re.fullmatch(r"[\-\s\d٠-٩]{1,6}", l.strip())]
        out.append((p, "\n".join(lines)))
    return out


# --------------------------------------------------------------------------------------
# Ancrage (faithfulness) : part des termes de la réponse présents dans le contexte
# --------------------------------------------------------------------------------------
def content_tokens(text: str) -> list[str]:
    return analyze_word(_CITATION.sub(" ", text))


def grounding(answer: str, contexts: list[str]) -> tuple[float | None, list[str]]:
    """Retourne (score global 0-1, phrases insuffisamment appuyées par le contexte)."""
    if NO_ANSWER in answer or not answer.strip():
        return None, []
    ctx = set()
    for c in contexts:
        ctx.update(content_tokens(c))
    toks = content_tokens(answer)
    if not toks:
        return None, []
    score = sum(1 for t in toks if t in ctx) / len(toks)
    weak = []
    for s in split_sentences(_CITATION.sub("", answer)):
        st = content_tokens(s)
        if len(st) >= 3 and sum(1 for t in st if t in ctx) / len(st) < 0.5:
            weak.append(s)
    return round(score, 3), weak
