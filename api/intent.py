import re, hashlib, unicodedata
from typing import List

_STOPWORDS = {
    "what","is","the","a","an","in","on","at","of","to","for",
    "me","about","please","let","know","do","you","can","could",
    "tell","give","show",
}
GENERIC_INTENT = {
    "capital","define","definition","meaning","explain","describe",
    "who","what","where","when","why","how","latest","today","now"
}
_CONTRACTIONS = {
    "what's": "what is",
    "it's": "it is",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "can't": "cannot",
    "don't": "do not",
}

def normalize_unicode(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return s.replace("\u00A0", " ").replace("\u202F", " ")

def normalize_prompt(p: str) -> str:
    p = normalize_unicode(p)
    return " ".join(p.strip().lower().split())

def _expand_contractions(text: str) -> str:
    t = text
    for k, v in _CONTRACTIONS.items():
        t = t.replace(k, v)
    t = re.sub(r"\b(\w+)'s\b", r"\1", t)
    return t

def canonicalize_for_cache(p: str, clazz: str) -> str:
    t = _expand_contractions(normalize_unicode(p).lower())
    if clazz == "time_sensitive":
        t = re.sub(r"[^a-z0-9\s]", " ", t)
        toks = [w for w in t.split() if w and w not in _STOPWORDS]
        toks.sort()
        return " ".join(toks)
    else:
        t = re.sub(r"\s+", " ", re.sub(r"[^\S\r\n]+", " ", t)).strip()
        return t

def classify_intent(norm: str) -> str:
    time_sensitive_keywords = ["today","now","price","weather","score","breaking","current","latest"]
    return "time_sensitive" if any(x in norm for x in time_sensitive_keywords) else "evergreen"

def cache_key(canonical_prompt: str, model_ver: str = "router-v1", clazz: str = "evergreen") -> str:
    h = hashlib.sha1(canonical_prompt.encode("utf-8")).hexdigest()[:20]
    return f"cache:{model_ver}:{clazz}:{h}"

def _tokenize_basic(text: str) -> List[str]:
    t = re.sub(r"[^a-z0-9\s]+", " ", text.lower())
    return [w for w in t.split() if w]

def distinctive_tokens(text: str) -> set:
    toks = _tokenize_basic(text)
    return {w for w in toks if w not in _STOPWORDS and w not in GENERIC_INTENT}