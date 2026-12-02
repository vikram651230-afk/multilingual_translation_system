"""Protect non-translatable terms (error codes, URLs, emails, SKUs, handles)."""
import re
from typing import Dict, List, Tuple

_PROTECT_PATTERNS = [
    re.compile(r"https?://\S+"),                                         # URLs
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),                         # emails
    re.compile(r"\b(?:ERR|ERROR|CODE|E|SKU|ID)[-_ ]?\d{2,}\b", re.I),    # error codes
    re.compile(r"\b[A-Z]{2,}[-_]?\d+[A-Z0-9-]*\b"),                      # SKU / product ids
    re.compile(r"#\w+|@\w+"),                                            # tags / handles
]

# Pure-ASCII sentinel: NLLB's SentencePiece copies uppercase-Latin OOV tokens through
# verbatim into any target script, so the placeholder survives translation.
_SENTINEL_PREFIX = "NLLBKEEP"


def protect_terms(text: str) -> Tuple[str, Dict[str, str]]:
    """Replace protected spans with sentinels; return (masked_text, placeholder->original)."""
    spans: List[Tuple[int, int, str]] = []
    for pattern in _PROTECT_PATTERNS:
        for m in pattern.finditer(text):
            if m.group(0).strip():
                spans.append((m.start(), m.end(), m.group(0)))

    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    kept: List[Tuple[int, int, str]] = []
    for st, en, val in spans:
        if any(not (en <= k0 or st >= k1) for k0, k1, _ in kept):
            continue
        kept.append((st, en, val))

    ordered = sorted(kept, key=lambda s: s[0])
    idx_of = {(st, en): i for i, (st, en, _) in enumerate(ordered)}

    mapping: Dict[str, str] = {}
    for st, en, val in sorted(kept, key=lambda s: s[0], reverse=True):
        placeholder = f"{_SENTINEL_PREFIX}{idx_of[(st, en)]}"
        text = text[:st] + placeholder + text[en:]
        mapping[placeholder] = val
    return text, mapping


def restore_terms(text: str, mapping: Dict[str, str]) -> str:
    """Reverse :func:`protect_terms`, tolerating case/spacing the model may introduce."""
    for placeholder, original in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        digits = placeholder[len(_SENTINEL_PREFIX):]
        pat = re.compile(re.escape(_SENTINEL_PREFIX) + r"\s*" + digits + r"(?!\d)", re.I)
        text = pat.sub(lambda _m, o=original: o, text)
    return text


def postprocess(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
