"""Source-language detection with confidence reporting and graceful fallback."""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from langdetect import DetectorFactory, LangDetectException, detect_langs

from .config import GLOBAL_SEED, LANGUAGES

DetectorFactory.seed = GLOBAL_SEED  # langdetect is randomised by default


@dataclass
class DetectionResult:
    iso: Optional[str]
    confidence: float
    supported: bool
    candidates: List[Tuple[str, float]] = field(default_factory=list)
    note: str = ""


def detect_language(text: str, default_iso: str = "en") -> DetectionResult:
    """Detect the language of ``text``. Never raises for bad input."""
    if not text or not text.strip():
        return DetectionResult(default_iso, 0.0, True, note="Empty input; used default.")
    try:
        ranked = detect_langs(text)
    except LangDetectException:
        return DetectionResult(default_iso, 0.0, True, note="Detector could not decide; used default.")

    candidates = [(c.lang, float(c.prob)) for c in ranked]
    top_iso, top_prob = candidates[0]

    if top_iso not in LANGUAGES:
        return DetectionResult(
            default_iso, top_prob, False, candidates,
            f"Detected '{top_iso}' is unsupported; defaulted to '{default_iso}'.",
        )

    note = ""
    if len(candidates) > 1 and candidates[1][1] > 0.30:
        note = f"Possible code-switching: also detected '{candidates[1][0]}' (p={candidates[1][1]:.2f})."
    return DetectionResult(top_iso, top_prob, True, candidates, note)
