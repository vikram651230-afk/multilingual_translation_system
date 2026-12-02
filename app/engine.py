"""NLLB translation engine: model loading, single and batch translation."""
import logging
import random
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .config import GLOBAL_SEED, LANGUAGES, settings
from .detection import DetectionResult, detect_language
from .protect import postprocess, protect_terms, restore_terms

logger = logging.getLogger("translation_system")


@dataclass
class TranslationResult:
    source_text: str
    translated_text: str
    src_iso: str
    tgt_iso: str
    src_nllb: str
    tgt_nllb: str
    detection: DetectionResult
    num_input_tokens: int
    latency_ms: float


def nllb_code(iso: str) -> str:
    if iso not in LANGUAGES:
        raise KeyError(f"Unsupported language '{iso}'. Supported: {sorted(LANGUAGES)}")
    return LANGUAGES[iso]["nllb"]


def validate_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError(f"Input must be a string, got {type(text).__name__}.")
    if not text.strip():
        raise ValueError("Input text is empty.")
    return text.strip()


class TranslationEngine:
    """Wraps the NLLB tokenizer + model. Heavy imports happen in :meth:`load`."""

    def __init__(self) -> None:
        self.tokenizer = None
        self.model = None
        self.device = "cpu"
        self.loaded = False
        # tokenizer.src_lang is shared mutable state -> serialise translation calls.
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        import numpy as np
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        random.seed(GLOBAL_SEED)
        np.random.seed(GLOBAL_SEED)
        torch.manual_seed(GLOBAL_SEED)

        self.device = settings.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        logger.info("Loading tokenizer: %s", settings.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
        logger.info("Loading model (first run downloads ~2.4 GB)...")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(settings.model_name, torch_dtype=dtype)
        self.model.to(self.device)
        self.model.eval()

        for iso in LANGUAGES:  # verify every supported language code resolves
            self._bos_id(iso)
        self.loaded = True
        logger.info("Model ready on %s (dtype=%s).", self.device, dtype)

    def _bos_id(self, tgt_iso: str) -> int:
        token = nllb_code(tgt_iso)
        tok_id = self.tokenizer.convert_tokens_to_ids(token)
        if tok_id is None or tok_id == self.tokenizer.unk_token_id:
            raise ValueError(f"Could not resolve NLLB token id for '{token}'.")
        return tok_id

    # -------------------------------------------------------------- translation
    def _generate(self, masked: List[str], src_iso: str, tgt_iso: str) -> Tuple[List[str], int]:
        import torch

        self.tokenizer.src_lang = nllb_code(src_iso)
        enc = self.tokenizer(
            masked, return_tensors="pt", padding=True, truncation=True,
            max_length=settings.max_input_tokens,
        ).to(self.device)
        with torch.inference_mode():
            gen = self.model.generate(
                **enc, forced_bos_token_id=self._bos_id(tgt_iso), **settings.generation,
            )
        return self.tokenizer.batch_decode(gen, skip_special_tokens=True), int(enc["input_ids"].shape[1])

    def translate(self, text: str, tgt_iso: str, src_iso: Optional[str] = None,
                  protect: bool = True) -> TranslationResult:
        return self.translate_batch([text], tgt_iso, src_iso, protect)[0]

    def translate_batch(self, messages: Sequence[str], tgt_iso: str,
                        src_iso: Optional[str] = None, protect: bool = True) -> List[TranslationResult]:
        if not self.loaded:
            raise RuntimeError("Model is not loaded yet.")
        if tgt_iso not in LANGUAGES:
            raise ValueError(f"Unsupported target '{tgt_iso}'. Supported: {sorted(LANGUAGES)}")
        if src_iso is not None and src_iso not in LANGUAGES:
            raise ValueError(f"Unsupported source '{src_iso}'. Supported: {sorted(LANGUAGES)}")
        if not messages:
            return []

        cleaned = [validate_text(m) for m in messages]

        # Stage 2: resolve source language per message, then group by source.
        detections: List[DetectionResult] = []
        for m in cleaned:
            if src_iso:
                detections.append(DetectionResult(src_iso, 1.0, True, note="Source language provided by caller."))
            else:
                detections.append(detect_language(m))

        groups: Dict[str, List[int]] = {}
        for i, d in enumerate(detections):
            groups.setdefault(d.iso, []).append(i)

        results: List[Optional[TranslationResult]] = [None] * len(cleaned)
        with self._lock:
            for src, indices in groups.items():
                for start in range(0, len(indices), settings.batch_size):
                    chunk = indices[start:start + settings.batch_size]
                    masked, maps = [], []
                    for i in chunk:
                        mt, mp = protect_terms(cleaned[i]) if protect else (cleaned[i], {})
                        masked.append(mt)
                        maps.append(mp)

                    t0 = time.perf_counter()
                    decoded, n_tokens = self._generate(masked, src, tgt_iso)
                    per_item_ms = (time.perf_counter() - t0) * 1000.0 / len(chunk)

                    for j, i in enumerate(chunk):
                        out = restore_terms(decoded[j], maps[j]) if protect else decoded[j]
                        results[i] = TranslationResult(
                            source_text=cleaned[i], translated_text=postprocess(out),
                            src_iso=src, tgt_iso=tgt_iso, src_nllb=nllb_code(src),
                            tgt_nllb=nllb_code(tgt_iso), detection=detections[i],
                            num_input_tokens=n_tokens, latency_ms=per_item_ms,
                        )
        return [r for r in results if r is not None]
