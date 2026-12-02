"""Pydantic request/response models for the REST API."""
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field

from .config import settings


class DetectionOut(BaseModel):
    iso: Optional[str]
    language: Optional[str] = None
    confidence: float
    supported: bool
    candidates: List[Tuple[str, float]] = []
    note: str = ""


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=settings.max_text_chars)
    target: str = Field(..., description="Target ISO-639-1 code, e.g. 'hi'")
    source: Optional[str] = Field(None, description="Source ISO code; auto-detected when omitted")
    protect_terms: bool = True


class BatchTranslateRequest(BaseModel):
    messages: List[str] = Field(..., min_length=1, max_length=settings.max_batch_messages)
    target: str
    source: Optional[str] = None
    protect_terms: bool = True


class DetectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=settings.max_text_chars)


class TranslationOut(BaseModel):
    source_text: str
    translated_text: str
    src_iso: str
    tgt_iso: str
    src_language: str
    tgt_language: str
    detection: DetectionOut
    num_input_tokens: int
    latency_ms: float


class BatchTranslationOut(BaseModel):
    count: int
    total_ms: float
    results: List[TranslationOut]
