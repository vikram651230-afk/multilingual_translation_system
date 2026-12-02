"""Fast tests that need no model download (engine is stubbed)."""
import os

os.environ["SKIP_MODEL_LOAD"] = "1"

import pytest
from fastapi.testclient import TestClient

from app.detection import DetectionResult, detect_language
from app.main import app
from app.protect import postprocess, protect_terms, restore_terms


# ---------------------------------------------------------------- term protection
def test_protect_and_restore_roundtrip():
    text = "Payment failed with ERR-500, see https://x.io/help or mail help@acme.com"
    masked, mapping = protect_terms(text)
    assert "ERR-500" not in masked and "https://x.io/help" not in masked
    assert restore_terms(masked, mapping) == text


def test_restore_tolerates_spacing_and_case():
    masked, mapping = protect_terms("Error ERR-500 occurred")
    garbled = masked.replace("NLLBKEEP0", "nllbkeep 0")
    assert "ERR-500" in restore_terms(garbled, mapping)


def test_sentinel_10_does_not_clobber_1():
    text = " ".join(f"ERR-{100 + i}" for i in range(12))
    masked, mapping = protect_terms(text)
    assert restore_terms(masked, mapping) == text


def test_postprocess_whitespace():
    assert postprocess("  a   b \n c ") == "a b c"


# ---------------------------------------------------------------------- detection
def test_detection_empty_defaults():
    r = detect_language("   ")
    assert r.iso == "en" and r.confidence == 0.0


def test_detection_scripts():
    assert detect_language("मेरा ऑर्डर अभी तक नहीं पहुंचा है").iso == "hi"
    assert detect_language("என் ஆர்டர் இன்னும் வரவில்லை").iso == "ta"


# --------------------------------------------------------------------- API (stub)
class FakeEngine:
    loaded = True
    device = "cpu"

    def translate(self, text, tgt, src=None, protect=True):
        return self.translate_batch([text], tgt, src, protect)[0]

    def translate_batch(self, messages, tgt, src=None, protect=True):
        from app.config import LANGUAGES
        from app.engine import TranslationResult
        if tgt not in LANGUAGES:
            raise ValueError(f"Unsupported target '{tgt}'.")
        return [TranslationResult(m, f"[{tgt}] {m}", src or "en", tgt, "x", "y",
                                  DetectionResult(src or "en", 0.99, True), 5, 1.0) for m in messages]


@pytest.fixture()
def client():
    with TestClient(app) as c:
        app.state.engine = FakeEngine()
        yield c


def test_health_and_languages(client):
    assert client.get("/api/health").json()["model_loaded"] is True
    isos = {l["iso"] for l in client.get("/api/languages").json()["languages"]}
    assert isos == {"en", "fr", "es", "hi", "ta"}


def test_translate_ok(client):
    r = client.post("/api/translate", json={"text": "Hello", "target": "hi"})
    assert r.status_code == 200 and r.json()["translated_text"] == "[hi] Hello"


def test_translate_validation(client):
    assert client.post("/api/translate", json={"text": "", "target": "hi"}).status_code == 422
    assert client.post("/api/translate", json={"text": "Hi", "target": "xx"}).status_code == 422


def test_batch_preserves_order(client):
    r = client.post("/api/translate/batch", json={"messages": ["a", "b", "c"], "target": "fr"})
    assert [x["source_text"] for x in r.json()["results"]] == ["a", "b", "c"]


def test_index_served(client):
    assert "Lexora Support Translator" in client.get("/").text
