"""FastAPI application: REST API + static web UI."""
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import LANGUAGES, SUPPORTED_PAIRS, settings
from .detection import detect_language
from .engine import TranslationEngine, TranslationResult
from .schemas import (BatchTranslateRequest, BatchTranslationOut, DetectionOut,
                      DetectRequest, TranslateRequest, TranslationOut)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("translation_system")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = TranslationEngine()
    app.state.engine = engine
    if settings.skip_model_load:
        logger.warning("SKIP_MODEL_LOAD=1 -> model not loaded (test mode).")
    else:
        engine.load()  # blocks startup until the model is ready
    yield


app = FastAPI(title="Lexora Multilingual Support Translator", version="1.0.0", lifespan=lifespan)


def _detection_out(d) -> DetectionOut:
    return DetectionOut(
        iso=d.iso, language=LANGUAGES.get(d.iso, {}).get("name"), confidence=round(d.confidence, 4),
        supported=d.supported, candidates=[(c, round(p, 4)) for c, p in d.candidates], note=d.note,
    )


def _result_out(r: TranslationResult) -> TranslationOut:
    return TranslationOut(
        source_text=r.source_text, translated_text=r.translated_text,
        src_iso=r.src_iso, tgt_iso=r.tgt_iso,
        src_language=LANGUAGES[r.src_iso]["name"], tgt_language=LANGUAGES[r.tgt_iso]["name"],
        detection=_detection_out(r.detection), num_input_tokens=r.num_input_tokens,
        latency_ms=round(r.latency_ms, 1),
    )


def _engine() -> TranslationEngine:
    engine = app.state.engine
    if not getattr(engine, "loaded", False):
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    return engine


@app.get("/api/health")
def health():
    engine = app.state.engine
    return {"status": "ok", "model": settings.model_name,
            "model_loaded": bool(getattr(engine, "loaded", False)),
            "device": getattr(engine, "device", "n/a")}


@app.get("/api/languages")
def languages():
    return {
        "languages": [{"iso": k, "name": v["name"], "nllb": v["nllb"]} for k, v in LANGUAGES.items()],
        "supported_pairs": [list(p) for p in SUPPORTED_PAIRS],
    }


@app.post("/api/detect", response_model=DetectionOut)
def detect(req: DetectRequest):
    return _detection_out(detect_language(req.text))


@app.post("/api/translate", response_model=TranslationOut)
def translate(req: TranslateRequest):
    engine = _engine()
    try:
        result = engine.translate(req.text, req.target, req.source, req.protect_terms)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc).strip("'\""))
    except Exception:  # noqa: BLE001
        logger.exception("Translation failed")
        raise HTTPException(status_code=500, detail="Translation failed. See server logs.")
    return _result_out(result)


@app.post("/api/translate/batch", response_model=BatchTranslationOut)
def translate_batch(req: BatchTranslateRequest):
    engine = _engine()
    messages = [m for m in req.messages if m and m.strip()]
    if not messages:
        raise HTTPException(status_code=422, detail="No non-empty messages supplied.")
    t0 = time.perf_counter()
    try:
        results = engine.translate_batch(messages, req.target, req.source, req.protect_terms)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc).strip("'\""))
    except Exception:  # noqa: BLE001
        logger.exception("Batch translation failed")
        raise HTTPException(status_code=500, detail="Batch translation failed. See server logs.")
    return BatchTranslationOut(count=len(results), total_ms=round((time.perf_counter() - t0) * 1000, 1),
                               results=[_result_out(r) for r in results])


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
