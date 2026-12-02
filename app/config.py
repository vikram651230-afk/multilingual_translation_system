"""Central configuration: language registry + runtime settings (env-overridable)."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# ISO-639-1 key (what langdetect returns) -> display name + NLLB / FLORES-200 code.
LANGUAGES: Dict[str, Dict[str, str]] = {
    "en": {"name": "English", "nllb": "eng_Latn"},
    "fr": {"name": "French", "nllb": "fra_Latn"},
    "es": {"name": "Spanish", "nllb": "spa_Latn"},
    "hi": {"name": "Hindi", "nllb": "hin_Deva"},
    "ta": {"name": "Tamil", "nllb": "tam_Taml"},
}

SUPPORTED_PAIRS: List[Tuple[str, str]] = [
    ("en", "fr"), ("en", "es"), ("en", "hi"), ("en", "ta"),
    ("fr", "en"), ("es", "en"), ("hi", "en"), ("ta", "en"),
]

GLOBAL_SEED = 42


def _load_dotenv() -> None:
    """Minimal .env loader (no extra dependency)."""
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


@dataclass
class Settings:
    model_name: str = os.getenv("MODEL_NAME", "facebook/nllb-200-distilled-600M")
    device: str = os.getenv("DEVICE", "")  # resolved at model load
    max_input_tokens: int = int(os.getenv("MAX_INPUT_TOKENS", "512"))
    batch_size: int = int(os.getenv("BATCH_SIZE", "8"))
    max_text_chars: int = 5000
    max_batch_messages: int = 50
    skip_model_load: bool = os.getenv("SKIP_MODEL_LOAD", "0") == "1"  # used by tests
    generation: Dict = field(default_factory=lambda: {
        "num_beams": int(os.getenv("NUM_BEAMS", "5")),
        "max_new_tokens": int(os.getenv("MAX_NEW_TOKENS", "512")),
        "no_repeat_ngram_size": 3,
        "length_penalty": 1.0,
        "early_stopping": True,
    })


settings = Settings()
