<<<<<<< HEAD
# Multilingual translation system

End-to-end web application built from the `Multilingual_Translation_System.ipynb` notebook.
Model: `facebook/nllb-200-distilled-600M` (inference only, no training required).
Pairs: English <-> French, Spanish, Hindi, Tamil. Source language is auto-detected.

## Features
- Web UI (type text, pick languages, translate, copy, batch mode)
- REST API with automatic Swagger docs at `/docs`
- Language detection with confidence and code-switching note
- Protection of error codes, URLs, emails, SKUs and @handles during translation
- Batch translation grouped by source language
- Unit tests that run without downloading the model

## Project layout
```
app/        config, detection, protect (term masking), engine (NLLB), schemas, main (FastAPI)
static/     index.html (web UI)
tests/      test_app.py
scripts/    evaluate.py (optional BLEU / chrF on FLORES-200)
run.py      starts the server
```

## Run in VS Code (Windows)
1. Unzip, then File > Open Folder... > `multilingual_translation_system`.
2. Open a terminal (Ctrl+`) and create the environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   macOS / Linux: `source .venv/bin/activate`.
   If your machine has an NVIDIA GPU, install the CUDA build of PyTorch first from pytorch.org.
3. Press F5 and choose **Run Translator App** (or run `python run.py`).
4. The first start downloads the model (about 2.4 GB) and loads it. Wait for
   `Model ready on cpu` in the terminal, then open http://127.0.0.1:8000
5. Press Ctrl+Shift+P > "Python: Select Interpreter" and pick `.venv` if VS Code does not.

## API examples
```
curl -X POST http://127.0.0.1:8000/api/translate -H "Content-Type: application/json" \
  -d "{\"text\": \"My payment failed with error ERR-500\", \"target\": \"hi\"}"

curl -X POST http://127.0.0.1:8000/api/translate/batch -H "Content-Type: application/json" \
  -d "{\"messages\": [\"Where is my refund?\", \"Reset my password\"], \"target\": \"fr\"}"
```
Endpoints: `GET /api/health`, `GET /api/languages`, `POST /api/detect`,
`POST /api/translate`, `POST /api/translate/batch`.

## Tests and evaluation
```
pytest -v                          # fast, no model needed
python scripts/evaluate.py --samples 30   # BLEU / chrF (downloads FLORES-200)
```

## Configuration
Copy `.env.example` to `.env` to change the model, device, beam count or batch size.

## Troubleshooting
- Slow first start: model download and load. Later starts reuse the cached model.
- CPU is slow for long text: lower `NUM_BEAMS` to 2 in `.env`.
- `trust_remote_code` error in evaluate.py: FLORES loading depends on your `datasets` version;
  the pipeline is unaffected, only the optional script.
- Hindi/Tamil showing as boxes: install a Noto/Nirmala UI font (Windows 10+ includes them).
=======
# multilingual_translation_system
>>>>>>> c56d63245fa88bafe2d8a43d3c50591a9b28b964
