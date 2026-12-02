"""Optional: BLEU / chrF evaluation on FLORES-200 (needs model + internet).

Usage:  python scripts/evaluate.py --samples 30
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sacrebleu  # noqa: E402

from app.config import LANGUAGES, SUPPORTED_PAIRS  # noqa: E402
from app.engine import TranslationEngine  # noqa: E402


def load_pairs(src, tgt, n):
    from datasets import load_dataset
    s, t = LANGUAGES[src]["nllb"], LANGUAGES[tgt]["nllb"]
    ds = load_dataset("facebook/flores", f"{s}-{t}", split="dev", trust_remote_code=True)
    return [(r[f"sentence_{s}"], r[f"sentence_{t}"]) for r in ds.select(range(min(n, len(ds))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=30)
    args = ap.parse_args()

    engine = TranslationEngine()
    engine.load()
    print(f"{'pair':<8}{'BLEU':>8}{'chrF':>8}{'ms/sent':>10}")
    for src, tgt in SUPPORTED_PAIRS:
        try:
            pairs = load_pairs(src, tgt, args.samples)
        except Exception as exc:  # noqa: BLE001
            print(f"{src}->{tgt:<4} skipped ({type(exc).__name__}: {exc})")
            continue
        sources, refs = [p[0] for p in pairs], [p[1] for p in pairs]
        res = engine.translate_batch(sources, tgt, src_iso=src, protect=False)
        hyps = [r.translated_text for r in res]
        bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
        chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
        ms = sum(r.latency_ms for r in res) / len(res)
        print(f"{src}->{tgt:<4}{bleu:>8.1f}{chrf:>8.1f}{ms:>10.0f}")


if __name__ == "__main__":
    main()
