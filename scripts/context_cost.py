#!/usr/bin/env python
"""Cost of losing 5 s of context.

A 5 s enrollment + 0.5 s separator leaves 24.5 s of Whisper's 30 s window for audio.
This script decodes the same long-form audio with windows of each length in --windows
and reports WER, the number of windows (compute) and decode time. The difference
between 30 s and 24.5 s windows is the context cost of the prompt.

Long-form audio: whole LibriSpeech chapters (--subset, default test-clean), utterances
in order with 0.3 s pauses, up to --max-minutes per chapter. Plain Whisper is the
default model, so the number isolates the window-length effect from the conditioning.

--chunking pack (default): each window holds whole utterances, as many as fit with a
  pause at the end, so no window ends inside speech. Utterances longer than the
  smallest window are left out of every condition, so all windows see the same text.
--chunking cut: fixed-length cuts through the audio. A filled 30 s window then ends
  inside speech, and Whisper tends to drop that last stretch, which inflates the
  deletion rate at 30 s; kept only to reproduce the first measurement.

  python scripts/context_cost.py --librispeech-dir $S/LibriSpeech --out-dir results
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from transformers import WhisperFeatureExtractor, WhisperTokenizer

from tsasr import SAMPLE_RATE
from tsasr.audio import load_audio
from tsasr.evaluation import autocast
from tsasr.librispeech import index_subset
from tsasr.model import TSWhisper
from tsasr.text import corpus_scores, normalize, word_errors


PAUSE = int(0.3 * SAMPLE_RATE)


def chapters(root, subset, max_minutes, max_chapters, max_utt_sec=None):
    """Chapters as lists of (audio, text) utterances in reading order. Utterances longer
    than max_utt_sec are left out. Returns (docs, number left out)."""
    utts = index_subset(root, subset)
    by = defaultdict(list)
    for u in utts.values():
        by[(u["speaker"], u["chapter"])].append(u)
    out, skipped = [], 0
    for key in sorted(by)[:max_chapters]:
        us = sorted(by[key], key=lambda u: u["utt_id"])
        parts, total = [], 0.0
        for u in us:
            if max_utt_sec is not None and u["duration"] > max_utt_sec:
                skipped += 1
                continue
            if total + u["duration"] > max_minutes * 60:
                break
            parts.append((load_audio(u["path"]), u["text"]))
            total += u["duration"] + 0.3
        if parts:
            out.append({"id": f"{key[0]}-{key[1]}", "parts": parts, "text": " ".join(t for _, t in parts)})
    return out, skipped


def cut_windows(parts, n):
    """Fixed-length cuts through the chapter audio (utterances joined by pauses)."""
    pause = np.zeros(PAUSE, np.float32)
    audio = np.concatenate([x for a, _ in parts for x in (a, pause)])
    return [audio[s: s + n] for s in range(0, len(audio), n)]


def pack_windows(parts, n):
    """Whole utterances per window, each followed by a pause, total at most n samples."""
    pause = np.zeros(PAUSE, np.float32)
    wins, cur, used = [], [], 0
    for a, _ in parts:
        need = len(a) + PAUSE
        if cur and used + need > n:
            wins.append(np.concatenate(cur))
            cur, used = [], 0
        cur += [a, pause]
        used += need
    if cur:
        wins.append(np.concatenate(cur))
    return wins


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--librispeech-dir", required=True)
    p.add_argument("--subset", default="test-clean")
    p.add_argument("--max-minutes", type=float, default=5.0)
    p.add_argument("--max-chapters", type=int, default=87, help="test-clean has 87 chapters")
    p.add_argument("--windows", type=float, nargs="+", default=[30.0, 24.5])
    p.add_argument("--model", default="openai/whisper-small")
    p.add_argument("--ckpt", default=None, help="optional trained model, decoded without enrollment")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--chunking", default="pack", choices=["pack", "cut"])
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None
    if a.ckpt:
        model = TSWhisper.load(a.ckpt)
        name = model.cfg["model_name"]
        if model.frontend == "ssl":
            sys.exit("context_cost.py measures Whisper's 30 s window; use a Whisper-frontend model")
    else:
        model = TSWhisper(a.model, conditioning="none", use_lora=False)
        name = a.model
    model.to(device).eval()
    tok, fe = WhisperTokenizer.from_pretrained(name), WhisperFeatureExtractor.from_pretrained(name)
    max_utt = min(a.windows) - 0.3 if a.chunking == "pack" else None  # every kept utterance fits a window whole
    docs, skipped = chapters(a.librispeech_dir, a.subset, a.max_minutes, a.max_chapters, max_utt)
    results = {"model": a.ckpt or a.model, "subset": a.subset, "chunking": a.chunking, "n_docs": len(docs),
               "n_utts": sum(len(d["parts"]) for d in docs), "n_utts_left_out": skipped,
               "speech_minutes": round(sum(len(x) for d in docs for x, _ in d["parts"]) / SAMPLE_RATE / 60, 1),
               "windows": {}}
    make = pack_windows if a.chunking == "pack" else cut_windows
    for w in a.windows:
        n = int(w * SAMPLE_RATE)
        chunks = [(di, x) for di, d in enumerate(docs) for x in make(d["parts"], n)]
        hyp = defaultdict(list)
        t0 = time.time()
        for b in range(0, len(chunks), a.batch_size):
            batch = chunks[b: b + a.batch_size]
            feats = fe([c for _, c in batch], sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(device)
            with autocast(device, dtype):
                seqs = model.generate(feats)
            for (di, _), t in zip(batch, tok.batch_decode(seqs, skip_special_tokens=True)):
                hyp[di].append(t.strip())
        errs = [word_errors(normalize(d["text"]), normalize(" ".join(hyp[i]))) for i, d in enumerate(docs)]
        results["windows"][f"{w:g}"] = {"n_windows": len(chunks), "decode_sec": round(time.time() - t0, 1),
                                        **corpus_scores(errs)}
        print(json.dumps({"window_sec": w, **results["windows"][f"{w:g}"]}))
    ws = [f"{w:g}" for w in a.windows]
    if len(ws) >= 2:
        r0, r1 = results["windows"][ws[0]], results["windows"][ws[1]]
        results["cost"] = {"wer_abs_increase": round(r1["wer"] - r0["wer"], 2),
                           "window_ratio": round(r1["n_windows"] / max(r0["n_windows"], 1), 3)}
    os.makedirs(a.out_dir, exist_ok=True)
    tag = "context_cost_" + (os.path.basename(os.path.dirname(a.ckpt.rstrip("/"))) if a.ckpt else a.model.split("/")[-1])
    tag += "" if a.chunking == "cut" else "_pack"
    with open(os.path.join(a.out_dir, tag + ".json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results.get("cost", {})))


if __name__ == "__main__":
    main()
