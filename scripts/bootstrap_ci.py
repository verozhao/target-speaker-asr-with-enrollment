#!/usr/bin/env python
"""95% bootstrap confidence intervals for TS-WER and selection accuracy, and paired
comparisons of two runs on the same examples, from the .hyps.jsonl files evaluate.py
writes. Examples are resampled with replacement (corpus WER is recomputed each time).

  python scripts/bootstrap_ci.py results/A.hyps.jsonl results/B.hyps.jsonl ...
  python scripts/bootstrap_ci.py --pair results/A.hyps.jsonl results/B.hyps.jsonl
  python scripts/bootstrap_ci.py --subset-of results/dicow_libri2mix_test_clean.hyps.jsonl results/A.hyps.jsonl
      (scores A only on the examples of the --subset-of file, e.g. the DiCoW subset)

A paired difference is B minus A. It is reliable when its interval excludes 0; p is the
two-sided bootstrap p-value.
"""
import argparse
import json
import os

import numpy as np


def load(path, ids=None):
    with open(path) as f:
        recs = [json.loads(ln) for ln in f if ln.strip()]
    if ids is not None:
        recs = [r for r in recs if r["id"] in ids]
    return {r["id"]: r for r in recs}


def arrays(recs, keys):
    e = np.array([sum(recs[k]["errors_target"][x] for x in ("sub", "del", "ins")) for k in keys], dtype=np.int64)
    n = np.array([recs[k]["errors_target"]["ref_words"] for k in keys], dtype=np.int64)
    # selection counts only examples with at least two speakers to choose from (as in score())
    multi = np.array([len(recs[k].get("wer_per_speaker", [])) >= 2 for k in keys])
    follows = np.array([bool(recs[k].get("follows_enrolled")) for k in keys])
    return e, n, multi, follows


def boot_idx(n, b, seed):
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def wer(e, n, idx=None):
    if idx is None:
        return 100.0 * e.sum() / max(n.sum(), 1)
    return 100.0 * e[idx].sum(1) / np.maximum(n[idx].sum(1), 1)


def sel(multi, follows, idx=None):
    if idx is None:
        return 100.0 * follows[multi].mean() if multi.any() else float("nan")
    m = multi[idx]
    return 100.0 * (follows[idx] & m).sum(1) / np.maximum(m.sum(1), 1)


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def name(path):
    return os.path.basename(path).replace(".hyps.jsonl", "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"))
    p.add_argument("--subset-of", default=None, help="hyps file whose example ids define the subset")
    p.add_argument("--b", type=int, default=2000, help="bootstrap samples")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    ids = set(load(a.subset_of)) if a.subset_of else None

    for path in a.runs:
        recs = load(path, ids)
        keys = sorted(recs)
        e, n, multi, follows = arrays(recs, keys)
        idx = boot_idx(len(keys), a.b, a.seed)
        w_lo, w_hi = ci(wer(e, n, idx))
        s_lo, s_hi = ci(sel(multi, follows, idx))
        print(f"{name(path):70s} n={len(keys):5d}  TS-WER {wer(e, n):6.2f} [{w_lo:6.2f}, {w_hi:6.2f}]"
              f"  sel {sel(multi, follows):6.2f} [{s_lo:6.2f}, {s_hi:6.2f}]")

    for pa, pb in a.pair:
        ra, rb = load(pa, ids), load(pb, ids)
        keys = sorted(set(ra) & set(rb))
        ea, na, ma, fa = arrays(ra, keys)
        eb, nb, mb, fb = arrays(rb, keys)
        idx = boot_idx(len(keys), a.b, a.seed)
        d = wer(eb, nb, idx) - wer(ea, na, idx)
        d0 = wer(eb, nb) - wer(ea, na)
        lo, hi = ci(d)
        pval = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        ds = sel(mb, fb, idx) - sel(ma, fa, idx)
        s_lo, s_hi = ci(ds)
        print(f"{name(pb)}  minus  {name(pa)}  (n={len(keys)})\n"
              f"    TS-WER {d0:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] p={pval:.3f}"
              f"   sel {sel(mb, fb) - sel(ma, fa):+6.2f} [{s_lo:+6.2f}, {s_hi:+6.2f}]")


if __name__ == "__main__":
    main()
