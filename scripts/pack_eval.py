#!/usr/bin/env python
"""Copy what a set of evaluations needs into one folder, to run them on another machine:
test manifests, the audio they reference, the noise/RIR test lists with their audio,
and trained checkpoints. Copied manifests and lists use the placeholder @PACK@ for the
folder; on the other machine run  python scripts/pack_eval.py --relocate PACK_DIR

  python scripts/pack_eval.py --data-dir $DATA --exp-dir $EXP --out /path/to/pack \\
      --manifests libri2mix_test libri3mix_test ami_test --ckpts prefix_len1to10 none spk_wavlm prefix
Then on the other machine, with DATA=PACK/data EXP=PACK/exp RESULTS=PACK/results in
config.local.sh, the usual stages work, e.g.  bash scripts/run.sh eval $EXP/prefix_len1to10/best
Re-running skips files that are already copied. --dry-run only reports the size.
"""
import argparse
import json
import os
import shutil
import sys

TOKEN = "@PACK@"
LISTS = ("noise_test.txt", "rir_test.txt")


def packed(path):
    return f"{TOKEN}/audio/{path.lstrip('/')}"


def rewrite(obj, wanted):
    """Swap every audio path of a manifest record (mixture, enrollments) for its packed
    path. Clean sources stay as they are: evaluations of trained models never load them."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("mixture", "path") and isinstance(v, str) and v.startswith("/"):
                wanted.add(v)
                out[k] = packed(v)
            elif k == "sources":
                out[k] = v
            else:
                out[k] = rewrite(v, wanted)
        return out
    if isinstance(obj, list):
        return [rewrite(v, wanted) for v in obj]
    return obj


def relocate(pack):
    pack = os.path.abspath(pack)
    n = 0
    for root, _, files in os.walk(os.path.join(pack, "data")):
        for f in files:
            if f.endswith((".jsonl", ".txt")):
                p = os.path.join(root, f)
                s = open(p).read()
                if TOKEN in s:
                    open(p, "w").write(s.replace(TOKEN, pack))
                    n += 1
    print(f"relocated {n} files to {pack}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--relocate", default=None, help="fix the paths of an unpacked folder and exit")
    p.add_argument("--data-dir")
    p.add_argument("--exp-dir")
    p.add_argument("--out")
    p.add_argument("--manifests", nargs="*", default=["libri2mix_test", "libri3mix_test", "ami_test"])
    p.add_argument("--ckpts", nargs="*", default=[], help="run names under --exp-dir (their best/ is copied)")
    p.add_argument("--no-aug", action="store_true", help="skip the noise/RIR test lists")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.relocate:
        return relocate(a.relocate)
    if not (a.data_dir and a.exp_dir and a.out):
        sys.exit("--data-dir, --exp-dir and --out are required")

    wanted, manifests, lists = set(), {}, {}
    for m in a.manifests:
        src = os.path.join(a.data_dir, m + ".jsonl")
        with open(src) as f:
            manifests[m] = [json.dumps(rewrite(json.loads(ln), wanted)) for ln in f if ln.strip()]
    if not a.no_aug:
        for name in LISTS:
            src = os.path.join(a.data_dir, "aug", name)
            rows = []
            for ln in open(src):
                if not ln.strip():
                    continue
                parts = ln.rstrip("\n").split("\t")
                wanted.add(parts[-1])
                rows.append("\t".join(parts[:-1] + [packed(parts[-1])]))
            lists[name] = rows
    missing = [w for w in wanted if not os.path.exists(w)]
    if missing:
        sys.exit(f"{len(missing)} audio files not found, e.g. {missing[0]}")
    ckpts = {c: os.path.join(a.exp_dir, c, "best") for c in a.ckpts}
    for c, d in ckpts.items():
        if not os.path.isdir(d):
            sys.exit(f"no checkpoint {d}")
    size = sum(os.path.getsize(w) for w in wanted)
    size += sum(os.path.getsize(os.path.join(r, f)) for d in ckpts.values() for r, _, fs in os.walk(d) for f in fs)
    print(f"{len(wanted)} audio files, {len(ckpts)} checkpoints, {size / 1e9:.1f} GB")
    if a.dry_run:
        return

    os.makedirs(os.path.join(a.out, "data", "aug"), exist_ok=True)
    for i, w in enumerate(sorted(wanted)):
        dst = os.path.join(a.out, "audio", w.lstrip("/"))
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(w):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(w, dst)
        if (i + 1) % 2000 == 0:
            print(f"  copied {i + 1}/{len(wanted)}", flush=True)
    for m, rows in manifests.items():
        with open(os.path.join(a.out, "data", m + ".jsonl"), "w") as f:
            f.write("\n".join(rows) + "\n")
    for name, rows in lists.items():
        with open(os.path.join(a.out, "data", "aug", name), "w") as f:
            f.write("\n".join(rows) + "\n")
    for c, d in ckpts.items():
        dst = os.path.join(a.out, "exp", c, "best")
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(d, dst)
    os.makedirs(os.path.join(a.out, "results"), exist_ok=True)
    print(f"done: {a.out}  (on the other machine: python scripts/pack_eval.py --relocate <folder>)")


if __name__ == "__main__":
    main()
