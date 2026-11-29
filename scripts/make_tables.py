#!/usr/bin/env python
"""Write the final result tables (CSV + Markdown) from a results folder.

Reads the *.summary.json and *.compare.json files that evaluate.py and
compare_outputs.py write, and the *.hyps.jsonl files for 95% bootstrap intervals
and paired comparisons when they are present. Only numbers go into the tables:
no paths and no hypotheses.

  python scripts/make_tables.py --results results --out final_results
"""
import argparse
import csv
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("bci", os.path.join(HERE, "bootstrap_ci.py"))
bci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bci)

SYSTEMS = [  # (run tag, display name)
    ("whisper_mixture", "Whisper zero-shot, mixture only"),
    ("whisper_prefix", "Whisper zero-shot, untrained audio prefix"),
    ("whisper_source", "Whisper zero-shot, clean target source (topline)"),
    ("none-best", "No conditioning + LoRA"),
    ("spk_wavlm-best", "WavLM x-vector + LoRA"),
    ("prefix-best", "Audio prefix + LoRA, fixed 5 s"),
    ("prefix_len1to10-best", "Audio prefix + LoRA, random 1-10 s (main)"),
    ("prefix_len1to10_rank-best", "Main + ranking loss"),
    ("prefix_len1to10_3spk-best", "Main + 30% three-speaker mixtures"),
    ("ami_ft-best", "Main + AMI fine-tuning"),
    ("prefix_fullft-best", "Audio prefix + full fine-tuning, fixed 5 s"),
    ("wavlm-best", "WavLM front-end + full fine-tuning, fixed 5 s"),
]
TRAINED = [s for s in SYSTEMS if s[0].endswith("-best")]
L2, L3 = "libri2mix_test_clean_target_enr5s", "libri3mix_test_clean_target_enr5s"
AS = "ami_test_clean_target_enr5s_enrollfullboth"
AO = "ami_test_clean_target_enr5s_other_session_enrollfullboth"
AA = "ami_test_clean_target_enr5s"


class Results:
    def __init__(self, root, b, seed):
        self.root, self.b, self.seed = root, b, seed

    def summary(self, tag):
        p = os.path.join(self.root, tag + ".summary.json")
        return json.load(open(p)) if os.path.exists(p) else None

    def hyps(self, tag):
        p = os.path.join(self.root, tag + ".hyps.jsonl")
        return p if os.path.exists(p) else None

    def machine(self, tag):
        s = self.summary(tag)
        if not s:
            return ""
        return "cloud" if "/pack/" in s["system"] else "cluster" if "/work/" in s["system"] else "zero-shot"

    def wer(self, tag):
        s = self.summary(tag)
        return float(s["ts"]["wer"]) if s else None

    def sel(self, tag):
        s = self.summary(tag)
        return float(s["selection_acc"]) if s else None

    def ci(self, tag, ids=None):
        p = self.hyps(tag)
        if not p:
            return None
        recs = bci.load(p, ids)
        keys = sorted(recs)
        e, n, m, f = bci.arrays(recs, keys)
        idx = bci.boot_idx(len(keys), self.b, self.seed)
        lo, hi = bci.ci(bci.wer(e, n, idx))
        return {"n": len(keys), "wer": float(bci.wer(e, n)), "lo": float(lo), "hi": float(hi),
                "sel": float(bci.sel(m, f))}

    def pair(self, ta, tb, ids=None):
        pa, pb = self.hyps(ta), self.hyps(tb)
        if not (pa and pb):
            return None
        ra, rb = bci.load(pa, ids), bci.load(pb, ids)
        keys = sorted(set(ra) & set(rb))
        ea, na, _, _ = bci.arrays(ra, keys)
        eb, nb, _, _ = bci.arrays(rb, keys)
        idx = bci.boot_idx(len(keys), self.b, self.seed)
        d = bci.wer(eb, nb, idx) - bci.wer(ea, na, idx)
        lo, hi = bci.ci(d)
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        return {"n": len(keys), "diff": float(bci.wer(eb, nb) - bci.wer(ea, na)), "lo": float(lo),
                "hi": float(hi), "p": float(p), "clear": "yes" if lo > 0 or hi < 0 else "no"}

    def switch(self, run, corpus="libri2mix"):
        p = os.path.join(self.root, f"{run}_{corpus}_test_clean_interferer_enr5s__vs__{run}_{corpus}_test_clean_target_enr5s.compare.json")
        return json.load(open(p)) if os.path.exists(p) else None


def fmt(v, nd=1):
    """Round once, at output time (values are kept unrounded until here)."""
    return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def write(out, name, title, note, header, rows):
    digits = [3 if h == "p" else None for h in header]  # p-values keep 3 decimals everywhere
    with open(os.path.join(out, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[fmt(c, d or 2) for c, d in zip(r, digits)] for r in rows])
    md = [f"## {title}", "", note, "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(fmt(c, d or 1) for c, d in zip(r, digits)) + " |" for r in rows]
    return "\n".join(md) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="final_results")
    p.add_argument("--b", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = Results(a.results, a.b, a.seed)
    md = []

    rows = []
    for run, name in SYSTEMS:
        c2 = R.ci(f"{run}_{L2}") or {}
        sw = R.switch(run)
        rows.append([name, R.wer(f"{run}_{L2}"), c2.get("lo"), c2.get("hi"), R.sel(f"{run}_{L2}"),
                     R.wer(f"{run}_{L3}"), R.sel(f"{run}_{L3}"),
                     R.wer(f"{run}_{AS}"), R.wer(f"{run}_{AO}"), R.wer(f"{run}_{AA}"),
                     sw["switch_rate"] if sw else None, R.machine(f"{run}_{L2}")])
    md.append(write(a.out, "main", "Main results",
                    "TS-WER (%) and selection accuracy (%) with a 5 s enrollment. Libri2Mix: 6,000 test examples, "
                    "Libri3Mix: 9,000 (three speakers; only the three-speaker-training row saw three-speaker mixtures), "
                    "AMI: 1,779 windows where both enrollments "
                    "reach 5 s (same session / other session), and all 2,676 windows. Switch: % of outputs that "
                    "follow the other speaker when the two enrollments are swapped. 95% bootstrap interval for Libri2Mix.",
                    ["system", "L2 TS-WER", "L2 CI low", "L2 CI high", "L2 sel", "L3 TS-WER", "L3 sel",
                     "AMI same", "AMI other", "AMI all", "switch", "ran on"], rows))

    rows = []
    for run, name in TRAINED:
        sels = [R.sel(f"{run}_libri2mix_test_clean_{m}_enr5s") for m in ("target", "silence", "other", "none")]
        sw = R.switch(run)
        rows.append([name] + sels + [sw["identical_rate"] if sw else None, sw["switch_rate"] if sw else None])
    md.append(write(a.out, "controls", "Enrollment controls (Libri2Mix)",
                    "Selection accuracy (%) with the target's enrollment, digital silence, a speaker absent from the "
                    "mixture, and no enrollment. 50% is chance. Identical: % of outputs unchanged when the enrollment "
                    "is swapped to the other speaker.",
                    ["system", "target", "silence", "absent speaker", "no enrollment", "identical after swap", "switch"], rows))

    rows = []
    for run, name in TRAINED:
        rows.append([name] + [R.wer(f"{run}_libri2mix_test_clean_target_enr{d}s_fit10") for d in (1, 2, 5, 10)])
    md.append(write(a.out, "enrollment_length", "Enrollment length (Libri2Mix)",
                    "TS-WER (%) on the 5,996 test examples that fit a 10 s enrollment.",
                    ["system", "1 s", "2 s", "5 s", "10 s"], rows))

    rows = []
    for run, name in TRAINED:
        rows.append([name] + [R.wer(f"{run}_libri2mix_test_enroll_perturbed_target_enr5s_snr{s}") for s in (20, 10, 5, 0)])
    md.append(write(a.out, "enrollment_noise", "Enrollment quality (Libri2Mix)",
                    "TS-WER (%) when only the enrollment gets noise (held-out WHAM! noise) and reverberation "
                    "(held-out rooms) at the given SNR. The mixture stays clean.",
                    ["system", "SNR 20 dB", "SNR 10 dB", "SNR 5 dB", "SNR 0 dB"], rows))

    conds = [("clean", "clean_target_enr5s"), ("noisy enrollment", "enroll_perturbed_target_enr5s_snr5"),
             ("noisy mixture", "mix_perturbed_target_enr5s_snr5"), ("both noisy", "both_perturbed_target_enr5s_snr5")]
    rows = []
    for fam, base in (("random 1-10 s", "prefix_len1to10"), ("fixed 5 s", "prefix")):
        for aug, suffix in (("none", ""), ("mixture only", "_aug_mix_only"), ("both, shared room", "_aug_both_shared"),
                            ("both, independent rooms", "_aug_both_indep")):
            run = f"{base}{suffix}-best"
            row = [fam, aug]
            for _, t in conds:
                c = R.ci(f"{run}_libri2mix_test_{t}") or {}
                row += [c.get("wer", R.wer(f"{run}_libri2mix_test_{t}")), c.get("lo"), c.get("hi")]
            rows.append(row)
    hdr = ["recipe", "augmentation"]
    for c, _ in conds:
        hdr += [c, f"{c} CI low", f"{c} CI high"]
    md.append(write(a.out, "augmentation", "Training augmentation (Libri2Mix)",
                    "TS-WER (%) with 95% bootstrap intervals. Test noise and rooms are held out from training. "
                    "Noisy conditions use 5 dB SNR plus reverberation.", hdr, rows))

    M, Fx = "prefix_len1to10-best", "prefix-best"
    comps = [
        ("random vs fixed enrollment length", f"{Fx}_{L2}", f"{M}_{L2}"),
        ("main vs x-vector baseline", f"spk_wavlm-best_{L2}", f"{M}_{L2}"),
        ("ranking loss vs main, Libri2Mix", f"{M}_{L2}", f"prefix_len1to10_rank-best_{L2}"),
        ("ranking loss vs main, Libri3Mix", f"{M}_{L3}", f"prefix_len1to10_rank-best_{L3}"),
        ("ranking loss vs main, AMI same session", f"{M}_{AS}", f"prefix_len1to10_rank-best_{AS}"),
        ("three-speaker training vs main, Libri3Mix", f"{M}_{L3}", f"prefix_len1to10_3spk-best_{L3}"),
        ("three-speaker training vs main, Libri2Mix", f"{M}_{L2}", f"prefix_len1to10_3spk-best_{L2}"),
        ("three-speaker training vs main, AMI same session", f"{M}_{AS}", f"prefix_len1to10_3spk-best_{AS}"),
        ("full fine-tuning vs LoRA (fixed 5 s)", f"{Fx}_{L2}", f"prefix_fullft-best_{L2}"),
        ("WavLM front-end vs full fine-tuning, Libri2Mix", f"prefix_fullft-best_{L2}", f"wavlm-best_{L2}"),
        ("WavLM front-end vs full fine-tuning, Libri3Mix", f"prefix_fullft-best_{L3}", f"wavlm-best_{L3}"),
        ("WavLM front-end vs full fine-tuning, AMI same session", f"prefix_fullft-best_{AS}", f"wavlm-best_{AS}"),
        ("AMI fine-tuning vs main, AMI same session", f"{M}_{AS}", f"ami_ft-best_{AS}"),
        ("AMI fine-tuning vs main, Libri2Mix", f"{M}_{L2}", f"ami_ft-best_{L2}"),
    ]
    for run, name in (("prefix_len1to10-best", "main"), ("ami_ft-best", "AMI fine-tuned"),
                      ("prefix-best", "fixed 5 s"), ("spk_wavlm-best", "x-vector")):
        comps.append((f"other vs same session enrollment, AMI ({name})", f"{run}_{AS}", f"{run}_{AO}"))
    for fam, base in (("random", "prefix_len1to10"), ("fixed", "prefix")):
        for c, t in conds[1:]:
            test = f"libri2mix_test_{t}"
            comps += [(f"[{fam}] mixture-only augmentation vs none, {c}", f"{base}-best_{test}", f"{base}_aug_mix_only-best_{test}"),
                      (f"[{fam}] independent vs shared room, {c}", f"{base}_aug_both_shared-best_{test}", f"{base}_aug_both_indep-best_{test}")]
        comps.append((f"[{fam}] independent-room augmentation vs none, clean", f"{base}-best_{L2}", f"{base}_aug_both_indep-best_{L2}"))
    rows = []
    for label, ta, tb in comps:
        r = R.pair(ta, tb)
        if r:
            same = R.machine(ta) == R.machine(tb)
            rows.append([label, r["diff"], r["lo"], r["hi"], r["p"], r["clear"], r["n"], "yes" if same else "no"])
    md.append(write(a.out, "comparisons", "Paired comparisons",
                    "Second system minus first, in TS-WER points (negative = second is better), with a paired 95% "
                    "bootstrap interval over the same test examples. 'clear' = the interval excludes 0. When the two "
                    "systems were scored on different machines, add about 0.3 points (Libri) or 1 point (AMI) of "
                    "measurement noise: the same model differed by that much between the two machines.",
                    ["comparison", "difference", "CI low", "CI high", "p", "clear", "n", "same machine"], rows))

    dic = R.hyps("dicow_libri2mix_test_clean")
    if dic:
        ids = set(bci.load(dic))
        d = R.ci("dicow_libri2mix_test_clean")
        rows = [["DiCoW v3.2 (oracle diarization, large-v3-turbo)", d["wer"], d["lo"], d["hi"], d["sel"]]]
        for run, name in TRAINED:
            c = R.ci(f"{run}_{L2}", ids)
            if c:
                rows.append([name, c["wer"], c["lo"], c["hi"], c["sel"]])
        md.append(write(a.out, "dicow_subset", "Comparison with DiCoW on the same examples",
                        f"TS-WER (%) and selection accuracy (%) on the {d['n']} Libri2Mix test examples DiCoW was run on. "
                        "DiCoW gets oracle diarization masks and has Libri2Mix in its training data.",
                        ["system", "TS-WER", "CI low", "CI high", "sel"], rows))

    if R.hyps("dicow_ami_test_clean"):
        sub = R.hyps(f"{M}_{AS}")
        sub_ids = set(bci.load(sub)) if sub else None
        d_all = R.ci("dicow_ami_test_clean")
        d_sub = R.ci("dicow_ami_test_clean", sub_ids) if sub_ids else {}
        rows = [["DiCoW v3.2 (oracle diarization, large-v3-turbo)", d_all["wer"], d_all["lo"], d_all["hi"],
                 d_sub.get("wer"), d_sub.get("lo"), d_sub.get("hi"), d_all["sel"]]]
        for run, name in [SYSTEMS[0]] + TRAINED:
            c_all, c_sub = R.ci(f"{run}_{AA}") or {}, R.ci(f"{run}_{AS}") or {}
            rows.append([name, c_all.get("wer"), c_all.get("lo"), c_all.get("hi"),
                         c_sub.get("wer"), c_sub.get("lo"), c_sub.get("hi"), c_all.get("sel")])
        md.append(write(a.out, "dicow_ami", "Comparison with DiCoW on AMI",
                        f"TS-WER (%) on all {d_all['n']:,} AMI test windows and on the {d_sub.get('n', 0):,} windows of the "
                        "same/other-session comparison (our systems with a same-session enrollment there), with 95% "
                        "bootstrap intervals; selection accuracy (%) on all windows. DiCoW gets oracle diarization from "
                        "the word timings and has AMI in its training data; our systems get only the enrollment.",
                        ["system", "all windows", "all CI low", "all CI high", "1,779 windows", "1,779 CI low",
                         "1,779 CI high", "sel (all)"], rows))

    b = f"{M}_{L2}"
    rows = [["mixture at the usual position", R.wer(b + "_fit10")],
            ["whole input shifted 2 s later", R.wer(b + "_fit10_lead2")],
            ["whole input shifted 5 s later", R.wer(b + "_fit10_lead5")],
            ["enrollment after the mixture", R.wer(b + "_suffix")],
            ["enrollment + text prompt", R.wer(b + "_textprompt")]]
    md.append(write(a.out, "position_and_prompt", "Position and text prompt (main model, Libri2Mix)",
                    "TS-WER (%). The first three rows use the 5,996 examples that fit a 10 s enrollment.",
                    ["test", "TS-WER"], rows))

    rows = []
    for tag, label in (("context_cost_whisper-small_pack", "whole utterances per window"),
                       ("context_cost_whisper-small", "fixed cuts (window can end inside speech)")):
        pth = os.path.join(a.results, tag + ".json")
        if os.path.exists(pth):
            cc = json.load(open(pth))
            for w, r in cc["windows"].items():
                rows.append([label, w, r["n_windows"], float(r["wer"]), float(r["del_rate"]), float(r["decode_sec"])])
    if rows:
        md.append(write(a.out, "context_cost", "Cost of losing 5 s of context",
                        "Plain Whisper-small on long LibriSpeech test-clean chapters, decoded in windows of 30 s and "
                        "24.5 s (the room left next to a 5 s enrollment and 0.5 s separator).",
                        ["windowing", "window (s)", "windows", "WER", "deletions", "decode s"], rows))

    with open(os.path.join(a.out, "tables.md"), "w") as f:
        f.write("# Final result tables\n\nGenerated by `scripts/make_tables.py`. CSV versions sit next to this file.\n\n")
        f.write("\n".join(md))
    print(f"wrote {len(md)} tables to {a.out}")


if __name__ == "__main__":
    main()
