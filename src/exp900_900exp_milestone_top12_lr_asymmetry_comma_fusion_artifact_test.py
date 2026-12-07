#!/usr/bin/env python3
"""
Exp900 ([Hole L4-2 — 900-Experiment Milestone]): Is MS 408's Strong Top-Word
Left/Right Asymmetry (s/or -> aiin) Genuine Multi-Word Syntax OR a Narrow-
Comma (,) Pen-Lift Word-Splitting Artifact?
=============================================================================
Exp898 found striking Left-vs-Right neighbor entropy asymmetry among MS 408's
Top-12 words: 's' (+1.75b) and 'or' (+1.03b) tightly restrict their RIGHT
neighbor, while 'aiin' (-1.33b, W_0=0.2%) is tightly restricted from the LEFT.

Skeptic's check:
  In ZL3b-n.txt, narrow uncertain spaces are marked with ',' (e.g., s,aiin,
  or,aiin) vs clear spaces marked with '.'. If 's,aiin' is actually a single
  word 'saiin' split by a tiny pen lift, then FUSING ALL ',' commas (keeping
  ONLY clear '.' word spaces!) should make the asymmetry vanish!
  Conversely, if 's/or -> aiin' asymmetry SURVIVES across clear '.' spaces,
  then it is a genuine multi-word syntactic/collocational dependency!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    shannon_entropy,
)
from exp898_high_freq_function_word_role_profiles_ms408_vs_latin import (
    profile_top_words,
)


def load_prose_lines_mode(fuse_commas: bool) -> list[list[str]]:
    raw = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines()
    out = []
    for ln in raw:
        if ln.startswith("#") or not ln.startswith("<"):
            continue
        m = re.match(r"^<(f\d+[rv]\d*)\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        loc, body = m.group(2), m.group(3)
        if ",@P" not in loc and ",+P" not in loc:
            continue
        txt = re.sub(r"<[^>]*>", "", body)
        txt = re.sub(r"\{[^}]*\}", "", txt)
        txt = re.sub(r"\[([^:\]]+):[^\]]+\]", r"\1", txt)
        if fuse_commas:
            txt = txt.replace(",", "")
        ws = []
        for tok in re.split(r"[.,=\s]+", txt):
            tok = re.sub(r"[!?*%$-]", "", tok).strip()
            if tok:
                ws.append(tok)
        if len(ws) >= 2:
            out.append(ws)
    return out


def run_exp900() -> dict:
    print("=== Exp900 ([Hole L4-2 — 900-Exp Milestone]): Top-12 L/R Asymmetry — Comma-Fusion Artifact Test ===")
    lines_raw = load_prose_lines_mode(fuse_commas=False)
    lines_fused = load_prose_lines_mode(fuse_commas=True)

    targets = ["daiin", "ol", "chedy", "aiin", "shedy", "chol", "or", "ar", "s", "qokeedy", "sheey"]
    p_raw = profile_top_words(lines_raw, extra_words=targets, top_k=12)
    p_fus = profile_top_words(lines_fused, extra_words=targets, top_k=12)

    raw_map = {r["word"]: r for r in p_raw["top_words"]}
    fus_map = {r["word"]: r for r in p_fus["top_words"]}

    print(
        f"  Top-12 Summary: RAW   PosSD={p_raw['pos_dispersion_sd']:.4f} | Mean|H_L-H_R|={p_raw['mean_abs_LR_entropy_asym']:.4f}b\n"
        f"                  FUSED PosSD={p_fus['pos_dispersion_sd']:.4f} | Mean|H_L-H_R|={p_fus['mean_abs_LR_entropy_asym']:.4f}b"
    )
    comp = {}
    for w in ("s", "or", "aiin", "ol", "ar", "daiin", "chedy", "sheey"):
        r1 = raw_map.get(w)
        r2 = fus_map.get(w)
        if r1 and r2:
            # Also count exact bigram 's aiin' / 'or aiin' before & after fusion
            comp[w] = {
                "raw_freq": r1["freq"],
                "fused_freq": r2["freq"],
                "freq_retained_pct": round(100.0 * r2["freq"] / max(r1["freq"], 1), 1),
                "raw_LR_diff": r1["H_diff_L_minus_R"],
                "fused_LR_diff": r2["H_diff_L_minus_R"],
                "raw_w0_pct": r1["w0_pct"],
                "fused_w0_pct": r2["w0_pct"],
            }
            print(
                f"    [{w:6s}] freq: {r1['freq']:4d}->{r2['freq']:4d} ({comp[w]['freq_retained_pct']:5.1f}%) | "
                f"L-R: {r1['H_diff_L_minus_R']:+5.2f}b -> {r2['H_diff_L_minus_R']:+5.2f}b | "
                f"W0: {r1['w0_pct']:4.1f}% -> {r2['w0_pct']:4.1f}%"
            )

    # Check exact bigram counts for ('s','aiin') and ('or','aiin') raw vs fused
    bg_raw = Counter((ln[i], ln[i + 1]) for ln in lines_raw for i in range(len(ln) - 1))
    bg_fus = Counter((ln[i], ln[i + 1]) for ln in lines_fused for i in range(len(ln) - 1))
    s_aiin_raw, s_aiin_fus = bg_raw[("s", "aiin")], bg_fus[("s", "aiin")]
    or_aiin_raw, or_aiin_fus = bg_raw[("or", "aiin")], bg_fus[("or", "aiin")]
    print(f"  Exact Bigrams: ('s','aiin') {s_aiin_raw} -> {s_aiin_fus} ({100*s_aiin_fus/max(s_aiin_raw,1):.1f}% clear '.') | ('or','aiin') {or_aiin_raw} -> {or_aiin_fus} ({100*or_aiin_fus/max(or_aiin_raw,1):.1f}% clear '.')")

    out = {
        "experiment": "Exp900_900Exp_Milestone_Top12_LR_Asymmetry_Comma_Fusion_Artifact_Test",
        "raw_summary": {"pos_sd": p_raw["pos_dispersion_sd"], "mean_abs_lr_asym": p_raw["mean_abs_LR_entropy_asym"]},
        "fused_summary": {"pos_sd": p_fus["pos_dispersion_sd"], "mean_abs_lr_asym": p_fus["mean_abs_LR_entropy_asym"]},
        "word_comparison": comp,
        "key_bigrams": {
            "s_aiin_raw": s_aiin_raw,
            "s_aiin_clear_dot": s_aiin_fus,
            "s_aiin_clear_pct": round(100.0 * s_aiin_fus / max(s_aiin_raw, 1), 1),
            "or_aiin_raw": or_aiin_raw,
            "or_aiin_clear_dot": or_aiin_fus,
            "or_aiin_clear_pct": round(100.0 * or_aiin_fus / max(or_aiin_raw, 1), 1),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp900_900exp_milestone_top12_lr_asymmetry_comma_fusion_artifact_test.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp900()
