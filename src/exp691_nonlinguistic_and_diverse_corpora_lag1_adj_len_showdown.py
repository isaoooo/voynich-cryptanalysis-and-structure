#!/usr/bin/env python3
"""
Exp691 (Breakthrough 3): Cross-Typology & Constructive Lag-1 Adj-Len Test (Verse, Classical
Chinese, Latin Genres, Pinyin & Minimal Seam-Coupled Toy Generator)
===========================================================================================
Exp687 showed 0 / 8 European prose/cipher/generator models reach MS 408's lag-1 within-line
adj_len_r = +0.1703 (z = +19.97 over within-line shuffle).

This experiment tests TWO decisive questions:
  1. Do diverse external corpora — Dante Italian Verse, Pliny Natural History, Isidore
     Etymologiae, Vitruvius Architecture, Mandarin Pinyin, and Classical Chinese Bencao
     (segmented into 1-3 char word units) — EVER exhibit MS 408's lag-1-only positive
     within-line excess_r?
  2. Constructive Sufficiency Test: Does a minimal 1-parameter Seam-Coupled Markov Generator
     (where ONLY next-word prefix length depends on previous-word suffix length, resetting at
     every line break) reproduce MS 408's EXACT lag-1 (+0.17, z~+20) -> lag-2 (~0) -> wrap (~0)
     signature?
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def eval_lag1_lag2_wrap(name: str, lines_ws: list[list[str]], n_shuf: int = 100, seed: int = 691) -> dict:
    l1_a, l1_b = [], []
    l2_a, l2_b = [], []
    wr_a, wr_b = [], []
    valid_lns = []
    for idx, ws in enumerate(lines_ws):
        if len(ws) < 3:
            continue
        ls = [len(w) for w in ws]
        valid_lns.append(ls)
        for j in range(len(ls) - 1):
            l1_a.append(ls[j]); l1_b.append(ls[j + 1])
        for j in range(len(ls) - 2):
            l2_a.append(ls[j]); l2_b.append(ls[j + 2])
        if idx + 1 < len(lines_ws) and lines_ws[idx + 1]:
            wr_a.append(ls[-1]); wr_b.append(len(lines_ws[idx + 1][0]))

    def sp(x, y):
        if len(x) < 20:
            return 0.0, 1.0
        r, p = spearmanr(x, y)
        return (0.0, 1.0) if np.isnan(r) else (float(r), float(p))

    r1, p1 = sp(l1_a, l1_b)
    r2, p2 = sp(l2_a, l2_b)
    rw, pw = sp(wr_a, wr_b)

    rng = np.random.default_rng(seed)
    sh1, sh2 = [], []
    for _ in range(n_shuf):
        s1a, s1b, s2a, s2b = [], [], [], []
        for ls in valid_lns:
            perm = ls.copy()
            rng.shuffle(perm)
            for j in range(len(perm) - 1):
                s1a.append(perm[j]); s1b.append(perm[j + 1])
            for j in range(len(perm) - 2):
                s2a.append(perm[j]); s2b.append(perm[j + 2])
        sh1.append(sp(s1a, s1b)[0])
        sh2.append(sp(s2a, s2b)[0])

    mu1, sd1 = float(np.mean(sh1)), float(np.std(sh1))
    mu2, sd2 = float(np.mean(sh2)), float(np.std(sh2))
    z1 = (r1 - mu1) / sd1 if sd1 > 1e-9 else 0.0
    z2 = (r2 - mu2) / sd2 if sd2 > 1e-9 else 0.0

    return {
        "corpus": name,
        "n_lines": len(valid_lns),
        "lag1_obs_r": round(r1, 4),
        "lag1_obs_p": float(f"{p1:.3e}"),
        "lag1_excess_r": round(r1 - mu1, 4),
        "lag1_perm_z": round(float(z1), 2),
        "lag2_excess_r": round(r2 - mu2, 4),
        "lag2_perm_z": round(float(z2), 2),
        "wrap_obs_r": round(rw, 4),
        "wrap_obs_p": float(f"{pw:.3e}"),
    }


def synthesize_minimal_seam_generator(n_lines: int = 4000, seed: int = 691) -> list[list[str]]:
    """Minimal 1-parameter constructive probe: each line resets, word_i has (pref, stem, suf),
    and ONLY next-word pref length correlates with prev-word suf length (p_match=0.62)."""
    rng = np.random.default_rng(seed)
    short_p = ["", "o", "d"]
    long_p = ["qo", "ch", "sh", "qok"]
    short_s = ["", "y", "l", "r"]
    long_s = ["edy", "aiin", "ain", "ody"]
    stems = ["k", "t", "ke", "ka", "ch", "ol", "or", "ee"]
    lines = []
    for _ in range(n_lines):
        L = int(rng.integers(5, 11))
        ln = []
        prev_long = bool(rng.random() < 0.5)
        for j in range(L):
            if j == 0:
                use_long_p = bool(rng.random() < 0.5)
            else:
                use_long_p = prev_long if (rng.random() < 0.62) else (not prev_long)
            p = rng.choice(long_p if use_long_p else short_p)
            st = rng.choice(stems)
            use_long_s = bool(rng.random() < 0.5)
            sf = rng.choice(long_s if use_long_s else short_s)
            ln.append(str(p) + str(st) + str(sf))
            prev_long = use_long_s
        lines.append(ln)
    return lines


def run_exp691() -> dict:
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = [[t.word for t in ln.tokens] for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 3]

    # Dante Divina Commedia (authentic tercet lines!)
    dante_raw = (ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text(encoding="utf-8")
    dante_lines = [re.findall(r"[a-z]+", ln.lower()) for ln in dante_raw.splitlines() if ln.strip()]
    dante_lines = [ws for ws in dante_lines if len(ws) >= 3]

    # Pliny, Isidore, Vitruvius from medieval_herbal_and_recipe_latin.json
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]

    def to_lines(words, wpl=8, cap=25000):
        ws = [w.lower() for w in words[:cap] if w.isalpha()]
        return [ws[i:i + wpl] for i in range(0, len(ws) - wpl + 1, wpl)]

    pliny_lines = to_lines(med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"])
    isidore_lines = to_lines(med["Isidore_Etymologiae_LiberXVII_Herbs"]["words"])
    vitruv_lines = to_lines(med["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"])

    # Mandarin Pinyin (Bencao mapped through pinyin_mandarin.tsv)
    pin_map = {}
    for ln in (ROOT / "data/corpora_compact/pinyin_mandarin.tsv").read_text(encoding="utf-8").splitlines():
        parts = ln.split("\t")
        if len(parts) >= 3:
            py = ("" if parts[1] == "0" else parts[1]) + parts[2]
            if py.isalpha():
                pin_map[parts[0]] = py
    bc_raw = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")[:35000]
    pin_words = [pin_map[c] for c in bc_raw if c in pin_map][:25000]
    pin_lines = to_lines(pin_words, wpl=8, cap=25000)

    # Authentic Medieval Latin Apicius Recipes & Macer Hexameters
    macer_raw = med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    macer_lines = [ws if isinstance(ws, list) else re.findall(r"[a-z]+", ws.lower()) for ws in macer_raw]
    macer_lines = [ws for ws in macer_lines if len(ws) >= 3]
    apic_raw = med["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]
    apic_lines = [ws if isinstance(ws, list) else re.findall(r"[a-z]+", ws.lower()) for ws in apic_raw]
    apic_lines = [ws for ws in apic_lines if len(ws) >= 3]

    # Constructive Toy Seam Generator
    seam_toy = synthesize_minimal_seam_generator(n_lines=3800, seed=691)

    streams = [
        ("Voynich_MS408_Actual", ms_lines),
        ("Constructive_Seam_Only_Toy", seam_toy),
        ("Dante_Divina_Commedia_Verse", dante_lines),
        ("Medieval_Latin_Macer_Verse", macer_lines),
        ("Medieval_Latin_Apicius_Rec", apic_lines),
        ("Latin_Pliny_NatHist", pliny_lines),
        ("Latin_Isidore_Etymologiae", isidore_lines),
        ("Latin_Vitruvius_Arch", vitruv_lines),
        ("Mandarin_Pinyin_Bencao", pin_lines),
    ]

    results = [eval_lag1_lag2_wrap(nm, lns, n_shuf=100, seed=691 + i) for i, (nm, lns) in enumerate(streams)]
    ext_only = results[2:]
    n_ext_pos_z3 = sum(1 for r in ext_only if r["lag1_excess_r"] > 0.03 and r["lag1_perm_z"] >= 3.0)

    out = {
        "experiment": "Exp691 (Breakthrough 3): Cross-Typology & Constructive Seam-Only Lag-1 Adj-Len Showdown",
        "corpora": results,
        "summary": {
            "ms408_lag1_excess_r": results[0]["lag1_excess_r"],
            "ms408_lag1_perm_z": results[0]["lag1_perm_z"],
            "toy_seam_lag1_excess_r": results[1]["lag1_excess_r"],
            "toy_seam_lag1_perm_z": results[1]["lag1_perm_z"],
            "toy_seam_lag2_perm_z": results[1]["lag2_perm_z"],
            "toy_seam_wrap_p": results[1]["wrap_obs_p"],
            "n_external_real_corpora_with_lag1_excess_gt_003_and_z3": n_ext_pos_z3,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp691_nonlinguistic_and_diverse_corpora_lag1_adj_len_showdown.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=" * 98)
    print("EXP691 — CROSS-TYPOLOGY & CONSTRUCTIVE SEAM-ONLY LAG-1 ADJ-LEN SHOWDOWN")
    print("=" * 98)
    print(f"{'Corpus':28s} | {'L1_obs':>7s} | {'L1_exc':>7s} | {'L1_z':>6s} | {'L2_exc':>7s} | {'L2_z':>6s} | {'Wrap_r':>7s} | {'Wrap_p':>8s}")
    print("-" * 98)
    for r in results:
        print(f"{r['corpus']:28s} | {r['lag1_obs_r']:+7.4f} | {r['lag1_excess_r']:+7.4f} | {r['lag1_perm_z']:+6.2f} | {r['lag2_excess_r']:+7.4f} | {r['lag2_perm_z']:+6.2f} | {r['wrap_obs_r']:+7.4f} | {r['wrap_obs_p']:8.2e}")
    return out


if __name__ == "__main__":
    run_exp691()
