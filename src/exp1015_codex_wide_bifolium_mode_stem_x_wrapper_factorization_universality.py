#!/usr/bin/env python3
"""
Exp1015 (Layer-4 Pivot Phase 3):
Codex-Wide Universality of Stem x Wrapper Factorization Across All 5 Bimodal Sections
vs Authentic Medieval Latin Chapter Splits.

Research Question:
  Exp1010 made a striking discovery in Stars: the discrete Mode 1 (V:e) <-> Mode 2 (V:a) switch
  across the 30 x 25 C4+C5 Stem x Wrapper matrix is 100% factorized (JSD_Joint = 0.1207b vs
  JSD_Indep = 0.1220b, Joint/Indep = 0.99x), with nearly equal Stem (0.060b) and Wrapper (0.068b)
  contributions (Wrapper/Stem JSD ratio = 1.14x).

  Does this factorized two-dial architecture hold UNIVERSALLY across ALL 5 bimodal MS 408 sections
  (Stars, Herbal-A, Herbal-B, Astro/Zodiac, Cosmo/Rosettes)? And how does it compare against
  authentic Medieval Latin (Celsus Book-I vs Book-VI, Macer Herbs split) on the exact same
  Top-30 Stem x Top-25 Wrapper JSD decomposition?
  Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    p = p / max(float(p.sum()), 1e-12)
    q = q / max(float(q.sum()), 1e-12)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-15))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def decompose_mode_pair(pairs_m1: list[tuple[str, str]], pairs_m2: list[tuple[str, str]],
                        top30_s: list[str], top25_w: list[str], label: str) -> dict:
    s_idx = {s: i for i, s in enumerate(top30_s)}
    w_idx = {w: j for j, w in enumerate(top25_w)}
    m1 = np.zeros((len(top30_s), len(top25_w)), dtype=float)
    m2 = np.zeros((len(top30_s), len(top25_w)), dtype=float)
    for st, wr in pairs_m1:
        if st in s_idx and wr in w_idx:
            m1[s_idx[st], w_idx[wr]] += 1.0
    for st, wr in pairs_m2:
        if st in s_idx and wr in w_idx:
            m2[s_idx[st], w_idx[wr]] += 1.0

    # Add tiny Laplace smoothing only? No, exact raw empirical JSD matches Exp1010!
    jsd_joint = jsd_bits(m1.ravel(), m2.ravel())
    jsd_stem = jsd_bits(m1.sum(axis=1), m2.sum(axis=1))
    jsd_wrap = jsd_bits(m1.sum(axis=0), m2.sum(axis=0))
    p1_ind = np.outer(m1.sum(axis=1), m1.sum(axis=0)).ravel()
    p2_ind = np.outer(m2.sum(axis=1), m2.sum(axis=0)).ravel()
    jsd_indep = jsd_bits(p1_ind, p2_ind)

    return {
        "label": label,
        "n_m1": int(m1.sum()),
        "n_m2": int(m2.sum()),
        "jsd_joint_bits": round(jsd_joint, 4),
        "jsd_stem_bits": round(jsd_stem, 4),
        "jsd_wrap_bits": round(jsd_wrap, 4),
        "jsd_indep_bits": round(jsd_indep, 4),
        "joint_over_indep": round(jsd_joint / max(jsd_indep, 1e-9), 3),
        "wrap_over_stem_ratio": round(jsd_wrap / max(jsd_stem, 1e-9), 3),
    }


def ward_k2_folios(fol_toks: dict[str, list[tuple[str, str]]], top50_s: list[str], top25_w: list[str]) -> tuple[set[str], set[str]]:
    fols = sorted(f for f, ts in fol_toks.items() if len(ts) >= 20)
    feats = top50_s + top25_w
    f_idx = {k: i for i, k in enumerate(feats)}
    X = np.zeros((len(fols), len(feats)), dtype=float)
    for r_i, f in enumerate(fols):
        n = len(fol_toks[f])
        for st, wr in fol_toks[f]:
            if st in f_idx:
                X[r_i, f_idx[st]] += 1.0 / n
            if wr in f_idx:
                X[r_i, f_idx[wr]] += 1.0 / n
    # Z-score columns
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1.0)
    Z = (X - mu) / sd
    labs = fcluster(linkage(Z, method="ward"), t=2, criterion="maxclust")
    c1 = {f for f, lb in zip(fols, labs) if lb == 1}
    c2 = {f for f, lb in zip(fols, labs) if lb == 2}
    return c1, c2


def run_exp1015() -> dict:
    print("=== Exp1015 (Layer-4 Pivot Phase 3): Codex-Wide Stem x Wrapper Factorization Universality ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    # Global Top-50 stems & Top-25 wrappers
    sc, wc = Counter(), Counter()
    sec_fol_toks = defaultdict(lambda: defaultdict(list))
    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        sec = r.section
        # Group into the 5 bimodal frontiers
        if sec == "H" and r.language == "A" and r.locus_class == "P":
            grp = "Herbal_A"
        elif sec == "H" and r.language == "B" and r.locus_class == "P":
            grp = "Herbal_B"
        elif sec == "S" and r.locus_class == "P":
            grp = "Stars_Q20"
        elif sec in ("A", "Z"):
            grp = "Astro_Zodiac"
        elif sec == "C":
            grp = "Cosmo_Rosettes"
        else:
            grp = None
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            wr = f"{p}|{s}"
            if r.locus_class == "P":
                sc[st] += 1
                wc[wr] += 1
            if grp is not None:
                sec_fol_toks[grp][r.folio].append((st, wr))

    top50_s = [s for s, _ in sc.most_common(50)]
    top30_s = top50_s[:30]
    top25_w = [w for w, _ in wc.most_common(25)]

    results = []
    for grp in ["Stars_Q20", "Herbal_A", "Herbal_B", "Astro_Zodiac", "Cosmo_Rosettes"]:
        c1, c2 = ward_k2_folios(sec_fol_toks[grp], top50_s, top25_w)
        p1 = [t for f in c1 for t in sec_fol_toks[grp][f]]
        p2 = [t for f in c2 for t in sec_fol_toks[grp][f]]
        results.append(decompose_mode_pair(p1, p2, top30_s, top25_w, f"MS408_{grp}"))

    # External Authentic Historical Controls (Celsus, Macer, Old Italian under identical Ward K=2!)
    def eval_word_list(ws: list[str], name: str):
        ws = ws[:24000]
        pairs = [(w[1:-2] if len(w) >= 4 else w, f"{w[:1]}|{w[-2:]}" if len(w) >= 4 else "|") for w in ws]
        lsc = Counter(s for s, _ in pairs)
        lwc = Counter(w for _, w in pairs)
        l_top50 = [s for s, _ in lsc.most_common(50)]
        l_top30 = l_top50[:30]
        l_top25 = [w for w, _ in lwc.most_common(25)]
        chunks = {f"ch{i:02d}": pairs[i * 400 : (i + 1) * 400] for i in range(min(40, len(pairs) // 400))}
        c1, c2 = ward_k2_folios(chunks, l_top50, l_top25)
        p1 = [t for f in c1 for t in chunks[f]]
        p2 = [t for f in c2 for t in chunks[f]]
        return decompose_mode_pair(p1, p2, l_top30, l_top25, name)

    celsus_ws = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())
    med_j = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_ws = [w.lower() for w in med_j["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)]
    ital_ws = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())

    results.append(eval_word_list(celsus_ws, "Latin_Celsus_WardK2"))
    results.append(eval_word_list(macer_ws, "Latin_Macer_WardK2"))
    results.append(eval_word_list(ital_ws, "Old_Italian_WardK2"))

    print("  --- Codex-Wide Stem x Wrapper Factorization Showdown (30x25 Grid) ---")
    for r in results:
        print(
            f"    {r['label']:22s} (n={r['n_m1']:4d}/{r['n_m2']:4d}): "
            f"Joint={r['jsd_joint_bits']:.4f}b | Stem={r['jsd_stem_bits']:.4f}b | Wrap={r['jsd_wrap_bits']:.4f}b | "
            f"Joint/Indep={r['joint_over_indep']:.2f}x | Wrap/Stem={r['wrap_over_stem_ratio']:.2f}x"
        )

    ms_rows = [r for r in results if r["label"].startswith("MS408_")]
    lat_rows = [r for r in results if not r["label"].startswith("MS408_")]
    ms_mean_ws = float(np.mean([r["wrap_over_stem_ratio"] for r in ms_rows]))
    lat_mean_ws = float(np.mean([r["wrap_over_stem_ratio"] for r in lat_rows]))
    ms_mean_ji = float(np.mean([r["joint_over_indep"] for r in ms_rows]))
    lat_mean_ji = float(np.mean([r["joint_over_indep"] for r in lat_rows]))
    print(f"  Summary: MS 408 5/5 Bimodal mean Wrap/Stem={ms_mean_ws:.2f}x (Joint/Indep={ms_mean_ji:.2f}x) vs Latin Wrap/Stem={lat_mean_ws:.2f}x (Joint/Indep={lat_mean_ji:.2f}x)")

    out = {
        "experiment": "Exp1015_Codex_Wide_Bifolium_Mode_Stem_x_Wrapper_Factorization_Universality",
        "sections_and_controls": results,
        "ms408_5sec_mean_wrap_over_stem": round(ms_mean_ws, 3),
        "latin_2corp_mean_wrap_over_stem": round(lat_mean_ws, 3),
        "ms408_5sec_mean_joint_over_indep": round(ms_mean_ji, 3),
        "latin_2corp_mean_joint_over_indep": round(lat_mean_ji, 3),
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1015_codex_wide_bifolium_mode_stem_x_wrapper_factorization_universality.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1015()
