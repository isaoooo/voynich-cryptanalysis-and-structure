#!/usr/bin/env python3
"""
Experiment 168: Physical Material Seams (Ink Optics & Pigment Transitions) vs.
Statistical Text Seams (Lexical Cache & Topic Breaks) Across 137 Yale Beinecke Folios (v7.4.0).

Tests whether physical production boundaries (sudden jumps in text-ink Weber optical contrast
and transition density across consecutive folios, or conjoint bifolio sheet unity) align with
statistical text boundaries (vocabulary cosine jumps and rare-stem cache breaks), strictly
controlling for quire, scribe, dialect, and section boundaries via 2,000x within-stratum
permutation tests.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

from ivtff_parser import parse_ivtff

ROOT = Path(__file__).resolve().parent.parent
OPTICS_KEYS = [
    "left_l1_weber_pct",
    "mid_weber_pct",
    "right_lm1_weber_pct",
    "mid_transitions_per_100px",
    "right_lm1_transitions_per_100px",
]


def folio_sort_key(fid: str):
    m = re.match(r"f(\d+)([rv])(\d*)", fid)
    if not m:
        return (9999, 0, 0)
    return (int(m.group(1)), 0 if m.group(2) == "r" else 1, int(m.group(3) or 0))


def cosine_dist(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 1.0
    common = set(c1) & set(c2)
    dot = sum(c1[k] * c2[k] for k in common)
    n1 = float(np.sqrt(sum(v * v for v in c1.values())))
    n2 = float(np.sqrt(sum(v * v for v in c2.values())))
    return 1.0 - (dot / max(n1 * n2, 1e-9))


def run_exp168():
    print("=" * 80)
    print("EXP 168: PHYSICAL INK/OPTICS SEAMS VS. STATISTICAL LEXICAL/CACHE SEAMS")
    print("=" * 80)
    vis = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))["folios"]
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Build per-folio prose word counters & global frequency for rare/medium content stems (freq 2..30)
    folio_words = defaultdict(Counter)
    global_c = Counter()
    for ln in lines:
        if ln.locus_class != "P":
            continue
        for t in ln.tokens:
            if re.fullmatch(r"[a-z]+", t.word) and len(t.word) >= 2:
                folio_words[ln.folio][t.word] += 1
                global_c[t.word] += 1
    rare_med_vocab = {w for w, c in global_c.items() if 2 <= c <= 30}

    # Filter folios having both prose (>= 20 words) and valid text_ink_optics
    valid_folios = []
    for fid in sorted(vis.keys(), key=folio_sort_key):
        v = vis[fid]
        opt = v.get("text_ink_optics") or {}
        if sum(folio_words[fid].values()) < 20:
            continue
        if not all(k in opt and opt[k] is not None for k in OPTICS_KEYS):
            continue
        valid_folios.append(fid)

    # Z-score physical optics vectors & pigment 16D vectors across valid folios
    opt_mat = np.array([[float(vis[f]["text_ink_optics"][k]) for k in OPTICS_KEYS] for f in valid_folios], dtype=np.float64)
    opt_z = (opt_mat - opt_mat.mean(axis=0)) / (opt_mat.std(axis=0) + 1e-8)
    pig_keys = sorted(vis[valid_folios[0]]["features_16d"].keys())
    pig_mat = np.array([[float(vis[f]["features_16d"][k]) for k in pig_keys] for f in valid_folios], dtype=np.float64)
    pig_z = (pig_mat - pig_mat.mean(axis=0)) / (pig_mat.std(axis=0) + 1e-8)
    f2i = {f: i for i, f in enumerate(valid_folios)}

    # Build consecutive folio pairs (f_k, f_{k+1})
    pairs = []
    for f1, f2 in zip(valid_folios, valid_folios[1:]):
        i1, i2 = f2i[f1], f2i[f2]
        d_opt = float(np.linalg.norm(opt_z[i1] - opt_z[i2]))
        d_pig = float(np.linalg.norm(pig_z[i1] - pig_z[i2]))
        d_voc = cosine_dist(folio_words[f1], folio_words[f2])
        s1 = set(folio_words[f1]) & rare_med_vocab
        s2 = set(folio_words[f2]) & rare_med_vocab
        d_cache = 1.0 - (len(s1 & s2) / max(len(s1 | s2), 1))
        m1, m2 = vis[f1], vis[f2]
        same_stratum = (
            m1.get("quire") == m2.get("quire")
            and m1.get("scribe_hand") == m2.get("scribe_hand")
            and m1.get("currier_lang") == m2.get("currier_lang")
            and m1.get("section") == m2.get("section")
        )
        pairs.append({
            "f1": f1, "f2": f2,
            "stratum": f"{m1.get('quire')}_{m1.get('scribe_hand')}_{m1.get('currier_lang')}_{m1.get('section')}",
            "same_stratum": same_stratum,
            "d_ink_optics": d_opt,
            "d_pigment_16d": d_pig,
            "d_vocab_cos": d_voc,
            "d_cache_break": d_cache,
        })

    # Regime 1: All consecutive folio pairs (uncontrolled)
    all_opt = np.array([p["d_ink_optics"] for p in pairs])
    all_pig = np.array([p["d_pigment_16d"] for p in pairs])
    all_voc = np.array([p["d_vocab_cos"] for p in pairs])
    all_cac = np.array([p["d_cache_break"] for p in pairs])
    r_all_opt_voc, p_all_opt_voc = spearmanr(all_opt, all_voc)
    r_all_opt_cac, p_all_opt_cac = spearmanr(all_opt, all_cac)
    r_all_pig_voc, p_all_pig_voc = spearmanr(all_pig, all_voc)

    # Regime 2: Strictly Within-Quire, Same-Scribe, Same-Dialect, Same-Section pairs
    in_pairs = [p for p in pairs if p["same_stratum"]]
    in_opt = np.array([p["d_ink_optics"] for p in in_pairs])
    in_pig = np.array([p["d_pigment_16d"] for p in in_pairs])
    in_voc = np.array([p["d_vocab_cos"] for p in in_pairs])
    in_cac = np.array([p["d_cache_break"] for p in in_pairs])

    rng = np.random.default_rng(168)
    strata_ix = defaultdict(list)
    for idx, p in enumerate(in_pairs):
        strata_ix[p["stratum"]].append(idx)

    def _strat_perm_spearman(x, y, n_perm=2000):
        obs_r = float(spearmanr(x, y)[0])
        null_rs = []
        yp = y.copy()
        for _ in range(n_perm):
            for idxs in strata_ix.values():
                if len(idxs) > 1:
                    sub = y[idxs].copy()
                    rng.shuffle(sub)
                    yp[idxs] = sub
            null_rs.append(float(spearmanr(x, yp)[0]))
        p_one = (1 + sum(v >= obs_r - 1e-12 for v in null_rs)) / (n_perm + 1.0)
        return round(obs_r, 4), round(p_one, 4)

    r_in_opt_voc, p_in_opt_voc = _strat_perm_spearman(in_opt, in_voc)
    r_in_opt_cac, p_in_opt_cac = _strat_perm_spearman(in_opt, in_cac)
    r_in_pig_voc, p_in_pig_voc = _strat_perm_spearman(in_pig, in_voc)

    # Changepoint coincidence test (top-25% ink optics jumps vs top-25% cache breaks within stratum)
    thr_opt = float(np.quantile(in_opt, 0.75))
    thr_cac = float(np.quantile(in_cac, 0.75))
    a = int(np.sum((in_opt >= thr_opt) & (in_cac >= thr_cac)))
    b = int(np.sum((in_opt >= thr_opt) & (in_cac < thr_cac)))
    c = int(np.sum((in_opt < thr_opt) & (in_cac >= thr_cac)))
    d = int(np.sum((in_opt < thr_opt) & (in_cac < thr_cac)))
    or_cp, p_cp = fisher_exact([[a, b], [c, d]], alternative="greater")

    # Regime 3: Conjoint Bifolio Sheet Unity (same physical parchment sheet vs non-conjoint same-quire pairs)
    conjoint_opt, nonconj_opt = [], []
    conjoint_voc, nonconj_voc = [], []
    for i in range(len(valid_folios)):
        for j in range(i + 1, len(valid_folios)):
            f1, f2 = valid_folios[i], valid_folios[j]
            m1, m2 = vis[f1], vis[f2]
            if m1.get("quire") != m2.get("quire") or m1.get("scribe_hand") != m2.get("scribe_hand") or m1.get("currier_lang") != m2.get("currier_lang"):
                continue
            # Exclude recto/verso of the exact same leaf (same folio number)
            n1 = re.search(r"\d+", f1).group()
            n2 = re.search(r"\d+", f2).group()
            if n1 == n2:
                continue
            d_o = float(np.linalg.norm(opt_z[i] - opt_z[j]))
            d_v = cosine_dist(folio_words[f1], folio_words[f2])
            if m1.get("bifolio") and m1.get("bifolio") == m2.get("bifolio"):
                conjoint_opt.append(d_o); conjoint_voc.append(d_v)
            else:
                nonconj_opt.append(d_o); nonconj_voc.append(d_v)

    mw_opt_p = float(mannwhitneyu(conjoint_opt, nonconj_opt, alternative="less").pvalue) if conjoint_opt and nonconj_opt else 1.0
    mw_voc_p = float(mannwhitneyu(conjoint_voc, nonconj_voc, alternative="less").pvalue) if conjoint_voc and nonconj_voc else 1.0

    out = {
        "n_valid_folios_with_optics_and_prose": len(valid_folios),
        "n_consecutive_pairs_all": len(pairs),
        "n_consecutive_pairs_strict_within_stratum": len(in_pairs),
        "regime1_uncontrolled_consecutive_pairs": {
            "ink_optics_vs_vocab_cos_r": round(float(r_all_opt_voc), 4),
            "ink_optics_vs_vocab_cos_p": round(float(p_all_opt_voc), 4),
            "ink_optics_vs_cache_break_r": round(float(r_all_opt_cac), 4),
            "ink_optics_vs_cache_break_p": round(float(p_all_opt_cac), 4),
            "pigment_16d_vs_vocab_cos_r": round(float(r_all_pig_voc), 4),
            "pigment_16d_vs_vocab_cos_p": round(float(p_all_pig_voc), 4),
        },
        "regime2_strict_within_quire_scribe_dialect_section": {
            "ink_optics_vs_vocab_cos_r": r_in_opt_voc,
            "ink_optics_vs_vocab_cos_perm_p": p_in_opt_voc,
            "ink_optics_vs_cache_break_r": r_in_opt_cac,
            "ink_optics_vs_cache_break_perm_p": p_in_opt_cac,
            "pigment_16d_vs_vocab_cos_r": r_in_pig_voc,
            "pigment_16d_vs_vocab_cos_perm_p": p_in_pig_voc,
            "changepoint_top25pct_table": [[a, b], [c, d]],
            "changepoint_fisher_odds_ratio": round(float(or_cp), 3),
            "changepoint_fisher_p": round(float(p_cp), 4),
        },
        "regime3_conjoint_bifolio_sheet_unity": {
            "n_conjoint_pairs": len(conjoint_opt),
            "n_nonconjoint_same_quire_scribe_pairs": len(nonconj_opt),
            "conjoint_mean_ink_optics_dist": round(float(np.mean(conjoint_opt)), 4) if conjoint_opt else None,
            "nonconjoint_mean_ink_optics_dist": round(float(np.mean(nonconj_opt)), 4) if nonconj_opt else None,
            "ink_optics_conjoint_lt_nonconj_mw_p": round(mw_opt_p, 5),
            "conjoint_mean_vocab_cos_dist": round(float(np.mean(conjoint_voc)), 4) if conjoint_voc else None,
            "nonconjoint_mean_vocab_cos_dist": round(float(np.mean(nonconj_voc)), 4) if nonconj_voc else None,
            "vocab_conjoint_lt_nonconj_mw_p": round(mw_voc_p, 5),
        },
        "within_stratum_ink_vs_vocab_r": r_in_opt_voc,
        "within_stratum_ink_vs_vocab_p": p_in_opt_voc,
        "conjoint_ink_unity_mw_p": round(mw_opt_p, 5),
    }
    (ROOT / "results/exp168_physical_ink_seams_vs_lexical_seams.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Valid folios: {len(valid_folios)} | Consecutive pairs: {len(pairs)} (Within-stratum: {len(in_pairs)})")
    print(f"  [Regime 1 All] InkOptics vs Vocab: r={r_all_opt_voc:+.4f} (p={p_all_opt_voc:.4f}) | Pigment16D vs Vocab: r={r_all_pig_voc:+.4f} (p={p_all_pig_voc:.4f})")
    print(f"  [Regime 2 Strict] InkOptics vs Vocab: r={r_in_opt_voc:+.4f} (perm p={p_in_opt_voc:.4f}) | CacheBreak: r={r_in_opt_cac:+.4f} (p={p_in_opt_cac:.4f}) | CP Fisher p={p_cp:.4f}")
    print(f"  [Regime 3 Conjoint Sheet] InkOptics {out['regime3_conjoint_bifolio_sheet_unity']['conjoint_mean_ink_optics_dist']:.3f} vs {out['regime3_conjoint_bifolio_sheet_unity']['nonconjoint_mean_ink_optics_dist']:.3f} (MW p={mw_opt_p:.5f}) | Vocab MW p={mw_voc_p:.5f}")
    return out


if __name__ == "__main__":
    run_exp168()
