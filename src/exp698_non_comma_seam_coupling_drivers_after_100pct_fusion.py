#!/usr/bin/env python3
"""
Exp698 (Solid 1): What Exact Non-Comma Word/Morpheme Pairs Drive the Surviving 77.5% Seam Coupling
(z = +17.85) After 100% Comma Fusion?
==================================================================================================
Exp695 showed that fusing 100% of all 2,127 narrow `,` comma gaps in ZL3b-n removes 20-29% of
adj_len_r noise, YET 71.4% of lag-1 excess (z = +14.34) and 77.5% of Seam coupling (z = +17.85)
survive on unambiguous `.` word spaces.

This experiment dissects the surviving post-fusion Seam coupling to distinguish:
  H1 (Fixed Idiom Artifact): Driven by a small set of high-frequency fixed word bigrams.
  H2 (Residual BARE->BARE Only): Driven only by unaffixed pairs that happened to have `.` spaces.
  H3 (Lexicon-Wide Boundary Rule): Persists after masking Top-200 bigrams, dropping qo-/-edy,
     dropping ALL BARE->BARE, and restricting strictly to RARE/HAPAX word pairs (both <= 10 occ),
     with blind Odd->Even replication of the (Suf_i, Pref_{i+1}) Seam PMI matrix.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps


def fuse_commas(toks: list[str], seps: list[str]) -> list[str]:
    out = [toks[0]]
    for j, sep in enumerate(seps):
        if sep == ",":
            out[-1] = out[-1] + toks[j + 1]
        else:
            out.append(toks[j + 1])
    return out


def compute_seam_excess(lines_ws: list[list[str]], pair_filter=None, n_shuf: int = 100, seed: int = 698) -> dict:
    """Compute Spearman r of (len(Suf_i), len(Pref_{i+1})) with optional pair filter, vs within-line shuffle."""
    # Precompute per-line tuples: (word, pref, stem, suf, len_p, len_s)
    plines = []
    for ws in lines_ws:
        if len(ws) < 3:
            continue
        pl = []
        for w in ws:
            p, st, s = split_morph(w)
            pl.append((w, p, st, s, len(p), len(s)))
        plines.append(pl)

    def _eval(lns):
        xs, ys = [], []
        for ln in lns:
            for j in range(len(ln) - 1):
                a, b = ln[j], ln[j + 1]
                if pair_filter is not None and not pair_filter(a, b):
                    continue
                xs.append(a[5])  # len(Suf_i)
                ys.append(b[4])  # len(Pref_{i+1})
        if len(xs) < 30 or np.std(xs) < 1e-9 or np.std(ys) < 1e-9:
            return 0.0, 1.0, len(xs)
        r, p = spearmanr(xs, ys)
        return float(r), float(p), len(xs)

    r_obs, p_obs, n_pairs = _eval(plines)
    rng = np.random.default_rng(seed)
    sh = []
    for _ in range(n_shuf):
        sl = []
        for ln in plines:
            c = ln.copy()
            rng.shuffle(c)
            sl.append(c)
        sr, _, _ = _eval(sl)
        sh.append(sr)
    mu, sd = float(np.mean(sh)), float(np.std(sh))
    exc = r_obs - mu
    z = exc / sd if sd > 1e-9 else 0.0
    perm_p = (sum(1 for v in sh if v >= r_obs) + 1) / (n_shuf + 1)
    return {
        "n_pairs": n_pairs,
        "obs_r": round(r_obs, 4),
        "obs_p": p_obs,
        "shuf_mean_r": round(mu, 4),
        "excess_r": round(exc, 4),
        "perm_z": round(z, 2),
        "perm_p": round(perm_p, 4),
    }


def run_exp698() -> dict:
    print("=== Exp698: Non-Comma Seam Coupling Drivers After 100% Comma Fusion ===")
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")

    fused_folios = []
    fused_lines = []
    word_freq = Counter()
    bigram_freq = Counter()
    for fol, toks, seps in zl_raw:
        fw = fuse_commas(toks, seps)
        if len(fw) >= 3:
            fused_folios.append((fol, fw))
            fused_lines.append(fw)
            word_freq.update(fw)
            for j in range(len(fw) - 1):
                bigram_freq[(fw[j], fw[j + 1])] += 1

    # 1. Full 100% comma-fused baseline & covariance decomposition by (Suf_i, Pref_{i+1}) and 4 affix classes
    all_pairs = []
    for ws in fused_lines:
        ms = [split_morph(w) for w in ws]
        for j in range(len(ws) - 1):
            p1, st1, s1 = ms[j]
            p2, st2, s2 = ms[j + 1]
            all_pairs.append((ws[j], ws[j + 1], s1 or "BARE", p2 or "BARE", len(s1), len(p2)))

    xs_all = np.array([x[4] for x in all_pairs], dtype=float)
    ys_all = np.array([x[5] for x in all_pairs], dtype=float)
    mx, my = float(xs_all.mean()), float(ys_all.mean())
    total_cov = float(np.sum((xs_all - mx) * (ys_all - my)))

    class4_cov = Counter()
    class4_cnt = Counter()
    seam_cov = Counter()
    seam_cnt = Counter()
    for w1, w2, s1, p2, ls1, lp2 in all_pairs:
        c = (ls1 - mx) * (lp2 - my)
        cls = ("BARE" if s1 == "BARE" else "Aff") + "->" + ("BARE" if p2 == "BARE" else "Aff")
        class4_cov[cls] += c
        class4_cnt[cls] += 1
        seam_cov[(s1, p2)] += c
        seam_cnt[(s1, p2)] += 1

    class4_summary = {}
    for cls in ("BARE->BARE", "Aff->Aff", "BARE->Aff", "Aff->BARE"):
        class4_summary[cls] = {
            "n": class4_cnt[cls],
            "pct_pairs": round(100.0 * class4_cnt[cls] / len(all_pairs), 2),
            "cov_share_pct": round(100.0 * class4_cov[cls] / total_cov, 2) if total_cov > 0 else 0.0,
        }

    top12_seams = []
    for (s1, p2), c in seam_cov.most_common(12):
        top12_seams.append({
            "seam": f"{s1}->{p2}",
            "n": seam_cnt[(s1, p2)],
            "cov_share_pct": round(100.0 * c / total_cov, 2),
        })

    # 2. Ablation battery
    top_bg_sets = {k: set(bg for bg, _ in bigram_freq.most_common(k)) for k in (25, 100, 200)}
    ablations = {
        "Full_CommaFused": compute_seam_excess(fused_lines, None, n_shuf=100, seed=6981),
        "Drop_Top25_Bigrams": compute_seam_excess(
            fused_lines, lambda a, b: (a[0], b[0]) not in top_bg_sets[25], n_shuf=100, seed=6982
        ),
        "Drop_Top100_Bigrams": compute_seam_excess(
            fused_lines, lambda a, b: (a[0], b[0]) not in top_bg_sets[100], n_shuf=100, seed=6983
        ),
        "Drop_Top200_Bigrams": compute_seam_excess(
            fused_lines, lambda a, b: (a[0], b[0]) not in top_bg_sets[200], n_shuf=100, seed=6984
        ),
        "Drop_qo_and_edy": compute_seam_excess(
            fused_lines,
            lambda a, b: not (a[3] == "edy" or b[1].startswith("qo") or a[1].startswith("qo") or b[3] == "edy"),
            n_shuf=100,
            seed=6985,
        ),
        "Drop_ALL_BARE_to_BARE": compute_seam_excess(
            fused_lines, lambda a, b: not (a[5] == 0 and b[4] == 0), n_shuf=100, seed=6986
        ),
        "Rare_Pairs_Both_Le10": compute_seam_excess(
            fused_lines,
            lambda a, b: word_freq[a[0]] <= 10 and word_freq[b[0]] <= 10,
            n_shuf=100,
            seed=6987,
        ),
        "Rare_Pairs_Both_Le5": compute_seam_excess(
            fused_lines,
            lambda a, b: word_freq[a[0]] <= 5 and word_freq[b[0]] <= 5,
            n_shuf=100,
            seed=6988,
        ),
        "Hapax_Pairs_Both_Eq1": compute_seam_excess(
            fused_lines,
            lambda a, b: word_freq[a[0]] == 1 and word_freq[b[0]] == 1,
            n_shuf=100,
            seed=6989,
        ),
    }

    # 3. Blind Odd->Even replication of (Suf_i, Pref_{i+1}) PMI matrix after 100% comma fusion
    folio_order = sorted({f for f, _ in fused_folios})
    odd_folios = {f for idx, f in enumerate(folio_order) if idx % 2 == 0}

    def build_seam_pmi(half_is_odd: bool):
        cs, cp, csp = Counter(), Counter(), Counter()
        tot = 0
        for fol, ws in fused_folios:
            if (fol in odd_folios) != half_is_odd:
                continue
            ms = [split_morph(w) for w in ws]
            for j in range(len(ws) - 1):
                s1 = ms[j][2] or "BARE"
                p2 = ms[j + 1][0] or "BARE"
                cs[s1] += 1
                cp[p2] += 1
                csp[(s1, p2)] += 1
                tot += 1
        pmi = {}
        for (s1, p2), c in csp.items():
            if c >= 10:
                p_joint = c / tot
                p_ind = (cs[s1] / tot) * (cp[p2] / tot)
                pmi[(s1, p2)] = math.log2(p_joint / p_ind)
        return pmi

    pmi_odd = build_seam_pmi(True)
    pmi_even = build_seam_pmi(False)
    shared_cells = sorted(set(pmi_odd.keys()) & set(pmi_even.keys()))
    oe_r, oe_p = spearmanr([pmi_odd[k] for k in shared_cells], [pmi_even[k] for k in shared_cells])

    # Top positive and negative PMI cells
    ranked_pmi = sorted(
        [(k, round(0.5 * (pmi_odd[k] + pmi_even[k]), 3), round(pmi_odd[k], 3), round(pmi_even[k], 3)) for k in shared_cells],
        key=lambda x: -x[1],
    )

    out = {
        "experiment": "Exp698_NonComma_Seam_Coupling_Drivers_After_100pct_Fusion",
        "n_fused_lines": len(fused_lines),
        "n_fused_pairs": len(all_pairs),
        "class4_covariance_after_fusion": class4_summary,
        "top12_seam_covariance_drivers": top12_seams,
        "ablation_battery": ablations,
        "blind_odd_even_seam_pmi": {
            "n_shared_cells_ge10": len(shared_cells),
            "spearman_r": round(float(oe_r), 4),
            "p": float(oe_p),
            "top6_positive_pmi": [{"seam": f"{k[0]}->{k[1]}", "mean_pmi": m, "odd": o, "even": e} for k, m, o, e in ranked_pmi[:6]],
            "top6_negative_pmi": [{"seam": f"{k[0]}->{k[1]}", "mean_pmi": m, "odd": o, "even": e} for k, m, o, e in ranked_pmi[-6:]],
        },
        "summary": {
            "full_fused_seam_z": ablations["Full_CommaFused"]["perm_z"],
            "drop_top200_seam_z": ablations["Drop_Top200_Bigrams"]["perm_z"],
            "rare_le10_seam_z": ablations["Rare_Pairs_Both_Le10"]["perm_z"],
            "rare_le5_seam_z": ablations["Rare_Pairs_Both_Le5"]["perm_z"],
            "hapax_eq1_seam_z": ablations["Hapax_Pairs_Both_Eq1"]["perm_z"],
            "odd_even_seam_pmi_r": round(float(oe_r), 4),
            "bare_bare_cov_share_after_fusion_pct": class4_summary["BARE->BARE"]["cov_share_pct"],
        },
        "historical_plaintext_words_claimed": 0,
    }

    out_path = ROOT / "results/exp698_non_comma_seam_coupling_drivers_after_100pct_fusion.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in ablations.items():
        print(f"  {k:24s}: n={v['n_pairs']:5d}  obs_r={v['obs_r']:+.4f}  exc={v['excess_r']:+.4f}  z={v['perm_z']:+6.2f}")
    print(f"  4-Class Cov Share after 100% fusion: BARE->BARE={class4_summary['BARE->BARE']['cov_share_pct']}% | Aff->Aff={class4_summary['Aff->Aff']['cov_share_pct']}%")
    print(f"  Blind Odd->Even Seam PMI ({len(shared_cells)} cells): r={oe_r:+.4f}, p={oe_p:.2e}")
    return out


if __name__ == "__main__":
    run_exp698()
