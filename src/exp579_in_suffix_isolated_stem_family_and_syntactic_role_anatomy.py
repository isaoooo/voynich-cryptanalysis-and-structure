#!/usr/bin/env python3
"""
Exp579: Anatomy of the Isolated `-in` Suffix Stem Family vs the 5-Suffix Productive Paradigm (-ol/-or/-ey/-edy/-y).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (why `-in` stood alone in Exp576's 6-suffix minimal-pair table with <6 shared stems).
  - Exp576 established that `-ol < -or < -ey < -edy < -y` freely share stems and form a 9/10
    transitive positional & next-qo- ladder (Odd->Even r=+0.830), whereas `-in` was isolated.

Tests across Currier-B/Other & Herbal-A prose:
  1. Complete 6x6 Stem-Vocabulary Jaccard Overlap Matrix (and token-weighted cosine) among all 6
     major suffixes, quantifying how sharply `-in` separates from the 5 productive suffixes.
  2. Internal Stem Concentration of `-in` vs the other 5 suffixes (Top-5 stem share & Gini/HHI).
  3. Pure Syntactic Fingerprint of `-in` (line position, line-init/final, next-qo-, prev-suffix)
     with blind Odd -> Even replication.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp579_in_suffix_isolated_stem_family_and_syntactic_role_anatomy.json"
SUFS6 = ["edy", "ey", "in", "or", "ol", "y"]


def _split6(w: str) -> tuple[str, str]:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return w[:-len(s)], (s if s in SUFS6 else "")
    return w, ""


def _cosine(c1: Counter, c2: Counter) -> float:
    keys = set(c1) & set(c2)
    if not keys:
        return 0.0
    num = sum(c1[k] * c2[k] for k in keys)
    d1 = np.sqrt(sum(v * v for v in c1.values()))
    d2 = np.sqrt(sum(v * v for v in c2.values()))
    return float(num / max(d1 * d2, 1e-9))


def run_exp579() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    stems_cb = defaultdict(Counter)
    stems_ha = defaultdict(Counter)
    syn_cb = defaultdict(lambda: {"pos": [], "init": [], "fin": [], "next_qo": [], "prev_qo": []})
    syn_odd = defaultdict(lambda: {"pos": [], "next_qo": []})
    syn_evn = defaultdict(lambda: {"pos": [], "next_qo": []})

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        is_ha = (ln.section == "H" and str(ln.language) == "A")
        odd = _fnum(ln.folio) % 2 == 1
        words = [t.word for t in ln.tokens]
        L = len(words)
        for i, w in enumerate(words):
            st, sf = _split6(w)
            if not sf:
                continue
            if is_ha:
                stems_ha[sf][st] += 1
            else:
                stems_cb[sf][st] += 1
                p = i / max(L - 1, 1)
                syn_cb[sf]["pos"].append(p)
                syn_cb[sf]["init"].append(1 if i == 0 else 0)
                syn_cb[sf]["fin"].append(1 if i == L - 1 else 0)
                (syn_odd if odd else syn_evn)[sf]["pos"].append(p)
                if i + 1 < L:
                    nq = 1 if words[i + 1].startswith("qo") else 0
                    syn_cb[sf]["next_qo"].append(nq)
                    (syn_odd if odd else syn_evn)[sf]["next_qo"].append(nq)
                if i > 0:
                    syn_cb[sf]["prev_qo"].append(1 if words[i - 1].startswith("qo") else 0)

    # 1. 6x6 Stem Cosine & Jaccard (stems >= 3 occ)
    cos_mat = {s1: {} for s1 in SUFS6}
    jac_mat = {s1: {} for s1 in SUFS6}
    sets3 = {s: {st for st, c in stems_cb[s].items() if c >= 3} for s in SUFS6}
    for s1 in SUFS6:
        for s2 in SUFS6:
            cos_mat[s1][s2] = round(_cosine(stems_cb[s1], stems_cb[s2]), 4)
            u = len(sets3[s1] | sets3[s2])
            jac_mat[s1][s2] = round(len(sets3[s1] & sets3[s2]) / max(u, 1), 4)

    # Mean off-diagonal cosine of `-in` vs mean off-diagonal cosine among the other 5 suffixes
    in_cos = [cos_mat["in"][s] for s in SUFS6 if s != "in"]
    oth5 = [s for s in SUFS6 if s != "in"]
    oth5_cos = [cos_mat[s1][s2] for i, s1 in enumerate(oth5) for s2 in oth5[i + 1:]]
    _, p_in_iso = mannwhitneyu(in_cos, oth5_cos, alternative="less")

    # 2. Stem concentration (Top-5 stem token share) for each of the 6 suffixes
    conc = {}
    for s in SUFS6:
        tot = sum(stems_cb[s].values())
        top5 = stems_cb[s].most_common(5)
        conc[s] = {
            "n_tokens": tot,
            "n_unique_stems": len(stems_cb[s]),
            "top5_share_pct": round(100.0 * sum(c for _, c in top5) / max(tot, 1), 2),
            "top5_stems": [(st, c) for st, c in top5],
            "mean_cos_to_other5": round(float(np.mean([cos_mat[s][o] for o in SUFS6 if o != s])), 4),
        }

    # 3. Syntactic profile of all 6 suffixes (including -in) + Odd/Even
    syn_out = {}
    for s in SUFS6:
        d = syn_cb[s]
        syn_out[s] = {
            "mean_pos": round(float(np.mean(d["pos"])), 4),
            "odd_pos": round(float(np.mean(syn_odd[s]["pos"])), 4),
            "even_pos": round(float(np.mean(syn_evn[s]["pos"])), 4),
            "line_init_pct": round(100.0 * float(np.mean(d["init"])), 2),
            "line_final_pct": round(100.0 * float(np.mean(d["fin"])), 2),
            "next_qo_pct": round(100.0 * float(np.mean(d["next_qo"])), 2),
            "prev_qo_pct": round(100.0 * float(np.mean(d["prev_qo"])), 2),
        }

    # Also check Herbal-A `-in` stem concentration
    ha_in_tot = sum(stems_ha["in"].values())
    ha_in_top5 = stems_ha["in"].most_common(5)

    out = {
        "experiment": "Exp579: Anatomy of the Isolated -in Suffix Stem Family vs the 5-Suffix Productive Paradigm",
        "stem_cosine_isolation_test": {
            "in_mean_cos_to_other5": round(float(np.mean(in_cos)), 4),
            "other5_pairwise_mean_cos": round(float(np.mean(oth5_cos)), 4),
            "mwu_p_in_less": float(f"{p_in_iso:.3e}"),
        },
        "stem_concentration_and_top5": conc,
        "herbalA_in_top5": {
            "n_tokens": ha_in_tot,
            "top5_share_pct": round(100.0 * sum(c for _, c in ha_in_top5) / max(ha_in_tot, 1), 2),
            "top5_stems": ha_in_top5,
        },
        "syntactic_profiles_6suffix": syn_out,
        "cosine_matrix_6x6": cos_mat,
        "jaccard_ge3_matrix_6x6": jac_mat,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp579 Stem Isolation: -in mean cos={np.mean(in_cos):.4f} vs other-5 mean cos={np.mean(oth5_cos):.4f} (MW p={p_in_iso:.3e})")
    for s in SUFS6:
        c = conc[s]
        sy = syn_out[s]
        print(f"  -{s:3s} (n={c['n_tokens']:4d}, V={c['n_unique_stems']:3d}, top5={c['top5_share_pct']:5.1f}%): "
              f"mean_cos={c['mean_cos_to_other5']:.3f} | pos={sy['mean_pos']:.3f} | init={sy['line_init_pct']:4.1f}% | fin={sy['line_final_pct']:4.1f}% | nqo={sy['next_qo_pct']:4.1f}%")
    print("  -in Top-5 stems (Currier B):", conc["in"]["top5_stems"])
    print("  -in Top-5 stems (Herbal A) :", ha_in_top5)
    return out


if __name__ == "__main__":
    run_exp579()
