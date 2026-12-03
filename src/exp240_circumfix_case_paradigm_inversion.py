#!/usr/bin/env python3
"""
Exp240: Circumfix `Prefix x Suffix` Paradigm Inversion vs. Medieval Latin `Preposition x Case-Ending`
& Old Italian `Preposition x Inflection` (Bipartite 10x10 PMI Matrix QAP)!

Exp226–227 discovered massive stem- and slot-invariant circumfix coupling in MS 408
(`I(Prefix; Suffix | Exact Core, Slot) = +0.1597b, z = +63.5`, Odd->Even PMI r = +0.9213).

Exp240 tests whether MS 408's 10x10 `(Prefix x Suffix)` PMI matrix is structurally isomorphic
to a real historical language's bipartite government matrix:
  - Medieval Latin (Celsus + Macer): 10 Prepositions x 10 Case-Endings
  - Old Italian (Dante): 10 Prepositions/Clitics x 10 Inflectional Endings
  - PosCtrl1 (Split-Half Latin Prep x Case): validates exact bipartite matrix recovery power!
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix

OUT_JSON = ROOT / "results" / "exp240_circumfix_case_paradigm_inversion.json"

LAT_PREPS = ["in", "et", "ad", "cum", "de", "ex", "per", "vel", "ab", "pro"]
LAT_CASES = ["is", "um", "us", "ae", "am", "em", "os", "a", "o", "e"]

ITA_PREPS = ["di", "in", "a", "per", "con", "da", "che", "non", "la", "il"]
ITA_ENDS = ["re", "to", "no", "te", "si", "li", "a", "e", "i", "o"]


def _pmi_matrix_pairs(pairs: list[tuple[str, str]], rows: list[str], cols: list[str]) -> np.ndarray:
    R, C = len(rows), len(cols)
    ri = {x: i for i, x in enumerate(rows)}
    ci = {y: j for j, y in enumerate(cols)}
    mat = np.zeros((R, C), dtype=float)
    for a, b in pairs:
        if a in ri and b in ci:
            mat[ri[a], ci[b]] += 1.0
    tot = mat.sum() + R * C * 0.5
    p_ab = (mat + 0.5) / tot
    p_a = p_ab.sum(axis=1, keepdims=True)
    p_b = p_ab.sum(axis=0, keepdims=True)
    pmi = np.log2(p_ab / (p_a * p_b + 1e-12))
    sd = pmi.std()
    return (pmi - pmi.mean()) / sd if sd > 1e-9 else pmi


def _extract_prep_ending_pairs(words: list[str], preps: list[str], ends: list[str]) -> list[tuple[str, str]]:
    pset = set(preps)
    # Sort endings longest-first so "is" matches before "s", "um" before "m"
    ends_sorted = sorted(ends, key=len, reverse=True)
    pairs = []
    for i in range(len(words) - 1):
        if words[i] in pset and len(words[i + 1]) >= 3:
            nxt = words[i + 1]
            for e in ends_sorted:
                if nxt.endswith(e):
                    pairs.append((words[i], e))
                    break
    return pairs


def _bipartite_qap_align(A: np.ndarray, B: np.ndarray, n_perm: int = 300, seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Find row permutation pr and col permutation pc maximizing corr(A, B[pr][:, pc])
    via alternating Hungarian + 2-opt refinement, with 300x empirical permutation null.
    """
    R, C = A.shape
    rng = np.random.default_rng(seed)

    def _run_opt(B_target: np.ndarray, n_restarts: int = 12) -> tuple[np.ndarray, np.ndarray, float]:
        best_val = -1e9
        best_pr = np.arange(R)
        best_pc = np.arange(C)
        for rs in range(n_restarts):
            pr = np.arange(R) if rs == 0 else rng.permutation(R)
            pc = np.arange(C) if rs == 0 else rng.permutation(C)
            for _ in range(15):
                # Fix pc -> optimal pr via Hungarian on A @ B[:, pc].T
                cost_r = -(A @ B_target[:, pc].T)
                _, new_pr = linear_sum_assignment(cost_r)
                # Fix pr -> optimal pc via Hungarian on A.T @ B[pr, :]
                cost_c = -(A.T @ B_target[new_pr, :])
                _, new_pc = linear_sum_assignment(cost_c)
                if np.array_equal(new_pr, pr) and np.array_equal(new_pc, pc):
                    break
                pr, pc = new_pr, new_pc
            val = float(np.mean(A * B_target[np.ix_(pr, pc)]))
            if val > best_val:
                best_val = val
                best_pr, best_pc = pr.copy(), pc.copy()
        return best_pr, best_pc, best_val

    pr_opt, pc_opt, obs_val = _run_opt(B, n_restarts=20)

    # Null distribution: destroy bipartite structure of B by permuting entries inside each row independently
    # (preserves row marginals while destroying shared column structure!)
    null_vals = []
    for _ in range(n_perm):
        B_null = B.copy()
        for r in range(R):
            rng.shuffle(B_null[r])
        _, _, nv = _run_opt(B_null, n_restarts=4)
        null_vals.append(nv)
    null_arr = np.array(null_vals)
    z = float((obs_val - null_arr.mean()) / max(null_arr.std(), 1e-9))
    p = float((np.sum(null_arr >= obs_val) + 1) / (n_perm + 1))
    return pr_opt, pc_opt, {
        "bipartite_corr": round(obs_val, 4),
        "null_mean": round(float(null_arr.mean()), 4),
        "rel_z": round(z, 3),
        "perm_p": float(f"{p:.5f}"),
    }


def run_exp240() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ms_pairs = []
    p_cnt, s_cnt = Counter(), Counter()
    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        for t in ln.tokens:
            w = t.word
            if not w.isalpha() or len(w) < 3:
                continue
            p = _extract_ms_prefix(w)
            s = _extract_ms_suffix(w)
            if p != "NONE" and s != "NONE":
                ms_pairs.append((p, s))
                p_cnt[p] += 1
                s_cnt[s] += 1

    ms_top10_p = [x for x, _ in p_cnt.most_common(10)]
    ms_top10_s = [x for x, _ in s_cnt.most_common(10)]
    M_ms = _pmi_matrix_pairs(ms_pairs, ms_top10_p, ms_top10_s)

    # Load Latin (Celsus + Macer) & Old Italian (Dante)
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    cel_words = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").split() if w.isalpha()]
    mac_words = [w.lower() for w in med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    ita_words = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").split() if w.isalpha()]

    lat_pairs_1 = _extract_prep_ending_pairs(cel_words[:25000], LAT_PREPS, LAT_CASES)
    lat_pairs_2 = _extract_prep_ending_pairs(mac_words, LAT_PREPS, LAT_CASES)
    lat_pairs_all = lat_pairs_1 + lat_pairs_2
    ita_pairs = _extract_prep_ending_pairs(ita_words, ITA_PREPS, ITA_ENDS)

    M_lat1 = _pmi_matrix_pairs(lat_pairs_1, LAT_PREPS, LAT_CASES)
    M_lat2 = _pmi_matrix_pairs(lat_pairs_2, LAT_PREPS, LAT_CASES)
    M_lat_all = _pmi_matrix_pairs(lat_pairs_all, LAT_PREPS, LAT_CASES)
    M_ita = _pmi_matrix_pairs(ita_pairs, ITA_PREPS, ITA_ENDS)

    # PosCtrl: Cross-Author Latin (Celsus -> Macer) 10x10 Preposition x Case Government Alignment
    pr_pc, pc_pc, st_pc = _bipartite_qap_align(M_lat1, M_lat2, n_perm=300, seed=42)
    pc_prep_acc = 100.0 * float(np.mean([pr_pc[i] == i for i in range(10)]))
    pc_case_acc = 100.0 * float(np.mean([pc_pc[j] == j for j in range(10)]))

    # Target 1: MS 408 Circumfix (10x10) vs Medieval Latin Prep x Case (10x10)
    pr_ml, pc_ml, st_ml = _bipartite_qap_align(M_ms, M_lat_all, n_perm=300, seed=42)

    # Target 2: MS 408 Circumfix (10x10) vs Old Italian Prep x Inflection (10x10)
    pr_mi, pc_mi, st_mi = _bipartite_qap_align(M_ms, M_ita, n_perm=300, seed=42)

    res = {
        "experiment": "Exp240_Circumfix_Case_Paradigm_Inversion",
        "positive_control_cross_author_latin": {
            **st_pc,
            "exact_prep_top1_pct": round(pc_prep_acc, 1),
            "exact_case_top1_pct": round(pc_case_acc, 1),
        },
        "ms408_circumfix_10x10_vs_medieval_latin": {
            **st_ml,
            "exploratory_prefix_map": {ms_top10_p[i]: LAT_PREPS[pr_ml[i]] for i in range(10)},
            "exploratory_suffix_map": {ms_top10_s[j]: LAT_CASES[pc_ml[j]] for j in range(10)},
        },
        "ms408_circumfix_10x10_vs_old_italian": {
            **st_mi,
            "exploratory_prefix_map": {ms_top10_p[i]: ITA_PREPS[pr_mi[i]] for i in range(10)},
            "exploratory_suffix_map": {ms_top10_s[j]: ITA_ENDS[pc_mi[j]] for j in range(10)},
        },
        "headline_metrics": {
            "posctrl_latin_bipartite_z": st_pc["rel_z"],
            "posctrl_latin_bipartite_p": st_pc["perm_p"],
            "posctrl_exact_prep_pct": round(pc_prep_acc, 1),
            "posctrl_exact_case_pct": round(pc_case_acc, 1),
            "ms408_vs_latin_bipartite_z": st_ml["rel_z"],
            "ms408_vs_latin_bipartite_p": st_ml["perm_p"],
            "ms408_vs_italian_bipartite_z": st_mi["rel_z"],
            "ms408_vs_italian_bipartite_p": st_mi["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp240: PosCtrl Cross-Author Latin (Celsus->Macer): z={st_pc['rel_z']:+.2f} (p={st_pc['perm_p']}), "
          f"Prep Top-1={pc_prep_acc:.0f}%, Case Top-1={pc_case_acc:.0f}%")
    print(f"  MS 408 (10x10 Circumfix) vs Latin Prep x Case:   corr={st_ml['bipartite_corr']:.3f}, z={st_ml['rel_z']:+.2f} (p={st_ml['perm_p']})")
    print(f"  MS 408 (10x10 Circumfix) vs Italian Prep x End:  corr={st_mi['bipartite_corr']:.3f}, z={st_mi['rel_z']:+.2f} (p={st_mi['perm_p']})")
    return res


if __name__ == "__main__":
    run_exp240()
