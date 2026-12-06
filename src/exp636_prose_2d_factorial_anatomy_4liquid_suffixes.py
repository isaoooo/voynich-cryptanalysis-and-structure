#!/usr/bin/env python3
"""
Exp636: Prose 2D Factorial Anatomy (`V:a/V:o` × `-l/-r`) of the 4 Liquid Nominal Suffixes
(`-al, -ol, -ar, -or`) — Bridging Exp634's Physical-Label 2D Classifier Directly Into Body Prose!

Prior-check context (src/check_prior_experiments.py):
  - Exp634 discovered a massive 6×4 physical-label × 4-liquid-suffix 2D classifier matrix
    (chi2=60.14, p=2.38e-7, Cramer's V=0.309): Lz Zodiac 85% V:a (-al/-ar), Lf Plants 64% V:o
    (-ol/-or), Lt Tubes 86% -l (-al/-ol), Ls Stars 63% -r (-ar/-or).
  - Tests whether the EXACT same 4 liquid suffixes (`-al, -ol, -ar, -or`) preserve a clean 2D
    factorial separation (`V:a` vs `V:o` × `-l` vs `-r`) inside Currier-B and Currier-A body prose:
      1. Overall & strictly same-stem minimal-pair (`X+al / X+ol / X+ar / X+or`) line position,
         `W_0` rate, `W_last` rate, and `next qo-` rate (paired Wilcoxon for `a vs o` and `l vs r`).
      2. Section & dialect specialization across Herbal-A, Pharma-A, Herbal-B, Balneo-B, Q20-B.
      3. Blind Odd->Even replication of the 4-suffix × 6-feature profile matrix!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp636_prose_2d_factorial_anatomy_4liquid_suffixes.json"
LIQUIDS = ["al", "ol", "ar", "or"]


def _split_liq(w: str):
    for s in LIQUIDS:
        if w.endswith(s) and len(w) > 2:
            return w[:-2], s
    return None, None


def run_exp636() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect per-token records for Currier B and Currier A prose
    recs = {"B": [], "A": []}
    sec_counts = defaultdict(Counter)

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        lang = str(ln.language)
        if lang not in ("A", "B"):
            continue
        sec_key = f"{ln.section}_{lang}"
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        fn = _fnum(ln.folio)
        par = fn % 2
        for j, w in enumerate(ws):
            st, s = _split_liq(w)
            if s is None:
                continue
            sec_counts[sec_key][s] += 1
            rel = j / max(L - 1, 1)
            is_w0 = 1 if j == 0 else 0
            is_wl = 1 if j == L - 1 else 0
            nxt_qo = (1 if ws[j + 1].startswith("qo") else 0) if j + 1 < L else None
            nxt_aiin = (1 if ws[j + 1].endswith(("aiin", "ain", "in")) else 0) if j + 1 < L else None
            prv_edy = (1 if ws[j - 1].endswith("edy") else 0) if j > 0 else None
            recs[lang].append((st, s, rel, is_w0, is_wl, nxt_qo, nxt_aiin, prv_edy, par))

    def _summarize_lang(lang: str) -> dict:
        data = recs[lang]
        by_s = defaultdict(list)
        by_s_par = defaultdict(list)
        stem_s = defaultdict(lambda: defaultdict(list))
        for r in data:
            st, s, rel, w0, wl, nqo, nai, pedy, par = r
            by_s[s].append(r)
            by_s_par[(s, par)].append(r)
            stem_s[st][s].append(r)

        def _prof(rows):
            n = len(rows)
            if n == 0:
                return {}
            nqos = [r[5] for r in rows if r[5] is not None]
            nais = [r[6] for r in rows if r[6] is not None]
            peds = [r[7] for r in rows if r[7] is not None]
            return {
                "n": n,
                "mean_pos": round(float(np.mean([r[2] for r in rows])), 4),
                "w0_pct": round(100.0 * float(np.mean([r[3] for r in rows])), 2),
                "wlast_pct": round(100.0 * float(np.mean([r[4] for r in rows])), 2),
                "next_qo_pct": round(100.0 * float(np.mean(nqos)), 2) if nqos else 0.0,
                "next_in_pct": round(100.0 * float(np.mean(nais)), 2) if nais else 0.0,
                "prev_edy_pct": round(100.0 * float(np.mean(peds)), 2) if peds else 0.0,
            }

        profiles = {f"-{s}": _prof(by_s[s]) for s in LIQUIDS}

        # Orthogonal 2x2 factorial contrasts on ALL tokens:
        # 1. V:a (-al/-ar) vs V:o (-ol/-or)
        va_pos = [r[2] for s in ("al", "ar") for r in by_s[s]]
        vo_pos = [r[2] for s in ("ol", "or") for r in by_s[s]]
        _, p_pos_ao = mannwhitneyu(va_pos, vo_pos, alternative="two-sided")
        # 2. -l (-al/-ol) vs -r (-ar/-or)
        vl_pos = [r[2] for s in ("al", "ol") for r in by_s[s]]
        vr_pos = [r[2] for s in ("ar", "or") for r in by_s[s]]
        _, p_pos_lr = mannwhitneyu(vl_pos, vr_pos, alternative="two-sided")

        # Same-stem minimal-pair paired Wilcoxon tests (strictly holding stem X constant, >=5 each)
        def _same_stem_pair(s1: str, s2: str) -> dict:
            diffs_pos, diffs_qo, diffs_in = [], [], []
            stems_used = []
            for st, sd in sorted(stem_s.items()):
                if len(sd[s1]) >= 5 and len(sd[s2]) >= 5:
                    stems_used.append(st)
                    diffs_pos.append(float(np.mean([r[2] for r in sd[s1]])) - float(np.mean([r[2] for r in sd[s2]])))
                    q1 = [r[5] for r in sd[s1] if r[5] is not None]
                    q2 = [r[5] for r in sd[s2] if r[5] is not None]
                    diffs_qo.append(100.0 * (float(np.mean(q1)) - float(np.mean(q2))) if q1 and q2 else 0.0)
                    i1 = [r[6] for r in sd[s1] if r[6] is not None]
                    i2 = [r[6] for r in sd[s2] if r[6] is not None]
                    diffs_in.append(100.0 * (float(np.mean(i1)) - float(np.mean(i2))) if i1 and i2 else 0.0)
            n_st = len(stems_used)
            if n_st >= 6:
                _, p_p = wilcoxon(diffs_pos) if any(x != 0 for x in diffs_pos) else (0.0, 1.0)
                _, p_q = wilcoxon(diffs_qo) if any(x != 0 for x in diffs_qo) else (0.0, 1.0)
                _, p_i = wilcoxon(diffs_in) if any(x != 0 for x in diffs_in) else (0.0, 1.0)
            else:
                p_p = p_q = p_i = 1.0
            return {
                "n_shared_stems": n_st,
                "pos_diff_s1_minus_s2": round(float(np.mean(diffs_pos)), 4) if n_st else 0.0,
                "pos_n_positive": sum(1 for x in diffs_pos if x > 0),
                "pos_wilcoxon_p": float(f"{p_p:.3e}"),
                "next_qo_diff_pp": round(float(np.mean(diffs_qo)), 2) if n_st else 0.0,
                "next_qo_wilcoxon_p": float(f"{p_q:.3e}"),
                "next_in_diff_pp": round(float(np.mean(diffs_in)), 2) if n_st else 0.0,
                "next_in_wilcoxon_p": float(f"{p_i:.3e}"),
            }

        same_stem = {
            "al_vs_ol_vowel_a_vs_o_on_l": _same_stem_pair("al", "ol"),
            "ar_vs_or_vowel_a_vs_o_on_r": _same_stem_pair("ar", "or"),
            "al_vs_ar_coda_l_vs_r_on_a": _same_stem_pair("al", "ar"),
            "ol_vs_or_coda_l_vs_r_on_o": _same_stem_pair("ol", "or"),
        }

        # Blind Odd->Even replication across 4 suffixes x 5 rate metrics (20 cells, z-scored per metric)
        feats = ["mean_pos", "w0_pct", "wlast_pct", "next_qo_pct", "next_in_pct"]
        v_odd, v_even = [], []
        for f in feats:
            o_vals = np.array([_prof(by_s_par[(s, 1)])[f] for s in LIQUIDS], dtype=float)
            e_vals = np.array([_prof(by_s_par[(s, 0)])[f] for s in LIQUIDS], dtype=float)
            if o_vals.std() > 0 and e_vals.std() > 0:
                v_odd.extend(((o_vals - o_vals.mean()) / o_vals.std()).tolist())
                v_even.extend(((e_vals - e_vals.mean()) / e_vals.std()).tolist())
        r_oe, p_oe = spearmanr(v_odd, v_even) if len(v_odd) >= 8 else (0.0, 1.0)

        return {
            "n_liquid_tokens": len(data),
            "profiles": profiles,
            "factorial_all_tokens_pos": {
                "Va_mean_pos": round(float(np.mean(va_pos)), 4),
                "Vo_mean_pos": round(float(np.mean(vo_pos)), 4),
                "Va_minus_Vo": round(float(np.mean(va_pos) - np.mean(vo_pos)), 4),
                "Va_vs_Vo_mwu_p": float(f"{p_pos_ao:.3e}"),
                "L_mean_pos": round(float(np.mean(vl_pos)), 4),
                "R_mean_pos": round(float(np.mean(vr_pos)), 4),
                "L_minus_R": round(float(np.mean(vl_pos) - np.mean(vr_pos)), 4),
                "L_vs_R_mwu_p": float(f"{p_pos_lr:.3e}"),
            },
            "same_stem_minimal_pairs": same_stem,
            "blind_odd_even_20cell_profile": {
                "spearman_r": round(float(r_oe), 4),
                "spearman_p": float(f"{p_oe:.3e}"),
            },
        }

    # Section x 4-liquid contingency table
    target_secs = ["H_A", "P_A", "H_B", "B_B", "S_B"]
    mat_sec = np.array([[sec_counts[sk][s] for s in LIQUIDS] for sk in target_secs], dtype=int)
    c2_sec, p_sec, _, _ = chi2_contingency(mat_sec)
    # Within Currier-B only (H_B, B_B, S_B)
    mat_b = np.array([[sec_counts[sk][s] for s in LIQUIDS] for sk in ("H_B", "B_B", "S_B")], dtype=int)
    c2_b, p_b, _, _ = chi2_contingency(mat_b)
    sec_table = {}
    for sk in target_secs:
        tot = sum(sec_counts[sk][s] for s in LIQUIDS)
        sec_table[sk] = {
            "n_liquid": tot,
            "pct_within_liquid": {f"-{s}": round(100.0 * sec_counts[sk][s] / max(tot, 1), 2) for s in LIQUIDS},
        }

    out = {
        "experiment": "Exp636: Prose 2D Factorial Anatomy (`V:a/V:o` × `-l/-r`) of the 4 Liquid Nominal Suffixes (`-al, -ol, -ar, -or`)",
        "Currier_B_prose": _summarize_lang("B"),
        "Currier_A_prose": _summarize_lang("A"),
        "section_x_4liquid_matrix": {
            "all_5sections_chi2": round(float(c2_sec), 3),
            "all_5sections_p": float(f"{p_sec:.3e}"),
            "within_CurrierB_3sections_chi2": round(float(c2_b), 3),
            "within_CurrierB_3sections_p": float(f"{p_b:.3e}"),
            "per_section": sec_table,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp636()
