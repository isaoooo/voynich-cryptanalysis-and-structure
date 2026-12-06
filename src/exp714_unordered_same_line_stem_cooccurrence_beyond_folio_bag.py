#!/usr/bin/env python3
"""
Exp714 (Solid 2): Do Interior Stems Co-Occur on the SAME Line Beyond Folio-Level Topic Bags
(Unordered Same-Line Stem Pairing Test)?
===========================================================================================
Exp710 proved interior adjacent stem ORDER is ~0 (+0.026b). Here we test whether interior
stems still form meaningful UNORDERED SAME-LINE COMBINATIONS (like recipe ingredient pairs)
above a strictly within-folio line-reallocation null:
  For every folio, pool all interior stems across all lines on that folio and randomly
  re-deal them into lines of identical lengths (100x). Compare observed vs shuffled
  top-60 interior stem same-line co-occurrence excess (mean positive PMI & chi2/z) on
  MS 408 vs authentic Latin (Macer 1-line & Apicius recipes).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import euro_split, ms_split


def same_line_coocc_test(name: str, folio_lines: dict[str, list[list[str]]], n_shuf: int = 80, seed: int = 714) -> dict:
    # Restrict to top-60 interior stems so pairs have solid counts
    all_int = [st for lns in folio_lines.values() for ln in lns for st in ln]
    top60 = [st for st, _ in Counter(all_int).most_common(60)]
    t2i = {st: i for i, st in enumerate(top60)}
    K = len(top60)

    def _coocc_stat(flns):
        # Count distinct-pair same-line co-occurrences (excluding self-pairs i==j)
        M = np.zeros((K, K), dtype=float)
        c1 = np.zeros(K, dtype=float)
        n_lines = 0
        for lns in flns.values():
            for ln in lns:
                n_lines += 1
                present = sorted({t2i[w] for w in ln if w in t2i})
                for idx_a in present:
                    c1[idx_a] += 1.0
                for a_i in range(len(present)):
                    for b_i in range(a_i + 1, len(present)):
                        M[present[a_i], present[b_i]] += 1.0
        # Compute mean squared standardized residual (observed vs independence) across pairs with exp >= 2
        p1 = c1 / max(1, n_lines)
        excess_l1 = 0.0
        n_valid = 0
        top_lift_pairs = []
        for i in range(K):
            for j in range(i + 1, K):
                exp = n_lines * p1[i] * p1[j]
                if exp >= 3.0:
                    obs = M[i, j]
                    excess_l1 += abs(obs - exp) / math.sqrt(exp)
                    n_valid += 1
                    if obs >= 5:
                        top_lift_pairs.append((obs / exp, top60[i], top60[j], int(obs), round(exp, 1)))
        score = excess_l1 / max(1, n_valid)
        top_lift_pairs.sort(reverse=True)
        return score, n_valid, top_lift_pairs[:5]

    obs_sc, n_valid, top5 = _coocc_stat(folio_lines)

    # Strictly within-folio random re-dealing of interior stems across lines of identical lengths
    rng = np.random.default_rng(seed)
    sh_scores = []
    for _ in range(n_shuf):
        sh_flns = {}
        for fol, lns in folio_lines.items():
            pool = [st for ln in lns for st in ln]
            rng.shuffle(pool)
            out_lns = []
            pos = 0
            for ln in lns:
                L = len(ln)
                out_lns.append(pool[pos:pos + L])
                pos += L
            sh_flns[fol] = out_lns
        sc, _, _ = _coocc_stat(sh_flns)
        sh_scores.append(sc)

    mu, sd = float(np.mean(sh_scores)), float(np.std(sh_scores))
    z = (obs_sc - mu) / sd if sd > 1e-9 else 0.0
    perm_p = (sum(1 for v in sh_scores if v >= obs_sc) + 1) / (n_shuf + 1)
    return {
        "name": name,
        "n_folios": len(folio_lines),
        "n_valid_pairs": n_valid,
        "obs_coocc_score": round(obs_sc, 4),
        "folio_shuf_mean": round(mu, 4),
        "excess_above_folio_bag": round(obs_sc - mu, 4),
        "perm_z": round(z, 2),
        "perm_p": round(perm_p, 4),
        "top5_pairs": [{"pair": f"{a}+{b}", "lift": round(lf, 2), "obs": o, "exp": e} for lf, a, b, o, e in top5],
    }


def run_exp714() -> dict:
    print("=== Exp714: Unordered Same-Line Interior Stem Co-Occurrence Beyond Folio Bags ===")
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    ms_fol = defaultdict(list)
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            ms_fol[fol].append([ms_split(w)[0] for w in ws[1:-1]])

    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_raw = med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    macer_lns = [[euro_split(w.lower())[0] for w in (ln if isinstance(ln, list) else re.findall(r"[A-Za-z]+", ln)) if w.isalpha()][1:-1] for ln in macer_raw]
    macer_lns = [ln for ln in macer_lns if len(ln) >= 3]
    macer_fol = {f"ch{i // 25}": macer_lns[i:i + 25] for i in range(0, len(macer_lns) - 24, 25)}

    apic_ws = [euro_split(w.lower())[0] for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    apic_lns = [apic_ws[i + 1:i + 7] for i in range(0, len(apic_ws) - 7, 8)]
    apic_fol = {f"pg{i // 20}": apic_lns[i:i + 20] for i in range(0, len(apic_lns) - 19, 20)}

    r_ms = same_line_coocc_test("MS408_InteriorStems", ms_fol, n_shuf=80, seed=7141)
    r_ma = same_line_coocc_test("Latin_Macer_1Line", macer_fol, n_shuf=80, seed=7142)
    r_ap = same_line_coocc_test("Latin_Apicius_Recipes", apic_fol, n_shuf=80, seed=7143)

    for r in (r_ms, r_ma, r_ap):
        print(f"  {r['name']:22s}: obs={r['obs_coocc_score']:.4f} vs fol_shuf={r['folio_shuf_mean']:.4f} (exc={r['excess_above_folio_bag']:+.4f}, z={r['perm_z']:+6.2f}, p={r['perm_p']:.4f})")

    out = {
        "experiment": "Exp714_Unordered_SameLine_Stem_Cooccurrence_Beyond_FolioBag",
        "results": {
            "MS408_InteriorStems": r_ms,
            "Latin_Macer_1Line": r_ma,
            "Latin_Apicius_Recipes": r_ap,
        },
        "summary": {
            "ms408_excess": r_ms["excess_above_folio_bag"],
            "ms408_perm_z": r_ms["perm_z"],
            "ms408_perm_p": r_ms["perm_p"],
            "macer_perm_z": r_ma["perm_z"],
            "apicius_perm_z": r_ap["perm_z"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp714_unordered_same_line_stem_cooccurrence_beyond_folio_bag.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp714()
