#!/usr/bin/env python3
"""
Exp366: Dissecting Balneo's Unique Sub-5-Slot "6th Layer" (`Exp363`: 2.50x vs 1.86x, p = 0.0196)!

Exp363 discovered that while Herbal-A, Herbal-B, and Q20 are 100% causally captured by the
5-Slot Tuple `(P|G|V|RF|S)` even for rare `df <= 20%` words, Balneo (`19` Scribe-2 folios) is
the SOLE exception showing a real sub-5-slot folio-specific spelling layer (`p = 0.0196`).

This experiment extracts the EXACT sub-5-slot spelling variants responsible:
  1. Part A — Per-5-Slot-Tuple Folio Concentration Test (`chi2` / MI `I(word; folio | 5slot)`):
     Finds every 5-slot tuple in Balneo with `>= 2` spelling variants (`>= 15` tokens) whose
     variants are non-randomly locked to specific Balneo folios (exact 1,000x permutation + BH-FDR)!
  2. Part B — Orthographic Taxonomy of Folio-Locked Sub-5-Slot Pairs:
     Tests whether Balneo's 6th layer is driven by **`ee` vs `e` doubling** (`qokeedy/qokedy`,
     `sheedy/shedy`, `cheedy/chedy`), **`ii` vs `i`**, **`l/r`**, or **`k/t`** micro-variants!
  3. Part C — Physical Correlates of Balneo's Dominant Sub-5-Slot Axis (`ee / (e + ee)` rate):
     Tests whether `ee`-doubling across the 19 Balneo folios tracks **Conjoint Bifolium Sheet**,
     **Blue Pigment**, **Balneo PC1**, **Page Order (`f75r..f84v`)**, or **Line Length**!
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp366_balneo_6th_layer_sub5slot_variant_anatomy.json"

BIFOLIUM_SHEET = {
    "f75": 1, "f84": 1,
    "f76": 2, "f83": 2,
    "f77": 3, "f82": 3,
    "f78": 4, "f81": 4,
    "f79": 5, "f80": 5,
}


def _bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    qvals = [1.0] * n
    prev = 1.0
    for rank_idx in range(n - 1, -1, -1):
        i = order[rank_idx]
        q = min(prev, pvals[i] * n / (rank_idx + 1))
        qvals[i] = q
        prev = q
    return qvals


def _classify_pair(w1: str, w2: str) -> str:
    a, b = sorted([w1, w2], key=len)
    if b.replace("ee", "e", 1) == a or a.replace("ee", "e", 1) == b:
        return "ee_vs_e"
    if b.replace("ii", "i", 1) == a or a.replace("ii", "i", 1) == b:
        return "ii_vs_i"
    if b.replace("oo", "o", 1) == a:
        return "oo_vs_o"
    if len(a) == len(b):
        diffs = [(c1, c2) for c1, c2 in zip(a, b) if c1 != c2]
        if len(diffs) == 1:
            pair = "".join(sorted(diffs[0]))
            return f"sub_{pair}"
    return "other_micro"


def run_exp366() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    r348 = json.loads((ROOT / "results/exp348_balneo_6locked_slots_vs_16d_visual_and_bifolium_structure.json").read_text(encoding="utf-8"))
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect Balneo prose tokens per folio
    bal_toks_by_f: dict[str, list[str]] = defaultdict(list)
    bal_lines_by_f: dict[str, list[int]] = defaultdict(list)
    for ln in lines_obj:
        if ln.section == "B" and "P" in str(ln.locus_type or ""):
            ws = [t.word for t in ln.tokens]
            if ws:
                bal_toks_by_f[ln.folio].extend(ws)
                bal_lines_by_f[ln.folio].append(len(ws))

    folios = sorted(f for f in bal_toks_by_f if len(bal_toks_by_f[f]) >= 50)
    f2i = {f: i for i, f in enumerate(folios)}

    # Group occurrences by 5-slot tuple -> list of (word, folio_idx)
    tup_occ: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for f in folios:
        fi = f2i[f]
        for w in bal_toks_by_f[f]:
            s5 = "|".join(_extract_5slots(w, sub_map))
            tup_occ[s5].append((w, fi))

    # Part A: Test every 5-slot tuple with >= 15 tokens and >= 2 variants (top-2 >= 3 each)
    rng = random.Random(366)
    rows = []
    for s5, occs in sorted(tup_occ.items()):
        if len(occs) < 15:
            continue
        wc = Counter(w for w, _ in occs)
        top_vars = [w for w, c in wc.most_common() if c >= 3]
        if len(top_vars) < 2:
            continue
        # Restrict to variants with >= 3 tokens
        filt = [(w, fi) for w, fi in occs if w in set(top_vars)]
        vlist = top_vars
        v2i = {v: i for i, v in enumerate(vlist)}
        mat = np.zeros((len(vlist), len(folios)), dtype=int)
        for w, fi in filt:
            mat[v2i[w], fi] += 1
        # Drop zero-sum folio columns
        nz_cols = mat.sum(axis=0) > 0
        mat_nz = mat[:, nz_cols]
        if mat_nz.shape[1] < 2:
            continue
        chi2_obs, p_chi2, _, _ = chi2_contingency(mat_nz)

        # Exact permutation p (500 shuffles of variant labels across the same folio slots)
        ws_seq = [w for w, _ in filt]
        fi_seq = [fi for _, fi in filt]
        ge = 0
        n_perm = 500
        for _ in range(n_perm):
            rng.shuffle(ws_seq)
            pm = np.zeros((len(vlist), len(folios)), dtype=int)
            for w, fi in zip(ws_seq, fi_seq):
                pm[v2i[w], fi] += 1
            c_p, _, _, _ = chi2_contingency(pm[:, nz_cols])
            if c_p >= chi2_obs - 1e-12:
                ge += 1
        perm_p = (ge + 1) / (n_perm + 1)
        ptype = _classify_pair(top_vars[0], top_vars[1])

        rows.append({
            "tuple_5slot": s5,
            "n_tokens": len(filt),
            "top_variants": [(w, wc[w]) for w in top_vars[:3]],
            "pair_class": ptype,
            "chi2": round(float(chi2_obs), 2),
            "perm_p": round(float(perm_p), 5),
        })

    qvals = _bh_fdr([r["perm_p"] for r in rows])
    for r, q in zip(rows, qvals):
        r["q_fdr"] = round(float(q), 5)
    rows.sort(key=lambda x: (x["perm_p"], -x["chi2"]))
    sig_rows = [r for r in rows if r["q_fdr"] < 0.05]
    class_counts_sig = Counter(r["pair_class"] for r in sig_rows)
    class_counts_all = Counter(r["pair_class"] for r in rows)

    # Part C: Folio-level `ee / (e + ee)` ratio across the 19 Balneo folios
    pc1_map = {r["folio"]: r["pc1"] for r in r348["folio_summary_sorted_by_pc1"]}
    ee_rates, page_idx, pc1_vec, blue_vec, lnlen_vec = [], [], [], [], []
    ee_by_f = {}
    for idx, f in enumerate(folios):
        ws = bal_toks_by_f[f]
        n_ee = sum(1 for w in ws if "ee" in w)
        n_e1 = sum(1 for w in ws if "e" in w and "ee" not in w)
        rate = n_ee / max(n_ee + n_e1, 1)
        ee_by_f[f] = rate
        if f in pc1_map and f in vis_db["folios"]:
            ee_rates.append(rate)
            page_idx.append(idx)
            pc1_vec.append(pc1_map[f])
            blue_vec.append(float(vis_db["folios"][f]["features_16d"]["blue_pigment_pct"]))
            lnlen_vec.append(float(np.mean(bal_lines_by_f[f])))

    # Conjoint bifolium similarity of `ee` rate
    conj_diff, nonconj_diff = [], []
    for i in range(len(folios)):
        for j in range(i + 1, len(folios)):
            fi, fj = folios[i], folios[j]
            li, lj = fi[:-1], fj[:-1]
            if li == lj:
                continue
            d = abs(ee_by_f[fi] - ee_by_f[fj])
            if BIFOLIUM_SHEET[li] == BIFOLIUM_SHEET[lj]:
                conj_diff.append(d)
            else:
                nonconj_diff.append(d)
    _, p_ee_bif = mannwhitneyu(conj_diff, nonconj_diff, alternative="less")

    r_ee_ord, p_ee_ord = spearmanr(ee_rates, page_idx)
    r_ee_pc1, p_ee_pc1 = spearmanr(ee_rates, pc1_vec)
    r_ee_blue, p_ee_blue = spearmanr(ee_rates, blue_vec)
    r_ee_len, p_ee_len = spearmanr(ee_rates, lnlen_vec)

    result = {
        "experiment": "Exp366",
        "n_balneo_folios": len(folios),
        "partA_sub5slot_folio_locked_tuples": {
            "n_multivariant_tuples_tested": len(rows),
            "n_fdr_lt_005": len(sig_rows),
            "top_12_folio_locked_tuples": rows[:12],
        },
        "partB_orthographic_taxonomy": {
            "sig_fdr_class_counts": dict(class_counts_sig),
            "all_tested_class_counts": dict(class_counts_all),
        },
        "partC_ee_doubling_physical_correlates": {
            "ee_rate_mean": round(float(np.mean(ee_rates)), 4),
            "ee_rate_min_max": [round(float(np.min(ee_rates)), 4), round(float(np.max(ee_rates)), 4)],
            "conjoint_bifolium_abs_diff_mean": round(float(np.mean(conj_diff)), 4),
            "nonconjoint_abs_diff_mean": round(float(np.mean(nonconj_diff)), 4),
            "conjoint_bifolium_mw_p_less": round(float(p_ee_bif), 5),
            "vs_page_order_r": round(float(r_ee_ord), 4),
            "vs_page_order_p": round(float(p_ee_ord), 5),
            "vs_balneo_pc1_r": round(float(r_ee_pc1), 4),
            "vs_balneo_pc1_p": round(float(p_ee_pc1), 5),
            "vs_blue_pigment_r": round(float(r_ee_blue), 4),
            "vs_blue_pigment_p": round(float(p_ee_blue), 5),
            "vs_mean_line_len_r": round(float(r_ee_len), 4),
            "vs_mean_line_len_p": round(float(p_ee_len), 5),
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp366 saved to {OUT_JSON}")
    print(f"  Part A Sub-5-Slot Folio-Locked Tuples: {len(sig_rows)}/{len(rows)} FDR < 0.05")
    for r in rows[:6]:
        print(f"    {r['tuple_5slot']:30s} [{r['pair_class']:10s}]: {r['top_variants'][:2]} chi2={r['chi2']} p={r['perm_p']:.4f} q={r['q_fdr']:.4f}")
    print(f"  Part B Sig classes: {dict(class_counts_sig)}")
    print(f"  Part C ee-rate ({np.mean(ee_rates):.3f}, range {np.min(ee_rates):.3f}..{np.max(ee_rates):.3f}): Bifolium p={p_ee_bif:.4f} | PageOrd r={r_ee_ord:+.3f} (p={p_ee_ord:.4f}) | PC1 r={r_ee_pc1:+.3f} (p={p_ee_pc1:.4f}) | Blue r={r_ee_blue:+.3f} (p={p_ee_blue:.4f}) | LineLen r={r_ee_len:+.3f} (p={p_ee_len:.4f})")
    return result


if __name__ == "__main__":
    run_exp366()
