#!/usr/bin/env python3
"""
Exp1009 ([Layer-4 Breakthrough Phase]): Direct Structural Comparison of MS 408
Against 4 Historical Non-Prose Closed-Code Record Systems (Galenic 4x4 Humoral
Table, Llullian Combinatorial Notation, Formulaic Recipe Ledger & Medieval
Cappelli Abbreviated Latin)
==============================================================================
Instead of comparing MS 408 only to ordinary narrative prose, we confront
MS 408 directly against 4 concrete non-prose / closed-code historical systems:
  1. `Sys1_Galenic_Humoral_4x4`: Fixed-slot Galenic De Gradibus records
     (Substance_Class + Hot/Cold + Dry/Moist + Degree_1..4 + Action) with
     bifolium-grouped chapters & online suffix agreement.
  2. `Sys2_Llullian_Combinatorial`: Ramon Llull Ars Brevis (1308) 9-to-18
     letter combinatorial chambers (non-repeating within-chamber substitution).
  3. `Sys3_Formulaic_Recipe_Ledger`: Standardized 1-line apothecary ledger
     (Header + Ingredient_Code + Process_Code + Vehicle + Dose_Closer).
  4. `Sys4_Cappelli_Abbreviated_Latin`: Authentic Celsus Latin heavily
     compressed via Cappelli-style suspension (3-char stem + std abbrev marks).
  Plus `Celsus_Narrative_Prose` as the baseline!

All 6 systems are evaluated on 5 Paradigm-Geometry Diagnostics:
  D1. Within-Class Mutual Exclusivity (`Delta_PMI = Cross_PMI - Within_PMI`)
  D2. Slot Specialization (`I(Top50 ; Line_Slot)` in bits)
  D3. Top-50 Carrier Share of 25-Leaf Topic MI (%)
  D4. Effective Dimensionality (`PR_60`)
  D5. Top-50 Transition Antisymmetry (`pp` excess above shuffle)

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp982_stars_0148bit_leaf_topic_mi_source_decomposition_top50_vs_compound_vs_atomic import (
    decompose_docs,
)
from exp985_effective_dimensionality_svd_spectrum_ms408_vs_latin_and_italian import (
    svd_dim_profile,
)


def slot5(i: int, n: int) -> int:
    if n <= 1 or i == 0:
        return 0
    if i == n - 1:
        return 4
    r = i / (n - 1)
    return 1 if r < 0.35 else (2 if r < 0.65 else 3)


def eval_paradigm_5d(name: str, lines_st: list[list[str]], lines_wr: list[list[str]], seed: int) -> dict:
    all_st = [w for l in lines_st for w in l]
    all_wr = [w for l in lines_wr for w in l]
    cnt = Counter(all_st)
    top50 = [w for w, _ in cnt.most_common(50)]
    t50_set = set(top50)
    tot = len(all_st)

    # D1: Mutual Exclusivity via K=5 distributional clustering of Top-50
    left_c = {s: Counter() for s in top50}
    right_c = {s: Counter() for s in top50}
    slot_c = {s: np.zeros(5, dtype=float) for s in top50}
    adj_bg = Counter()
    tot_adj = 0
    for l in lines_st:
        n = len(l)
        for i, s in enumerate(l):
            if s in t50_set:
                slot_c[s][slot5(i, n)] += 1.0
                if i > 0:
                    left_c[s][l[i - 1]] += 1
                if i + 1 < n:
                    right_c[s][l[i + 1]] += 1
            if i + 1 < n:
                tot_adj += 1
                if s in t50_set and l[i + 1] in t50_set:
                    adj_bg[(s, l[i + 1])] += 1

    t20 = top50[:20]
    X = np.array([
        [left_c[s][k] / max(1, cnt[s]) for k in t20]
        + [right_c[s][k] / max(1, cnt[s]) for k in t20]
        + (slot_c[s] / max(1, cnt[s])).tolist()
        for s in top50
    ], dtype=float)
    Xz = (X - X.mean(axis=0, keepdims=True)) / np.maximum(X.std(axis=0, keepdims=True), 1e-9)
    lab = fcluster(linkage(pdist(Xz, metric="euclidean"), method="ward"), 5, criterion="maxclust")
    s2c = {s: int(c) for s, c in zip(top50, lab)}

    w_pmi, c_pmi = [], []
    for a in top50:
        for b in top50:
            if a == b:
                continue
            pa, pb = cnt[a] / tot, cnt[b] / tot
            pab = (adj_bg[(a, b)] + 0.25) / (tot_adj + 0.25 * 2500)
            pmi = math.log2(pab / max(pa * pb, 1e-12))
            if s2c[a] == s2c[b]:
                w_pmi.append(pmi)
            else:
                c_pmi.append(pmi)
    d1_excl = float(np.mean(c_pmi) - np.mean(w_pmi))

    # D2: Slot Specialization I(Top50 ; Slot5) in bits
    mat_sl = np.array([slot_c[s] for s in top50], dtype=float)
    st_tot = mat_sl.sum()
    p_ij = mat_sl / max(st_tot, 1.0)
    p_i = p_ij.sum(axis=1, keepdims=True)
    p_j = p_ij.sum(axis=0, keepdims=True)
    mask = p_ij > 0
    d2_slot_mi = float(np.sum(p_ij[mask] * np.log2(p_ij[mask] / (p_i * p_j)[mask])))

    # D3: Top-50 Carrier Share of 25-Leaf Topic MI
    L25 = min(400, len(all_st) // 25)
    docs25 = [all_st[i * L25 : (i + 1) * L25] for i in range(25)]
    dec = decompose_docs(name, docs25, seed)
    d3_top50_mi = float(dec["strata"]["1_Top50_Carrier"]["share_of_total_topic_mi_pct"])

    # D4: 60-Leaf SVD PR
    L60 = min(250, len(all_st) // 60)
    ds60 = [all_st[i * L60 : (i + 1) * L60] for i in range(60)]
    dw60 = [all_wr[i * L60 : (i + 1) * L60] for i in range(60)]
    d4_pr = float(svd_dim_profile(name, ds60, dw60)["participation_ratio"])

    # D5: Top-50 Transition Antisymmetry (pp)
    asym_num, asym_den = 0.0, 0.0
    for i, a in enumerate(top50):
        for b in top50[i + 1 :]:
            fab, fba = adj_bg[(a, b)], adj_bg[(b, a)]
            if fab + fba >= 5:
                asym_num += abs(fab - fba)
                asym_den += (fab + fba)
    d5_asym = 100.0 * asym_num / max(asym_den, 1.0)

    return {
        "name": name,
        "D1_exclusivity_delta_pmi": round(d1_excl, 3),
        "D2_slot_mi_bits": round(d2_slot_mi, 4),
        "D3_top50_topic_share_pct": round(d3_top50_mi, 1),
        "D4_svd_pr_60": round(d4_pr, 2),
        "D5_top50_asym_pct": round(d5_asym, 1),
    }


def gen_galenic_4x4(n_lines: int = 2000, seed: int = 10091):
    """Galenic De Gradibus 4x4 Humoral Table: [SubClass] [Hot/Cold] [Dry/Moist] [Deg1..4] [Action] [Dose]"""
    rng = np.random.default_rng(seed)
    slots = [
        [f"sub{i:02d}" for i in range(12)],          # Slot 0: Substance class
        ["calid", "frig", "temp", "ferv", "gel"],    # Slot 1: Thermal quality
        ["sicc", "humid", "arida", "moll", "visc"],  # Slot 2: Moisture quality
        ["gr1", "gr2", "gr3", "gr4", "med"],         # Slot 3: Degree 1..4
        [f"act{i:02d}" for i in range(10)],          # Slot 4: Medical action
        ["dr1", "dr2", "unc", "manip", "qsat", "fin"],  # Slot 5: Dose / closer
    ]
    rare = [f"herb{i:04d}x" for i in range(400)]
    wraps = [f"p{i}|s{j}" for i in range(5) for j in range(5)]
    # 3 bifolium chapters tilting Thermal/Moisture/Action
    l_st, l_wr = [], []
    for li in range(n_lines):
        mode = (li // 80) % 3
        line_s, line_w = [], []
        nw = int(rng.integers(6, 10))
        for wi in range(nw):
            s_idx = min(5, int(wi * 6 / nw))
            if rng.random() < 0.07:
                st = rare[int(rng.integers(0, len(rare)))]
            else:
                pool = slots[s_idx]
                p = np.ones(len(pool), dtype=float)
                p[(mode + s_idx) % len(pool)] *= 3.5
                p /= p.sum()
                st = pool[int(rng.choice(len(pool), p=p))]
            wp = np.ones(len(wraps), dtype=float)
            wp[(mode * 4 + s_idx) % len(wraps)] *= 3.0
            wp /= wp.sum()
            line_s.append(st)
            line_w.append(wraps[int(rng.choice(len(wraps), p=wp))])
        l_st.append(line_s)
        l_wr.append(line_w)
    return l_st, l_wr


def gen_llullian_ars(n_lines: int = 2000, seed: int = 10092):
    """Ramon Llull Ars Brevis (1308) combinatorial chambers (non-repeating within-line 9-principle tuples)."""
    rng = np.random.default_rng(seed)
    princ = [f"L{c}" for c in "bcdefghiklmnpqrstv"]  # 18 principles
    mods = [f"M{i:02d}" for i in range(40)]  # 40 modifiers -> populates Lev<=1 stratum cleanly
    rare = [f"x{i:04d}z" for i in range(300)]
    wraps = [f"a{i}|z{j}" for i in range(5) for j in range(5)]
    l_st, l_wr = [], []
    for li in range(n_lines):
        mode = (li // 80) % 4
        nw = int(rng.integers(7, 10))
        # Draw without replacement from principles for strong mutual exclusivity
        p_w = np.ones(len(princ), dtype=float)
        p_w[mode * 4 : mode * 4 + 4] *= 2.8
        p_w /= p_w.sum()
        chosen = list(rng.choice(princ, size=min(nw, 6), replace=False, p=p_w))
        line_s = []
        for wi in range(nw):
            if wi < len(chosen) and rng.random() < 0.7:
                line_s.append(chosen[wi])
            elif rng.random() < 0.08:
                line_s.append(rare[int(rng.integers(0, len(rare)))])
            else:
                line_s.append(mods[int(rng.integers(0, len(mods)))])
        l_st.append(line_s)
        l_wr.append([wraps[(mode * 3 + wi) % len(wraps)] for wi in range(nw)])
    return l_st, l_wr


def gen_formulaic_ledger(n_lines: int = 2000, seed: int = 10093):
    """Formulaic 1-line Apothecary Ledger with soft slot gradients & weak local order."""
    rng = np.random.default_rng(seed)
    core = [f"k{i:02d}" for i in range(65)]
    rare = [f"q{i:04d}w" for i in range(600)]
    vocab = core + rare
    base_c = 0.90 * np.exp(-0.055 * np.arange(65))
    base_c /= base_c.sum() / 0.90
    base_p = np.concatenate([base_c, np.full(len(rare), 0.10 / len(rare))])
    mode_p = []
    for _ in range(3):
        p = base_p.copy()
        p[:65] *= np.exp(rng.normal(0.0, 0.75, size=65))
        p /= p.sum()
        mode_p.append(p)
    wraps = [f"f{i}|e{j}" for i in range(6) for j in range(6)]
    slot_pref = {core[i]: (i % 5) / 4.0 for i in range(65)}
    l_st, l_wr = [], []
    for li in range(n_lines):
        m = (li // 80) % 3
        nw = int(rng.integers(7, 11))
        ls, lw = [], []
        for wi in range(nw):
            pos = wi / max(1, nw - 1)
            cands = rng.choice(len(vocab), size=2, p=mode_p[m])
            if cands[0] < 65 and cands[1] < 65 and rng.random() < 0.45:
                st = vocab[cands[0] if abs(slot_pref[vocab[cands[0]]] - pos) <= abs(slot_pref[vocab[cands[1]]] - pos) else cands[1]]
            else:
                st = vocab[cands[0]]
            ls.append(st)
            lw.append(wraps[(m * 5 + int(rng.integers(0, 12))) % len(wraps)])
        l_st.append(ls)
        l_wr.append(lw)
    return l_st, l_wr


def run_exp1009() -> dict:
    print("=== Exp1009 ([Layer-4 Pivot]): MS 408 vs 4 Non-Prose Closed-Code Historical Record Systems (5D) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    ms_ls, ms_lw = [], []
    for r in lines:
        if r.locus_class == "P" and r.language == "B":
            ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
            if len(ws) >= 3:
                s_row, w_row = [], []
                for w in ws:
                    p, rem, s = strip_with_rings(w, r1_s, r3_s)
                    s_row.append(rem if rem else w)
                    w_row.append(f"{p}|{s}")
                ms_ls.append(s_row)
                ms_lw.append(w_row)

    # Celsus Narrative Prose & Cappelli-Compressed Celsus (3-char suspension + std mark)
    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:18000]
    cel_ls = [celsus[i : i + 9] for i in range(0, len(celsus) - 9, 9)]
    cel_lw = [[f"{w[:1]}|{w[-2:]}" for w in l] for l in cel_ls]
    cap_ls = [[w[:3] for w in l] for l in cel_ls]
    cap_lw = [[f"|{w[-1]}" for w in l] for l in cel_ls]

    gal_ls, gal_lw = gen_galenic_4x4()
    llu_ls, llu_lw = gen_llullian_ars()
    led_ls, led_lw = gen_formulaic_ledger()

    systems = [
        eval_paradigm_5d("MS408_CurrierB_Real", ms_ls, ms_lw, seed=1009),
        eval_paradigm_5d("Sys1_Galenic_Humoral_4x4", gal_ls, gal_lw, seed=10091),
        eval_paradigm_5d("Sys2_Llullian_Combinatorial", llu_ls, llu_lw, seed=10092),
        eval_paradigm_5d("Sys3_Formulaic_Recipe_Ledger", led_ls, led_lw, seed=10093),
        eval_paradigm_5d("Sys4_Cappelli_Abbrev_Latin", cap_ls, cap_lw, seed=10094),
        eval_paradigm_5d("Base_Celsus_Narrative_Prose", cel_ls, cel_lw, seed=10095),
    ]

    ms = systems[0]
    keys = ["D1_exclusivity_delta_pmi", "D2_slot_mi_bits", "D3_top50_topic_share_pct", "D4_svd_pr_60", "D5_top50_asym_pct"]
    stds = [max(float(np.std([s[k] for s in systems])), 1e-6) for k in keys]
    for s in systems:
        s["d_5d"] = round(float(np.sqrt(np.mean([((s[k] - ms[k]) / sd) ** 2 for k, sd in zip(keys, stds)]))), 3)
    systems.sort(key=lambda x: x["d_5d"])

    print("  --- 5D Non-Prose Closed-Code Historical Systems Showdown ---")
    for s in systems:
        print(
            f"    {s['name']:29s}: d5D={s['d_5d']:5.3f} | Excl={s['D1_exclusivity_delta_pmi']:+.3f} "
            f"| SlotMI={s['D2_slot_mi_bits']:.3f}b | Top50={s['D3_top50_topic_share_pct']:5.1f}% "
            f"| PR60={s['D4_svd_pr_60']:5.2f} | Asym={s['D5_top50_asym_pct']:4.1f}%"
        )

    out = {
        "experiment": "Exp1009_Non_Prose_Closed_Code_Historical_Record_Systems_Structural_Showdown",
        "ranked_systems": systems,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp1009_non_prose_closed_code_historical_record_systems_structural_showdown.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp1009()
