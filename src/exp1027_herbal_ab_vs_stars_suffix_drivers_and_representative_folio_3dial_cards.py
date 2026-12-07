#!/usr/bin/env python3
"""
Exp1027 (Layer-4 Pivot — Suffix Drivers of Herbal-A/B Shared PC1 Axis vs Stars Orthogonal Axis &
Representative Stars Leaf 3-Dial Paragraph Cards):
  1. Suffix Driver Decomposition (Pole B = Global 226-folio Right-18 PC1 orientation from Exp1024):
     Lists all 18 suffixes with their exact log2 OR in Herbal-A, Herbal-B, and Stars, plus
     Global PC1 loading, partitioning them into:
       - Herbal-A & Herbal-B Shared PC1 Drivers
       - Stars-Specific Orthogonal Drivers
       - Section-Divergent Suffixes
  2. Representative Stars Leaves 3-Dial Paragraph Cards:
     Selects the richest Stars Mode-1 leaf and richest Stars Mode-2 leaf and outputs a complete
     paragraph-by-paragraph 3-Dial Card (Line-0 W0 & header words, C3 flag, top Left-18 prefixes,
     Center-6 class profile, top Right-18 suffixes, D1 V:a rate, and peak within-folio z-dial).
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


def log2_or_vec(c_pos: Counter, c_neg: Counter, suf_list: list[str]) -> np.ndarray:
    t1, t2 = sum(c_pos.values()), sum(c_neg.values())
    return np.array([
        math.log2(((c_pos[s] + 0.5) * (t2 - c_neg[s] + 0.5)) / ((t1 - c_pos[s] + 0.5) * (c_neg[s] + 0.5)))
        for s in suf_list
    ], dtype=float)


def ward_k2_raw(fol_sufs: dict[str, list[str]], suf_list: list[str]) -> tuple[set[str], set[str]]:
    fols = sorted(f for f, ss in fol_sufs.items() if len(ss) >= 20)
    s_idx = {s: i for i, s in enumerate(suf_list)}
    X = np.zeros((len(fols), len(suf_list)), dtype=float)
    for i, f in enumerate(fols):
        n = len(fol_sufs[f])
        for s in fol_sufs[f]:
            if s in s_idx:
                X[i, s_idx[s]] += 1.0 / n
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1.0)
    labs = fcluster(linkage((X - mu) / sd, method="ward"), t=2, criterion="maxclust")
    return {f for f, lb in zip(fols, labs) if lb == 1}, {f for f, lb in zip(fols, labs) if lb == 2}


def d1_va_rate(sufs: list[str]) -> float:
    va = {"ar", "al", "am", "ain", "aiin", "a"}
    ve = {"edy", "ey", "eey", "ee", "e", "dy"}
    na = sum(1 for s in sufs if s in va)
    ne = sum(1 for s in sufs if s in ve)
    return na / max(1, na + ne)


def run_exp1027() -> dict:
    print("=== Exp1027 (Layer-4 Pivot): Suffix Drivers (HA/HB vs Stars) & Representative Stars 3-Dial Cards ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    stars_m1 = set(r988["k2_clusters"]["cluster_1_folios"])
    stars_m2 = set(r988["k2_clusters"]["cluster_2_folios"])

    stem_to_cls = {m: c["class_id"] for c in r1007["stem_paradigm_classes"] for m in c["members"]}
    cls_list = ["C1", "C2", "C3", "C4", "C5", "C6"]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    c_idx = {c: i for i, c in enumerate(cls_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    # Collect folio-level suffix counts + Stars paragraphs
    fol_sufs_all = defaultdict(list)
    fol_lang = {}
    ha_fol_sufs, hb_fol_sufs = defaultdict(list), defaultdict(list)
    stars_c1, stars_c2 = Counter(), Counter()
    stars_paras = []
    cur = None

    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        fol_lang[r.folio] = r.language
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            sk = s if s in s_idx else ""
            fol_sufs_all[r.folio].append(sk)
            if r.locus_class == "P":
                if r.section == "H" and r.language == "A":
                    ha_fol_sufs[r.folio].append(sk)
                elif r.section == "H" and r.language == "B":
                    hb_fol_sufs[r.folio].append(sk)
                elif r.section == "S":
                    if r.folio in stars_m1:
                        stars_c1[sk] += 1
                    elif r.folio in stars_m2:
                        stars_c2[sk] += 1
        if r.locus_class == "P" and r.section == "S":
            if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
                if cur is not None:
                    stars_paras.append(cur)
                cur = {"folio": r.folio, "lines_raw": [], "toks": []}
            cur["lines_raw"].append(ws)
            for w in ws:
                p, rem, s = strip_with_rings(w, r1_s, r3_s)
                st = rem if rem else w
                cur["toks"].append((p if p in p_idx else "", stem_to_cls.get(st, "RARE"), s if s in s_idx else ""))
    if cur is not None:
        stars_paras.append(cur)

    # Global 226-folio Right-18 PC1
    fols = sorted(fol_sufs_all.keys())
    Xs = np.zeros((len(fols), 18))
    for i, f in enumerate(fols):
        n = len(fol_sufs_all[f])
        for sk in fol_sufs_all[f]:
            Xs[i, s_idx[sk]] += 1.0 / n
    mu = Xs.mean(axis=0)
    sd = np.where(Xs.std(axis=0) > 1e-9, Xs.std(axis=0), 1.0)
    Xz = (Xs - mu) / sd
    _, _, Vt = np.linalg.svd(Xz, full_matrices=False)
    pc1_scores = Xz @ Vt[0]
    pc1_load = Vt[0].copy()
    # Orient Global PC1 so Currier A > Currier B (same as Exp1024)
    mean_a = float(np.mean([pc1_scores[i] for i, f in enumerate(fols) if fol_lang[f] == "A"]))
    mean_b = float(np.mean([pc1_scores[i] for i, f in enumerate(fols) if fol_lang[f] == "B"]))
    if mean_a < mean_b:
        pc1_scores = -pc1_scores
        pc1_load = -pc1_load
    fol_pc1 = {f: float(pc1_scores[i]) for i, f in enumerate(fols)}

    # Orient Herbal-A, Herbal-B, Stars onto Pole B (Global PC1)
    ha_1, ha_2 = ward_k2_raw(ha_fol_sufs, suf_list)
    hb_1, hb_2 = ward_k2_raw(hb_fol_sufs, suf_list)

    def orient_pole_b(f1, f2, f_sufs):
        m1 = float(np.mean([fol_pc1[f] for f in f1]))
        m2 = float(np.mean([fol_pc1[f] for f in f2]))
        pos_f, neg_f = (f1, f2) if m1 >= m2 else (f2, f1)
        cp = Counter(s for f in pos_f for s in f_sufs[f])
        cn = Counter(s for f in neg_f for s in f_sufs[f])
        return log2_or_vec(cp, cn, suf_list)

    v_ha = orient_pole_b(ha_1, ha_2, ha_fol_sufs)
    v_hb = orient_pole_b(hb_1, hb_2, hb_fol_sufs)
    # Stars Pole B: orient Mode 1 vs Mode 2 so higher mean Global PC1 is positive
    m1_pc1 = float(np.mean([fol_pc1[f] for f in stars_m1 if f in fol_pc1]))
    m2_pc1 = float(np.mean([fol_pc1[f] for f in stars_m2 if f in fol_pc1]))
    v_st = log2_or_vec(stars_c1, stars_c2, suf_list) if m1_pc1 >= m2_pc1 else log2_or_vec(stars_c2, stars_c1, suf_list)

    driver_table = []
    shared_ha_hb = []
    stars_orth_drivers = []
    for i, s in enumerate(suf_list):
        sname = s if s else "NULL"
        ha_v, hb_v, st_v, ld_v = float(v_ha[i]), float(v_hb[i]), float(v_st[i]), float(pc1_load[i])
        same_hab = (ha_v * hb_v > 0) and (abs(ha_v) >= 0.35 and abs(hb_v) >= 0.35)
        st_strong = abs(st_v) >= 0.45
        role = "neutral"
        if same_hab and st_strong and (st_v * ha_v > 0):
            role = "shared_all_three"
        elif same_hab and not st_strong:
            role = "herbal_ab_shared_only"
        elif same_hab and st_strong and (st_v * ha_v < 0):
            role = "herbal_ab_vs_stars_inverted"
        elif st_strong and not same_hab:
            role = "stars_specific_driver"
        row = {
            "suffix": sname,
            "global_pc1_loading": round(ld_v, 3),
            "herbal_A_log2OR_poleB": round(ha_v, 3),
            "herbal_B_log2OR_poleB": round(hb_v, 3),
            "stars_log2OR_poleB": round(st_v, 3),
            "role": role,
        }
        driver_table.append(row)
        if same_hab:
            shared_ha_hb.append(sname)
        if st_strong:
            stars_orth_drivers.append(sname)

    driver_table.sort(key=lambda r: -abs(r["global_pc1_loading"]))
    print("  Top Suffix Drivers (Pole B = Global PC1 A>B):")
    for r in driver_table[:10]:
        print(f"    {r['suffix']:5s} PC1={r['global_pc1_loading']:+.3f} | HA={r['herbal_A_log2OR_poleB']:+.3f} HB={r['herbal_B_log2OR_poleB']:+.3f} Stars={r['stars_log2OR_poleB']:+.3f} [{r['role']}]")

    # Part B: Representative Stars Leaves 3-Dial Paragraph Cards
    by_fol = defaultdict(list)
    for pr in stars_paras:
        by_fol[pr["folio"]].append(pr)

    rep_m1 = max([f for f in stars_m1 if f in by_fol], key=lambda f: len(by_fol[f]))
    rep_m2 = max([f for f in stars_m2 if f in by_fol], key=lambda f: len(by_fol[f]))

    def build_leaf_cards(fol: str, mode_label: str) -> dict:
        plist = by_fol[fol]
        # Compute leaf-level 42D mean & std for z-peak identification
        V = []
        for pr in plist:
            vp, vc, vs = np.zeros(18), np.zeros(6), np.zeros(18)
            n = max(1, len(pr["toks"]))
            for p, c, s in pr["toks"]:
                vp[p_idx[p]] += 1.0 / n
                if c in c_idx:
                    vc[c_idx[c]] += 1.0 / n
                vs[s_idx[s]] += 1.0 / n
            V.append(np.concatenate([vp, vc, vs]))
        V = np.array(V)
        mu_l = V.mean(axis=0)
        sd_l = np.where(V.std(axis=0) > 1e-9, V.std(axis=0), 1.0)
        feat_names = [f"L:{p or 'NULL'}" for p in pref_list] + [f"M:{c}" for c in cls_list] + [f"R:{s or 'NULL'}" for s in suf_list]

        cards = []
        for idx, pr in enumerate(plist):
            n_tok = len(pr["toks"])
            cp = Counter(p or "NULL" for p, _, _ in pr["toks"])
            cc = Counter(c for _, c, _ in pr["toks"] if c in c_idx)
            cs = Counter(s or "NULL" for _, _, s in pr["toks"])
            l0_words = pr["lines_raw"][0]
            has_c3 = any(c == "C3" for _, c, _ in pr["toks"][:len(l0_words)])
            z = (V[idx] - mu_l) / sd_l
            top_z_idx = int(np.argmax(z))
            cards.append({
                "para_idx": idx + 1,
                "n_lines": len(pr["lines_raw"]),
                "n_tokens": n_tok,
                "W0": l0_words[0],
                "line0_head4": " ".join(l0_words[:4]),
                "line0_has_C3": has_c3,
                "top2_Left18": [[k, round(v / n_tok, 3)] for k, v in cp.most_common(2)],
                "top2_Center6": [[k, round(v / max(1, sum(cc.values())), 3)] for k, v in cc.most_common(2)],
                "top2_Right18": [[k, round(v / n_tok, 3)] for k, v in cs.most_common(2)],
                "D1_Va_rate": round(d1_va_rate([s for _, _, s in pr["toks"]]), 3),
                "peak_within_leaf_feature": f"{feat_names[top_z_idx]} (z={z[top_z_idx]:+.2f})",
            })
        return {
            "folio": fol,
            "stars_mode": mode_label,
            "n_paragraphs": len(cards),
            "leaf_D1_Va_rate": round(d1_va_rate([s for pr in plist for _, _, s in pr["toks"]]), 3),
            "paragraph_cards": cards,
        }

    card_m1 = build_leaf_cards(rep_m1, "Mode_1")
    card_m2 = build_leaf_cards(rep_m2, "Mode_2")
    print(f"  Representative Leaves: Mode 1 = {rep_m1} ({card_m1['n_paragraphs']} paras, D1={card_m1['leaf_D1_Va_rate']}), Mode 2 = {rep_m2} ({card_m2['n_paragraphs']} paras, D1={card_m2['leaf_D1_Va_rate']})")

    out = {
        "experiment": "Exp1027",
        "title": "Herbal-A/B Shared PC1 vs Stars Orthogonal Suffix Drivers & Representative Stars 3-Dial Cards",
        "suffix_driver_summary": {
            "n_herbal_ab_shared_drivers": len(shared_ha_hb),
            "herbal_ab_shared_suffixes": shared_ha_hb,
            "n_stars_strong_drivers": len(stars_orth_drivers),
            "stars_strong_suffixes": stars_orth_drivers,
        },
        "suffix_driver_table_18": driver_table,
        "representative_stars_cards": {
            "mode_1_leaf": card_m1,
            "mode_2_leaf": card_m2,
        },
    }
    out_path = ROOT / "results/exp1027_herbal_ab_vs_stars_suffix_drivers_and_representative_folio_3dial_cards.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1027()
