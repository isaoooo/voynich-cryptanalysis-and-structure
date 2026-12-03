#!/usr/bin/env python3
"""
Exp356: Anatomy of Balneo's Unique Within-Paragraph Root Echo (1.35x, Exp353) &
Within-Folio Adjacent-Paragraph Continuity Across the 19 Scribe-2 Balneo Folios!

Exp353 discovered that Balneo (n = 81 paragraphs) is the ONLY section of MS 408 with significant
within-paragraph Stage-2 peeled-root echo (20/80: 1.352x, p = 0.0210; 50/50: 1.249x, p = 0.0199).
Why does Balneo echo at the peeled-root level while Q20 echoes ONLY at the full-word/outer-frame
level (Exp352/Exp354) and Herbal-A anti-echoes (0.76x)?

  1. Part A — Balneo 5-Slot Factor Ablation (`Full_Surface_Word`, `5Slot_Tuple`, `Outer_Frame_PS`,
     `Inner_Core_GVRF`, `Stage2_Peeled_Root`, `Shuffled_Null`) on Balneo's 81 paragraphs!
  2. Part B — Within-Folio Adjacent-Paragraph vs. Non-Adjacent-Paragraph Similarity in Balneo:
     Exp347 showed page-to-page order is null (p = 0.740) while Exp348 proved conjoint bifolia
     lock (p = 0.00017). Inside a single Balneo page, do adjacent paragraphs flow sequentially
     or are paragraphs independent mini-units?
  3. Part C — Top Within-Paragraph Repeating Balneo Roots & Coupling to Blue-Water Pigment / PC1:
     Extracts the top repeating Balneo roots and checks whether high-echo Balneo folios track
     Balneo PC1 or blue water pigment!
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22

OUT_JSON = ROOT / "results" / "exp356_balneo_paragraph_root_echo_and_bifolium_blue_water_coupling.json"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _slot_vec(words: list[str], feat_keys: list[str], sub_map: dict[str, str]) -> np.ndarray:
    c = Counter()
    for w in words:
        for ft in _extract_5slots(w, sub_map):
            c[ft] += 1
    tot = max(len(words), 1)
    return np.array([c[k] / tot for k in feat_keys], dtype=float)


def _eval_echo(folio_paras: dict[str, list[list[str]]], frac: float) -> dict:
    all_p = [p for plist in folio_paras.values() for p in plist]
    n_p = len(all_p)
    df = Counter(t for p in all_p for t in set(p))
    content = {t for t, c in df.items() if c <= 0.50 * n_p and len(t) >= 2}

    same_r, other_r = [], []
    for f in sorted(folio_paras):
        plist = folio_paras[f]
        if len(plist) < 2:
            continue
        sp = [(set(p[:max(2, int(round(frac * len(p))))]) & content,
               set(p[max(2, int(round(frac * len(p)))):]) & content) for p in plist]
        for i, (st, bd) in enumerate(sp):
            if not st:
                continue
            same_r.append(len(st & bd) / len(st))
            other_r.append(float(np.mean([
                len(st & sp[j][1]) / len(st) for j in range(len(sp)) if j != i
            ])))
    sm, om = float(np.mean(same_r)), float(np.mean(other_r))
    _, p_w = wilcoxon(same_r, other_r, alternative="greater")
    return {
        "n_paras": len(same_r),
        "same_pct": round(100.0 * sm, 2),
        "other_pct": round(100.0 * om, 2),
        "lift": round(sm / max(om, 1e-12), 3),
        "wilcoxon_p_greater": float(p_w),
    }


def run_exp356() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    r348 = json.loads((ROOT / "results/exp348_balneo_6locked_slots_vs_16d_visual_and_bifolium_structure.json").read_text(encoding="utf-8"))
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    feat_keys = sorted(r[1] for r in RULEBOOK_22)

    # Extract Balneo paragraphs (>= 15 tokens)
    raw_by_folio: dict[str, list[list[str]]] = defaultdict(list)
    cur_f = None
    cur_w: list[str] = []

    def _flush():
        nonlocal cur_w
        if cur_f and len(cur_w) >= 15:
            raw_by_folio[cur_f].append(list(cur_w))
        cur_w = []

    for ln in lines_obj:
        if ln.section != "B":
            continue
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if ln.folio != cur_f:
            _flush()
            cur_f = ln.folio
        elif ln.is_para_start_line:
            _flush()
        cur_w.extend(ws)
    _flush()

    # Part A: 6-way representation ablation on Balneo paragraphs
    reps: dict[str, dict[str, list[list[str]]]] = {
        k: defaultdict(list) for k in (
            "Full_Surface_Word",
            "5Slot_Tuple",
            "Outer_Frame_PS",
            "Inner_Core_GVRF",
            "Stage2_Peeled_Root",
            "WithinFolio_Shuffled_Root_Null",
        )
    }
    rng = random.Random(356)
    for f, plist in sorted(raw_by_folio.items()):
        flat_sk = []
        peeled_list = []
        for p in plist:
            reps["Full_Surface_Word"][f].append(p)
            s5, ps, gvrf, sks = [], [], [], []
            for w in p:
                P, G, V, RF, S = _extract_5slots(w, sub_map)
                s5.append(f"{P}|{G}|{V}|{RF}|{S}")
                ps.append(f"{P}|{S}")
                gvrf.append(f"{G}|{V}|{RF}")
                c = _peel_voynich_core(w)
                sk = _skeletonize_core(c, sub_map)
                sks.append(sk if sk else c)
            reps["5Slot_Tuple"][f].append(s5)
            reps["Outer_Frame_PS"][f].append(ps)
            reps["Inner_Core_GVRF"][f].append(gvrf)
            reps["Stage2_Peeled_Root"][f].append(sks)
            peeled_list.append(sks)
            flat_sk.extend(sks)
        rng.shuffle(flat_sk)
        pos = 0
        for sks in peeled_list:
            reps["WithinFolio_Shuffled_Root_Null"][f].append(flat_sk[pos:pos + len(sks)])
            pos += len(sks)

    partA_50 = {k: _eval_echo(v, 0.50) for k, v in reps.items()}
    partA_20 = {k: _eval_echo(v, 0.20) for k, v in reps.items()}

    # Part B: Within-folio adjacent vs non-adjacent paragraph similarity
    adj_5slot, nonadj_5slot = [], []
    adj_root, nonadj_root = [], []
    for f, plist in sorted(raw_by_folio.items()):
        m = len(plist)
        if m < 3:
            continue
        vecs = [_slot_vec(p, feat_keys, sub_map) for p in plist]
        rsets = [set(sks) for sks in reps["Stage2_Peeled_Root"][f]]
        for i in range(m):
            for j in range(i + 1, m):
                c = _cos(vecs[i], vecs[j])
                jac = len(rsets[i] & rsets[j]) / max(len(rsets[i] | rsets[j]), 1)
                if j == i + 1:
                    adj_5slot.append(c)
                    adj_root.append(jac)
                else:
                    nonadj_5slot.append(c)
                    nonadj_root.append(jac)

    _, p_adj_5slot = mannwhitneyu(adj_5slot, nonadj_5slot, alternative="greater")
    _, p_adj_root = mannwhitneyu(adj_root, nonadj_root, alternative="greater")

    # Part C: Top repeating Balneo peeled roots & folio-level echo vs PC1 / blue pigment
    all_sk_paras = [p for plist in reps["Stage2_Peeled_Root"].values() for p in plist]
    n_p = len(all_sk_paras)
    df = Counter(r for p in all_sk_paras for r in set(p))
    content = {r for r, c in df.items() if c <= 0.50 * n_p and len(r) >= 2}

    root_rows = []
    for r in sorted(content):
        if df[r] < 5:
            continue
        s_hits, o_rates = [], []
        for f, plist in reps["Stage2_Peeled_Root"].items():
            if len(plist) < 2:
                continue
            halves = [(set(p[:len(p) // 2]), set(p[len(p) // 2:])) for p in plist]
            for i, (h1, h2) in enumerate(halves):
                if r in h1:
                    s_hits.append(1.0 if r in h2 else 0.0)
                    o_rates.append(float(np.mean([1.0 if r in halves[j][1] else 0.0 for j in range(len(plist)) if j != i])))
        if len(s_hits) >= 4:
            root_rows.append({
                "root_skel": r,
                "df_paras": df[r],
                "n_h1": len(s_hits),
                "same_h2_pct": round(100.0 * float(np.mean(s_hits)), 1),
                "other_h2_pct": round(100.0 * float(np.mean(o_rates)), 1),
                "excess_pp": round(100.0 * float(np.mean(s_hits) - np.mean(o_rates)), 1),
            })
    root_rows.sort(key=lambda x: x["excess_pp"], reverse=True)

    # Folio-level echo excess vs PC1 and blue_pigment_pct
    pc1_map = {row["folio"]: row["pc1"] for row in r348["folio_summary_sorted_by_pc1"]}
    fol_echo, fol_pc1, fol_blue = [], [], []
    for f, plist in sorted(reps["Stage2_Peeled_Root"].items()):
        if len(plist) < 2 or f not in pc1_map or f not in vis_db["folios"]:
            continue
        sp = [(set(p[:len(p) // 2]) & content, set(p[len(p) // 2:]) & content) for p in plist]
        exs = []
        for i, (h1, h2) in enumerate(sp):
            if not h1:
                continue
            exs.append(len(h1 & h2) / len(h1) - float(np.mean([len(h1 & sp[j][1]) / len(h1) for j in range(len(sp)) if j != i])))
        if exs:
            fol_echo.append(float(np.mean(exs)))
            fol_pc1.append(pc1_map[f])
            fol_blue.append(float(vis_db["folios"][f]["features_16d"]["blue_pigment_pct"]))

    r_epc1, p_epc1 = spearmanr(fol_echo, fol_pc1)
    r_eblue, p_eblue = spearmanr(fol_echo, fol_blue)

    result = {
        "experiment": "Exp356",
        "n_balneo_folios_with_paras": len(raw_by_folio),
        "n_balneo_paragraphs_ge15": n_p,
        "partA_50_50_ablation": partA_50,
        "partA_20_80_ablation": partA_20,
        "partB_within_folio_adjacent_para_continuity": {
            "n_adj_pairs": len(adj_5slot),
            "n_nonadj_pairs": len(nonadj_5slot),
            "adj_5slot_cos_mean": round(float(np.mean(adj_5slot)), 4),
            "nonadj_5slot_cos_mean": round(float(np.mean(nonadj_5slot)), 4),
            "adj_5slot_mw_p": float(p_adj_5slot),
            "adj_root_jaccard_mean": round(float(np.mean(adj_root)), 4),
            "nonadj_root_jaccard_mean": round(float(np.mean(nonadj_root)), 4),
            "adj_root_mw_p": float(p_adj_root),
        },
        "partC_top_repeating_balneo_roots_and_water_coupling": {
            "top_10_repeating_roots": root_rows[:10],
            "n_folios_echo_corr": len(fol_echo),
            "folio_echo_vs_pc1_r": round(float(r_epc1), 4),
            "folio_echo_vs_pc1_p": float(p_epc1),
            "folio_echo_vs_blue_pigment_r": round(float(r_eblue), 4),
            "folio_echo_vs_blue_pigment_p": float(p_eblue),
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp356 saved to {OUT_JSON} (n_paras={n_p})")
    print("  --- Part A: Balneo 50/50 & 20/80 Ablation ---")
    for k in reps:
        print(f"    {k:32s}: 50/50={partA_50[k]['lift']:.3f}x (p={partA_50[k]['wilcoxon_p_greater']:.2e}) | 20/80={partA_20[k]['lift']:.3f}x (p={partA_20[k]['wilcoxon_p_greater']:.2e})")
    print(f"  --- Part B: Within-Folio Adj vs NonAdj ---")
    print(f"    5-slot cos: {np.mean(adj_5slot):.4f} vs {np.mean(nonadj_5slot):.4f} (p={p_adj_5slot:.4f}); Root Jaccard: {np.mean(adj_root):.4f} vs {np.mean(nonadj_root):.4f} (p={p_adj_root:.4f})")
    print(f"  --- Part C: Top Repeating Balneo Roots & Coupling ---")
    for row in root_rows[:5]:
        print(f"    root={row['root_skel']:8s} (df={row['df_paras']}): +{row['excess_pp']:4.1f} pp (same={row['same_h2_pct']}% vs {row['other_h2_pct']}%)")
    print(f"    Folio echo vs PC1: r={r_epc1:+.4f} (p={p_epc1:.4f}) | vs Blue pigment: r={r_eblue:+.4f} (p={p_eblue:.4f})")
    return result


if __name__ == "__main__":
    run_exp356()
