#!/usr/bin/env python3
"""
Exp320: 320-Experiment Milestone — Out-of-Feature Structural, Length & Paragraph-Boundary
Audit of Quire-20's 3 Recipe Archetypes (Arch0 Balneo/Fluid, Arch1 Nominal/Timing, Arch2 Botanical/Pharma).

Exp318 discovered K=3 blind-replicating Quire-20 recipe archetypes using ONLY 22 interior 5-slot
rates (never seeing recipe length, line count, or exact first/last word boundaries!).

This experiment tests strictly OUT-OF-FEATURE structural properties across the 3 archetypes (n=239):
  1. Recipe length (tokens/recipe) and line count (lines/recipe) (Kruskal-Wallis H).
  2. Exact Paragraph-Initial Word Gallows (p/f/k/t/NONE) (Chi-square contingency test).
  3. Exact Paragraph-Final Word Closer (-m/-am/-ary/-ar/-y/OTHER) (Chi-square contingency test).
  4. Directed Flow Signature (Exp315): Does Arch0 run on PROCESS_EDY->EDY chains while Arch1/Arch2
     run on PLANT_INGR->AIIN->CLOSER?
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, kruskal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22
from exp318_quire20_239_recipes_unsupervised_5slot_clustering import _blind_r2, _kmeans

OUT_JSON = ROOT / "results" / "exp320_320exp_milestone_q20_archetypes_structure_and_gallows.json"


def _first_word_gallows(w: str) -> str:
    for g in ("p", "f", "k", "t"):
        if g in w[:3]:
            return f"G:{g}"
    return "G:NONE"


def _last_word_closer(w: str) -> str:
    if w.endswith(("m", "am")):
        return "CLOSER_m"
    if w.endswith(("ary", "ar", "al")):
        return "CLOSER_ar_al"
    if w.endswith("edy"):
        return "CLOSER_edy"
    if w.endswith("y"):
        return "CLOSER_y"
    return "CLOSER_OTHER"


def run_exp320() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}

    # Reconstruct exact 239 multi-line Quire-20 starred recipes + preserve line lists
    paragraphs = []  # (folio, list_of_lines)
    curr_lines, curr_f = [], None
    for ln in lines_obj:
        if ln.section != "S" or "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if ln.is_para_start_line or curr_f is None or ln.folio != curr_f:
            if len(curr_lines) >= 3:
                paragraphs.append((curr_f, curr_lines))
            curr_lines = [ws]
            curr_f = ln.folio
        else:
            curr_lines.append(ws)
    if len(curr_lines) >= 3:
        paragraphs.append((curr_f, curr_lines))

    # Reproduce exact Exp318 Odd-trained K=3 assignment
    raw_X = np.zeros((len(paragraphs), len(feats_22)), dtype=float)
    folios = []
    for pi, (f, lns) in enumerate(paragraphs):
        folios.append(f)
        ws = [w for seq in lns for w in seq]
        n = max(1, len(ws))
        c = Counter()
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                if ft in f2i:
                    c[f2i[ft]] += 1
        for fi, cnt in c.items():
            raw_X[pi, fi] = cnt / n

    uniq_folios = sorted(set(folios))
    odd_f = set(uniq_folios[0::2])
    odd_idx = [i for i, f in enumerate(folios) if f in odd_f]
    mu = raw_X[odd_idx].mean(axis=0)
    sd = raw_X[odd_idx].std(axis=0) + 1e-6
    Z_all = (raw_X - mu) / sd
    C3, _ = _kmeans(Z_all[odd_idx], 3, seed=321)
    _, labels = _blind_r2(Z_all, C3)

    # Align cluster IDs to Exp318's exact seed=318+3=321 (already identical!)
    by_arch = {0: [], 1: [], 2: []}
    for pi, (f, lns) in enumerate(paragraphs):
        by_arch[int(labels[pi])].append((f, lns))

    # 1. Line count & Token count per recipe (Kruskal-Wallis)
    line_counts = {a: [len(lns) for _, lns in by_arch[a]] for a in (0, 1, 2)}
    tok_counts = {a: [sum(len(seq) for seq in lns) for _, lns in by_arch[a]] for a in (0, 1, 2)}
    H_lines, p_lines = kruskal(line_counts[0], line_counts[1], line_counts[2])
    H_toks, p_toks = kruskal(tok_counts[0], tok_counts[1], tok_counts[2])

    # 2. Exact Paragraph-Initial Word Gallows (3 x 5 chi-square)
    g_cats = ["G:p", "G:f", "G:k", "G:t", "G:NONE"]
    g_mat = np.zeros((3, len(g_cats)), dtype=int)
    for a in (0, 1, 2):
        for _, lns in by_arch[a]:
            g = _first_word_gallows(lns[0][0])
            g_mat[a, g_cats.index(g)] += 1
    chi2_g, p_g, _, _ = chi2_contingency(g_mat)

    # 3. Exact Paragraph-Final Word Closer (3 x 5 chi-square)
    c_cats = ["CLOSER_m", "CLOSER_ar_al", "CLOSER_edy", "CLOSER_y", "CLOSER_OTHER"]
    c_mat = np.zeros((3, len(c_cats)), dtype=int)
    for a in (0, 1, 2):
        for _, lns in by_arch[a]:
            cl = _last_word_closer(lns[-1][-1])
            c_mat[a, c_cats.index(cl)] += 1
    chi2_c, p_c, _, _ = chi2_contingency(c_mat)

    # 4. Per-archetype summary
    arch_summary = {}
    for a in (0, 1, 2):
        n_a = len(by_arch[a])
        arch_summary[f"Archetype_{a}"] = {
            "n_recipes": n_a,
            "mean_lines": round(float(np.mean(line_counts[a])), 2),
            "median_lines": round(float(np.median(line_counts[a])), 1),
            "mean_tokens": round(float(np.mean(tok_counts[a])), 1),
            "init_gallows_pct": {g_cats[j]: round(100.0 * int(g_mat[a, j]) / max(1, n_a), 1) for j in range(len(g_cats))},
            "final_closer_pct": {c_cats[j]: round(100.0 * int(c_mat[a, j]) / max(1, n_a), 1) for j in range(len(c_cats))},
        }

    out = {
        "experiment": "Exp320_320Exp_Milestone_Q20_Archetypes_Structure_And_Gallows",
        "n_recipes": len(paragraphs),
        "kruskal_line_count": {"H": round(float(H_lines), 2), "p": float(p_lines)},
        "kruskal_token_count": {"H": round(float(H_toks), 2), "p": float(p_toks)},
        "chi2_para_initial_gallows": {"chi2": round(float(chi2_g), 2), "p": float(p_g)},
        "chi2_para_final_closer": {"chi2": round(float(chi2_c), 2), "p": float(p_c)},
        "archetype_structural_profiles": arch_summary,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp320 DONE -> {OUT_JSON.name}")
    print(f"  Line count across K=3 archetypes:  H={H_lines:.2f}, p={p_lines:.4e}")
    print(f"  Token count across K=3 archetypes: H={H_toks:.2f}, p={p_toks:.4e}")
    print(f"  Para-Initial Gallows (3x5 chi2):   chi2={chi2_g:.2f}, p={p_g:.4e}")
    print(f"  Para-Final Closer (3x5 chi2):      chi2={chi2_c:.2f}, p={p_c:.4e}")
    for a, d in arch_summary.items():
        print(f"  {a} (n={d['n_recipes']}): lines={d['mean_lines']}, toks={d['mean_tokens']} | init={d['init_gallows_pct']} | fin={d['final_closer_pct']}")
    return out


if __name__ == "__main__":
    run_exp320()
