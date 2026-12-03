#!/usr/bin/env python3
"""
Exp385: Complete Semantic, Positional & Functional Coordinate Atlas of P_Prefix
(All Prefix Values, Strict Odd -> Even Blind Replication).

Exp381 proved P_Prefix holds 29.2% (2.76 b/tok) of all remaining unpredicted blind
entropy (#1 freest dial!), and Exp382 proved it is the #1 positional & 2.15x left-syntax
gate. This experiment maps EVERY P_Prefix value (>= 50 tokens) across 10 orthogonal
functional coordinates and tests strict Odd -> Even blind replication:
  - Domain rates: Herbal-A, Herbal-B, Balneo, Q20-Recipes, Pharma, Astro/Zodiac
  - Structural rates: Label (@L) share, Line-Initial, Line-Final, Para-Start
  - Dominant incoming S_{t-1} syntactic trigger
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp385_prefix_12values_complete_semantic_and_functional_atlas.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _sec_group(sec: str, lang: str) -> str:
    if sec == "H" and lang == "A":
        return "Herbal-A"
    if sec == "H" and lang == "B":
        return "Herbal-B"
    if sec == "B":
        return "Balneo"
    if sec == "S":
        return "Q20-Recipes"
    if sec == "P":
        return "Pharma"
    if sec in ("A", "Z", "C"):
        return "Astro_Zod"
    return "Other"


def _collect_profiles(lines_obj, fmeta, sub_map, parity=None):
    pref_tot = Counter()
    pref_sec = defaultdict(Counter)
    pref_lbl = Counter()
    pref_prose = Counter()
    pref_init = Counter()
    pref_fin = Counter()
    pref_p0 = Counter()
    pref_prev_s = defaultdict(Counter)

    for ln in lines_obj:
        if parity is not None and (_fnum(ln.folio) % 2) != parity:
            continue
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        tups = [_extract_5slots(w, sub_map) for w in ws]
        sg = _sec_group(fmeta.get(ln.folio, {}).get("I", "?"), fmeta.get(ln.folio, {}).get("L", "?"))
        is_l = ("L" in lt)
        is_p = ("P" in lt)
        nw = len(tups)
        for i, tup in enumerate(tups):
            p = tup[0]
            pref_tot[p] += 1
            pref_sec[p][sg] += 1
            if is_l:
                pref_lbl[p] += 1
            if is_p:
                pref_prose[p] += 1
                if i == 0:
                    pref_init[p] += 1
                    if ln.is_para_start_line:
                        pref_p0[p] += 1
                if i == nw - 1:
                    pref_fin[p] += 1
                if i > 0:
                    pref_prev_s[p][tups[i - 1][4]] += 1

    return pref_tot, pref_sec, pref_lbl, pref_prose, pref_init, pref_fin, pref_p0, pref_prev_s


def _feat_vec(p, store):
    pref_tot, pref_sec, pref_lbl, pref_prose, pref_init, pref_fin, pref_p0, _ = store
    nt = max(pref_tot[p], 1)
    np_ = max(pref_prose[p], 1)
    return [
        pref_sec[p]["Herbal-A"] / nt,
        pref_sec[p]["Herbal-B"] / nt,
        pref_sec[p]["Balneo"] / nt,
        pref_sec[p]["Q20-Recipes"] / nt,
        pref_sec[p]["Pharma"] / nt,
        pref_sec[p]["Astro_Zod"] / nt,
        pref_lbl[p] / nt,
        pref_init[p] / np_,
        pref_fin[p] / np_,
        pref_p0[p] / np_,
    ]


def run_exp385() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    st_all = _collect_profiles(lines_obj, fmeta, sub_map, parity=None)
    st_odd = _collect_profiles(lines_obj, fmeta, sub_map, parity=1)
    st_even = _collect_profiles(lines_obj, fmeta, sub_map, parity=0)

    prefs = [p for p, c in st_all[0].most_common() if c >= 50]
    vec_odd, vec_even = [], []
    atlas = []
    for p in prefs:
        vo = _feat_vec(p, st_odd)
        ve = _feat_vec(p, st_even)
        va = _feat_vec(p, st_all)
        vec_odd.extend(vo)
        vec_even.extend(ve)
        top_prev_s = st_all[7][p].most_common(1)[0][0] if st_all[7][p] else "NONE"
        # Assign data-driven dominant functional role
        if va[6] >= 0.12:
            role = "Entity_Label_Marker"
        elif va[9] >= 0.045:
            role = "Paragraph_Opener"
        elif va[7] >= 0.18:
            role = "Line_Initial_Opener"
        elif va[2] >= 0.30:
            role = "Balneo_Process_Marker"
        elif va[0] >= 0.35:
            role = "HerbalA_Botanical_Marker"
        elif va[3] >= 0.35:
            role = "Q20_Recipe_Marker"
        else:
            role = "General_Core_Opener"

        atlas.append({
            "prefix": p,
            "total_count": int(st_all[0][p]),
            "HerbalA_pct": round(va[0] * 100.0, 1),
            "Balneo_pct": round(va[2] * 100.0, 1),
            "Q20_pct": round(va[3] * 100.0, 1),
            "Label_pct": round(va[6] * 100.0, 1),
            "LineInit_pct": round(va[7] * 100.0, 1),
            "LineFin_pct": round(va[8] * 100.0, 1),
            "ParaStart_pct": round(va[9] * 100.0, 1),
            "top_prev_S_trigger": top_prev_s,
            "dominant_role": role,
        })

    r_mat, p_mat = spearmanr(vec_odd, vec_even)

    # Also test per-feature Odd <-> Even Spearman across the prefixes
    feat_names = ["Herbal-A", "Herbal-B", "Balneo", "Q20-Recipes", "Pharma", "Astro_Zod", "Label_L", "LineInit", "LineFin", "ParaStart"]
    per_feat_rep = {}
    for fi, fn in enumerate(feat_names):
        xo = [_feat_vec(p, st_odd)[fi] for p in prefs]
        xe = [_feat_vec(p, st_even)[fi] for p in prefs]
        rf, pf = spearmanr(xo, xe)
        per_feat_rep[fn] = {"spearman_r": round(float(rf), 4), "p": float(pf)}

    result = {
        "experiment": "Exp385",
        "n_prefixes_ge50": len(prefs),
        "n_matrix_cells": len(vec_odd),
        "blind_odd_even_full_matrix_spearman_r": round(float(r_mat), 4),
        "blind_odd_even_full_matrix_p": float(p_mat),
        "per_feature_odd_even_replication": per_feat_rep,
        "prefix_functional_atlas": atlas,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp385 saved to {OUT_JSON} (n_prefixes={len(prefs)}, cells={len(vec_odd)})")
    print(f"  Full Matrix Odd<->Even Replication: r={r_mat:+.4f} (p={p_mat:.3e})")
    for row in atlas:
        print(f"  {row['prefix']:8s} (n={row['total_count']:5d}): HA={row['HerbalA_pct']:4.1f}% B={row['Balneo_pct']:4.1f}% "
              f"Q20={row['Q20_pct']:4.1f}% | L={row['Label_pct']:4.1f}% Init={row['LineInit_pct']:4.1f}% P0={row['ParaStart_pct']:4.1f}% "
              f"| {row['dominant_role']}")
    return result


if __name__ == "__main__":
    run_exp385()
