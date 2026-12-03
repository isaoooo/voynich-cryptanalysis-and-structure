#!/usr/bin/env python3
"""
Exp233: Currier A<->B Unified Dialect Normalization (`-edy` <-> `-ol/-or/-ody`) —
Does Normalizing the Exp230 Paradigm Split Boost Cross-Dialect Hub & Latin Graphlet Alignment?

Exp230 discovered that on identical peeled cores, Currier B `-edy` (-32.03 pp, p=7.7e-8)
is replaced 100% by Currier A `{-ol +17.15 pp, -or +11.94 pp, -ody +4.50 pp}`.

Exp233 tests whether normalizing Currier A and B words by collapsing the dialect-specific
suffix split (`-edy` in B and `-ol/-or/-ody` in A -> canonical paradigm tag `~P1`) while
preserving the exact peeled core improves:
  1. Cross-Dialect `Currier A <-> Currier B` vocabulary Jaccard & PMI-hub centrality
     correlation (comparing Raw Surface Words vs. Currier-Normalized Surface Forms vs.
     Peeled Cores!)
  2. H+P+S Top-40 Word-Level Graphlet QAP vs. Medieval Latin (Celsus, Macer, Apicius)
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp210_golden_pmi_hub_top15_dossier import _pmi_matrix_for_vocab
from exp219_nomenclator_word_graphlet_attack import _build_word_graphlet, _graphlet_qap_align, _extract_latin_content_lines

OUT_JSON = ROOT / "results" / "exp233_currier_ab_unified_normalization_test.json"


def _normalize_ab_surface(w: str) -> str:
    """Collapse the Exp230 Currier B `-edy` <-> Currier A `{-ol, -or, -ody}` split on surface words."""
    for suf in ("edy", "ody", "ol", "or"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            return w[:-len(suf)] + "ED"
    return w


def _eval_ab_bridge(lines_a: list[list[str]], lines_b: list[list[str]], n_top: int = 80) -> dict:
    ca = Counter(w for ln in lines_a for w in ln)
    cb = Counter(w for ln in lines_b for w in ln)
    top_a = {w for w, _ in ca.most_common(n_top)}
    top_b = {w for w, _ in cb.most_common(n_top)}
    jacc = len(top_a & top_b) / max(len(top_a | top_b), 1)

    shared = sorted(w for w in ca if ca[w] >= 5 and cb[w] >= 5)
    # Use top-60 shared by combined freq
    shared.sort(key=lambda w: -(ca[w] + cb[w]))
    shared60 = shared[:60]
    if len(shared60) < 15:
        return {"top80_jaccard": round(jacc, 4), "n_shared_ge5": len(shared), "pmi_hub_ab_r": 0.0, "pmi_hub_ab_p": 1.0}
    pa = _pmi_matrix_for_vocab(lines_a, shared60)
    pb = _pmi_matrix_for_vocab(lines_b, shared60)
    r, p = spearmanr(pa.sum(axis=1), pb.sum(axis=1))
    return {
        "top80_jaccard": round(jacc, 4),
        "n_shared_ge5": len(shared),
        "pmi_hub_ab_r": round(float(r), 4),
        "pmi_hub_ab_p": float(f"{p:.3e}"),
    }


def run_exp233() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    raw_a, raw_b = [], []
    norm_a, norm_b = [], []
    peel_a, peel_b = [], []
    hps_norm_lines = []

    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        if len(toks) < 3:
            continue
        ntoks = [_normalize_ab_surface(w) for w in toks]
        ptoks = [c for c in (_peel_voynich_core(w) for w in toks) if len(c) >= 2]
        if ln.language == "A":
            raw_a.append(toks)
            norm_a.append(ntoks)
            if len(ptoks) >= 2:
                peel_a.append(ptoks)
        elif ln.language == "B":
            raw_b.append(toks)
            norm_b.append(ntoks)
            if len(ptoks) >= 2:
                peel_b.append(ptoks)
        if ln.section in ("H", "P", "S"):
            hps_norm_lines.append(ntoks)

    st_raw = _eval_ab_bridge(raw_a, raw_b, 80)
    st_norm = _eval_ab_bridge(norm_a, norm_b, 80)
    st_peel = _eval_ab_bridge(peel_a, peel_b, 80)

    # Test Unified Normalized H+P+S Top-40 Word Graphlet QAP vs. Celsus & Macer Latin
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_lines = _extract_latin_content_lines(str(med_lat["Macer_Floridus_DeViribusHerbarum_11c"]), 1500)
    cel_lines = _extract_latin_content_lines((ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"), 1500)

    def _top40(lns):
        return [w for w, _ in Counter(w for ln in lns for w in ln).most_common(40)]

    nv = _top40(hps_norm_lines)
    mv = _top40(mac_lines)
    cv = _top40(cel_lines)

    N1, N2, Fn = _build_word_graphlet(hps_norm_lines, nv)
    M1, M2, Fm = _build_word_graphlet(mac_lines, mv)
    C1, C2, Fc = _build_word_graphlet(cel_lines, cv)

    _, _, qap_cel = _graphlet_qap_align(N1, N2, Fn, C1, C2, Fc, n_perm=300, seed=42)
    _, _, qap_mac = _graphlet_qap_align(N1, N2, Fn, M1, M2, Fm, n_perm=300, seed=42)

    res = {
        "experiment": "Exp233_Currier_AB_Unified_Normalization_Test",
        "cross_dialect_AB_bridge": {
            "Raw_Surface_Words": st_raw,
            "Exp230_Dialect_Normalized_ED": st_norm,
            "Full_Peeled_Cores": st_peel,
        },
        "normalized_hps_graphlet_vs_latin": {
            "vs_Celsus_Latin": qap_cel,
            "vs_Macer_Latin": qap_mac,
        },
        "headline_metrics": {
            "raw_ab_top80_jaccard": st_raw["top80_jaccard"],
            "norm_ab_top80_jaccard": st_norm["top80_jaccard"],
            "peel_ab_top80_jaccard": st_peel["top80_jaccard"],
            "raw_ab_shared_ge5": st_raw["n_shared_ge5"],
            "norm_ab_shared_ge5": st_norm["n_shared_ge5"],
            "norm_ab_pmi_hub_r": st_norm["pmi_hub_ab_r"],
            "norm_ab_pmi_hub_p": st_norm["pmi_hub_ab_p"],
            "norm_hps_vs_celsus_z": qap_cel["rel_z"],
            "norm_hps_vs_celsus_p": qap_cel["perm_p"],
            "norm_hps_vs_macer_z": qap_mac["rel_z"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp233 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp233()
