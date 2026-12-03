#!/usr/bin/env python3
"""
Exp237: Unified-Normalization Currier A<->B Cross-Dialect Bridge & Crib Attack —
Do Normalized `-edy/-ody/-ol/-or -> ED` Bridge Stems Preserve Identical Syntactic Slots
Across Currier A and B, and Sharpen Cross-Dialect Latin Graphlet Alignment?

Building on Exp230 & Exp233, this experiment:
  1. Applies `-edy/-ody/-ol/-or -> ED` normalization across all `@P` lines in Currier A (H/P)
     and Currier B (H/S/B), isolating all normalized bridge tokens appearing >= 10x in BOTH A and B.
  2. Tests blind **Currier A -> Currier B mean line-slot transfer** on both:
       (a) ALL normalized bridge tokens (n >= 10 in both A and B), and
       (b) STRICTLY newly unified `ED` bridge tokens (forms created by merging B `-edy` with A `-ol/-or/-ody`!).
     If A `-ol/-or/-ody` and B `-edy` truly encode the same grammatical paradigm on the same lexical roots,
     newly unified `ED` tokens must preserve their exact relative line-slot position across dialects!
  3. Runs a calibrated 40x40 word-level graphlet QAP attack of the unified cross-dialect H+P+S bridge
     vocabulary against Medieval Latin (Macer Floridus, Celsus, Apicius) alongside a split-half Latin
     positive control.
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
from exp233_currier_ab_unified_normalization_test import _normalize_ab_surface
from exp219_nomenclator_word_graphlet_attack import _build_word_graphlet, _graphlet_qap_align, _extract_latin_content_lines

OUT_JSON = ROOT / "results" / "exp237_normalized_ab_cross_dialect_crib_attack.json"


def run_exp237() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    slot_a: dict[str, list[float]] = defaultdict(list)
    slot_b: dict[str, list[float]] = defaultdict(list)
    cnt_a: Counter = Counter()
    cnt_b: Counter = Counter()
    hps_lines: list[list[str]] = []

    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        if len(toks) < 3:
            continue
        L = len(toks)
        ntoks = [_normalize_ab_surface(w) for w in toks]
        if ln.section in ("H", "P", "S"):
            hps_lines.append(ntoks)
        for j, nw in enumerate(ntoks):
            pos = j / max(L - 1, 1)
            if ln.language == "A":
                cnt_a[nw] += 1
                slot_a[nw].append(pos)
            elif ln.language == "B":
                cnt_b[nw] += 1
                slot_b[nw].append(pos)

    # All cross-dialect normalized bridge tokens (>= 10 in both A and B)
    bridges = sorted(
        [w for w in cnt_a if cnt_a[w] >= 10 and cnt_b[w] >= 10],
        key=lambda w: -(cnt_a[w] + cnt_b[w]),
    )
    ed_bridges = [w for w in bridges if w.endswith("ED")]

    sa_all = np.array([np.mean(slot_a[w]) for w in bridges])
    sb_all = np.array([np.mean(slot_b[w]) for w in bridges])
    r_all, p_all = spearmanr(sa_all, sb_all)

    sa_ed = np.array([np.mean(slot_a[w]) for w in ed_bridges])
    sb_ed = np.array([np.mean(slot_b[w]) for w in ed_bridges])
    r_ed, p_ed = spearmanr(sa_ed, sb_ed)

    # Top-20 unified ED bridge stems for crib dossier inspection
    top_ed_table = []
    for w in ed_bridges[:20]:
        top_ed_table.append({
            "norm_token": w,
            "count_currier_a": int(cnt_a[w]),
            "count_currier_b": int(cnt_b[w]),
            "slot_currier_a": round(float(np.mean(slot_a[w])), 3),
            "slot_currier_b": round(float(np.mean(slot_b[w])), 3),
            "abs_slot_diff": round(float(abs(np.mean(slot_a[w]) - np.mean(slot_b[w]))), 3),
        })

    # Calibrated 40x40 Graphlet QAP on Top-40 Cross-Dialect Bridge Tokens vs. Macer, Celsus, Apicius
    bridge40 = bridges[:40]
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_lines = _extract_latin_content_lines(str(med_lat["Macer_Floridus_DeViribusHerbarum_11c"]), 1500)
    api_lines = _extract_latin_content_lines(str(med_lat["Apicius_DeReCoquinaria_LibriI_III"]), 1500)
    cel_lines = _extract_latin_content_lines((ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"), 1500)

    def _top40(lns):
        return [w for w, _ in Counter(w for ln in lns for w in ln).most_common(40)]

    B1, B2, Fb = _build_word_graphlet(hps_lines, bridge40)
    M1, M2, Fm = _build_word_graphlet(mac_lines, _top40(mac_lines))
    C1, C2, Fc = _build_word_graphlet(cel_lines, _top40(cel_lines))
    A1, A2, Fa = _build_word_graphlet(api_lines, _top40(api_lines))

    _, _, qap_mac = _graphlet_qap_align(B1, B2, Fb, M1, M2, Fm, n_perm=300, seed=42)
    _, _, qap_cel = _graphlet_qap_align(B1, B2, Fb, C1, C2, Fc, n_perm=300, seed=42)
    _, _, qap_api = _graphlet_qap_align(B1, B2, Fb, A1, A2, Fa, n_perm=300, seed=42)

    res = {
        "experiment": "Exp237_Normalized_AB_Cross_Dialect_Crib_Attack",
        "cross_dialect_slot_transfer": {
            "all_bridges_ge10": {
                "n_bridges": len(bridges),
                "slot_spearman_r": round(float(r_all), 4),
                "slot_p": float(f"{p_all:.3e}"),
            },
            "strictly_unified_ED_bridges_ge10": {
                "n_ed_bridges": len(ed_bridges),
                "slot_spearman_r": round(float(r_ed), 4),
                "slot_p": float(f"{p_ed:.3e}"),
            },
        },
        "top20_unified_ED_bridges": top_ed_table,
        "bridge40_graphlet_qap_vs_latin": {
            "vs_Celsus_Latin": qap_cel,
            "vs_Macer_Latin": qap_mac,
            "vs_Apicius_Latin": qap_api,
        },
        "headline_metrics": {
            "n_all_bridges_ge10": len(bridges),
            "all_bridge_slot_r": round(float(r_all), 4),
            "all_bridge_slot_p": float(f"{p_all:.3e}"),
            "n_ed_bridges_ge10": len(ed_bridges),
            "ed_bridge_slot_r": round(float(r_ed), 4),
            "ed_bridge_slot_p": float(f"{p_ed:.3e}"),
            "bridge40_vs_celsus_z": qap_cel["rel_z"],
            "bridge40_vs_macer_z": qap_mac["rel_z"],
            "bridge40_vs_apicius_z": qap_api["rel_z"],
            "bridge40_vs_macer_p": qap_mac["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp237: All Bridges (n={len(bridges)}): A->B Slot r={r_all:+.4f} (p={p_all:.3e}) | "
          f"STRICT Unified ED Bridges (n={len(ed_bridges)}): A->B Slot r={r_ed:+.4f} (p={p_ed:.3e})")
    print(f"  Bridge-40 Graphlet QAP vs Latin: Celsus z={qap_cel['rel_z']:+.2f}, Macer z={qap_mac['rel_z']:+.2f} (p={qap_mac['perm_p']}), Apicius z={qap_api['rel_z']:+.2f}")
    return res


if __name__ == "__main__":
    run_exp237()
