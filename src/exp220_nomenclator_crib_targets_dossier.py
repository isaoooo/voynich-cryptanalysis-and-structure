#!/usr/bin/env python3
"""
Exp220 (v9.0.0 Milestone): External Historical Crib-Hunting Dossier —
Top-100 Peeled Content Cores of Voynich MS 408 (`data/ms408_nomenclator_crib_targets_top100.csv`).

Exp217–219 established two decisive milestones:
  1. 10 of 12 major cipher/language hypotheses are falsified; peeled-core macro-lexical
     laws (Heaps beta=0.640, Hapax=64.2%, Fano=1.179) land 1.76x closer to a word-level
     Productive-Affix Nomenclator (Class [11]) than a finite notation (Class [12]).
  2. Even for a true Latin medical Nomenclator, cross-author word-level graphlet matching
     achieves z=+6.80 yet 0.0% exact Top-1 without external cribs — proving that anchoring
     k >= 15 Golden PMI-Hubs via external historical cribs (Exp208) is the sole valid path
     to plaintext decipherment.

Exp220 exports an open, machine-readable Top-100 Peeled-Core Crib Target Dossier combining:
  - Total tokens, number of inflected forms, Top-3 surface forms
  - Mean line slot & predicted functional role (R0..R4)
  - Section distribution (H, B, S, P, Z/A) & H+P+S Triad specificity (%)
  - Positive PMI Hub Degree (all corpus + blind Odd->Even Spearman replication r)
  - Scribe-1 Herbal-A quire-free Axis-2 polarity (from Exp209)
  - Top-3 PMI co-occurring core neighbors
  - Explicit falsification criterion for any proposed historical plaintext gloss
  - Hard epistemic invariant: `plaintext_word_claimed = NONE`
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp207_galenic_humoral_antipmi_grid import _folio_num
from exp210_golden_pmi_hub_top15_dossier import _pmi_matrix_for_vocab

OUT_CSV = ROOT / "data" / "ms408_nomenclator_crib_targets_top100.csv"
OUT_JSON = ROOT / "results" / "exp220_nomenclator_crib_targets_dossier.json"


def _role_from_slot(s: float) -> str:
    if s < 0.36:
        return "R0_OPENER"
    if s < 0.45:
        return "R1_EARLY"
    if s < 0.55:
        return "R2_MEDIAL"
    if s < 0.65:
        return "R3_LATE"
    return "R4_CLOSER"


def run_exp220() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    r209 = json.loads((ROOT / "results/exp209_scribe1_opposition_spectral_dissection.json").read_text(encoding="utf-8"))
    r210 = json.loads((ROOT / "results/exp210_golden_pmi_hub_top15_dossier.json").read_text(encoding="utf-8"))

    # Axis-2 poles from Exp209
    ax2_a = set(r209.get("axis_poles", {}).get("Axis_2_Pole_Neg", []))
    ax2_b = set(r209.get("axis_poles", {}).get("Axis_2_Pole_Pos", []))
    golden15 = {row["peeled_core"] for row in r210.get("top15_golden_pmi_hubs", [])}

    all_peel, odd_peel, even_peel = [], [], []
    core_cnt = Counter()
    core_forms: dict[str, Counter] = defaultdict(Counter)
    core_secs: dict[str, Counter] = defaultdict(Counter)
    core_slots: dict[str, list[float]] = defaultdict(list)

    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        if len(toks) < 3:
            continue
        peel = [_peel_voynich_core(w) for w in toks]
        peel_valid = [c for c in peel if len(c) >= 2]
        if len(peel_valid) < 2:
            continue
        all_peel.append(peel_valid)
        if _folio_num(ln.folio) % 2 == 1:
            odd_peel.append(peel_valid)
        else:
            even_peel.append(peel_valid)
        L = len(toks)
        for j, (rw, pc) in enumerate(zip(toks, peel)):
            if len(pc) < 2:
                continue
            core_cnt[pc] += 1
            core_forms[pc][rw] += 1
            core_secs[pc][ln.section] += 1
            core_slots[pc].append(j / max(L - 1, 1))

    vocab100 = [w for w, _ in core_cnt.most_common(100)]
    pmi_all = _pmi_matrix_for_vocab(all_peel, vocab100)
    pmi_odd = _pmi_matrix_for_vocab(odd_peel, vocab100)
    pmi_even = _pmi_matrix_for_vocab(even_peel, vocab100)

    deg_all = pmi_all.sum(axis=1)
    deg_odd = pmi_odd.sum(axis=1)
    deg_even = pmi_even.sum(axis=1)
    r_oe, p_oe = spearmanr(deg_odd, deg_even)

    # Sort Top-100 by PMI hub degree descending (prioritizing avalanche cribs!)
    order = np.argsort(-deg_all)
    rows = []
    for rank, idx in enumerate(order, 1):
        c = vocab100[idx]
        tot = core_cnt[c]
        sc = core_secs[c]
        pct_h = round(100.0 * sc["H"] / tot, 1)
        pct_b = round(100.0 * sc["B"] / tot, 1)
        pct_s = round(100.0 * sc["S"] / tot, 1)
        pct_p = round(100.0 * sc["P"] / tot, 1)
        pct_za = round(100.0 * (sc["Z"] + sc["A"] + sc["C"]) / tot, 1)
        hps_pct = round(100.0 * (sc["H"] + sc["P"] + sc["S"]) / tot, 1)
        mslot = round(float(np.mean(core_slots[c])), 3)
        role = _role_from_slot(mslot)
        top3_f = "|".join(f for f, _ in core_forms[c].most_common(3))
        nb_idx = np.argsort(-pmi_all[idx])[:3]
        top3_nb = "|".join(vocab100[j] for j in nb_idx)
        pol = "AXIS2_POLE_A" if c in ax2_a else ("AXIS2_POLE_B" if c in ax2_b else "NEUTRAL")
        dom_sec = "H+P+S_PHARMA" if hps_pct >= 75.0 else ("BALNEO_HEAVY" if pct_b >= 35.0 else "CROSS_SECTION")
        fals_rule = f"Proposed gloss must fit {role} (slot~{mslot:.2f}), {dom_sec} (HPS={hps_pct:.0f}%), and co-occur with {top3_nb}"
        rows.append({
            "crib_priority_rank": rank,
            "peeled_core": c,
            "total_tokens": int(tot),
            "n_inflected_forms": len(core_forms[c]),
            "top3_surface_forms": top3_f,
            "mean_line_slot": mslot,
            "predicted_role": role,
            "pct_H": pct_h,
            "pct_B": pct_b,
            "pct_S": pct_s,
            "pct_P": pct_p,
            "pct_ZA": pct_za,
            "hps_triad_pct": hps_pct,
            "pmi_hub_degree": round(float(deg_all[idx]), 2),
            "odd_hub_degree": round(float(deg_odd[idx]), 2),
            "even_hub_degree": round(float(deg_even[idx]), 2),
            "is_golden_hub_top15": "YES" if c in golden15 else "NO",
            "scribe1_axis2_polarity": pol,
            "top3_pmi_neighbors": top3_nb,
            "falsification_rule": fals_rule,
            "plaintext_word_claimed": "NONE",
        })

    # Write CSV
    fieldnames = list(rows[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    n_hps_dom = sum(1 for r in rows if r["hps_triad_pct"] >= 75.0)
    n_balneo = sum(1 for r in rows if r["pct_B"] >= 35.0)
    res = {
        "experiment": "Exp220_Nomenclator_Crib_Targets_Top100_Dossier",
        "csv_path": "data/ms408_nomenclator_crib_targets_top100.csv",
        "n_targets_exported": len(rows),
        "n_columns": len(fieldnames),
        "plaintext_words_claimed": 0,
        "blind_odd_even_hub_degree_spearman_r": round(float(r_oe), 4),
        "blind_odd_even_hub_degree_p": float(f"{p_oe:.3e}"),
        "n_hps_dominant_ge75pct": n_hps_dom,
        "n_balneo_heavy_ge35pct": n_balneo,
        "top10_priority_crib_targets": rows[:10],
        "headline_metrics": {
            "n_targets_exported": len(rows),
            "blind_odd_even_top100_hub_r": round(float(r_oe), 4),
            "n_hps_dominant_targets": n_hps_dom,
            "plaintext_words_claimed": 0,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp220 saved -> {OUT_CSV.name} ({len(rows)} rows x {len(fieldnames)} cols) & {OUT_JSON.name}")
    print(f"  Blind Odd->Even Top-100 Hub Degree Spearman r = {r_oe:+.4f} (p = {p_oe:.3e}) | H+P+S >= 75%: {n_hps_dom}/100 | Balneo >= 35%: {n_balneo}/100")
    for r in rows[:5]:
        print(f"    #{r['crib_priority_rank']:2d} {r['peeled_core']:6s} | deg={r['pmi_hub_degree']:5.1f} | n={r['total_tokens']:4d} ({r['n_inflected_forms']:2d} forms) | slot={r['mean_line_slot']:.2f} ({r['predicted_role']}) | HPS={r['hps_triad_pct']:5.1f}% | {r['scribe1_axis2_polarity']}")
    return res


if __name__ == "__main__":
    run_exp220()
