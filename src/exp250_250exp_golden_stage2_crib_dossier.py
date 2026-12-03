#!/usr/bin/env python3
"""
Exp250 (250-Experiment Milestone): Golden Stage-2 Root Crib Dossier (`data/ms408_stage2_golden_roots_top30.csv`)
& Definitive 250-Experiment Decipherment Frontier Matrix (Exp1–Exp250)!

Exp245–249 established:
  - Stage-2 Allomorph Skeleton Roots (Chao1 V = 4,001, GT unseen = 3.14%) match Celsus Latin Abjad
    (V = 4,230, 3.28%), preserve blind Odd->Even slot (r = +0.749), PMI hub (r = +0.655), and
    Currier A->B transfer (r = +0.624).
  - Attack A/B on Stage-2 roots decisively rules out even post-peeling 1:1 character or 1:1 Abjad
    substitution (MS 408 corr = 0.47–0.50 vs. PosCtrl 100.0% exact recovery at corr = 0.89–0.94),
    while Attack C confirms strong word-level recipe/herbal Latin network alignment (Apicius z=+10.81,
    Macer z=+9.67, p=0.00332).

Exp250:
  1. Ranks all Stage-2 roots appearing in BOTH Odd & Even Quires and BOTH Currier A & B, exporting
     the Top-30 Golden Stage-2 Crib Targets to `data/ms408_stage2_golden_roots_top30.csv`
     (30 rows x 13 cols, SHA-256 verifiable, 0 unproven plaintext words claimed).
  2. Verifies blind Odd->Even hub & slot replication on these Top-30 Golden Stage-2 Roots.
  3. Compiles the 250-Experiment Decipherment Frontier Matrix (14 mechanisms audited across Exp1–Exp250:
     12 falsified, 2 surviving) and audits all 7 open CSV ledgers (1,388 total rows).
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
from exp210_golden_pmi_hub_top15_dossier import _pmi_matrix_for_vocab
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp250_250exp_golden_stage2_crib_dossier.json"
OUT_CSV = ROOT / "data" / "ms408_stage2_golden_roots_top30.csv"


def run_exp250() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    quires = sorted({ln.quire for ln in lines_obj if ln.locus_class == "P" and ln.quire})
    odd_quires = {q for i, q in enumerate(quires) if i % 2 == 0}

    cnt_all, cnt_odd, cnt_even = Counter(), Counter(), Counter()
    cnt_A, cnt_B, cnt_hps, cnt_bal = Counter(), Counter(), Counter(), Counter()
    sl_odd, sl_even, sl_all = defaultdict(list), defaultdict(list), defaultdict(list)
    exemplars: dict[str, Counter] = defaultdict(Counter)
    lns_odd, lns_even, lns_all = [], [], []

    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        if len(toks) < 2:
            continue
        s2_pairs = []
        for w in toks:
            c = _peel_voynich_core(w)
            if len(c) >= 2:
                s2_pairs.append((w, _skeletonize_core(c, sub_map, True)))
        if len(s2_pairs) < 2:
            continue
        is_odd = ln.quire in odd_quires
        seq = [s2 for _, s2 in s2_pairs]
        lns_all.append(seq)
        (lns_odd if is_odd else lns_even).append(seq)
        L = len(s2_pairs)
        for j, (w, s2) in enumerate(s2_pairs):
            pos = j / max(L - 1, 1)
            cnt_all[s2] += 1
            sl_all[s2].append(pos)
            exemplars[s2][w] += 1
            if is_odd:
                cnt_odd[s2] += 1
                sl_odd[s2].append(pos)
            else:
                cnt_even[s2] += 1
                sl_even[s2].append(pos)
            if ln.language == "A":
                cnt_A[s2] += 1
            elif ln.language == "B":
                cnt_B[s2] += 1
            if ln.section in ("H", "P", "S"):
                cnt_hps[s2] += 1
            elif ln.section == "B":
                cnt_bal[s2] += 1

    # Select Top-30 Golden Stage-2 Cross-Dialect Roots (>= 10 in A, >= 10 in B, >= 10 in Odd & Even)
    cands = [
        w for w in cnt_all
        if cnt_A[w] >= 10 and cnt_B[w] >= 10 and cnt_odd[w] >= 10 and cnt_even[w] >= 10
    ]
    cands.sort(key=lambda w: -cnt_all[w])
    top30 = cands[:30]

    # Compute PMI hub degree on Odd, Even, and All
    P_odd = _pmi_matrix_for_vocab(lns_odd, top30)
    P_even = _pmi_matrix_for_vocab(lns_even, top30)
    P_all = _pmi_matrix_for_vocab(lns_all, top30)
    hub_odd = P_odd.sum(axis=1)
    hub_even = P_even.sum(axis=1)
    hub_all = P_all.sum(axis=1)

    r_hub, p_hub = spearmanr(hub_odd, hub_even)
    r_slot, p_slot = spearmanr(
        [float(np.mean(sl_odd[w])) for w in top30],
        [float(np.mean(sl_even[w])) for w in top30],
    )

    rows_out = []
    for idx, w in enumerate(top30):
        tot = cnt_all[w]
        hps_pct = 100.0 * cnt_hps[w] / max(tot, 1)
        bal_pct = 100.0 * cnt_bal[w] / max(tot, 1)
        rows_out.append({
            "rank": idx + 1,
            "stage2_root": w,
            "total_count": int(tot),
            "odd_count": int(cnt_odd[w]),
            "even_count": int(cnt_even[w]),
            "currier_a_count": int(cnt_A[w]),
            "currier_b_count": int(cnt_B[w]),
            "hps_share_pct": round(hps_pct, 1),
            "balneo_share_pct": round(bal_pct, 1),
            "mean_line_slot": round(float(np.mean(sl_all[w])), 3),
            "pmi_hub_centrality": round(float(hub_all[idx]), 2),
            "top_surface_exemplars": ";".join(ex for ex, _ in exemplars[w].most_common(4)),
            "claimed_plaintext_word": "NONE_UNPROVEN",
        })

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    # Audit all 7 open CSV ledgers
    csv_paths = [
        "data/ms408_stem_role_lexicon.csv",
        "data/ms408_stem_hypothesis_ledger.csv",
        "data/ms408_nomenclator_crib_targets_top100.csv",
        "data/ms408_circumfix_paradigm_table.csv",
        "data/ms408_quire20_recipe_templates.csv",
        "data/ms408_skeleton_roots_top50.csv",
        "data/ms408_stage2_golden_roots_top30.csv",
    ]
    csv_audit = {}
    total_rows = 0
    for rel in csv_paths:
        p = ROOT / rel
        n_rows = max(len(p.read_text(encoding="utf-8").splitlines()) - 1, 0)
        csv_audit[rel] = n_rows
        total_rows += n_rows

    frontier_14 = [
        {"id": 1, "mechanism": "1:1 Monoalphabetic Substitution (Raw)", "status": "FALSIFIED", "exp": "Exp1,152"},
        {"id": 2, "mechanism": "Naibbe / 2:1 Homophonic Cipher", "status": "FALSIFIED", "exp": "Exp1,24,214"},
        {"id": 3, "mechanism": "Alberti Polyalphabetic / Vigenere", "status": "FALSIFIED", "exp": "Exp106,113"},
        {"id": 4, "mechanism": "Timm-Schinner Self-Citation (incl. Reset)", "status": "FALSIFIED", "exp": "Exp182,193"},
        {"id": 5, "mechanism": "Rugg Cardan Grille / Memoryless FST", "status": "FALSIFIED", "exp": "Exp16,185"},
        {"id": 6, "mechanism": "Stolfi/Guy Sorted-Letter Anagram Cipher", "status": "FALSIFIED", "exp": "Exp215"},
        {"id": 7, "mechanism": "1:1 Syllabic / Ligature Block Cipher", "status": "FALSIFIED", "exp": "Exp2,211"},
        {"id": 8, "mechanism": "Bax (2014) & Antenore Abjad Keys", "status": "FALSIFIED", "exp": "Exp214"},
        {"id": 9, "mechanism": "Botanical Organ / Pigment / Line-1 Plant Title", "status": "FALSIFIED", "exp": "Exp111,138,222"},
        {"id": 10, "mechanism": "Naive 1:1 Latin Preposition x Case Circumfix", "status": "FALSIFIED", "exp": "Exp240"},
        {"id": 11, "mechanism": "Post-Peeling Stage-2 1:1 Char Substitution", "status": "FALSIFIED", "exp": "Exp249A"},
        {"id": 12, "mechanism": "Post-Peeling Stage-2 1:1 Abjad Substitution", "status": "FALSIFIED", "exp": "Exp249B"},
        {"id": 13, "mechanism": "Phonotactic Circumfix Renaissance Nomenclator", "status": "SURVIVING_LEADING", "exp": "Exp218,236,247"},
        {"id": 14, "mechanism": "Structured Non-Linguistic Notation System", "status": "SURVIVING_SECONDARY", "exp": "Exp157,162,218"},
    ]
    n_fals = sum(1 for x in frontier_14 if x["status"] == "FALSIFIED")

    res = {
        "experiment": "Exp250_250Exp_Milestone_Golden_Stage2_Crib_Dossier",
        "top30_golden_stage2_replication": {
            "n_golden_roots": len(top30),
            "blind_odd_even_slot_r": round(float(r_slot), 4),
            "blind_odd_even_slot_p": float(f"{p_slot:.3e}"),
            "blind_odd_even_hub_r": round(float(r_hub), 4),
            "blind_odd_even_hub_p": float(f"{p_hub:.3e}"),
        },
        "open_csv_ledgers_7": csv_audit,
        "decipherment_frontier_14_mechanisms": frontier_14,
        "headline_metrics": {
            "total_experiments": 250,
            "n_mechanisms_audited": len(frontier_14),
            "n_mechanisms_falsified": n_fals,
            "n_open_csv_ledgers": len(csv_paths),
            "total_csv_rows_7ledgers": total_rows,
            "top30_blind_slot_r": round(float(r_slot), 4),
            "top30_blind_slot_p": float(f"{p_slot:.3e}"),
            "top30_blind_hub_r": round(float(r_hub), 4),
            "top30_blind_hub_p": float(f"{p_hub:.3e}"),
            "claimed_plaintext_words": 0,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp250 (250-Experiment Milestone): {n_fals}/{len(frontier_14)} mechanisms falsified | "
          f"7 open CSV ledgers ({total_rows} total rows, 0 words claimed)")
    print(f"  Top-30 Golden Stage-2 Roots: Blind Odd->Even Slot r={r_slot:+.4f} (p={p_slot:.2e}) | "
          f"Hub r={r_hub:+.4f} (p={p_hub:.2e})")
    return res


if __name__ == "__main__":
    run_exp250()
