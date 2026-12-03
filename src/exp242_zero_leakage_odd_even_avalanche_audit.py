#!/usr/bin/env python3
"""
Exp242: Strict Zero-Leakage Odd->Even Holdout Avalanche Audit (Unseen Ranks 26..60) —
Self-Auditing Exp241's Exploratory z=+2.63 Signal Against Overlap & Fitting Bias!

In Exp241, injecting Exp239's k=12 exploratory anchors yielded z=+2.63 (p=0.0050) on
Quire 20's unanchored Top-40 frames, with the explicit caveat that 13/28 unanchored frames
(ranks 13..25) had appeared inside Exp239's Top-25 QAP fitting pool.

Exp242 eliminates BOTH sources of potential leakage simultaneously:
  1. Anchors (k=12) are fit STRICTLY on Odd Folios (Quire 20 Odd vs. Celsus Odd, Top-25 only).
  2. The avalanche is evaluated STRICTLY on Held-Out Even Folios (Quire 20 Even vs. Celsus Even)
     AND STRICTLY on 100% unseen ranks 26..60 (35 frames NEVER touched during anchor fitting!).
  3. Calibrated identically on PosCtrl1 (Split Celsus) and PosCtrl2 (Cross-Author Celsus->Macer).
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix
from exp239_q20_recipe_zone_latin_alignment import _build_zone_and_trans_matrices, _joint_qap_align, _chunk_latin_to_recipe_paras
from exp241_anchored_q20_recipe_avalanche_test import _cooc_trans_profile, _anchored_avalanche_eval

OUT_JSON = ROOT / "results" / "exp242_zero_leakage_odd_even_avalanche_audit.json"


def _fnum(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def run_exp242() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Split Quire 20 starred-recipe paragraphs strictly into Odd vs. Even folios
    q20_odd: list[list[list[str]]] = []
    q20_even: list[list[list[str]]] = []
    cur_p: list[list[str]] = []
    cur_is_odd = True
    fc_odd, fc_all = Counter(), Counter()

    for ln in lines_obj:
        if ln.locus_class != "P" or ln.section != "S":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        if len(toks) < 2:
            continue
        frames = [f"{_extract_ms_prefix(w)}-...-{_extract_ms_suffix(w)}" for w in toks]
        is_odd = (_fnum(ln.folio) % 2 == 1)
        for f in frames:
            fc_all[f] += 1
            if is_odd:
                fc_odd[f] += 1
        if ln.is_para_start_line and cur_p:
            (q20_odd if cur_is_odd else q20_even).append(cur_p)
            cur_p = []
        if not cur_p:
            cur_is_odd = is_odd
        cur_p.append(frames)
    if cur_p:
        (q20_odd if cur_is_odd else q20_even).append(cur_p)

    # Vocabulary strictly ordered by Odd-folio frequency (zero peeking at Even!)
    ms_v60 = [f for f, _ in fc_odd.most_common() if f != "NONE-...-NONE"][:60]
    ms_top25 = ms_v60[:25]
    ms_unseen35 = ms_v60[25:60]  # 100% unseen during anchor fitting!

    # Load Celsus & Macer and split Odd vs. Even paragraphs
    cel_words = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").split() if w.isalpha()]
    cel_paras = _chunk_latin_to_recipe_paras(cel_words[:28000], 4, 9)
    cel_odd, cel_even = cel_paras[0::2], cel_paras[1::2]
    cel_v60 = [w for w, _ in Counter(w for p in cel_odd for ln in p for w in ln).most_common(60)]
    cel_top25 = cel_v60[:25]
    cel_unseen35 = cel_v60[25:60]

    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_words = [w.lower() for w in med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    mac_paras = _chunk_latin_to_recipe_paras(mac_words, 4, 9)
    cc = Counter(w for p in cel_paras for ln in p for w in ln)
    cm = Counter(w for p in mac_paras for ln in p for w in ln)
    sh60 = sorted([w for w in cc if cc[w] >= 4 and cm[w] >= 4], key=lambda w: -(cc[w] + cm[w]))[:60]

    # Step 1: Fit k=12 anchors STRICTLY on Odd-only Top-25 (Quire 20 Odd -> Celsus Odd)
    Z_mo, T_mo = _build_zone_and_trans_matrices(q20_odd, ms_top25)
    Z_co, T_co = _build_zone_and_trans_matrices(cel_odd, cel_top25)
    perm_odd, st_odd = _joint_qap_align(Z_mo, T_mo, Z_co, T_co, n_perm=200, seed=42)

    # Step 2: Evaluate strictly on HELD-OUT EVEN folios x UNSEEN RANKS 26..60!
    # Construct vocab = [12 anchors] + [35 strictly unseen ranks 26..60] (total N=47, zero overlap!)
    ms_eval_vocab = [ms_top25[i] for i in range(12)] + ms_unseen35
    cel_eval_vocab = [cel_top25[perm_odd[i]] for i in range(12)] + cel_unseen35
    # Guarantee unique target tokens
    seen_c = set()
    anch_pairs = []
    cel_clean_anch = []
    ms_clean_anch = []
    for i in range(12):
        cw = cel_top25[perm_odd[i]]
        if cw not in seen_c:
            seen_c.add(cw)
            ms_clean_anch.append(ms_top25[i])
            cel_clean_anch.append(cw)
    k_eff = len(ms_clean_anch)
    ms_eval_vocab = ms_clean_anch + ms_unseen35
    cel_eval_vocab = cel_clean_anch + [w for w in cel_unseen35 if w not in seen_c][:len(ms_unseen35)]
    n_un = min(len(ms_eval_vocab) - k_eff, len(cel_eval_vocab) - k_eff)
    ms_eval_vocab = ms_eval_vocab[:k_eff + n_un]
    cel_eval_vocab = cel_eval_vocab[:k_eff + n_un]
    id_anch = [(i, i) for i in range(k_eff)]

    T_me, C_me = _cooc_trans_profile(q20_even, ms_eval_vocab)
    T_ce, C_ce = _cooc_trans_profile(cel_even, cel_eval_vocab)
    ms_holdout = _anchored_avalanche_eval(T_me, C_me, T_ce, C_ce, id_anch, true_map_known=False, n_perm=300, seed=42)

    # PosCtrl1: Split Celsus (12 anchors from Top-25 -> 35 strictly unseen ranks 26..60 on Even!)
    p1_vocab = cel_v60[:12] + cel_v60[25:60]
    Tp1_o, Cp1_o = _cooc_trans_profile(cel_odd, p1_vocab)
    Tp1_e, Cp1_e = _cooc_trans_profile(cel_even, p1_vocab)
    p1_holdout = _anchored_avalanche_eval(Tp1_o, Cp1_o, Tp1_e, Cp1_e, [(i, i) for i in range(12)], true_map_known=True, n_perm=300, seed=42)

    # PosCtrl2: Cross-Author Celsus -> Macer (12 anchors from Top-25 -> 35 unseen ranks 26..60!)
    p2_vocab = sh60[:12] + sh60[25:60]
    Tp2_c, Cp2_c = _cooc_trans_profile(cel_paras, p2_vocab)
    Tp2_m, Cp2_m = _cooc_trans_profile(mac_paras, p2_vocab)
    p2_holdout = _anchored_avalanche_eval(Tp2_c, Cp2_c, Tp2_m, Cp2_m, [(i, i) for i in range(12)], true_map_known=True, n_perm=300, seed=42)

    verdict = "SURVIVES_ZERO_LEAKAGE_HOLDOUT" if ms_holdout["avalanche_p"] < 0.05 else "FALSIFIED_AS_IN_SAMPLE_OVERLAP_BIAS"

    res = {
        "experiment": "Exp242_Zero_Leakage_Odd_Even_Avalanche_Audit",
        "odd_only_anchor_fit": st_odd,
        "PosCtrl1_SplitCelsus_Unseen26_60": p1_holdout,
        "PosCtrl2_CrossAuthor_Unseen26_60": p2_holdout,
        "Real_MS408_EvenHoldout_Unseen26_60": ms_holdout,
        "verdict": verdict,
        "headline_metrics": {
            "posctrl1_unseen_top1_pct": p1_holdout["unanchored_exact_top1_pct"],
            "posctrl1_unseen_top5_pct": p1_holdout["unanchored_exact_top5_pct"],
            "posctrl1_unseen_avalanche_z": p1_holdout["avalanche_z"],
            "posctrl2_unseen_avalanche_z": p2_holdout["avalanche_z"],
            "ms408_zero_leakage_avalanche_z": ms_holdout["avalanche_z"],
            "ms408_zero_leakage_avalanche_p": ms_holdout["avalanche_p"],
            "verdict": verdict,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp242 (STRICT Zero-Leakage Even Folios x Unseen Ranks 26..60):")
    print(f"  PosCtrl1 Split Celsus:      Top-1={p1_holdout['unanchored_exact_top1_pct']}%, Top-5={p1_holdout['unanchored_exact_top5_pct']}%, z={p1_holdout['avalanche_z']:+.2f} (p={p1_holdout['avalanche_p']})")
    print(f"  PosCtrl2 CrossAuthor Latin: Top-1={p2_holdout['unanchored_exact_top1_pct']}%, Top-5={p2_holdout['unanchored_exact_top5_pct']}%, z={p2_holdout['avalanche_z']:+.2f} (p={p2_holdout['avalanche_p']})")
    print(f"  Real MS 408 Even Holdout:   cos={ms_holdout['obs_unanchored_cos']:.4f} vs null {ms_holdout['scrambled_anchor_null_cos']:.4f}, z={ms_holdout['avalanche_z']:+.2f} (p={ms_holdout['avalanche_p']}) -> {verdict}")
    return res


if __name__ == "__main__":
    run_exp242()
