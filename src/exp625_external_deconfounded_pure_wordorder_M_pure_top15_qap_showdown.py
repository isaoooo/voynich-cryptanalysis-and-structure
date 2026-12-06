#!/usr/bin/env python3
"""
Exp625 (External Decipherment Confrontation / 勝負手):
Deconfounded Pure Word-Order `M_pure = M_obs - M_shuf` Top-15 Function-Word QAP Showdown —
Forward European vs Mirror-Reversed European vs Classical Chinese vs Encrypted-Macer PosCtrl
& Shuffled-MS408 NegCtrl (Zero Line-Level 2-Register Confound!).

Prior-check context (src/check_prior_experiments.py):
  - Directly resolves Exp607/610/620: Exp604/607/610 all ran on raw `M_obs`, which we now know
    carried +23.3 pp of line-level 2-register symmetric inflation (Exp620).
  - Re-runs the EXACT Exp607/610 blind Odd->Even 15x15 QAP showdown (1,000x permutation test)
    on BOTH `M_pure = M_obs - M_shuf` (100% free of line-level clustering!) AND its pure
    directed component `A_pure = (M_pure - M_pure^T)/2` across all 10 external & control pairs!
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp604_external_top15_function_word_transition_network_qap_showdown import _chunk_words
from exp610_external_pure_antisymmetric_directed_flow_qap_showdown import _decompose, _eval_component
from exp620_620exp_milestone_within_line_shuffle_subtraction_pure_wordorder_pmi import _pure_wordorder_matrix

OUT_JSON = ROOT / "results" / "exp625_external_deconfounded_pure_wordorder_M_pure_top15_qap_showdown.json"


def run_exp625() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"]
    ms_odd, ms_even = ms_b[0::2], ms_b[1::2]
    v_ms = [w for w, _ in Counter(w for ws in ms_b for w in ws).most_common(15)]

    rng = random.Random(42)
    ms_shuf = [rng.sample(ws, len(ws)) for ws in ms_b]
    ms_shuf_o, ms_shuf_e = ms_shuf[0::2], ms_shuf[1::2]

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())
    mc_w = [w.lower() for w in lat_data["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    ce_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text().split() if w.isalpha()]
    it_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text().split() if w.isalpha()]

    bc_c = [ch for ch in (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")[:60000] if "\u4e00" <= ch <= "\u9fff"]
    sn_c = [ch for ch in (ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8") if "\u4e00" <= ch <= "\u9fff"]

    mc_l = _chunk_words(mc_w, 7)
    ce_l = _chunk_words(ce_w, 9)
    it_l = _chunk_words(it_w, 9)
    bc_l = _chunk_words(bc_c, 9)
    sn_l = _chunk_words(sn_c, 9)

    mc_rev = [ws[::-1] for ws in mc_l]
    ce_rev = [ws[::-1] for ws in ce_l]
    it_rev = [ws[::-1] for ws in it_l]

    v_mc = [w for w, _ in Counter(mc_w).most_common(15)]
    v_ce = [w for w, _ in Counter(ce_w).most_common(15)]
    v_it = [w for w, _ in Counter(it_w).most_common(15)]
    v_bc = [w for w, _ in Counter(bc_c).most_common(15)]
    v_sn = [w for w, _ in Counter(sn_c).most_common(15)]

    mc_q0, mc_q1, mc_q2, mc_q3 = mc_l[0::4], mc_l[1::4], mc_l[2::4], mc_l[3::4]
    ep = list(range(15))
    rng.shuffle(ep)
    v_mc_enc = [v_mc[i] for i in ep]

    # Precompute pure word-order matrices (M_pure = M_obs - M_shuf_20x) once per half!
    cache = {}
    def _get_pure(key: str, lines: list[list[str]], vocab: list[str], seed: int) -> tuple[np.ndarray, np.ndarray]:
        if key not in cache:
            _, Mp = _pure_wordorder_matrix(lines, vocab, n_shuf=20, seed=seed)
            _, Ap, _ = _decompose(Mp)
            cache[key] = (Mp, Ap)
        return cache[key]

    pairs = [
        ("PosCtrl_Encrypted_Macer_vs_Macer", "mc_q0", mc_q0, v_mc_enc, "mc_q2", mc_q2, v_mc_enc, "mc_q1", mc_q1, v_mc, "mc_q3", mc_q3, v_mc, 30),
        ("Fwd_Latin_Macer", "ms_o", ms_odd, v_ms, "ms_e", ms_even, v_ms, "mc_o", mc_l[0::2], v_mc, "mc_e", mc_l[1::2], v_mc, 31),
        ("Rev_Latin_Macer_Mirror", "ms_o", ms_odd, v_ms, "ms_e", ms_even, v_ms, "mcr_o", mc_rev[0::2], v_mc, "mcr_e", mc_rev[1::2], v_mc, 32),
        ("Fwd_Old_Italian", "ms_o", ms_odd, v_ms, "ms_e", ms_even, v_ms, "it_o", it_l[0::2], v_it, "it_e", it_l[1::2], v_it, 33),
        ("Rev_Old_Italian_Mirror", "ms_o", ms_odd, v_ms, "ms_e", ms_even, v_ms, "itr_o", it_rev[0::2], v_it, "itr_e", it_rev[1::2], v_it, 34),
        ("Fwd_Latin_Celsus", "ms_o", ms_odd, v_ms, "ms_e", ms_even, v_ms, "ce_o", ce_l[0::2], v_ce, "ce_e", ce_l[1::2], v_ce, 35),
        ("Rev_Latin_Celsus_Mirror", "ms_o", ms_odd, v_ms, "ms_e", ms_even, v_ms, "cer_o", ce_rev[0::2], v_ce, "cer_e", ce_rev[1::2], v_ce, 36),
        ("NonEuro_Classical_Chinese_Bencao", "ms_o", ms_odd, v_ms, "ms_e", ms_even, v_ms, "bc_o", bc_l[0::2], v_bc, "bc_e", bc_l[1::2], v_bc, 37),
        ("NonEuro_Classical_Chinese_Shennong", "ms_o", ms_odd, v_ms, "ms_e", ms_even, v_ms, "sn_o", sn_l[0::2], v_sn, "sn_e", sn_l[1::2], v_sn, 38),
        ("NegCtrl_Shuffled_MS408_vs_Macer", "mss_o", ms_shuf_o, v_ms, "mss_e", ms_shuf_e, v_ms, "mc_o", mc_l[0::2], v_mc, "mc_e", mc_l[1::2], v_mc, 39),
    ]

    results = []
    for label, k1o, l1o, v1o, k1e, l1e, v1e, k2o, l2o, v2o, k2e, l2e, v2e, sd in pairs:
        M1o, A1o = _get_pure(k1o, l1o, v1o, sd)
        M1e, A1e = _get_pure(k1e, l1e, v1e, sd + 10)
        M2o, A2o = _get_pure(k2o, l2o, v2o, sd + 20)
        M2e, A2e = _get_pure(k2e, l2e, v2e, sd + 30)
        res_m = _eval_component(M1o, M1e, M2o, M2e, seed=sd)
        res_a = _eval_component(A1o, A1e, A2o, A2e, seed=sd + 100)
        results.append({
            "label": label,
            "M_pure_wordorder": res_m,
            "A_pure_directed": res_a,
        })

    def _grp(prefix: str, key: str) -> float:
        return round(float(np.mean([r[key]["blind_even_z"] for r in results if r["label"].startswith(prefix)])), 2)

    out = {
        "experiment": "Exp625 (External Decipherment Confrontation): Deconfounded Pure Word-Order `M_pure` & `A_pure` Top-15 QAP Showdown",
        "group_mean_blind_even_z": {
            "M_pure_wordorder": {
                "Forward_European_mean_z": _grp("Fwd_", "M_pure_wordorder"),
                "MirrorReversed_European_mean_z": _grp("Rev_", "M_pure_wordorder"),
                "NonEuropean_ClassicalChinese_mean_z": _grp("NonEuro_", "M_pure_wordorder"),
            },
            "A_pure_directed": {
                "Forward_European_mean_z": _grp("Fwd_", "A_pure_directed"),
                "MirrorReversed_European_mean_z": _grp("Rev_", "A_pure_directed"),
                "NonEuropean_ClassicalChinese_mean_z": _grp("NonEuro_", "A_pure_directed"),
            },
        },
        "comparisons": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp625()
