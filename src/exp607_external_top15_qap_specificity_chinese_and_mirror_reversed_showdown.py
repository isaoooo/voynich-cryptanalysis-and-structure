#!/usr/bin/env python3
"""
Exp607 (External Decipherment Confrontation / 勝負手):
Language-Typology Specificity of Exp604's Top-15 Function-Word QAP Alignment —
Forward European Corpora vs Non-European Classical Chinese (Bencao & Shennong)
AND Mirror-Reversed European Corpora (Macer, Celsus, Old Italian).

Prior-check context (src/check_prior_experiments.py):
  - Directly tests the open question from Exp604 (where MS 408 Currier-B Top-15 aligned
    with Latin Macer z=+4.61, Old Italian +3.97, and Latin Celsus +3.78 on blind Even halves,
    while Shuffled MS 408 was NULL z=-0.17).
  - Decisive Specificity Test:
      * Run the EXACT same 15x15 zero-diagonal double-centered blind Odd->Even QAP against:
        1. Forward European: Latin Macer, Old Italian, Latin Celsus
        2. Mirror-Reversed European (Transposed directed flow!): Macer_Rev, OldItalian_Rev, Celsus_Rev
        3. Non-European Herbal Classics: Classical Chinese Bencao & Shennong
        4. Positive Control (Encrypted Macer vs Macer) & Negative Control (Shuffled MS 408 vs Macer)
      * If MS 408's z=+3.8..+4.6 is Forward-European-Specific, it should beat BOTH Classical
        Chinese AND Mirror-Reversed European corpora!
      * If Classical Chinese or Mirror-Reversed European also score z=+3.8..+4.6, then Top-15
        QAP captures generic universal Markov sparsity/hub-structure shared by all languages!
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp604_external_top15_function_word_transition_network_qap_showdown import (
    _chunk_words,
    _eval_pair,
)

OUT_JSON = ROOT / "results" / "exp607_external_top15_qap_specificity_chinese_and_mirror_reversed_showdown.json"


def run_exp607() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [
        [t.word for t in ln.tokens]
        for ln in lines_obj
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"
    ]
    ms_odd, ms_even = ms_b[0::2], ms_b[1::2]
    v_ms = [w for w, _ in Counter(w for ws in ms_b for w in ws).most_common(15)]

    rng = random.Random(42)
    ms_shuf = [rng.sample(ws, len(ws)) for ws in ms_b]
    ms_shuf_o, ms_shuf_e = ms_shuf[0::2], ms_shuf[1::2]

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())
    mc_w = [w.lower() for w in lat_data["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    ce_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text().split() if w.isalpha()]
    it_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text().split() if w.isalpha()]

    bc_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")[:60000]
    bc_c = [ch for ch in bc_txt if "\u4e00" <= ch <= "\u9fff"]
    sn_txt = (ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8")
    sn_c = [ch for ch in sn_txt if "\u4e00" <= ch <= "\u9fff"]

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

    # Positive control: Encrypted Macer vs Macer (4 interleaved quarters)
    mc_q0, mc_q1, mc_q2, mc_q3 = mc_l[0::4], mc_l[1::4], mc_l[2::4], mc_l[3::4]
    ep = list(range(15))
    rng.shuffle(ep)
    v_mc_enc = [v_mc[i] for i in ep]

    results = [
        _eval_pair(mc_q0, mc_q2, mc_q1, mc_q3, v_mc_enc, v_mc, "PosCtrl_Encrypted_Macer_vs_Macer", seed=10),
        _eval_pair(ms_odd, ms_even, mc_l[0::2], mc_l[1::2], v_ms, v_mc, "Fwd_Latin_Macer", seed=11),
        _eval_pair(ms_odd, ms_even, mc_rev[0::2], mc_rev[1::2], v_ms, v_mc, "Rev_Latin_Macer_Mirror", seed=12),
        _eval_pair(ms_odd, ms_even, it_l[0::2], it_l[1::2], v_ms, v_it, "Fwd_Old_Italian", seed=13),
        _eval_pair(ms_odd, ms_even, it_rev[0::2], it_rev[1::2], v_ms, v_it, "Rev_Old_Italian_Mirror", seed=14),
        _eval_pair(ms_odd, ms_even, ce_l[0::2], ce_l[1::2], v_ms, v_ce, "Fwd_Latin_Celsus", seed=15),
        _eval_pair(ms_odd, ms_even, ce_rev[0::2], ce_rev[1::2], v_ms, v_ce, "Rev_Latin_Celsus_Mirror", seed=16),
        _eval_pair(ms_odd, ms_even, bc_l[0::2], bc_l[1::2], v_ms, v_bc, "NonEuro_Classical_Chinese_Bencao", seed=17),
        _eval_pair(ms_odd, ms_even, sn_l[0::2], sn_l[1::2], v_ms, v_sn, "NonEuro_Classical_Chinese_Shennong", seed=18),
        _eval_pair(ms_shuf_o, ms_shuf_e, mc_l[0::2], mc_l[1::2], v_ms, v_mc, "NegCtrl_Shuffled_MS408_vs_Macer", seed=19),
    ]

    fwd_z = float(np.mean([r["blind_even_z"] for r in results if r["label"].startswith("Fwd_")]))
    rev_z = float(np.mean([r["blind_even_z"] for r in results if r["label"].startswith("Rev_")]))
    zh_z = float(np.mean([r["blind_even_z"] for r in results if r["label"].startswith("NonEuro_")]))

    out = {
        "experiment": "Exp607 (External Decipherment Confrontation): Language-Typology Specificity of Top-15 Function-Word QAP (Forward Euro vs Mirror-Reversed vs Classical Chinese)",
        "group_mean_blind_even_z": {
            "Forward_European_mean_z": round(fwd_z, 2),
            "MirrorReversed_European_mean_z": round(rev_z, 2),
            "NonEuropean_ClassicalChinese_mean_z": round(zh_z, 2),
        },
        "comparisons": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp607()
