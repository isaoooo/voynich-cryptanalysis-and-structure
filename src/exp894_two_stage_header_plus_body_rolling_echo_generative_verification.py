#!/usr/bin/env python3
"""
Exp894 ([Hole L3-1 Complete Resolution]): Minimal Two-Stage Process
(Independent Line-0 Header + Topic-Scoped Body Rolling Lev==1 Echo)
vs MS 408 on ALL 5 Discriminative Metrics Simultaneously
=============================================================================
Exp883 eliminated M1 (Memoryless Table), M2 (Pure Self-Citation), and M3
(Cardan Grille), while M4 (Latin) lacked MS 408's adjacent-line Lev==1 echo.
Exp886 & Exp892 then uncovered the exact missing structure:
  - Line 0 of each paragraph is a separate header register (zero/negative echo
    into Body Lines L1..L5+).
  - Body Lines (L1->L2..L5+) share a paragraph-specific vocabulary/topic
    distribution AND roll a mild (~15%) local 1-line Lev==1 echo (65% stem
    variation + 35% affix variation) that resets completely at paragraph breaks.

Here we build this minimal Two-Stage Process (M5_TwoStage_Header_BodyEcho)
and score it head-to-head against MS 408 Real on ALL 5 discriminative metrics:
  - G1: In-Para Adjacent-Line Lev==1 Excess (MS 408 ~ +2.5pp)
  - G2: Cross-Para Adjacent-Line Lev==1 Excess (MS 408 ~ 0.0pp)
  - G3: Line 0 -> Line 1..5+ Anchor Echo (MS 408 <= 0.0pp)
  - G4: Paragraph-Boundary Drop Ratio D2 (MS 408 ~ 0.243)
  - G5: Within-Folio Heaps Exponent D3 (MS 408 ~ 0.878)
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp881_pharma_sameblock_and_samefolio_label_to_prose_1to1_test import lev1
from exp883_4_competing_mechanisms_discriminative_elimination_audit import (
    eval_3_discriminative_metrics,
)
from exp886_adjacent_line_lev1_echo_inflection_vs_stem_mutation_anatomy import two_prop_z


def eval_extra_para_metrics(folios_paras, rng: np.random.Generator) -> dict:
    # Cross-para Lev==1 excess & Line 0 -> Body (L2+) anchor excess
    cr_tot = cr_obs = cr_ctrl = 0
    l0_tot = l0_obs = l0_ctrl = 0
    for paras in folios_paras:
        flat = [ln for p in paras for ln in p if ln]
        if len(flat) < 5:
            continue
        for pi, p in enumerate(paras):
            if pi > 0 and p and paras[pi - 1]:
                prev_s = set(paras[pi - 1][-1])
                rand_s = set(flat[int(rng.integers(0, len(flat)))])
                for w in p[0]:
                    cr_tot += 1
                    if any(pw != w and lev1(w, pw) for pw in prev_s):
                        cr_obs += 1
                    if any(rw != w and lev1(w, rw) for rw in rand_s):
                        cr_ctrl += 1
            if len(p) >= 3:
                l0_s = set(p[0])
                seen = set(p[0])
                for k in range(1, len(p)):
                    rand_s = set(flat[int(rng.integers(0, len(flat)))])
                    if k >= 2:
                        for w in p[k]:
                            if w in seen:
                                continue
                            l0_tot += 1
                            if any(pw != w and lev1(w, pw) for pw in l0_s):
                                l0_obs += 1
                            if any(rw != w and lev1(w, rw) for rw in rand_s):
                                l0_ctrl += 1
                    seen.update(p[k])
    cr_exc = 100.0 * cr_obs / max(cr_tot, 1) - 100.0 * cr_ctrl / max(cr_tot, 1)
    l0_exc = 100.0 * l0_obs / max(l0_tot, 1) - 100.0 * l0_ctrl / max(l0_tot, 1)
    return {
        "G2_cross_para_lev1_exc_pp": round(cr_exc, 2),
        "G2_cross_para_z": round(two_prop_z(cr_obs, max(cr_tot, 1), cr_ctrl, max(cr_tot, 1)), 2),
        "G3_line0_to_body_exc_pp": round(l0_exc, 2),
        "G3_line0_to_body_z": round(two_prop_z(l0_obs, max(l0_tot, 1), l0_ctrl, max(l0_tot, 1)), 2),
    }


def run_exp894() -> dict:
    print("=== Exp894 ([Hole L3-1 Resolution]): Two-Stage Header + Body Rolling Echo vs MS 408 (5 Metrics) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    by_fol = defaultdict(list)
    l0_vocab = Counter()
    body_vocab = Counter()

    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens]
        is_new = r.locus_type.startswith("@")
        by_fol[r.folio].append((is_new, ws))
        if is_new:
            l0_vocab.update(ws)
        else:
            body_vocab.update(ws)

    ms_struct, shape_spec = [], []
    for fol, seq in sorted(by_fol.items()):
        paras, cur = [], []
        for is_new, ws in seq:
            if is_new and cur:
                paras.append(cur)
                cur = []
            cur.append(ws)
        if cur:
            paras.append(cur)
        if sum(len(p) for p in paras) >= 6:
            ms_struct.append(paras)
            shape_spec.append([[len(ln) for ln in p] for p in paras])

    # Precompute pools for M5:
    # - Header pool from Line-0 empirical distribution
    # - Body pool partitioned into 12 paragraph-topic sub-pools (Dirichlet/Zipf) + mild 15% prev-line Lev==1 echo
    l0_words, l0_cnts = zip(*l0_vocab.items())
    l0_probs = np.array(l0_cnts, dtype=float) / sum(l0_cnts)

    b_words = [w for w, _ in body_vocab.most_common()]
    b_cnts = np.array([body_vocab[w] for w in b_words], dtype=float)
    b_base_p = b_cnts / b_cnts.sum()

    # Build 20 topic-boosted body distributions (each paragraph picks 1 topic -> creates realistic D2 drop!)
    rng = np.random.default_rng(894)
    n_topics = 20
    topic_probs = []
    for _ in range(n_topics):
        boost = rng.gamma(shape=0.18, scale=1.0, size=len(b_words))
        tp = b_base_p * (0.15 + boost)
        tp /= tp.sum()
        topic_probs.append(tp)

    # Precompute 1-char edit neighbors inside body vocab for fast realistic Lev==1 echo
    top_b = b_words[:1200]
    by_len = defaultdict(list)
    for w in top_b:
        by_len[len(w)].append(w)
    lev1_map = {}
    for w in top_b:
        cands = []
        for L in (len(w) - 1, len(w), len(w) + 1):
            for cw in by_len.get(L, []):
                if cw != w and lev1(w, cw):
                    cands.append(cw)
        if cands:
            lev1_map[w] = cands

    # Generate M5_TwoStage_Header_BodyEcho
    m5_struct = []
    p_echo = 0.09  # mild local 1-line Lev==1 echo ONLY in Body Lines (L1->L2..L5+)
    for paras in shape_spec:
        f_out = []
        for p in paras:
            p_out = []
            tp = topic_probs[int(rng.integers(0, n_topics))]
            for li, l_len in enumerate(p):
                if li == 0:
                    # Stage 1: Independent Line-0 Header Register
                    idxs = rng.choice(len(l0_words), size=l_len, p=l0_probs)
                    ln = [l0_words[i] for i in idxs]
                else:
                    # Stage 2: Paragraph-Topic Body Line + mild 1-line Lev==1 echo from prev BODY line (li >= 2)
                    ln = []
                    prev_body = p_out[li - 1] if li >= 2 else []
                    for _ in range(l_len):
                        if prev_body and rng.random() < p_echo:
                            src = prev_body[int(rng.integers(0, len(prev_body)))]
                            if src in lev1_map:
                                ln.append(lev1_map[src][int(rng.integers(0, len(lev1_map[src])))])
                                continue
                        ln.append(b_words[int(rng.choice(len(b_words), p=tp))])
                p_out.append(ln)
            f_out.append(p_out)
        m5_struct.append(f_out)

    # Evaluate MS 408 Real & M5 on all 5 metrics
    ms_3 = eval_3_discriminative_metrics(ms_struct, rng)
    ms_2 = eval_extra_para_metrics(ms_struct, rng)
    m5_3 = eval_3_discriminative_metrics(m5_struct, rng)
    m5_2 = eval_extra_para_metrics(m5_struct, rng)

    ms_all = {**ms_3, **ms_2}
    m5_all = {**m5_3, **m5_2}

    gates = {
        "G1_in_para_lev1_pos_1_to_5pp": bool(1.0 <= m5_all["D1_adj_lev1_excess_pp"] <= 5.0),
        "G2_cross_para_lev1_near_zero": bool(abs(m5_all["G2_cross_para_lev1_exc_pp"]) <= 2.5),
        "G3_line0_to_body_nonpos": bool(m5_all["G3_line0_to_body_exc_pp"] <= 0.5),
        "G4_para_drop_ratio_015_to_040": bool(0.15 <= m5_all["D2_cross_over_in_ratio"] <= 0.40),
        "G5_heaps_beta_080_to_094": bool(0.80 <= m5_all["D3_heaps_beta"] <= 0.94),
    }
    n_pass = sum(gates.values())

    print(f"  [MS408_Real] D1={ms_all['D1_adj_lev1_excess_pp']:+.2f}pp | G2_CrP={ms_all['G2_cross_para_lev1_exc_pp']:+.2f}pp | G3_L0={ms_all['G3_line0_to_body_exc_pp']:+.2f}pp | D2_Para={ms_all['D2_cross_over_in_ratio']:.3f} | D3_Heaps={ms_all['D3_heaps_beta']:.4f}")
    print(f"  [M5_TwoStg ] D1={m5_all['D1_adj_lev1_excess_pp']:+.2f}pp | G2_CrP={m5_all['G2_cross_para_lev1_exc_pp']:+.2f}pp | G3_L0={m5_all['G3_line0_to_body_exc_pp']:+.2f}pp | D2_Para={m5_all['D2_cross_over_in_ratio']:.3f} | D3_Heaps={m5_all['D3_heaps_beta']:.4f} | Gates={n_pass}/5")

    out = {
        "experiment": "Exp894_TwoStage_Header_Plus_Body_Rolling_Echo_Generative_Verification",
        "ms408_real": ms_all,
        "m5_two_stage": m5_all,
        "m5_gates": gates,
        "m5_gates_passed": n_pass,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp894_two_stage_header_plus_body_rolling_echo_generative_verification.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp894()
