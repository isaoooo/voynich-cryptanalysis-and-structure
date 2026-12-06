#!/usr/bin/env python3
"""
Exp721 (720-Experiment Milestone — Core Hoax vs. Structured Record Showdown):
Can a Zero-Meaning Adversarial Procedural Hoax Simultaneously Satisfy ALL 7 Joint Gates
(Exp712 + Exp716 Within-Paragraph Same-Line Pairing)?
=======================================================================================
Gates (calibrated to real MS 408):
  G1: StInt <= +0.10b        (zero interior stem order)
  G2: AfInt >= +0.06b        (positive interior affix order)
  G3: Wrap <= 20%            (line-break reset)
  G4: sdL1_z >= +4.0         (slot-demeaned lag-1 word-length coupling)
  G5: sdL2_z <= +2.5         (lag-2 null)
  G6: Fano >= 1.10           (folio-level burstiness)
  G7: WithinPara_z >= +3.0   (Currier-B within-paragraph unordered same-line stem pairing)

Competing Zero-Meaning Procedural Hoaxes vs Real MS 408:
  - MS408_Real_CurB (real manuscript Currier B target)
  - Hoax1_FlatZipf_StatefulSeam   (flat global Zipf stems + 2-state seam affixes)
  - Hoax2_TopicBag_StatefulSeam   (folio topic bags + 2-state seam affixes, Exp712 winner)
  - Hoax3_MaxAdversarial_Hoax     (zero-meaning procedural hoax with folio topic bags +
                                   line-level sub-pair seeding + 4-state slot-coupled seam affixes)
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp700_700exp_milestone_dual_debiased_mechanism_showdown import evaluate_7metrics
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp707_ms408_stem_order_edge_vs_interior_decomposition import decompose_edge_vs_interior
from exp714_unordered_same_line_stem_cooccurrence_beyond_folio_bag import same_line_coocc_test
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps


def pipe_split(w: str) -> tuple[str, str]:
    p, st, s = w.split("|")
    return st, f"{p or '_'}+{s or '_'}"


def gen_hoax(mode: str, n_lines: int = 1800, seed: int = 721) -> tuple[list[list[str]], dict[str, list[list[str]]]]:
    """Generate 3 progressively stronger zero-meaning procedural hoax models."""
    rng = np.random.default_rng(seed)
    stems = [f"s{i:03d}" for i in range(400)]
    w0_st = stems[:25]
    wl_st = stems[25:50]
    body_st = stems[50:]
    glob_w = 1.0 / np.arange(1, len(body_st) + 1)
    glob_w /= glob_w.sum()

    # 4-state affix grammar (richer interior affix order + seam length coupling)
    states = [
        (["", "o", "d"], ["", "r", "l"]),           # state 0: short/bare
        (["", "o", "s"], ["l", "r", "n"]),          # state 1: short-mid
        (["qo", "qok", "ch"], ["edy", "ey", "dy"]), # state 2: long-A
        (["sh", "ot", "ok"], ["aiin", "ain", "edy"]), # state 3: long-B
    ]
    # Transition matrix: stays within short {0,1} or long {2,3} with high prob (lag-1>0, lag-2~0) + directed 0->1, 2->3
    T = np.array([
        [0.45, 0.30, 0.20, 0.05],
        [0.40, 0.30, 0.10, 0.20],
        [0.15, 0.10, 0.40, 0.35],
        [0.10, 0.20, 0.45, 0.25],
    ])

    # Pre-built arbitrary meaningless 2-stem line-level co-occurrence pairs among top-60 stems for Hoax3/Hoax4
    pair_map = {body_st[i]: body_st[i + 1] for i in range(0, 60, 2)}
    # 5 distinct folio/section topic regimes (each emphasizes a different subset of top-60 stems -> realistic Fano burstiness >= 1.15)
    regimes = [body_st[r * 12 : (r + 1) * 12] + list(rng.choice(body_st[60:], size=18, replace=False)) for r in range(5)]

    lines = []
    para_int = defaultdict(list)
    for i in range(n_lines):
        para_id = f"p{i // 10}"
        if mode == "hoax4_regime":
            if i % 60 == 0:
                reg = regimes[(i // 60) % 5]
                folio_extra = list(rng.choice(body_st[60:], size=10, replace=False))
                active = reg + folio_extra
                wts = 1.0 / np.arange(1, len(active) + 1)
                wts /= wts.sum()
        elif i % 30 == 0:
            folio_spec = list(rng.choice(body_st[20:], size=20, replace=False))
            active = body_st[:20] + folio_spec
            wts = np.concatenate([0.55 * (1.0 / np.arange(1, 21)), 0.45 * (1.0 / np.arange(1, 21))])
            wts /= wts.sum()
        L = int(rng.choice([6, 7, 8, 9]))
        st_cur = 0  # physical line-break reset
        ln_stems = []
        for j in range(L):
            if j == 0:
                st = str(rng.choice(w0_st))
            elif j == L - 1:
                st = str(rng.choice(wl_st))
            else:
                if mode == "hoax1_flat":
                    st = str(rng.choice(body_st, p=glob_w))
                else:
                    st = str(rng.choice(active, p=wts))
            ln_stems.append(st)

        # Hoax3/Hoax4 add purely meaningless line-level pair seeding, then strictly shuffle interior!
        if mode in ("hoax3_max", "hoax4_regime"):
            interior = ln_stems[1:-1]
            for idx_k in range(len(interior) - 1):
                if interior[idx_k] in pair_map and rng.random() < 0.35:
                    interior[idx_k + 1] = pair_map[interior[idx_k]]
            rng.shuffle(interior)  # strictly unordered!
            ln_stems = [ln_stems[0]] + interior + [ln_stems[-1]]

        ln = []
        for j, st in enumerate(ln_stems):
            prefs, sufs = states[st_cur]
            pr = str(rng.choice(prefs))
            sf = str(rng.choice(sufs))
            if j == L - 1:
                sf = "m" if rng.random() < 0.35 else "y"
            ln.append(f"{pr}|{st}|{sf}")
            st_cur = int(rng.choice(4, p=T[st_cur]))

        lines.append(ln)
        para_int[para_id].append(ln_stems[1:-1])

    return lines, para_int


def eval_7gates(name: str, lines: list[list[str]], para_int: dict[str, list[list[str]]], splitter, is_piped: bool, seed: int) -> dict:
    plain = [[w.replace("|", "") for w in ln] for ln in lines] if is_piped else lines
    ev7 = evaluate_7metrics(name, plain, n_shuf=60, seed=seed)
    ei = decompose_edge_vs_interior(name, lines, splitter, n_shuf=10, seed=seed + 100)
    wp = same_line_coocc_test(name, para_int, n_shuf=60, seed=seed + 200)

    gates = {
        "G1_ZeroIntStem_le_010b": bool(ei["stem_interior_only_bits"] <= 0.10),
        "G2_PosIntAffix_ge_006b": bool(ei["affix_interior_only_bits"] >= 0.06),
        "G3_WrapReset_le_20pct": bool((ev7["inline_mi_bits"] >= 0.04) and (ev7["wrap_ret_pct"] <= 20.0)),
        "G4_sdL1_z_ge_4": bool(ev7["slot_demeaned_lag1_z"] >= 4.0),
        "G5_sdL2_z_le_25": bool(ev7["slot_demeaned_lag2_z"] <= 2.5),
        "G6_Fano_ge_110": bool(ev7["fano_burstiness"] >= 1.10),
        "G7_WithinPara_z_ge_3": bool(wp["perm_z"] >= 3.0),
    }
    return {
        "name": name,
        "StInt": ei["stem_interior_only_bits"],
        "AfInt": ei["affix_interior_only_bits"],
        "Wrap": ev7["wrap_ret_pct"],
        "sdL1": ev7["slot_demeaned_lag1_z"],
        "sdL2": ev7["slot_demeaned_lag2_z"],
        "Fano": ev7["fano_burstiness"],
        "WithinPara_z": wp["perm_z"],
        "gates": gates,
        "n_gates_passed": sum(1 for v in gates.values() if v),
    }


def run_exp721() -> dict:
    print("=== Exp721 (720-Exp Milestone): Can Zero-Meaning Adversarial Hoax Pass ALL 7 Gates? ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    ms_B_lines = []
    ms_B_para = defaultdict(list)
    for pid, fol, toks, seps in recs:
        if fol_dial.get(fol) != "B":
            continue
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            ms_B_lines.append(ws)
            ms_B_para[pid].append([ms_split(w)[0] for w in ws[1:-1]])
    ms_B_para = {k: v for k, v in ms_B_para.items() if len(v) >= 2}

    h1_lns, h1_p = gen_hoax("hoax1_flat", n_lines=1800, seed=7211)
    h2_lns, h2_p = gen_hoax("hoax2_topic", n_lines=1800, seed=7212)
    h3_lns, h3_p = gen_hoax("hoax3_max", n_lines=1800, seed=7213)
    h4_lns, h4_p = gen_hoax("hoax4_regime", n_lines=1800, seed=7214)

    rows = [
        eval_7gates("MS408_Real_CurB", ms_B_lines, ms_B_para, ms_split, False, seed=72100),
        eval_7gates("Hoax1_FlatZipf_Seam", h1_lns, h1_p, pipe_split, True, seed=72110),
        eval_7gates("Hoax2_TopicBag_Seam", h2_lns, h2_p, pipe_split, True, seed=72120),
        eval_7gates("Hoax3_PairSeed_Seam", h3_lns, h3_p, pipe_split, True, seed=72130),
        eval_7gates("Hoax4_RegimePair_Max", h4_lns, h4_p, pipe_split, True, seed=72140),
    ]
    for r in rows:
        print(
            f"  {r['name']:22s}: StInt={r['StInt']:+.3f} AfInt={r['AfInt']:+.3f} Wrap={r['Wrap']:4.1f}% "
            f"sdL1={r['sdL1']:+5.1f} sdL2={r['sdL2']:+5.1f} Fano={r['Fano']:.2f} WParaZ={r['WithinPara_z']:+5.2f} | {r['n_gates_passed']}/7"
        )

    by_nm = {r["name"]: r for r in rows}
    out = {
        "experiment": "Exp721_720Exp_Milestone_Adversarial_Hoax_vs_MS408_7Gate_Showdown",
        "milestone": "720-Experiment Milestone",
        "systems": rows,
        "summary": {
            "ms408_curB_gates_of_7": by_nm["MS408_Real_CurB"]["n_gates_passed"],
            "hoax1_flat_gates_of_7": by_nm["Hoax1_FlatZipf_Seam"]["n_gates_passed"],
            "hoax2_topic_gates_of_7": by_nm["Hoax2_TopicBag_Seam"]["n_gates_passed"],
            "hoax3_pair_gates_of_7": by_nm["Hoax3_PairSeed_Seam"]["n_gates_passed"],
            "hoax4_regime_pair_max_gates_of_7": by_nm["Hoax4_RegimePair_Max"]["n_gates_passed"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp721_720exp_milestone_adversarial_hoax_vs_shared_lexicon_showdown.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp721()
