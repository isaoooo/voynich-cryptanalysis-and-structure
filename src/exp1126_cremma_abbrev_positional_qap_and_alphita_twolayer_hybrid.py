#!/usr/bin/env python3
"""
Exp1126 (v15.241.0, Phase 4 External 15th-Century Primary Sources):
Part 1: Direct Positional & Intra-Word Bigram Transition QAP/Hungarian Alignment
        Between Real 15c Unexpanded Abbreviation Inventory (CREMMA-Medieval-LAT Atomic 1-Glyph),
        MS 408 (Paleo 1-Glyph), and Expanded Medieval Latin (UD_Latin_Medieval)
        with Strict Odd->Even Split Cross-Validation & 1,000x Random Permutation Null.
Part 2: Real 15c Medical Glossary (Alphita) & Unexpanded Diplomatic Latin (CREMMA)
        Closed-Frame vs Open-Botanical/Content Vocabulary in Exp1123's Two-Layer Boundary Architecture
        (7FP + FP8 + Two-Tier + Minimal DFA) vs Expanded UD Latin & Literary Hybrids.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1095_seven_fingerprint_hard_scorecard_and_15c_human_encoders import evaluate_7_fingerprints
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import _basic_fp8_metrics, parse_conllu
from exp1113_real_corpus_closed_frame_open_noun_hybrid_fp8 import (
    _lev1_or_0,
    _mutual_info_survival,
    apply_scribal_d1_variant,
)
from exp1114_fp8_meaningful_hybrid_vs_zero_plaintext_productive_generator import _compute_hapax_anatomy
from exp1118_twotier_core_hapax_8of8_calibrated_wfsa_vs_high_hapax_hybrids import _twotier_metrics
from exp1119_ms408_core_minimal_dfa_dawg_mdl_vs_natural_languages import match_length_histogram
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import (
    COMPLETE_11_Q20,
    analyze_minimal_dfa_topology,
)
from exp1124_cremma_medieval_latin_diplomatic_vs_ms408_dfa_and_fp8 import (
    load_cremma_diplomatic,
    load_q20_eva_tokens,
)
from exp1125_alphita_glossary_and_nottingham_abc_raw_dfa_and_fp8 import (
    load_alphita_corpus,
)

CORP_DIR = ROOT / "local_data/corpora_full"
ZL_PATH = ROOT / "data/ZL3b-n.txt"
OUT_JSON = ROOT / "results/exp1126_cremma_abbrev_positional_qap_and_alphita_twolayer_hybrid.json"


def compute_pos_and_bigram(tokens: list[str], top_chars: list[str]) -> tuple[np.ndarray, np.ndarray]:
    k = len(top_chars)
    idx = {c: i for i, c in enumerate(top_chars)}
    pos = np.zeros((k, 3), dtype=float)
    bg = np.zeros((k, k), dtype=float)
    for w in tokens:
        L = len(w)
        if L == 0:
            continue
        for pos_i, ch in enumerate(w):
            if ch in idx:
                ci = idx[ch]
                if pos_i == 0:
                    pos[ci, 0] += 1.0
                elif pos_i == L - 1:
                    pos[ci, 2] += 1.0
                else:
                    pos[ci, 1] += 1.0
        for a, b in zip(w, w[1:]):
            if a in idx and b in idx:
                bg[idx[a], idx[b]] += 1.0
    row_sum = pos.sum(axis=1, keepdims=True)
    pos_norm = np.divide(pos, np.maximum(row_sum, 1.0))
    bg_norm = bg / max(bg.sum(), 1.0)
    return pos_norm, bg_norm


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel()
    bf = b.ravel()
    if af.std() < 1e-12 or bf.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def align_and_eval_odd_even(
    toks_a: list[str],
    toks_b: list[str],
    k: int = 18,
    n_perm: int = 1000,
    seed: int = 1126,
) -> dict:
    a_odd = [w for i, w in enumerate(toks_a) if i % 2 == 1]
    a_even = [w for i, w in enumerate(toks_a) if i % 2 == 0]
    b_odd = [w for i, w in enumerate(toks_b) if i % 2 == 1]
    b_even = [w for i, w in enumerate(toks_b) if i % 2 == 0]

    top_a = [c for c, _ in Counter("".join(a_odd)).most_common(k)]
    top_b = [c for c, _ in Counter("".join(b_odd)).most_common(k)]

    pos_a_odd, bg_a_odd = compute_pos_and_bigram(a_odd, top_a)
    pos_b_odd, bg_b_odd = compute_pos_and_bigram(b_odd, top_b)
    pos_a_ev, bg_a_ev = compute_pos_and_bigram(a_even, top_a)
    pos_b_ev, bg_b_ev = compute_pos_and_bigram(b_even, top_b)

    cost = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            cost[i, j] = np.abs(pos_a_odd[i] - pos_b_odd[j]).sum()
    _, col_ind = linear_sum_assignment(cost)
    perm_pos = list(col_ind)

    def odd_score(p: list[int]) -> float:
        r_p = pearson_r(pos_a_odd, pos_b_odd[p])
        r_b = pearson_r(bg_a_odd, bg_b_odd[np.ix_(p, p)])
        return 0.5 * r_p + 0.5 * r_b

    perm_qap = list(perm_pos)
    best_sc = odd_score(perm_qap)
    improved = True
    iters = 0
    while improved and iters < 30:
        improved = False
        iters += 1
        for i in range(k):
            for j in range(i + 1, k):
                perm_qap[i], perm_qap[j] = perm_qap[j], perm_qap[i]
                sc = odd_score(perm_qap)
                if sc > best_sc + 1e-6:
                    best_sc = sc
                    improved = True
                else:
                    perm_qap[i], perm_qap[j] = perm_qap[j], perm_qap[i]

    ev_pos_r = pearson_r(pos_a_ev, pos_b_ev[perm_qap])
    ev_bg_r = pearson_r(bg_a_ev, bg_b_ev[np.ix_(perm_qap, perm_qap)])
    ev_pos_hung_r = pearson_r(pos_a_ev, pos_b_ev[perm_pos])
    ev_bg_hung_r = pearson_r(bg_a_ev, bg_b_ev[np.ix_(perm_pos, perm_pos)])

    rng = random.Random(seed)
    null_pos = []
    null_bg = []
    base = list(range(k))
    for _ in range(n_perm):
        rp = list(base)
        rng.shuffle(rp)
        null_pos.append(pearson_r(pos_a_ev, pos_b_ev[rp]))
        null_bg.append(pearson_r(bg_a_ev, bg_b_ev[np.ix_(rp, rp)]))
    np_arr = np.array(null_pos)
    nb_arr = np.array(null_bg)
    z_pos = float((ev_pos_r - np_arr.mean()) / max(np_arr.std(), 1e-9))
    z_bg = float((ev_bg_r - nb_arr.mean()) / max(nb_arr.std(), 1e-9))
    p_pos = float((np.sum(np_arr >= ev_pos_r) + 1) / (n_perm + 1))
    p_bg = float((np.sum(nb_arr >= ev_bg_r) + 1) / (n_perm + 1))

    return {
        "k_symbols": k,
        "odd_train_pos_r": round(pearson_r(pos_a_odd, pos_b_odd[perm_qap]), 4),
        "odd_train_bg_r": round(pearson_r(bg_a_odd, bg_b_odd[np.ix_(perm_qap, perm_qap)]), 4),
        "even_blind_hungarian_pos_r": round(ev_pos_hung_r, 4),
        "even_blind_hungarian_bg_r": round(ev_bg_hung_r, 4),
        "even_blind_qap_pos_r": round(ev_pos_r, 4),
        "even_blind_qap_bg_r": round(ev_bg_r, 4),
        "even_null_pos_mean_std": [round(float(np_arr.mean()), 4), round(float(np_arr.std()), 4)],
        "even_null_bg_mean_std": [round(float(nb_arr.mean()), 4), round(float(nb_arr.std()), 4)],
        "even_blind_z_pos": round(z_pos, 2),
        "even_blind_p_pos": round(p_pos, 4),
        "even_blind_z_bg": round(z_bg, 2),
        "even_blind_p_bg": round(p_bg, 4),
    }


def run_exp1126() -> dict:
    cremma = load_cremma_diplomatic()
    alph = load_alphita_corpus()
    if not cremma.get("available") or not alph.get("available"):
        return {
            "experiment": "Exp1126",
            "title": "CREMMA 15c Abbreviation Positional/Bigram QAP & Alphita Two-Layer Boundary Hybrid",
            "status": "SKIPPED_LOCAL_DATA_ABSENT",
            "historical_plaintext_words_claimed": 0,
        }

    q20_eva = load_q20_eva_tokens()
    q20_paleo = [to_paleo_1glyph(w) for w in q20_eva]
    ud_latin_p = parse_conllu(CORP_DIR / "latin_medieval.conllu", max_keep=60000)
    ud_latin = [w.lower() for w in ud_latin_p["forms"] if w.isalpha()]

    # Part 1: Direct Odd->Even Blind QAP/Hungarian Alignment (K=18)
    part1_qap = {
        "MS408_Paleo1G_vs_CREMMA_Atomic1G": align_and_eval_odd_even(q20_paleo, cremma["tokens_atomic"], k=18, n_perm=1000, seed=11261),
        "MS408_Paleo1G_vs_UD_Latin_Expanded": align_and_eval_odd_even(q20_paleo, ud_latin, k=18, n_perm=1000, seed=11262),
        "PosCtrl_CREMMA_Atomic1G_vs_UD_Latin_Expanded": align_and_eval_odd_even(cremma["tokens_atomic"], ud_latin, k=18, n_perm=1000, seed=11263),
        "SelfCtrl_MS408_Paleo1G_Odd_vs_Even": align_and_eval_odd_even(q20_paleo, q20_paleo, k=18, n_perm=1000, seed=11264),
    }

    # Part 2: Exact Exp1123 Two-Layer Boundary Hybrid setup on Real 15c Alphita & CREMMA vs UD Latin
    import re
    lines, _, _ = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    left18_v = ["<NULL>"] + sorted([p for p in r1_set if p])
    right18_v = ["<NULL>"] + sorted([s for s in r3_set if s])

    def v_decomp(w: str):
        pr, st, su = strip_with_rings(w, r1_s, r3_s)
        return (pr or "<NULL>"), (st if st else w), (su or "<NULL>")

    def strip_core(w: str) -> str:
        return v_decomp(w)[1]

    cnt_all = Counter(strip_core(w) for w in all_p_ws)
    v_stem50 = [s for s, _ in cnt_all.most_common(50)]

    complete_11 = ["f103", "f104", "f105", "f106", "f107", "f108", "f111", "f112", "f113", "f114", "f115"]
    bifolium_pairs = [(1, 10), (2, 9), (3, 8), (4, 7), (5, 6)]
    leaf_map = {f: i for i, f in enumerate(complete_11)}
    q20_ll = [[] for _ in complete_11]
    q20_sd = [[] for _ in complete_11]
    cur_l, cur_f, cur_li, cur_s = [], None, None, None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws or not (r.section == "S" and r.quire == "T" and r.folio[:-1] in leaf_map):
            continue
        bf = r.folio[:-1]
        if r.is_para_start_line or r.folio != cur_f:
            if cur_l:
                q20_ll[cur_li].append(cur_l)
                q20_sd[cur_li].append(cur_s)
            cur_l = [ws]
            cur_f = r.folio
            cur_li = leaf_map[bf]
            cur_s = r.folio[-1]
        else:
            cur_l.append(ws)
    if cur_l:
        q20_ll[cur_li].append(cur_l)
        q20_sd[cur_li].append(cur_s)

    q20_lp = [[[w for ln in p for w in ln] for p in lp] for lp in q20_ll]
    q20_all_words = [w for lp in q20_lp for p in lp for w in p]
    q20_n = len(q20_all_words)
    q20_cnt = Counter(q20_all_words)

    core_words = sorted([w for w, c in q20_cnt.items() if c >= 5])
    core_set = set(core_words)
    eva_hist = Counter(len(w) for w in core_words)

    p0_pool = []
    w0_pool = []
    wlast_pool = []
    for ll_leaf in q20_ll:
        for p_lines in ll_leaf:
            for li, ln in enumerate(p_lines):
                for wi, w in enumerate(ln):
                    if li == 0 and wi == 0:
                        p0_pool.append(w)
                    elif wi == 0:
                        w0_pool.append(w)
                    elif wi == len(ln) - 1:
                        wlast_pool.append(w)

    core_trigrams = set()
    for w in core_words:
        p = f"^{w}$"
        for i in range(len(p) - 2):
            core_trigrams.add(p[i:i + 3])

    cand_bank = list(dict.fromkeys(core_words))
    cand_set = set(cand_bank)
    for l in left18_v:
        for s in v_stem50:
            for r in right18_v:
                w = ("" if l == "<NULL>" else l) + s + ("" if r == "<NULL>" else r)
                if 2 <= len(w) <= 10 and w not in cand_set:
                    pw = f"^{w}$"
                    trigs = [pw[i:i + 3] for i in range(len(pw) - 2)]
                    if trigs and sum(1 for t in trigs if t in core_trigrams) / len(trigs) >= 0.70:
                        cand_bank.append(w)
                        cand_set.add(w)

    def eval_hybrid_model(name: str, lp_out, ll_out, extra: dict, seed: int) -> dict:
        sc = evaluate_7_fingerprints(lp_out, ll_out, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(seed))
        flat = [w for lp in lp_out for p in lp for w in p]
        fp8 = _basic_fp8_metrics(flat)
        tt = _twotier_metrics(flat)
        all_8 = bool(sc["score_out_of_7"] == 7 and fp8["passes_fp8_double_paradox"])
        sampled, exact_ok = match_length_histogram(Counter(flat), eva_hist)
        dfa_q = analyze_minimal_dfa_topology(sampled)["min_dfa_states"]
        return {
            "score_out_of_7": sc["score_out_of_7"],
            "flags": sc["flags"],
            "fp8": fp8,
            "twotier": tt,
            "all_8_fp_pass": all_8,
            "all_8_and_twotier_pass": bool(all_8 and tt["passes_twotier"]),
            "min_dfa_states_eva_hist": dfa_q,
            "min_dfa_exact_hist": exact_ok,
            "open_vocab_recovery": extra,
        }

    def run_twolayer_15c_hybrid(raw_tokens: list[str], top_closed_n: int, seed: int):
        rng = np.random.default_rng(seed)
        toks = raw_tokens[:q20_n]
        cnt = Counter(toks)
        closed_set = {w for w, _ in cnt.most_common(top_closed_n)}
        # Bijective mapping for OPEN types into cand_bank (mid-line) and bound_bank (boundary slots)
        open_types = [w for w, _ in cnt.most_common() if w not in closed_set]
        open_map = {}
        for idx_o, ow in enumerate(open_types):
            open_map[ow] = cand_bank[idx_o % len(cand_bank)]
        closed_types = [w for w, _ in cnt.most_common(top_closed_n)]
        closed_map = {cw: core_words[i % len(core_words)] for i, cw in enumerate(closed_types)}

        lp_out = []
        ll_out = []
        plain_open = []
        cipher_open = []
        pos = 0
        for ll_leaf in q20_ll:
            l_p = []
            l_l = []
            for p_lines in ll_leaf:
                p_flat = []
                p_l = []
                for li, ln in enumerate(p_lines):
                    new_ln = []
                    for wi in range(len(ln)):
                        pw = toks[pos % len(toks)]
                        pos += 1
                        is_open = pw not in closed_set
                        is_bound = (li == 0 and wi == 0) or (wi == 0) or (wi == len(ln) - 1)
                        if is_open:
                            cw = open_map[pw]
                            if is_bound and wi == len(ln) - 1 and not cw.endswith("m") and rng.random() < 0.28:
                                cw = cw + "m"
                            elif is_bound and li == 0 and wi == 0 and rng.random() < 0.55:
                                cw = p0_pool[int(rng.integers(len(p0_pool)))]
                            elif rng.random() < 0.12:
                                cw = apply_scribal_d1_variant(cw, rng)
                            plain_open.append(pw)
                            cipher_open.append(cw)
                        else:
                            if li == 0 and wi == 0:
                                cw = p0_pool[int(rng.integers(len(p0_pool)))]
                            elif wi == len(ln) - 1 and rng.random() < 0.25:
                                cw = wlast_pool[int(rng.integers(len(wlast_pool)))]
                            else:
                                cw = closed_map[pw]
                        new_ln.append(cw)
                    p_l.append(new_ln)
                    p_flat.extend(new_ln)
                l_l.append(p_l)
                l_p.append(p_flat)
            ll_out.append(l_l)
            lp_out.append(l_p)

        # Open-vocab recovery & MI survival
        c_to_p = defaultdict(Counter)
        for p_w, c_w in zip(plain_open, cipher_open):
            c_to_p[c_w][p_w] += 1
        exact_hits = sum(1 for p_w, c_w in zip(plain_open, cipher_open) if c_to_p[c_w].most_common(1)[0][0] == p_w)
        exact_rec = 100.0 * exact_hits / max(len(plain_open), 1)
        mi_surv = _mutual_info_survival(plain_open, cipher_open)
        mean_coll = float(np.mean([len(v) for v in c_to_p.values()])) if c_to_p else 1.0
        extra = {
            "n_open_tokens": len(plain_open),
            "n_open_types": len(set(plain_open)),
            "exact_recall_pct": round(exact_rec, 2),
            "mean_collision": round(mean_coll, 2),
            "mi_retention_pct": round(mi_surv["mi_survival_pct"] if isinstance(mi_surv, dict) else float(mi_surv), 2),
        }
        return lp_out, ll_out, extra

    part2_hybrids = {}
    part2_hybrids["MS408_StarsQ20_Real"] = eval_hybrid_model("MS408_StarsQ20_Real", q20_lp, q20_ll, {}, seed=112600)
    for name, raw_toks, sd in [
        ("Hybrid_Alphita15c_TwoLayer_Bound", alph["clean_tokens"], 112601),
        ("Hybrid_CREMMA15c_TwoLayer_Bound", cremma["tokens_atomic"], 112602),
        ("Hybrid_UD_Latin_TwoLayer_Bound", ud_latin, 112603),
    ]:
        lp_h, ll_h, ex_h = run_twolayer_15c_hybrid(raw_toks, top_closed_n=80, seed=sd)
        part2_hybrids[name] = eval_hybrid_model(name, lp_h, ll_h, ex_h, seed=sd + 100)

    mc = part1_qap["MS408_Paleo1G_vs_CREMMA_Atomic1G"]
    mu = part1_qap["MS408_Paleo1G_vs_UD_Latin_Expanded"]
    pc = part1_qap["PosCtrl_CREMMA_Atomic1G_vs_UD_Latin_Expanded"]

    out = {
        "experiment": "Exp1126",
        "title": "Direct 15c Unexpanded Abbreviation (CREMMA) Positional/Bigram QAP & Alphita/CREMMA Two-Layer Boundary Hybrid Showdown",
        "part1_positional_bigram_qap_odd_even": part1_qap,
        "part2_real_15c_twolayer_boundary_hybrids": part2_hybrids,
        "summary": {
            "ms408_vs_cremma_blind_pos_r": mc["even_blind_qap_pos_r"],
            "ms408_vs_cremma_blind_bg_r": mc["even_blind_qap_bg_r"],
            "ms408_vs_cremma_blind_bg_z": mc["even_blind_z_bg"],
            "ms408_vs_ud_latin_blind_bg_r": mu["even_blind_qap_bg_r"],
            "ms408_vs_ud_latin_blind_bg_z": mu["even_blind_z_bg"],
            "posctrl_cremma_vs_ud_latin_blind_bg_r": pc["even_blind_qap_bg_r"],
            "posctrl_cremma_vs_ud_latin_blind_bg_z": pc["even_blind_z_bg"],
            "alphita_hybrid_7fp": part2_hybrids["Hybrid_Alphita15c_TwoLayer_Bound"]["score_out_of_7"],
            "alphita_hybrid_fp8": part2_hybrids["Hybrid_Alphita15c_TwoLayer_Bound"]["fp8"]["passes_fp8_double_paradox"],
            "alphita_hybrid_8_and_tt": part2_hybrids["Hybrid_Alphita15c_TwoLayer_Bound"]["all_8_and_twotier_pass"],
            "cremma_hybrid_7fp": part2_hybrids["Hybrid_CREMMA15c_TwoLayer_Bound"]["score_out_of_7"],
            "cremma_hybrid_fp8": part2_hybrids["Hybrid_CREMMA15c_TwoLayer_Bound"]["fp8"]["passes_fp8_double_paradox"],
            "cremma_hybrid_8_and_tt": part2_hybrids["Hybrid_CREMMA15c_TwoLayer_Bound"]["all_8_and_twotier_pass"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1126()
    print("=== Exp1126 Part 1: Odd->Even Blind Positional & Bigram QAP (K=18, 1000x Perm) ===")
    for k, v in res["part1_positional_bigram_qap_odd_even"].items():
        print(
            f"  {k:44s} | BlindPos r={v['even_blind_qap_pos_r']:+.4f} (z={v['even_blind_z_pos']:+5.2f}, p={v['even_blind_p_pos']:.4f}) "
            f"| BlindBG r={v['even_blind_qap_bg_r']:+.4f} (z={v['even_blind_z_bg']:+5.2f}, p={v['even_blind_p_bg']:.4f})"
        )
    print("\n=== Exp1126 Part 2: Real 15c Two-Layer Boundary Hybrids (8/8 + Two-Tier + MinDFA) ===")
    for k, v in res["part2_real_15c_twolayer_boundary_hybrids"].items():
        f8 = v["fp8"]
        tt = v["twotier"]
        rec = v.get("open_vocab_recovery", {})
        rec_s = f"OpenRec={rec.get('exact_recall_pct', 0):.1f}% Coll={rec.get('mean_collision', 0):.2f} MI={rec.get('mi_retention_pct', 0):.1f}%" if rec else "REF"
        print(
            f"  {k:36s} | 7FP={v['score_out_of_7']}/7 [{v['flags']}] | h2={f8['h2_char_bits']:.2f} "
            f"(C={tt['core_h2']:.2f}/H={tt['hapax_h2']:.2f},TT={tt['passes_twotier']}) B={f8['heaps_beta']:.3f} Hpx={f8['hapax_type_pct']:.1f}% "
            f"FP8={f8['passes_fp8_double_paradox']} 8+TT={v['all_8_and_twotier_pass']} | DFA|Q|={v['min_dfa_states_eva_hist']} | {rec_s}"
        )
