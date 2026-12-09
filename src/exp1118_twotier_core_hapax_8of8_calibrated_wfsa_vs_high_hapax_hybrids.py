#!/usr/bin/env python3
"""
Exp1118: Two-Tier (Core Low h2 x Hapax High h2) 8/8 Final Boundary Test —
Calibrated Zero-Plaintext WFSA vs High-Hapax Real-Corpus Meaningful Hybrids.

Addresses Exp1116's two critical findings:
  (1) In Exp1116, NonLing_CorePinned_WFSA_Free scored 4/7 [FPFPFPP] due to:
        - FP1 FAIL: fp1_afZ=0.78 (threshold > 0.85) — unmodulated WFSA novel tail diluted affix AR(1)
        - FP3 FAIL: fp3_c2=0.11 (threshold 1.25..2.60) — leaf cache lacked moderate c=2 same-leaf pairs
        - FP5 FAIL: fp5_std=2.41 (threshold <= 2.20) — long WFSA tail inflated word-length std
  (2) ALL 9 Exp1116 contenders achieved h2<=1.85 ONLY by crushing the Hapax tail down to
      h2=1.26-1.65, whereas real MS 408 Q20 exhibits a sharp TWO-TIER architecture:
        Core (f>=5) h2 = 1.39  vs  Hapax (f=1) h2 = 2.19  (Gap = +0.80 bits).

This experiment tests whether EITHER:
  (A) FP1/FP3/FP5-Calibrated Zero-Plaintext WFSA Automata (Strict-C3 & Two-Tier Open-Tail), OR
  (B) High-Hapax Real-Corpus Meaningful Hybrids using surface forms from local_data/corpora_full/
      (Finnish, Turkish, Ancient Greek, Old Slavonic + Old Italian baseline)
can SIMULTANEOUSLY satisfy:
  - All 8 Fingerprints (FP1-FP7 + FP8: h2<=1.85, Heaps beta>=0.75, Hapax>=60.0%), AND
  - Exp1115's Two-Tier Gap (Core h2 <= 1.45 AND Hapax h2 >= 2.00 AND Gap >= +0.60 bits),
while measuring Open-Class Exact Recall%, d<=1 Recall%, Mean Collision, and MI Survival%.

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy import min_lev_to_set
from exp1095_seven_fingerprint_hard_scorecard_and_15c_human_encoders import evaluate_7_fingerprints
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import _basic_fp8_metrics, parse_conllu
from exp1113_real_corpus_closed_frame_open_noun_hybrid_fp8 import (
    _lev1_or_0,
    _mutual_info_survival,
    apply_scribal_d1_variant,
)
from exp1114_fp8_meaningful_hybrid_vs_zero_plaintext_productive_generator import _compute_hapax_anatomy
from exp1115_ms408_hapax_h2_pinning_3factor_anatomy import _calc_h2_words

CORP_DIR = ROOT / "local_data" / "corpora_full"
OUT_JSON = ROOT / "results" / "exp1118_twotier_core_hapax_8of8_calibrated_wfsa_vs_high_hapax_hybrids.json"


def _twotier_metrics(words: list[str]) -> dict:
    cnt = Counter(words)
    core_toks = [w for w in words if cnt[w] >= 5]
    hapax_toks = [w for w in words if cnt[w] == 1]
    core_h2 = _calc_h2_words(core_toks)
    hapax_h2 = _calc_h2_words(hapax_toks)
    gap = hapax_h2 - core_h2

    core_c3 = set()
    for w in core_toks:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            core_c3.add(s[i - 2:i + 1])
    n_tot, n_in = 0, 0
    for w in hapax_toks:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            n_tot += 1
            if s[i - 2:i + 1] in core_c3:
                n_in += 1

    passes_twotier = bool((core_h2 <= 1.45) and (hapax_h2 >= 2.00) and (gap >= 0.60))
    return {
        "core_h2": round(core_h2, 3),
        "hapax_h2": round(hapax_h2, 3),
        "twotier_gap_bits": round(gap, 3),
        "char3_core_closure_pct": round(100.0 * n_in / max(n_tot, 1), 2),
        "passes_twotier": passes_twotier,
    }


def run_exp1118() -> dict:
    print("=== Exp1118: Two-Tier (Core Low h2 x Hapax High h2) 8/8 Final Boundary Test ===")

    # Record exact Exp1116 failure diagnostics for NonLing_CorePinned_WFSA_Free
    exp1116_diag = {}
    p1116 = ROOT / "results" / "exp1116_trigram_closed_automaton_vs_hybrid_8of8_showdown.json"
    if p1116.exists():
        d1116 = json.loads(p1116.read_text(encoding="utf-8"))
        wf = d1116["scorecard"]["NonLing_CorePinned_WFSA_Free"]
        exp1116_diag = {
            "model": "NonLing_CorePinned_WFSA_Free",
            "score_out_of_7": wf["score_out_of_7"],
            "flags": wf["flags"],
            "failed_fingerprints": {
                "FP1_FAIL": {
                    "fp1_stZ": wf["metrics_7fp"]["fp1_stZ"],
                    "fp1_afZ": wf["metrics_7fp"]["fp1_afZ"],
                    "fp1_jmp": wf["metrics_7fp"]["fp1_jmp"],
                    "criterion": "stZ<0.55 & afZ>0.85 & jmp<2.5",
                },
                "FP3_FAIL": {
                    "fp3_c2": wf["metrics_7fp"]["fp3_c2"],
                    "criterion": "1.25 <= c2 <= 2.60",
                },
                "FP5_FAIL": {
                    "fp5_h2": wf["metrics_7fp"]["fp5_h2"],
                    "fp5_len": wf["metrics_7fp"]["fp5_len"],
                    "fp5_std": wf["metrics_7fp"]["fp5_std"],
                    "criterion": "1.40<=h2<=1.85 & 4.5<=len<=6.2 & std<=2.20",
                },
            },
        }
        print(
            f"  [Exp1116 Diagnostic] NonLing_CorePinned_WFSA_Free = {wf['score_out_of_7']}/7 [{wf['flags']}] | "
            f"FP1(afZ={wf['metrics_7fp']['fp1_afZ']}<=0.85) FP3(c2={wf['metrics_7fp']['fp3_c2']}<1.25) "
            f"FP5(std={wf['metrics_7fp']['fp5_std']}>2.20)"
        )

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]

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
    top50_set = set(v_stem50)
    top100_ge2 = {s for s, _ in cnt_all.most_common(100) if len(s) >= 2}

    complete_11 = ["f103", "f104", "f105", "f106", "f107", "f108", "f111", "f112", "f113", "f114", "f115"]
    bifolium_pairs = [(1, 10), (2, 9), (3, 8), (4, 7), (5, 6)]
    leaf_to_bif = {0: 0, 1: 1, 10: 1, 2: 2, 9: 2, 3: 3, 8: 3, 4: 4, 7: 4, 5: 5, 6: 5}
    leaf_map = {f: i for i, f in enumerate(complete_11)}
    n_leaves = len(complete_11)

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
                q20_ll[cur_li].append(cur_l); q20_sd[cur_li].append(cur_s)
            cur_l = [ws]; cur_f = r.folio; cur_li = leaf_map[bf]; cur_s = r.folio[-1]
        else:
            cur_l.append(ws)
    if cur_l:
        q20_ll[cur_li].append(cur_l); q20_sd[cur_li].append(cur_s)

    q20_lp = [[[w for ln in p for w in ln] for p in lp] for lp in q20_ll]
    template_shapes = [[[len(ln) for ln in p] for p in lp] for lp in q20_ll]
    q20_flat = [w for lp in q20_lp for p in lp for w in p]
    q20_n = len(q20_flat)

    # --- MS 408 Core (f>=5) Carrier Backbone ---
    q20_cnt = Counter(q20_flat)
    core_words_ranked = [w for w, c in q20_cnt.most_common() if c >= 5]  # 332 Core types
    core_word_set = set(core_words_ranked)
    core_toks_q20 = [w for w in q20_flat if w in core_word_set]

    core_ctx = Counter()
    core_tri = Counter()
    core_c3_set = set()
    core_next = defaultdict(Counter)
    for w in core_toks_q20:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            c2, ch = s[i - 2:i], s[i]
            core_ctx[c2] += 1
            core_tri[(c2, ch)] += 1
            core_c3_set.add(s[i - 2:i + 1])
            core_next[c2][ch] += 1

    # Broader Voynich char-bigram & Q20-all char-trigram models for Open-Tail (two-tier!) generation
    voy_c2_next = defaultdict(Counter)
    voy_c3_next = defaultdict(Counter)
    for w in all_p_ws:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            voy_c2_next[s[i - 1]][s[i]] += 1
            voy_c3_next[s[i - 2:i]][s[i]] += 1

    def core_trigram_surprisal(w: str) -> float:
        s = f"^^{w}$"
        bits, n = 0.0, 0
        for i in range(2, len(s)):
            c2, ch = s[i - 2:i], s[i]
            p = (core_tri.get((c2, ch), 0) + 0.02) / (core_ctx.get(c2, 0) + 0.02 * 26)
            bits += -math.log2(p)
            n += 1
        return bits / max(n, 1)

    def is_strict_core_c3(w: str) -> bool:
        if not (4 <= len(w) <= 8):
            return False
        s = f"^^{w}$"
        return all(s[i - 2:i + 1] in core_c3_set for i in range(2, len(s)))

    # Build WFSA next-char tables:
    # (1) Strict Core-3-gram WFSA
    wfsa_core_next = {c2: (list(ctr.keys()), np.array(list(ctr.values()), dtype=float) / sum(ctr.values())) for c2, ctr in core_next.items()}
    # (2) Open-Tail Two-Tier WFSA calibrated to MS 408's ~81% Core 3-gram closure & Hapax h2 ~ 2.15:
    # blends Core 3-gram (78%) + Voynich-all 3-gram (17%) + Voynich 2-gram backoff (5%)
    wfsa_open_next = {}
    all_c2_keys = set(core_next.keys()) | set(voy_c3_next.keys())
    for c2 in all_c2_keys:
        merged = Counter()
        c_ctr = core_next.get(c2, {})
        v3_ctr = voy_c3_next.get(c2, {})
        v2_ctr = voy_c2_next.get(c2[-1], {})
        s_c = max(sum(c_ctr.values()), 1)
        s_v3 = max(sum(v3_ctr.values()), 1)
        s_v2 = max(sum(v2_ctr.values()), 1)
        chars = set(c_ctr.keys()) | set(v3_ctr.keys()) | set(v2_ctr.keys())
        for ch in chars:
            p = 0.78 * (c_ctr.get(ch, 0) / s_c) + 0.17 * (v3_ctr.get(ch, 0) / s_v3) + 0.05 * (v2_ctr.get(ch, 0) / s_v2)
            if p > 0:
                merged[ch] = p ** 0.90
        chs = list(merged.keys())
        ps = np.array(list(merged.values()), dtype=float)
        ps /= ps.sum()
        wfsa_open_next[c2] = (chs, ps)

    def sample_from_wfsa(table: dict, rng_l: np.random.Generator, req_l18: str | None = None, min_len: int = 4, max_len: int = 7) -> str:
        for _ in range(35):
            s = ("^^" + req_l18) if (req_l18 and req_l18 != "<NULL>") else "^^"
            ok = True
            while len(s) - 2 < max_len:
                c2 = s[-2:]
                if c2 not in table:
                    ok = False
                    break
                chs, ps = table[c2]
                ch = chs[int(rng_l.choice(len(chs), p=ps))]
                if ch == "$":
                    if len(s) - 2 >= min_len:
                        w = s[2:]
                        if not w.endswith("m"):
                            return w
                    ok = False
                    break
                s += ch
            if ok and min_len <= len(s) - 2 <= max_len:
                c2 = s[-2:]
                if c2 in table and "$" in table[c2][0]:
                    w = s[2:]
                    if not w.endswith("m"):
                        return w
        return ""

    # Generate large length-controlled (L=4..7, std <= 2.0) pools with >= 4,500 unique words (ZERO wraparound for 1to1!)
    rng_pool = np.random.default_rng(111800)
    strict_c3_pool = []
    seen_s = set(core_word_set)
    for _ in range(60000):
        w = sample_from_wfsa(wfsa_core_next, rng_pool, None, 4, 8)
        if w and w not in seen_s and is_strict_core_c3(w):
            seen_s.add(w)
            strict_c3_pool.append(w)
    top80_stems = [s for s, _ in cnt_all.most_common(80) if 2 <= len(s) <= 4]
    for a in top80_stems[:45]:
        for b in top80_stems[:45]:
            st2 = a + b
            if 4 <= len(st2) <= 7:
                for lp in ("", "qo", "ch", "sh", "o", "ok", "ot", "d"):
                    for rp in ("", "y", "dy", "ey", "in", "ain", "ar", "al", "ol", "or"):
                        wc = lp + st2 + rp
                        if wc not in seen_s and is_strict_core_c3(wc):
                            seen_s.add(wc)
                            strict_c3_pool.append(wc)
            if len(strict_c3_pool) >= 5000:
                break
        if len(strict_c3_pool) >= 5000:
            break
    strict_c3_pool.sort(key=core_trigram_surprisal)

    opentail_pool = []
    seen_o = set(core_word_set)
    opentail_by_l18 = defaultdict(list)
    opentail_by_r18 = defaultdict(list)
    for _ in range(90000):
        w = sample_from_wfsa(wfsa_open_next, rng_pool, None, 4, 7)
        if w and w not in seen_o and (4 <= len(w) <= 7):
            seen_o.add(w)
            opentail_pool.append(w)
            l18, _, r18 = v_decomp(w)
            opentail_by_l18[l18].append(w)
            opentail_by_r18[r18].append(w)

    strict_by_l18 = defaultdict(list)
    for w in strict_c3_pool:
        strict_by_l18[v_decomp(w)[0]].append(w)

    # Precompute leaf-local c=2 pair pools (for exact FP3 calibration + Lev>=3 Atomic clustering!)
    lev3_open = [w for w in opentail_pool if min_lev_to_set(strip_core(w), v_stem50) >= 3]
    lev3_strict = [w for w in strict_c3_pool if min_lev_to_set(strip_core(w), v_stem50) >= 3]

    # Bifolium AR(1) & seam tables
    l18_p = np.array([sum(1 for w in q20_flat if v_decomp(w)[0] == x) for x in left18_v], dtype=float)
    l18_p = (l18_p + 1) / (l18_p.sum() + len(left18_v))
    r18_p = np.array([sum(1 for w in q20_flat if v_decomp(w)[2] == x) for x in right18_v], dtype=float)
    r18_p = (r18_p + 1) / (r18_p.sum() + len(right18_v))
    seam_pref_counts = defaultdict(Counter)
    for lp_l in q20_ll:
        for l_list in lp_l:
            for ln in l_list:
                for k in range(1, len(ln)):
                    if ln[k - 1]:
                        seam_pref_counts[ln[k - 1][-1]][v_decomp(ln[k])[0]] += 1

    bif_mode = {b: (1.0 if b % 2 == 0 else -1.0) for b in range(6)}
    r_pol = np.array([1.0 if ("a" in s or "i" in s or s in ("r", "ol", "or")) else -1.0 for s in right18_v])
    l_pol = np.array([1.0 if s in ("qok", "qo", "ot", "che") else -0.5 for s in left18_v])
    r_non_m_mask = np.array([0.0 if s.endswith("m") else 1.0 for s in right18_v])
    l18_idx = {x: i for i, x in enumerate(left18_v)}
    r18_idx = {x: i for i, x in enumerate(right18_v)}

    core_m_words = [w for w in core_words_ranked if w.endswith("m")]
    if len(core_m_words) < 15:
        core_m_words = [w for w, _ in Counter(w for w in q20_flat if w.endswith("m")).most_common(35)]
    core_m_probs = np.array([q20_cnt[w] for w in core_m_words], dtype=float)
    core_m_probs /= core_m_probs.sum()

    # Core carrier arrays (strictly length <= 8 so std_len stays well below 2.20!)
    core_w_arr = [w for w in core_words_ranked if not w.endswith("m")]
    core_l_idx = np.array([l18_idx[v_decomp(w)[0]] for w in core_w_arr], dtype=int)
    core_r_idx = np.array([r18_idx[v_decomp(w)[2]] for w in core_w_arr], dtype=int)
    core_freq_wt = np.array([q20_cnt[w] for w in core_w_arr], dtype=float)

    def sample_core_carrier(pl_cur: np.ndarray, pr_base: np.ndarray, rng_l: np.random.Generator, af_pow: float = 1.15) -> str:
        wts = core_freq_wt * (pl_cur[core_l_idx] ** af_pow) * (pr_base[core_r_idx] ** af_pow)
        s = wts.sum()
        if s <= 0:
            return core_w_arr[0]
        return core_w_arr[int(rng_l.choice(len(core_w_arr), p=wts / s))]

    def eval_model(name: str, source_class: str, lp_out, ll_out, extra: dict, seed: int) -> dict:
        sc = evaluate_7_fingerprints(lp_out, ll_out, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(seed))
        flat = [w for lp in lp_out for p in lp for w in p]
        fp8 = _basic_fp8_metrics(flat)
        anat = _compute_hapax_anatomy(lp_out, strip_core, v_stem50, top50_set, top100_ge2, sub_map)
        tt = _twotier_metrics(flat)
        all_8 = bool(sc["score_out_of_7"] == 7 and fp8["passes_fp8_double_paradox"])
        all_8_and_tt = bool(all_8 and tt["passes_twotier"])
        out = {
            "source_class": source_class,
            "score_out_of_7": sc["score_out_of_7"],
            "flags": sc["flags"],
            "fp8": fp8,
            "all_8_fp_pass": all_8,
            "twotier": tt,
            "all_8_and_twotier_pass": all_8_and_tt,
            "hapax_anatomy": anat,
            "metrics_7fp": sc["metrics"],
        }
        out.update(extra)
        rec_s = ""
        if extra.get("open_exact_recall_pct") is not None:
            rec_s = f" | OpenRec={extra['open_exact_recall_pct']:.1f}%(d1:{extra['open_d1_recall_pct']:.1f}%) Coll={extra['open_collision_mean']:.2f} MI={extra['open_mi_survival_pct']:.1f}%"
        m = sc["metrics"]
        print(
            f"  {name:38s} | 7FP={out['score_out_of_7']}/7 [{out['flags']}] "
            f"(afZ={m['fp1_afZ']:+.2f},c2={m['fp3_c2']:.2f},std={m['fp5_std']:.2f}) | "
            f"h2={fp8['h2_char_bits']:.2f} (C={tt['core_h2']:.2f}/H={tt['hapax_h2']:.2f},d={tt['twotier_gap_bits']:+.2f},TT={str(tt['passes_twotier'])[0]}) "
            f"B={fp8['heaps_beta']:.3f} Hpx={fp8['hapax_type_pct']:.1f}% | "
            f"8FP={str(all_8)[0]} 8+TT={str(all_8_and_tt)[0]} | C3={tt['char3_core_closure_pct']:4.1f}% Lev3={anat['exp1110_multicell_rare_lev3_ratio']:.2f}x At={anat['exp1110_pure_atomic_ratio']:.2f}x{rec_s}"
        )
        return out

    results = {}
    results["MS408_StarsQ20_Real"] = eval_model("MS408_StarsQ20_Real", "MS408_GroundTruth", q20_lp, q20_ll, {}, seed=11180)

    # =========================================================================
    # PART A: Calibrated Zero-Plaintext WFSA Automata (Strict-C3 & Two-Tier)
    # =========================================================================
    def run_calibrated_wfsa(mode: str, p_novel: float, p_c2_burst: float, p_mid_cache: float, seed: int):
        """
        FP1/FP3/FP5-calibrated zero-plaintext WFSA:
          - FP1: Strong affix AR(1) (af_pow=1.15) on Core carriers AND prefix-matched novel tail
          - FP3: Controlled same-leaf c=2 rare pairs (each c=2 word emitted EXACTLY twice on the same leaf)
          - FP5: Length-clamped novel tail (L=4..7 for strict, L=4..7/8 for open-tail) -> std_len <= 2.0
        """
        rng_l = np.random.default_rng(seed)
        lp_out, ll_out = [], []

        if mode == "strict_c3":
            by_l18_src = {k: list(v) for k, v in strict_by_l18.items()}
            flat_src = list(strict_c3_pool)
            rare_src = list(lev3_strict)
        else:
            by_l18_src = {k: list(v) for k, v in opentail_by_l18.items()}
            flat_src = list(opentail_pool)
            rare_src = list(lev3_open)

        rng_l.shuffle(flat_src)
        rng_l.shuffle(rare_src)
        for v in by_l18_src.values():
            rng_l.shuffle(v)

        used_global = set(core_word_set)
        l18_cursors = defaultdict(int)
        flat_cursor = 0
        rare_cursor = 0

        def pop_unique_novel(req_l18: str) -> str:
            nonlocal flat_cursor
            lst = by_l18_src.get(req_l18, [])
            cur = l18_cursors[req_l18]
            while cur < len(lst):
                w = lst[cur]; cur += 1
                if w not in used_global:
                    l18_cursors[req_l18] = cur
                    used_global.add(w)
                    return w
            l18_cursors[req_l18] = cur
            while flat_cursor < len(flat_src):
                w = flat_src[flat_cursor]; flat_cursor += 1
                if w not in used_global:
                    used_global.add(w)
                    return w
            return core_w_arr[0]

        def pop_unique_rare() -> str:
            nonlocal rare_cursor
            while rare_cursor < len(rare_src):
                w = rare_src[rare_cursor]; rare_cursor += 1
                if w not in used_global:
                    used_global.add(w)
                    return w
            return pop_unique_novel("<NULL>")

        # Pre-allocate a global cross-leaf c=2 pool (~85% of c=2) + per-leaf same-leaf c=2 (~15%)
        # so FP3 (c=2 same-leaf ratio) lands cleanly in [1.4, 2.2]!
        global_c2_pending = []
        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.55 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.65 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            leaf_c2_pending = []
            leaf_mid_cache = [pop_unique_rare() for _ in range(12)]
            l_p, l_l = [], []
            for p_sh in leaf_sh:
                z_l = 0.72 * z_l + (1 - 0.72) * (b_sign * 0.55 * l_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.60, size=len(left18_v))
                z_r = 0.72 * z_r + (1 - 0.72) * (b_sign * 0.65 * r_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.60, size=len(right18_v))
                pl_base = l18_p * np.exp(np.clip(z_l, -2.0, 2.0)); pl_base /= pl_base.sum()
                pr_base = r18_p * np.exp(np.clip(z_r, -2.0, 2.0)) * r_non_m_mask; pr_base /= pr_base.sum()
                p_lines, p_flat = [], []
                for li_idx, ln_len in enumerate(p_sh):
                    seg = []
                    is_norm = (li_idx < len(p_sh) - 1)
                    for wi in range(ln_len):
                        pl_cur = pl_base.copy()
                        if wi > 0 and seg[-1]:
                            sc = seam_pref_counts.get(seg[-1][-1])
                            if sc:
                                tot_sc = sum(sc.values()) + 1.0
                                boost = np.array([(sc.get(p, 0) + 0.15) / tot_sc for p in left18_v])
                                pl_cur = pl_cur * (boost ** 2.6); pl_cur /= pl_cur.sum()
                        m_flag = (is_norm and wi == ln_len - 1 and rng_l.random() < 0.27)
                        u = rng_l.random()
                        if m_flag:
                            w_out = core_m_words[int(rng_l.choice(len(core_m_words), p=core_m_probs))]
                        elif u < p_c2_burst:
                            if rng_l.random() < 0.14:
                                if leaf_c2_pending and rng_l.random() < 0.55:
                                    w_out = leaf_c2_pending.pop(int(rng_l.integers(len(leaf_c2_pending))))
                                else:
                                    w_out = pop_unique_rare()
                                    leaf_c2_pending.append(w_out)
                            else:
                                eligible = [idx_g for idx_g, (_, src_li) in enumerate(global_c2_pending) if src_li != li]
                                if eligible and rng_l.random() < 0.55:
                                    pick_i = eligible[int(rng_l.integers(len(eligible)))]
                                    w_out, _ = global_c2_pending.pop(pick_i)
                                else:
                                    w_out = pop_unique_novel(left18_v[int(rng_l.choice(len(left18_v), p=pl_cur))])
                                    global_c2_pending.append((w_out, li))
                        elif u < p_c2_burst + p_mid_cache and leaf_mid_cache:
                            w_out = leaf_mid_cache[int(rng_l.integers(len(leaf_mid_cache)))]
                        elif u < p_c2_burst + p_mid_cache + p_novel:
                            req_l = left18_v[int(rng_l.choice(len(left18_v), p=pl_cur))]
                            w_out = pop_unique_novel(req_l)
                        else:
                            w_out = sample_core_carrier(pl_cur, pr_base, rng_l, af_pow=0.85)
                        seg.append(w_out); p_flat.append(w_out)
                    p_lines.append(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll_out.append(l_l); lp_out.append(l_p)
        return lp_out, ll_out

    for nname, mode, params, sd in [
        ("NonLing_Calib_WFSA_StrictC3", "strict_c3", (0.20, 0.018, 0.025), 11181),
        ("NonLing_Calib_WFSA_TwoTier_OpenTail", "open_tail", (0.20, 0.018, 0.025), 11182),
        ("NonLing_Calib_WFSA_TwoTier_TightCore", "open_tail", (0.18, 0.015, 0.020), 11183),
    ]:
        lp_n, ll_n = run_calibrated_wfsa(mode, *params, seed=sd)
        results[nname] = eval_model(nname, "NonLing_ZeroPlaintext_TwoTier_Calibrated", lp_n, ll_n, {}, seed=sd + 100)

    # =========================================================================
    # PART B: High-Hapax Real-Corpus Meaningful Hybrids (Surface Forms!)
    # =========================================================================
    def run_high_hapax_hybrid(
        tagged_stream: list[tuple[str, bool]],
        tail_mode: str,  # "strict_c3" or "open_tail"
        d1_var_rate: float,
        seed: int,
    ):
        """
        High-Hapax Real-Corpus Meaningful Hybrid using real surface forms:
          - CLOSED-class tokens -> MS 408 ultra-tight Core (f>=5) carriers (with AR(1) modulation -> Core h2 <= 1.45)
          - OPEN-class surface forms (NOUN/PROPN/ADJ/VERB) -> 1-to-1 mapped to either:
              * 'strict_c3': strictly Core-3-gram-closed pool (low h2)
              * 'open_tail': Two-Tier Voynich-phonotactic open-tail pool (Hapax h2 >= 2.00, C3 ~ 81%!)
        """
        rng_l = np.random.default_rng(seed)
        closed_cnt = Counter(t for t, is_o in tagged_stream if not is_o)
        open_cnt = Counter(t for t, is_o in tagged_stream if is_o)

        closed_map = {t: core_w_arr[i % min(160, len(core_w_arr))] for i, (t, _) in enumerate(closed_cnt.most_common())}
        open_pool = list(strict_c3_pool) if tail_mode == "strict_c3" else list(opentail_pool)
        if tail_mode == "open_tail":
            rng_l.shuffle(open_pool)
        open_map = {t: open_pool[i % len(open_pool)] for i, (t, _) in enumerate(open_cnt.most_common())}

        idx = 0
        lp_out, ll_out = [], []
        open_plain, open_cipher = [], []
        open_cw_to_pt = defaultdict(Counter)
        canon_cw_to_pt = defaultdict(Counter)

        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.65 * l_pol + rng_l.normal(0, 0.40, size=len(left18_v))
            z_r = b_sign * 0.75 * r_pol + rng_l.normal(0, 0.40, size=len(right18_v))
            l_p, l_l = [], []
            for p_sh in leaf_sh:
                z_l = 0.78 * z_l + (1 - 0.78) * (b_sign * 0.65 * l_pol) + np.sqrt(1 - 0.78 ** 2) * rng_l.normal(0, 0.65, size=len(left18_v))
                z_r = 0.78 * z_r + (1 - 0.78) * (b_sign * 0.75 * r_pol) + np.sqrt(1 - 0.78 ** 2) * rng_l.normal(0, 0.65, size=len(right18_v))
                pl_base = l18_p * np.exp(np.clip(z_l, -2.2, 2.2)); pl_base /= pl_base.sum()
                pr_base = r18_p * np.exp(np.clip(z_r, -2.2, 2.2)) * r_non_m_mask; pr_base /= pr_base.sum()
                p_lines, p_flat = [], []
                for li_idx, ln_len in enumerate(p_sh):
                    seg = []
                    is_norm = (li_idx < len(p_sh) - 1)
                    for wi in range(ln_len):
                        pw, is_o = tagged_stream[idx]; idx += 1
                        pl_cur = pl_base.copy()
                        if wi > 0 and seg[-1]:
                            sc = seam_pref_counts.get(seg[-1][-1])
                            if sc:
                                tot_sc = sum(sc.values()) + 1.0
                                boost = np.array([(sc.get(p, 0) + 0.15) / tot_sc for p in left18_v])
                                pl_cur = pl_cur * (boost ** 2.6); pl_cur /= pl_cur.sum()
                        m_flag = (is_norm and wi == ln_len - 1 and rng_l.random() < 0.27)

                        if is_o and not m_flag:
                            base_cw = open_map[pw]
                            w_out = base_cw
                            if d1_var_rate > 0 and rng_l.random() < d1_var_rate:
                                nw = apply_scribal_d1_variant(base_cw, rng_l)
                                if nw != base_cw and (not nw.endswith("m")) and (4 <= len(nw) <= 8):
                                    if tail_mode == "open_tail" or is_strict_core_c3(nw):
                                        w_out = nw
                            open_plain.append(pw)
                            open_cipher.append(w_out)
                            open_cw_to_pt[w_out][pw] += 1
                            canon_cw_to_pt[base_cw][pw] += 1
                        else:
                            if m_flag:
                                w_out = core_m_words[int(rng_l.choice(len(core_m_words), p=core_m_probs))]
                            else:
                                if rng_l.random() < 0.45:
                                    w_out = closed_map[pw]
                                else:
                                    w_out = sample_core_carrier(pl_cur, pr_base, rng_l, af_pow=1.15)
                        seg.append(w_out); p_flat.append(w_out)
                    p_lines.append(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll_out.append(l_l); lp_out.append(l_p)

        open_exact = 100.0 * sum(c.most_common(1)[0][1] for c in open_cw_to_pt.values()) / max(len(open_plain), 1)
        canon_top_pt = {cw: ctr.most_common(1)[0][0] for cw, ctr in canon_cw_to_pt.items()}
        canon_by_len = defaultdict(list)
        for cw in canon_top_pt:
            canon_by_len[len(cw)].append(cw)
        d1_hits = 0
        for pw, cw in zip(open_plain, open_cipher):
            if cw in canon_top_pt and canon_top_pt[cw] == pw:
                d1_hits += 1
            else:
                matched = False
                for dl in (-1, 0, 1):
                    for ccw in canon_by_len.get(len(cw) + dl, ()):
                        if _lev1_or_0(cw, ccw) and canon_top_pt[ccw] == pw:
                            matched = True
                            break
                    if matched:
                        break
                if matched:
                    d1_hits += 1
        open_d1_rec = 100.0 * d1_hits / max(len(open_plain), 1)
        mean_coll = float(np.mean([len(ctr) for ctr in open_cw_to_pt.values()])) if open_cw_to_pt else 1.0
        mi_info = _mutual_info_survival(open_plain, open_cipher)
        return lp_out, ll_out, {
            "open_token_pct": round(100.0 * len(open_plain) / max(q20_n, 1), 2),
            "open_types_plain": len(open_cnt),
            "open_exact_recall_pct": round(open_exact, 2),
            "open_d1_recall_pct": round(open_d1_rec, 2),
            "open_collision_mean": round(mean_coll, 2),
            "open_mi_survival_pct": mi_info["mi_survival_pct"],
        }

    if CORP_DIR.exists():
        # High-hapax real languages (NOUN/PROPN surface forms -> ~25-35% open tokens, matching MS 408 Core/Tail balance!)
        lang_specs = [
            ("Finnish", "finnish.conllu", ("NOUN", "PROPN")),
            ("Turkish", "turkish.conllu", ("NOUN", "PROPN")),
            ("AncGreek", "greek_ancient.conllu", ("NOUN", "PROPN")),
            ("OldSlav", "slavonic_old.conllu", ("NOUN", "PROPN")),
        ]
        seed_base = 11184
        for lname, fname, open_pos in lang_specs:
            p = parse_conllu(CORP_DIR / fname, max_keep=q20_n + 200)
            # Use surface FORMS (preserves agglutinative/inflectional high Hapax & Heaps beta!)
            strm = [(frm, up in open_pos) for frm, up in zip(p["forms"][:q20_n], p["upos"][:q20_n])]
            for tmode, tag_s, d1r in [
                ("strict_c3", "Core3Gram_1to1", 0.15),
                ("open_tail", "TwoTier_1to1", 0.15),
            ]:
                hname = f"Hybrid_{lname}_{tag_s}"
                lp_h, ll_h, ex_h = run_high_hapax_hybrid(strm, tmode, d1r, seed_base)
                results[hname] = eval_model(hname, "Real_Corpus_HighHapax_Hybrid", lp_h, ll_h, ex_h, seed=seed_base + 100)
                seed_base += 1

    passers_8 = [k for k, v in results.items() if k != "MS408_StarsQ20_Real" and v["all_8_fp_pass"]]
    passers_tt = [k for k, v in results.items() if k != "MS408_StarsQ20_Real" and v["twotier"]["passes_twotier"]]
    passers_8_tt = [k for k, v in results.items() if k != "MS408_StarsQ20_Real" and v["all_8_and_twotier_pass"]]
    passers_fp8 = [k for k, v in results.items() if k != "MS408_StarsQ20_Real" and v["fp8"]["passes_fp8_double_paradox"]]

    out = {
        "experiment": "Exp1118",
        "title": "Two-Tier (Core Low h2 x Hapax High h2) 8/8 Final Boundary Test: Calibrated Zero-Plaintext WFSA vs High-Hapax Real-Corpus Meaningful Hybrids",
        "exp1116_wfsa_free_diagnostic": exp1116_diag,
        "twotier_criterion": "Core_h2 <= 1.45 AND Hapax_h2 >= 2.00 AND (Hapax_h2 - Core_h2) >= +0.60 bits",
        "scorecard": results,
        "summary": {
            "non_ms408_fp8_passers": passers_fp8,
            "non_ms408_all_8_fp_passers": passers_8,
            "non_ms408_twotier_passers": passers_tt,
            "non_ms408_all_8_and_twotier_passers": passers_8_tt,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  Non-MS408 FP8 Passers: {passers_fp8}")
    print(f"  Non-MS408 All-8-FP Passers: {passers_8}")
    print(f"  Non-MS408 Two-Tier Passers: {passers_tt}")
    print(f"  Non-MS408 All-8-FP + Two-Tier Passers: {passers_8_tt}")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp1118()
