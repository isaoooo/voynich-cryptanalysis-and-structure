#!/usr/bin/env python3
"""
Exp1116: Core-3-Gram-Closed & Core-Pinned Showdown — Can Zero-Plaintext Productive
Automata OR Real-Corpus Meaningful Hybrids Break 8/8 (7 Hard Fingerprints + FP8)?

Directly implements Exp1115's discovery:
  MS 408 Q20 pins h2=1.76 NOT by having a super-low-h2 hapax tail (MS408 Hapax h2=2.19,
  Core 3-gram closure=81.0%), but by combining:
    (1) an ultra-tight Core (f>=5) carrier backbone (Core h2=1.39, 332 types covering ~68%
        of tokens, End-slot h2=1.11, Start-slot h2=2.34) with
    (2) a Core-3-gram-closed & position-constrained productive / open-class tail.

Head-to-Head Contenders on Exact Stars Q20 11-Leaf / 277-Paragraph / 10,291-Token Template:
  (A) Zero-Plaintext Productive Automata (source_class="NonLing_ZeroPlaintext_TrigramClosed"):
      1. NonLing_CorePinned_3GramAutomaton_Free:
         Exact Core (f>=5) carrier backbone + pure Core-3-gram-closed WFSA automaton tail
         (with bifolium AR(1), seam reset, normal-line Wlast -m, and leaf-local rare cache).
      2. NonLing_CorePinned_3Gram_Comp_d1_LeafCache:
         Core (f>=5) carrier backbone + Core-3-gram-closed 5-dial/2-stem compounds/d=1 variants
         + leaf-local rare cache (matching MS 408's 81-100% Core 3-gram closure & End-slot h2).
      3. NonLing_CorePinned_Strict100C3_LeafCache:
         100% Core-3-gram-closed productive + compound + d=1 tail + leaf-local rare cache.

  (B) Real-Corpus Meaningful Hybrids with Core-Pinning & 3-Gram Closure
      (source_class="Real_Corpus_Hybrid_TrigramClosed") across 3 Real Corpora
      (UD_italian_old, UD_german, ZH_bencao_gangmu):
      - Regime 1 (Exact_1to1_Core3Gram): CLOSED tokens mapped to MS 408's ultra-tight Core
        (f>=5) carriers (preserving Zipf rank -> Core h2 ~ 1.40) + OPEN (NOUN/PROPN) types
        mapped 1-to-1 to lowest-h2 Core-3-gram-closed Voynich words (+ scribal d=1 variant).
      - Regime 2 (Compressed_h2Le185): Same Core-pinned architecture, sweeping/compressing
        open-noun codebook capacity K_open so h2 <= 1.85 is strictly enforced, measuring exact
        Open_Exact_Recall%, Open_d1_Recall%, Mean_Collision, and Open_MI_Survival%.

Unified Evaluation Table:
  - 7 Hard Fingerprints (FP1-FP7) + FP8 (h2 <= 1.85, Heaps beta >= 0.75, Hapax >= 60.0%)
  - all_8_fp_pass
  - Exp1114 Hapax Internal Anatomy (d1_to_core%, 2-stem_compound%, multi-cell Rare_Lev3+, Pure_Atomic_Rare)
  - Exp1115 Core h2, Hapax h2, Core 3-gram closure%
  - For hybrids: Open_Exact_Recall%, Open_d1_Recall%, Mean_Collision, Open_MI_Survival%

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
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import (
    _basic_fp8_metrics,
    parse_conllu,
    parse_zh_text,
)
from exp1113_real_corpus_closed_frame_open_noun_hybrid_fp8 import (
    _lev1_or_0,
    _mutual_info_survival,
    apply_scribal_d1_variant,
)
from exp1114_fp8_meaningful_hybrid_vs_zero_plaintext_productive_generator import _compute_hapax_anatomy
from exp1115_ms408_hapax_h2_pinning_3factor_anatomy import _calc_h2_words

CORP_DIR = ROOT / "local_data" / "corpora_full"
OUT_JSON = ROOT / "results" / "exp1116_trigram_closed_automaton_vs_hybrid_8of8_showdown.json"


def _core_closure_and_band_h2(words: list[str]) -> dict:
    cnt = Counter(words)
    core_toks = [w for w in words if cnt[w] >= 5]
    hapax_toks = [w for w in words if cnt[w] == 1]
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
    return {
        "core_h2": round(_calc_h2_words(core_toks), 3),
        "hapax_h2": round(_calc_h2_words(hapax_toks), 3),
        "char3_core_closure_pct": round(100.0 * n_in / max(n_tot, 1), 2),
    }


def run_exp1116() -> dict:
    print("=== Exp1116: Core-3-Gram-Closed Automaton vs Real-Corpus Hybrid 8/8 Showdown ===")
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

    # --- Build MS 408 Q20 Core (f>=5) Carrier Backbone & Core Char-3-Gram WFSA ---
    q20_cnt = Counter(q20_flat)
    core_words_ranked = [w for w, c in q20_cnt.most_common() if c >= 5]  # 332 Core types!
    core_word_set = set(core_words_ranked)
    core_toks_q20 = [w for w in q20_flat if w in core_word_set]

    # Core char-3-gram transition table (exact probabilities from Core f>=5 tokens!)
    core_ctx = Counter()
    core_tri = Counter()
    core_c3_set = set()
    core_next = defaultdict(Counter)
    for w in core_toks_q20:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            c2 = s[i - 2:i]
            ch = s[i]
            core_ctx[c2] += 1
            core_tri[(c2, ch)] += 1
            core_c3_set.add(s[i - 2:i + 1])
            core_next[c2][ch] += 1

    # Also build Q20 full char-3-gram set (for slightly looser ~85% closure if needed)
    q20_c3_set = set()
    for w in q20_flat:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            q20_c3_set.add(s[i - 2:i + 1])

    def core_trigram_surprisal(w: str) -> float:
        s = f"^^{w}$"
        bits = 0.0
        n = 0
        for i in range(2, len(s)):
            c2, ch = s[i - 2:i], s[i]
            p = (core_tri.get((c2, ch), 0) + 0.02) / (core_ctx.get(c2, 0) + 0.02 * 26)
            bits += -math.log2(p)
            n += 1
        return bits / max(n, 1)

    def is_strict_core_c3(w: str) -> bool:
        if not (3 <= len(w) <= 10):
            return False
        s = f"^^{w}$"
        return all(s[i - 2:i + 1] in core_c3_set for i in range(2, len(s)))

    # Core carrier distribution indexed by (L18, R18) and exact Q20 frequency
    core_by_frame = defaultdict(Counter)
    core_by_l18 = defaultdict(Counter)
    for w in core_words_ranked:
        l18, _, r18 = v_decomp(w)
        c = q20_cnt[w]
        core_by_frame[(l18, r18)][w] += c
        core_by_l18[l18][w] += c

    core_m_words = [w for w in core_words_ranked if w.endswith("m")]
    if len(core_m_words) < 15:
        core_m_words = [w for w, _ in Counter(w for w in q20_flat if w.endswith("m")).most_common(35)]
    core_m_probs = np.array([q20_cnt[w] for w in core_m_words], dtype=float)
    core_m_probs /= core_m_probs.sum()

    # Pre-build WFSA transition arrays from Core (f>=5)
    wfsa_next = {}
    for c2, ctr in core_next.items():
        chs = list(ctr.keys())
        ps = np.array(list(ctr.values()), dtype=float)
        ps /= ps.sum()
        wfsa_next[c2] = (chs, ps)

    def sample_wfsa_word(rng_l: np.random.Generator, req_l18: str | None = None, min_len: int = 4, max_len: int = 9) -> str:
        """Sample a novel word strictly inside MS 408 Core (f>=5) char-3-gram WFSA."""
        for _ in range(30):
            if req_l18 and req_l18 != "<NULL>":
                s = "^^" + req_l18
            else:
                s = "^^"
            ok = True
            while len(s) - 2 < max_len:
                c2 = s[-2:]
                if c2 not in wfsa_next:
                    ok = False
                    break
                chs, ps = wfsa_next[c2]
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
                # try closing with '$'
                if "$" in core_next.get(s[-2:], {}):
                    w = s[2:]
                    if not w.endswith("m"):
                        return w
        return core_words_ranked[int(rng_l.integers(len(core_words_ranked)))]

    # Pre-generate a large pool of strictly Core-3-gram-closed novel/productive words & 2-stem compounds
    # sorted by lowest Core-trigram surprisal (minimum possible h2!)
    rng_pool = np.random.default_rng(111600)
    wfsa_novel_pool = []
    seen_novel = set(core_word_set)
    # 1) Direct WFSA samples (100% Core char-3-gram closed!)
    for _ in range(18000):
        w = sample_wfsa_word(rng_pool, None, 4, 9)
        if w not in seen_novel and is_strict_core_c3(w):
            seen_novel.add(w)
            wfsa_novel_pool.append(w)

    # 2) Strictly Core-3-gram-closed 2-stem compounds (Top-100 stems)
    top80_stems = [s for s, _ in cnt_all.most_common(80) if 2 <= len(s) <= 4]
    core_closed_compounds = []
    for a in top80_stems[:45]:
        for b in top80_stems[:45]:
            st2 = a + b
            if 4 <= len(st2) <= 7:
                for lp in ("", "qo", "ch", "sh", "o", "ok", "ot", "d"):
                    for rp in ("", "y", "dy", "ey", "in", "ain", "ar", "al", "ol", "or"):
                        wc = lp + st2 + rp
                        if wc not in seen_novel and is_strict_core_c3(wc):
                            seen_novel.add(wc)
                            core_closed_compounds.append(wc)
                            wfsa_novel_pool.append(wc)
                            break
            if len(core_closed_compounds) >= 2000:
                break
        if len(core_closed_compounds) >= 2000:
            break

    # 3) Strictly Core-3-gram-closed d=1 variants of Core words
    core_closed_d1_pool = []
    for cw in core_words_ranked:
        for _ in range(12):
            nw = apply_scribal_d1_variant(cw, rng_pool)
            if nw != cw and nw not in seen_novel and (not nw.endswith("m")) and is_strict_core_c3(nw):
                seen_novel.add(nw)
                core_closed_d1_pool.append(nw)
                wfsa_novel_pool.append(nw)

    # Sort all Core-3-gram-closed pools by lowest Core-trigram surprisal!
    wfsa_novel_pool.sort(key=core_trigram_surprisal)
    core_closed_compounds.sort(key=core_trigram_surprisal)
    core_closed_d1_pool.sort(key=core_trigram_surprisal)

    # Index novel pool by L18 for seam-respecting selection
    novel_by_l18 = defaultdict(list)
    for w in wfsa_novel_pool:
        novel_by_l18[v_decomp(w)[0]].append(w)

    # Leaf-local rare-stem cache (100% Core-3-gram-closed Lev>=3 rare stems so multi-cell Rare_Lev3+ & Atomic survive!)
    lev3_core_closed = [
        w for w in (core_closed_compounds + wfsa_novel_pool)
        if min_lev_to_set(strip_core(w), v_stem50) >= 3
    ]
    lev3_core_closed = list(dict.fromkeys(lev3_core_closed))
    leaf_rare_cache = [[] for _ in range(n_leaves)]
    for i, w in enumerate(lev3_core_closed[: n_leaves * 24]):
        leaf_rare_cache[i % n_leaves].append(w)

    # Bifolium AR(1) & seam tables (identical to Exp1114)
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

    # Core carrier word sampling helper (strictly preserves MS 408 Core f>=5 Zipf weights -> Core h2 ~ 1.40!)
    core_w_arr = core_words_ranked
    core_l_idx = np.array([l18_idx[v_decomp(w)[0]] for w in core_w_arr], dtype=int)
    core_r_idx = np.array([r18_idx[v_decomp(w)[2]] for w in core_w_arr], dtype=int)
    core_freq_wt = np.array([q20_cnt[w] for w in core_w_arr], dtype=float)
    core_non_m = np.array([0.0 if w.endswith("m") else 1.0 for w in core_w_arr], dtype=float)

    def sample_core_carrier(pl_cur: np.ndarray, pr_base: np.ndarray, rng_l: np.random.Generator) -> str:
        wts = core_freq_wt * core_non_m * (pl_cur[core_l_idx] ** 0.75) * (pr_base[core_r_idx] ** 0.65)
        s = wts.sum()
        if s <= 0:
            return core_w_arr[0]
        return core_w_arr[int(rng_l.choice(len(core_w_arr), p=wts / s))]

    def eval_model(name: str, source_class: str, lp_out, ll_out, extra: dict, seed: int) -> dict:
        sc = evaluate_7_fingerprints(lp_out, ll_out, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(seed))
        flat = [w for lp in lp_out for p in lp for w in p]
        fp8 = _basic_fp8_metrics(flat)
        anat = _compute_hapax_anatomy(lp_out, strip_core, v_stem50, top50_set, top100_ge2, sub_map)
        c3info = _core_closure_and_band_h2(flat)
        out = {
            "source_class": source_class,
            "score_out_of_7": sc["score_out_of_7"],
            "flags": sc["flags"],
            "fp8": fp8,
            "all_8_fp_pass": bool(sc["score_out_of_7"] == 7 and fp8["passes_fp8_double_paradox"]),
            "hapax_anatomy": anat,
            "core_closure_and_band_h2": c3info,
            "metrics_7fp": sc["metrics"],
        }
        out.update(extra)
        rec_s = ""
        if extra.get("open_exact_recall_pct") is not None:
            rec_s = f" | OpenRec={extra['open_exact_recall_pct']:.1f}%(d1:{extra['open_d1_recall_pct']:.1f}%) Coll={extra['open_collision_mean']:.2f} MI={extra['open_mi_survival_pct']:.1f}%"
        print(
            f"  {name:38s} | 7FP={out['score_out_of_7']}/7 [{out['flags']}] | "
            f"h2={fp8['h2_char_bits']:.2f} (C={c3info['core_h2']:.2f}/H={c3info['hapax_h2']:.2f}) "
            f"B={fp8['heaps_beta']:.3f} Hpx={fp8['hapax_type_pct']:.1f}% 8FP={str(out['all_8_fp_pass']):5s} | "
            f"C3={c3info['char3_core_closure_pct']:5.1f}% d1={anat['hapax_d1_to_core_pct']:4.1f}% "
            f"Cmp={anat['hapax_2stem_compound_pct']:4.1f}% Lev3={anat['exp1110_multicell_rare_lev3_ratio']:.2f}x At={anat['exp1110_pure_atomic_ratio']:.2f}x{rec_s}"
        )
        return out

    results = {}
    results["MS408_StarsQ20_Real"] = eval_model("MS408_StarsQ20_Real", "MS408_GroundTruth", q20_lp, q20_ll, {}, seed=11160)

    # =========================================================================
    # PART A: Zero-Plaintext Core-Pinned + Core-3-Gram-Closed Automata
    # =========================================================================
    def run_zero_plaintext_automaton(
        p_novel_wfsa: float,
        p_d1_core: float,
        p_comp_core: float,
        p_leaf_cache: float,
        allow_d1_jitter: bool,
        seed: int,
    ):
        rng_l = np.random.default_rng(seed)
        lp_out, ll_out = [], []
        used_hapax_idx = {"wfsa": 0, "d1": 0, "comp": 0}
        # Shuffle top low-surprisal pools deterministically
        wfsa_shuf = list(wfsa_novel_pool[:3200]); rng_l.shuffle(wfsa_shuf)
        d1_shuf = list(core_closed_d1_pool[:1800]); rng_l.shuffle(d1_shuf)
        comp_shuf = list(core_closed_compounds[:1800]); rng_l.shuffle(comp_shuf)

        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.55 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.65 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            rcache = leaf_rare_cache[li]
            l_p, l_l = [], []
            for p_sh in leaf_sh:
                z_l = 0.72 * z_l + (1 - 0.72) * (b_sign * 0.55 * l_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(left18_v))
                z_r = 0.72 * z_r + (1 - 0.72) * (b_sign * 0.65 * r_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(right18_v))
                pl_base = l18_p * np.exp(np.clip(z_l, -2.2, 2.2)); pl_base /= pl_base.sum()
                pr_base = r18_p * np.exp(np.clip(z_r, -2.2, 2.2)) * r_non_m_mask; pr_base /= pr_base.sum()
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
                        elif u < p_leaf_cache and rcache:
                            w_out = rcache[int(rng_l.integers(len(rcache)))]
                        elif u < p_leaf_cache + p_d1_core and d1_shuf:
                            w_out = d1_shuf[used_hapax_idx["d1"] % len(d1_shuf)]
                            used_hapax_idx["d1"] += 1
                        elif u < p_leaf_cache + p_d1_core + p_comp_core and comp_shuf:
                            w_out = comp_shuf[used_hapax_idx["comp"] % len(comp_shuf)]
                            used_hapax_idx["comp"] += 1
                        elif u < p_leaf_cache + p_d1_core + p_comp_core + p_novel_wfsa and wfsa_shuf:
                            w_out = wfsa_shuf[used_hapax_idx["wfsa"] % len(wfsa_shuf)]
                            used_hapax_idx["wfsa"] += 1
                        else:
                            w_out = sample_core_carrier(pl_cur, pr_base, rng_l)
                            if allow_d1_jitter and rng_l.random() < 0.04:
                                nw = apply_scribal_d1_variant(w_out, rng_l)
                                if nw != w_out and not nw.endswith("m"):
                                    w_out = nw
                        seg.append(w_out); p_flat.append(w_out)
                    p_lines.append(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll_out.append(l_l); lp_out.append(l_p)
        return lp_out, ll_out

    for nname, params, sd in [
        ("NonLing_CorePinned_WFSA_Free", (0.20, 0.00, 0.00, 0.06, False), 11161),
        ("NonLing_CorePinned_3Gram_Comp_d1_LC", (0.04, 0.08, 0.08, 0.07, False), 11162),
        ("NonLing_CorePinned_3Gram_Jitter_LC", (0.04, 0.07, 0.07, 0.07, True), 11163),
    ]:
        lp_n, ll_n = run_zero_plaintext_automaton(*params, seed=sd)
        results[nname] = eval_model(nname, "NonLing_ZeroPlaintext_TrigramClosed", lp_n, ll_n, {}, seed=sd + 100)

    # =========================================================================
    # PART B: Real-Corpus Meaningful Hybrids with Core-Pinning & 3-Gram Closure
    # =========================================================================
    def run_core_pinned_hybrid(
        tagged_stream: list[tuple[str, bool]],
        k_open_cap: int | None,
        d1_var_rate: float,
        seed: int,
    ):
        """
        Core-pinned meaningful hybrid:
          - CLOSED tokens -> mapped to MS 408's ultra-tight Core (f>=5) carriers (preserving
            Zipf rank + bifolium AR(1) modulation -> Core h2 ~ 1.40!).
          - OPEN (NOUN/PROPN) types -> mapped to strictly Core-3-gram-closed lowest-h2 Voynich
            words (either 1-to-1 when k_open_cap is None, or modulo-compressed to k_open_cap
            codewords to test the exact h2 <= 1.85 frontier!).
        """
        rng_l = np.random.default_rng(seed)
        closed_cnt = Counter(t for t, is_o in tagged_stream if not is_o)
        open_cnt = Counter(t for t, is_o in tagged_stream if is_o)

        # Map CLOSED types rank-by-rank to top Core carriers (leaving non-m Core words for body)
        core_nonm_ranked = [w for w in core_words_ranked if not w.endswith("m")]
        closed_map = {t: core_nonm_ranked[i % min(180, len(core_nonm_ranked))] for i, (t, _) in enumerate(closed_cnt.most_common())}
        # Group Core carriers by stem so AR(1) can gently modulate affix while preserving closed-word identity
        # (using exact Core carrier pool keeps Core h2 ~ 1.40!)
        closed_by_rank_bucket = {}
        for i, (t, _) in enumerate(closed_cnt.most_common()):
            base_w = core_nonm_ranked[i % min(180, len(core_nonm_ranked))]
            closed_by_rank_bucket[t] = base_w

        # Open-noun codebook: strictly Core-3-gram-closed words sorted by lowest Core-trigram surprisal!
        open_codebook = list(dict.fromkeys(
            core_closed_d1_pool[:700] + core_closed_compounds[:900] + wfsa_novel_pool[:2400]
        ))
        open_codebook.sort(key=core_trigram_surprisal)
        cap = len(open_codebook) if k_open_cap is None else min(k_open_cap, len(open_codebook))
        open_map = {t: open_codebook[i % cap] for i, (t, _) in enumerate(open_cnt.most_common())}
        # Track canonical open codeword -> plaintext types for d<=1 tolerant recall
        canon_cw_to_pt = defaultdict(Counter)

        idx = 0
        lp_out, ll_out = [], []
        open_plain, open_cipher = [], []
        open_cw_to_pt = defaultdict(Counter)
        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.55 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.65 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            l_p, l_l = [], []
            for p_sh in leaf_sh:
                z_l = 0.72 * z_l + (1 - 0.72) * (b_sign * 0.55 * l_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(left18_v))
                z_r = 0.72 * z_r + (1 - 0.72) * (b_sign * 0.65 * r_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(right18_v))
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

                        if is_o:
                            base_cw = open_map[pw]
                            w_out = base_cw
                            if d1_var_rate > 0 and rng_l.random() < d1_var_rate:
                                for _ in range(6):
                                    nw = apply_scribal_d1_variant(base_cw, rng_l)
                                    if nw != base_cw and (not nw.endswith("m")) and is_strict_core_c3(nw):
                                        w_out = nw
                                        break
                            open_plain.append(pw)
                            open_cipher.append(w_out)
                            open_cw_to_pt[w_out][pw] += 1
                            canon_cw_to_pt[base_cw][pw] += 1
                        else:
                            if m_flag:
                                w_out = core_m_words[int(rng_l.choice(len(core_m_words), p=core_m_probs))]
                            else:
                                # With 55% probability pick exact closed carrier, 45% AR(1)/seam-modulated Core carrier
                                if rng_l.random() < 0.55:
                                    w_out = closed_by_rank_bucket[pw]
                                else:
                                    w_out = sample_core_carrier(pl_cur, pr_base, rng_l)
                        seg.append(w_out); p_flat.append(w_out)
                    p_lines.append(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll_out.append(l_l); lp_out.append(l_p)

        # Open-class decoding & collision metrics
        open_exact = 100.0 * sum(c.most_common(1)[0][1] for c in open_cw_to_pt.values()) / max(len(open_plain), 1)
        # d<=1 tolerant recall: decode each observed open codeword by nearest canonical codeword (Lev <= 1)
        canon_list = list(canon_cw_to_pt.keys())
        canon_top_pt = {cw: ctr.most_common(1)[0][0] for cw, ctr in canon_cw_to_pt.items()}
        canon_by_len = defaultdict(list)
        for cw in canon_list:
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
            "open_codebook_cap": cap,
            "open_exact_recall_pct": round(open_exact, 2),
            "open_d1_recall_pct": round(open_d1_rec, 2),
            "open_collision_mean": round(mean_coll, 2),
            "open_mi_survival_pct": mi_info["mi_survival_pct"],
            "open_h_plain_bits": mi_info["h_plain_bits"],
            "open_mi_bits": mi_info["mi_bits"],
        }

    if CORP_DIR.exists():
        p_it = parse_conllu(CORP_DIR / "italian_old.conllu", max_keep=q20_n + 200)
        it_stream = [(lem, up in ("NOUN", "PROPN")) for lem, up in zip(p_it["lemmas"][:q20_n], p_it["upos"][:q20_n])]
        p_de = parse_conllu(CORP_DIR / "german.conllu", max_keep=q20_n + 200)
        de_stream = [(lem, up in ("NOUN", "PROPN")) for lem, up in zip(p_de["lemmas"][:q20_n], p_de["upos"][:q20_n])]
        p_bc = parse_zh_text(CORP_DIR / "bencao_gangmu.txt", max_keep=q20_n + 200)
        bc_top80 = {c for c, _ in Counter(p_bc["forms"][:q20_n]).most_common(80)}
        bc_stream = [(c, c not in bc_top80) for c in p_bc["forms"][:q20_n]]

        hybrid_specs = [
            ("Hybrid_OldItal_Core3Gram_1to1", it_stream, None, 0.30, 11164),
            ("Hybrid_OldItal_Core3Gram_Cap150", it_stream, 150, 0.30, 11165),
            ("Hybrid_German_Core3Gram_1to1", de_stream, None, 0.30, 11166),
            ("Hybrid_German_Core3Gram_Cap150", de_stream, 150, 0.30, 11167),
            ("Hybrid_Bencao_Core3Gram_1to1", bc_stream, None, 0.25, 11168),
            ("Hybrid_Bencao_Core3Gram_Cap150", bc_stream, 150, 0.25, 11169),
        ]
        for hname, strm, cap, d1r, sd in hybrid_specs:
            lp_h, ll_h, ex_h = run_core_pinned_hybrid(strm, cap, d1r, sd)
            results[hname] = eval_model(hname, "Real_Corpus_Hybrid_TrigramClosed", lp_h, ll_h, ex_h, seed=sd + 100)

    passers_8 = [k for k, v in results.items() if k != "MS408_StarsQ20_Real" and v["all_8_fp_pass"]]
    passers_fp8 = [k for k, v in results.items() if k != "MS408_StarsQ20_Real" and v["fp8"]["passes_fp8_double_paradox"]]
    passers_h2 = [k for k, v in results.items() if k != "MS408_StarsQ20_Real" and v["fp8"]["h2_char_bits"] <= 1.85]

    out = {
        "experiment": "Exp1116",
        "title": "Core-3-Gram-Closed & Core-Pinned Showdown: Zero-Plaintext Productive Automata vs Real-Corpus Meaningful Hybrids on All 8 Fingerprints + Hapax Anatomy + Open-Noun MI/Recall",
        "pool_sizes": {
            "core_fge5_types": len(core_words_ranked),
            "core_char3_inventory": len(core_c3_set),
            "wfsa_novel_core3gram_pool": len(wfsa_novel_pool),
            "core_closed_compounds_pool": len(core_closed_compounds),
            "core_closed_d1_pool": len(core_closed_d1_pool),
        },
        "scorecard": results,
        "summary": {
            "non_ms408_all_8_fp_passers": passers_8,
            "non_ms408_fp8_double_paradox_passers": passers_fp8,
            "non_ms408_h2_le_185_passers": passers_h2,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  Non-MS408 All-8-FP Passers: {passers_8}")
    print(f"  Non-MS408 FP8-Double-Paradox Passers: {passers_fp8}")
    print(f"  Non-MS408 h2<=1.85 Passers: {passers_h2}")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp1116()
