#!/usr/bin/env python3
"""
Exp1111: Final Internal-Statistics Phase Transition — Exact Reversible (>=95%) Plaintext
Entropy Ceiling H_max for 7/7 Hard Fingerprints & Candidate 8th Discriminating Fingerprint
Between Low-Entropy Structured Records, Non-Linguistic Structured Generators, and MS 408.

Protocol on Exact Stars Q20 11-Leaf / 277-Paragraph Template (identical to Exp1095/1105/1107):
  Uses the optimal reversible coupled-table attested-word encoder (`Opt3b_StemFirst_Coupled`
  from Exp1107: bijective plaintext-symbol -> attested MS 408 stem mapping, with attested-word
  selection driven by bifolium-locked AR(1) Left-18/Right-18 probabilities + within-line seam
  reset + line-final -m).
  Part 1 (Systematic Entropy Sweep H_in = 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 bits/word):
    - Generates structured Zipfian plaintext streams with controlled token entropy H_in
      (plus leaf-localized rare-item topic burstiness so FP3/FP6 are maximally favored),
      encodes via Opt3b_StemFirst_Coupled (Dec >= 95%), and evaluates ALL 7 Hard Fingerprints
      (FP1–FP7) + exact Bayes-optimal Decodability (%) + h2 + word length at every H_in!
  Part 2 (Low-Entropy Structured Benchmarks vs Zero-Plaintext Non-Linguistic Generators + FP8):
    - Evaluates on the exact same 7-fingerprint scorecard:
        (a) 3 Low-Entropy Structured Benchmarks (H <= 5.4b, Opt3b_StemFirst_Coupled):
              - Bench_Apothecary_Dosage_7FP
              - Bench_Medieval_Ephemeris_7FP
              - Bench_Calendar_Computus_7FP
        (b) 2 Zero-Plaintext Non-Linguistic Structured Generators (using identical AR(1) +
            bifolium lock + seam reset + Wlast -m + attested MS 408 vocabulary):
              - NonLing_Coupled_Markov_Slot (frame-coupled attested-word sampler, no leaf topic cache)
              - NonLing_Hier_Leaf_Attested_Volvelle (adds leaf-cached rare attested stems/words)
    - Computes 3 Candidate 8th Fingerprints (FP8) separating MS 408 from any 6/7–7/7 survivor:
        * FP8a: Heaps' law vocabulary growth exponent beta (V(N) ~ N^beta) & TTR
        * FP8b: Hapax legomena rate (types with count==1 / total types)
        * FP8c: Within-leaf cross-paragraph Pure_Atomic_Rare stem sharing ratio (Exp1110 metric)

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
from exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival import is_2part_compound
from exp1095_seven_fingerprint_hard_scorecard_and_15c_human_encoders import (
    evaluate_7_fingerprints,
)

OUT_JSON = ROOT / "results" / "exp1111_reversible_hmax_phase_transition_and_eighth_fingerprint.json"


def _shannon_h(items: list) -> float:
    n = len(items)
    if n == 0:
        return 0.0
    cnt = Counter(items)
    return float(-sum((c / n) * math.log2(c / n) for c in cnt.values()))


def _heaps_and_hapax(words: list[str]) -> dict:
    n = len(words)
    cnt = Counter(words)
    v_tot = len(cnt)
    hapax = sum(1 for c in cnt.values() if c == 1)
    pts = np.unique(np.geomspace(max(50, n // 50), n, 20).astype(int))
    seen = set()
    xs, ys = [], []
    p_set = set(pts.tolist())
    for i, w in enumerate(words, 1):
        seen.add(w)
        if i in p_set:
            xs.append(math.log(i))
            ys.append(math.log(max(len(seen), 1)))
    beta = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 else 0.0
    return {
        "n_tokens": n,
        "n_types": v_tot,
        "ttr": round(v_tot / max(n, 1), 4),
        "heaps_beta": round(beta, 4),
        "hapax_type_pct": round(100.0 * hapax / max(v_tot, 1), 2),
        "hapax_token_pct": round(100.0 * hapax / max(n, 1), 2),
    }


def _atomic_rare_leaf_ratio(
    leaf_paras: list[list[list[str]]],
    strip_fn,
    top50: list[str],
    top50_set: set[str],
    top100_ge2: set[str],
) -> dict:
    f_paras: dict[int, list[set[str]]] = defaultdict(list)
    lev_cache: dict[str, bool] = {}

    def is_atomic_rare(st: str) -> bool:
        if st not in lev_cache:
            if st in top50_set:
                lev_cache[st] = False
            else:
                d = min_lev_to_set(st, top50)
                lev_cache[st] = (d >= 2) and (not is_2part_compound(st, top100_ge2, allow_bridge1=True))
        return lev_cache[st]

    for li, lp in enumerate(leaf_paras):
        for p in lp:
            st_set = set()
            for w in p:
                st = strip_fn(w)
                if is_atomic_rare(st):
                    st_set.add(st)
            if st_set:
                f_paras[li].append(st_set)

    f_sets = {li: ps for li, ps in f_paras.items() if len(ps) >= 2}
    fols = sorted(f_sets.keys())
    if len(fols) < 2:
        return {"n_leaves": len(fols), "same": 0.0, "cross": 0.0, "ratio": 1.0}
    same_v = []
    for f in fols:
        ps = f_sets[f]
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                u = len(ps[i] | ps[j])
                same_v.append(len(ps[i] & ps[j]) / u if u else 0.0)
    cross_sum, cross_n = 0.0, 0
    for i in range(len(fols)):
        for j in range(i + 1, len(fols)):
            for a in f_sets[fols[i]]:
                for b in f_sets[fols[j]]:
                    u = len(a | b)
                    cross_sum += (len(a & b) / u) if u else 0.0
                    cross_n += 1
    sm = float(np.mean(same_v)) if same_v else 0.0
    cm = float(cross_sum / max(cross_n, 1))
    return {"n_leaves": len(fols), "same": round(sm, 5), "cross": round(cm, 5), "ratio": round(sm / max(cm, 1e-9), 3)}


def _calibrate_zipf_probs(target_h: float, K: int) -> np.ndarray:
    lo, hi = 0.0, 6.0
    ranks = np.arange(1, K + 1, dtype=float)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        p = ranks ** (-mid)
        p /= p.sum()
        h = float(-np.sum(p * np.log2(p + 1e-15)))
        if h > target_h:
            lo = mid
        else:
            hi = mid
    p = ranks ** (-0.5 * (lo + hi))
    return p / p.sum()


def run_exp1111() -> dict:
    print("=== Exp1111: Reversible (>=95%) H_max Phase Transition & 8th Fingerprint Showdown ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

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

    # Exact Q20 11-leaf template (identical to Exp1095/1105/1107)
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
        if not ws:
            continue
        if not (r.section == "S" and r.quire == "T" and r.folio[:-1] in leaf_map):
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
    template_shapes = [[[len(ln) for ln in p] for p in lp] for lp in q20_ll]
    q20_flat = [w for lp in q20_lp for p in lp for w in p]

    # Build exact Exp1107 attested within-word coupling tables
    frame_to_words = defaultdict(Counter)
    stem_to_words = defaultdict(Counter)
    frame_to_wlast_m = defaultdict(Counter)
    q20_set_counts = Counter(q20_flat)
    all_set_counts = Counter(all_p_ws)

    for w, cnt in all_set_counts.items():
        wt = cnt + 5 * q20_set_counts.get(w, 0)
        l18, st, r18 = v_decomp(w)
        frame_to_words[(l18, r18)][w] += wt
        stem_to_words[st][(l18, r18, w)] += wt
        if w.endswith("m"):
            frame_to_wlast_m[l18][w] += wt

    attested_stems_ranked = [st for st, _ in sorted(stem_to_words.items(), key=lambda kv: -sum(kv[1].values()))]
    m_words_ranked = [w for w, _ in Counter(w for w in q20_flat if w.endswith("m")).most_common()]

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

    # Reference MS 408 Q20
    ms_sc = evaluate_7_fingerprints(q20_lp, q20_ll, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(1111))
    ms_heaps = _heaps_and_hapax(q20_flat)
    ms_atomic = _atomic_rare_leaf_ratio(q20_lp, strip_core, v_stem50, top50_set, top100_ge2)
    print(
        f"  [MS408_StarsQ20_Real] score={ms_sc['score_out_of_7']}/7 [{ms_sc['flags']}] "
        f"h2={ms_sc['metrics']['fp5_h2']:.2f} len={ms_sc['metrics']['fp5_len']:.2f} | "
        f"Heaps={ms_heaps['heaps_beta']:.3f} Hapax={ms_heaps['hapax_type_pct']:.1f}% Atomic={ms_atomic['ratio']:.3f}x"
    )

    def encode_opt3b_coupled(plain_ll: list[list[list[list[str]]]], seed_offset: int = 0) -> dict:
        rng_l = np.random.default_rng(1111 + seed_offset)
        plain_flat = [s for lp in plain_ll for p in lp for ln in p for s in ln]
        h_in = _shannon_h(plain_flat)
        p_cnt = Counter(plain_flat)
        uniq_pt = [w for w, _ in p_cnt.most_common()]
        enc_st = {w: attested_stems_ranked[i % len(attested_stems_ranked)] for i, w in enumerate(uniq_pt)}

        lp_out, ll_out = [], []
        cw_to_pt = defaultdict(Counter)
        n_tok = 0

        for li, (leaf_sh, p_leaf) in enumerate(zip(template_shapes, plain_ll)):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.45 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.55 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            l_p, l_l = [], []
            for p_sh, p_src in zip(leaf_sh, p_leaf):
                z_l = 0.72 * z_l + (1 - 0.72) * (b_sign * 0.45 * l_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(left18_v))
                z_r = 0.72 * z_r + (1 - 0.72) * (b_sign * 0.55 * r_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(right18_v))
                pl_base = l18_p * np.exp(np.clip(z_l, -2.2, 2.2)); pl_base /= pl_base.sum()
                pr_base = r18_p * np.exp(np.clip(z_r, -2.2, 2.2)) * r_non_m_mask; pr_base /= pr_base.sum()
                p_lines, p_flat = [], []
                for li_idx, (ln_len, ln_src) in enumerate(zip(p_sh, p_src)):
                    seg = []
                    is_norm = (li_idx < len(p_sh) - 1)
                    for wi, pw in enumerate(ln_src):
                        pl_cur = pl_base.copy()
                        if wi > 0 and seg[-1]:
                            sc = seam_pref_counts.get(seg[-1][-1])
                            if sc:
                                tot_sc = sum(sc.values()) + 1.0
                                boost = np.array([(sc.get(p, 0) + 0.15) / tot_sc for p in left18_v])
                                pl_cur = pl_cur * (boost ** 2.6)
                                pl_cur /= pl_cur.sum()
                        m_flag = (is_norm and wi == ln_len - 1 and rng_l.random() < 0.25)
                        st = enc_st[pw]
                        items = list(stem_to_words[st].items())
                        if m_flag:
                            m_items = [it for it in items if it[0][2].endswith("m")]
                            if m_items:
                                items = m_items
                        wts = np.array([
                            pl_cur[l18_idx[l]] * (pr_base[r18_idx[r]] + 0.01) * (cnt ** 0.35)
                            for (l, r, _), cnt in items
                        ], dtype=float)
                        if wts.sum() <= 0:
                            wts = np.ones(len(items), dtype=float)
                        wts /= wts.sum()
                        w_out = items[int(rng_l.choice(len(items), p=wts))][0][2]
                        seg.append(w_out)
                        p_flat.append(w_out)
                        cw_to_pt[w_out][pw] += 1
                        n_tok += 1
                    p_lines.append(seg)
                l_l.append(p_lines)
                l_p.append(p_flat)
            ll_out.append(l_l)
            lp_out.append(l_p)

        n_dec = sum(c.most_common(1)[0][1] for c in cw_to_pt.values())
        dec_pct = 100.0 * n_dec / max(n_tok, 1)
        sc = evaluate_7_fingerprints(lp_out, ll_out, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(1111 + seed_offset))
        flat_enc = [w for lp in lp_out for p in lp for w in p]
        heaps = _heaps_and_hapax(flat_enc)
        atomic = _atomic_rare_leaf_ratio(lp_out, strip_core, v_stem50, top50_set, top100_ge2)
        return {
            "h_in_bits": round(h_in, 3),
            "n_plain_types": len(p_cnt),
            "decodability_pct": round(dec_pct, 2),
            "scorecard": sc,
            "fp8_heaps_hapax": heaps,
            "fp8_atomic_rare_ratio": atomic,
        }

    # --- PART 1: Systematic Entropy Sweep H_in = 2.0 .. 8.0 bits/word ---
    print("\n--- PART 1: SYSTEMATIC ENTROPY SWEEP H_in = 2.0 .. 8.0 bits/word (Opt3b_StemFirst_Coupled) ---")
    sweep_targets = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    part1_sweep = {}
    for hi_idx, h_target in enumerate(sweep_targets):
        K = min(3500, max(16, int(round(2.0 ** (h_target + 2.2)))))
        probs = _calibrate_zipf_probs(h_target, K)
        core_cut = max(4, min(K // 3, 64))
        tail_syms = list(range(core_cut, K))
        leaf_tail_pools = [[] for _ in range(n_leaves)]
        for ti, sym_i in enumerate(tail_syms):
            leaf_tail_pools[ti % n_leaves].append(sym_i)

        p_core = probs[:core_cut]
        p_core_sum = float(p_core.sum())
        p_tail_sum = 1.0 - p_core_sum
        p_core_norm = p_core / max(p_core_sum, 1e-12)
        leaf_tail_probs = [probs[pool] / probs[pool].sum() if pool else np.array([]) for pool in leaf_tail_pools]

        srng = np.random.default_rng(11110 + hi_idx * 100)
        plain_ll = [[] for _ in range(n_leaves)]
        for li, lp in enumerate(q20_ll):
            tpool = leaf_tail_pools[li]
            tprob = leaf_tail_probs[li]
            for p in lp:
                pp = []
                for ln in p:
                    pln = []
                    for _ in ln:
                        if tpool and srng.random() < p_tail_sum:
                            s_id = int(srng.choice(tpool, p=tprob)) if srng.random() < 0.70 else int(srng.choice(K, p=probs))
                        else:
                            s_id = int(srng.choice(core_cut, p=p_core_norm))
                        pln.append(f"S{s_id}")
                    pp.append(pln)
                plain_ll[li].append(pp)

        res_h = encode_opt3b_coupled(plain_ll, seed_offset=hi_idx * 17)
        key = f"H_target_{h_target:.1f}b"
        part1_sweep[key] = res_h
        sc = res_h["scorecard"]
        m = sc["metrics"]
        print(
            f"  {key:13s} | H_in={res_h['h_in_bits']:.2f}b | Dec={res_h['decodability_pct']:5.1f}% | "
            f"Score={sc['score_out_of_7']}/7 [{sc['flags']}] | h2={m['fp5_h2']:.2f} len={m['fp5_len']:.2f} | "
            f"Heaps={res_h['fp8_heaps_hapax']['heaps_beta']:.3f} Hapax={res_h['fp8_heaps_hapax']['hapax_type_pct']:.1f}% Atomic={res_h['fp8_atomic_rare_ratio']['ratio']:.2f}x"
        )

    # --- PART 2: Low-Entropy Structured Benchmarks vs Zero-Plaintext Non-Linguistic Generators ---
    print("\n--- PART 2: LOW-ENTROPY STRUCTURED BENCHMARKS VS NON-LINGUISTIC GENERATORS (+ FP8) ---")
    part2_showdown = {}

    def gen_apothecary_dosage(seed: int = 2001):
        grng = np.random.default_rng(seed)
        herbs = [f"HERB_{i}" for i in range(48)]
        measures = [f"MEAS_{i}" for i in range(12)]
        ops = [f"OP_{i}" for i in range(8)]
        out = [[] for _ in range(n_leaves)]
        for li, lp in enumerate(q20_ll):
            local_herbs = herbs[(li * 4) % 48 : (li * 4) % 48 + 4] or herbs[:4]
            for p in lp:
                pp = []
                for ln in p:
                    pln = []
                    for wi in range(len(ln)):
                        mod = wi % 3
                        if mod == 0:
                            pln.append(str(grng.choice(local_herbs)) if grng.random() < 0.70 else str(grng.choice(herbs)))
                        elif mod == 1:
                            pln.append(str(grng.choice(measures)))
                        else:
                            pln.append(str(grng.choice(ops)))
                    pp.append(pln)
                out[li].append(pp)
        return out

    def gen_ephemeris(seed: int = 2002):
        grng = np.random.default_rng(seed)
        signs = [f"SIGN_{i}" for i in range(12)]
        degs = [f"DEG_{i}" for i in range(30)]
        planets = [f"PLAN_{i}" for i in range(7)]
        out = [[] for _ in range(n_leaves)]
        for li, lp in enumerate(q20_ll):
            base_sign = signs[li % 12]
            for p in lp:
                pp = []
                for ln in p:
                    pln = []
                    for wi in range(len(ln)):
                        if wi == 0:
                            pln.append(str(grng.choice(planets)))
                        elif wi % 2 == 1:
                            pln.append(base_sign if grng.random() < 0.65 else str(grng.choice(signs)))
                        else:
                            pln.append(str(grng.choice(degs)))
                    pp.append(pln)
                out[li].append(pp)
        return out

    def gen_computus(seed: int = 2003):
        grng = np.random.default_rng(seed)
        gold = [f"GOLD_{i}" for i in range(19)]
        sol = [f"SOL_{i}" for i in range(28)]
        dom = [f"DOM_{i}" for i in range(7)]
        out = [[] for _ in range(n_leaves)]
        for li, lp in enumerate(q20_ll):
            local_sol = sol[(li * 2) % 28 : (li * 2) % 28 + 3] or sol[:3]
            for p in lp:
                pp = []
                for ln in p:
                    pln = []
                    for wi in range(len(ln)):
                        if wi % 3 == 0:
                            pln.append(str(grng.choice(gold)))
                        elif wi % 3 == 1:
                            pln.append(str(grng.choice(local_sol)) if grng.random() < 0.70 else str(grng.choice(sol)))
                        else:
                            pln.append(str(grng.choice(dom)))
                    pp.append(pln)
                out[li].append(pp)
        return out

    for bname, fn, soff in [
        ("Bench_Apothecary_Dosage_7FP", gen_apothecary_dosage, 301),
        ("Bench_Medieval_Ephemeris_7FP", gen_ephemeris, 302),
        ("Bench_Calendar_Computus_7FP", gen_computus, 303),
    ]:
        res_b = encode_opt3b_coupled(fn(), seed_offset=soff)
        res_b["source_type"] = "Structured_Benchmark_LowEntropy"
        part2_showdown[bname] = res_b

    # 2B. Zero-Plaintext Non-Linguistic Structured Generators (using exact same AR(1) + seam + Wlast -m!)
    frame_items = {fr: (list(c.keys()), np.array(list(c.values()), dtype=float) / sum(c.values())) for fr, c in frame_to_words.items()}
    rare_q20_words = [w for w, c in q20_set_counts.items() if 2 <= c <= 5]
    leaf_rare_cache = [[] for _ in range(n_leaves)]
    for i, w in enumerate(rare_q20_words):
        leaf_rare_cache[i % n_leaves].append(w)

    def run_nonling(use_leaf_cache: bool, seed: int) -> dict:
        rng_l = np.random.default_rng(seed)
        lp_out, ll_out = [], []
        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.45 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.55 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            rcache = leaf_rare_cache[li]
            l_p, l_l = [], []
            for p_sh in leaf_sh:
                z_l = 0.72 * z_l + (1 - 0.72) * (b_sign * 0.45 * l_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(left18_v))
                z_r = 0.72 * z_r + (1 - 0.72) * (b_sign * 0.55 * r_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(right18_v))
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
                                pl_cur = pl_cur * (boost ** 2.6)
                                pl_cur /= pl_cur.sum()
                        m_flag = (is_norm and wi == ln_len - 1 and rng_l.random() < 0.25)
                        if m_flag and m_words_ranked:
                            w_out = str(rng_l.choice(m_words_ranked[:80]))
                        elif use_leaf_cache and rcache and rng_l.random() < 0.14:
                            w_out = str(rng_l.choice(rcache))
                        else:
                            p_tok = left18_v[int(rng_l.choice(len(left18_v), p=pl_cur))]
                            s_tok = right18_v[int(rng_l.choice(len(right18_v), p=pr_base))]
                            if (p_tok, s_tok) in frame_items:
                                ws_c, ps_c = frame_items[(p_tok, s_tok)]
                                w_out = str(rng_l.choice(ws_c, p=ps_c))
                            else:
                                w_out = str(rng_l.choice(q20_flat))
                        seg.append(w_out)
                        p_flat.append(w_out)
                    p_lines.append(seg)
                l_l.append(p_lines)
                l_p.append(p_flat)
            ll_out.append(l_l)
            lp_out.append(l_p)
        sc = evaluate_7_fingerprints(lp_out, ll_out, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(seed))
        flat_enc = [w for lp in lp_out for p in lp for w in p]
        return {
            "source_type": "NonLinguistic_ZeroPlaintext",
            "h_in_bits": None,
            "decodability_pct": None,
            "scorecard": sc,
            "fp8_heaps_hapax": _heaps_and_hapax(flat_enc),
            "fp8_atomic_rare_ratio": _atomic_rare_leaf_ratio(lp_out, strip_core, v_stem50, top50_set, top100_ge2),
        }

    part2_showdown["NonLing_Coupled_Markov_Slot"] = run_nonling(use_leaf_cache=False, seed=2010)
    part2_showdown["NonLing_Hier_Leaf_Attested_Volvelle"] = run_nonling(use_leaf_cache=True, seed=2011)

    for k, v in part2_showdown.items():
        sc = v["scorecard"]
        m = sc["metrics"]
        print(
            f"  {k:36s} [{v['source_type'][:10]}] | Score={sc['score_out_of_7']}/7 [{sc['flags']}] | "
            f"h2={m['fp5_h2']:.2f} len={m['fp5_len']:.2f} | Heaps={v['fp8_heaps_hapax']['heaps_beta']:.3f} "
            f"Hapax={v['fp8_heaps_hapax']['hapax_type_pct']:.1f}% Atomic={v['fp8_atomic_rare_ratio']['ratio']:.2f}x"
        )

    hmax_fp5_rev95 = max(
        (v["h_in_bits"] for v in part1_sweep.values() if v["decodability_pct"] >= 95.0 and v["scorecard"]["flags"][4] == "P"),
        default=0.0,
    )
    hmax_7of7_rev95 = max(
        (v["h_in_bits"] for v in part1_sweep.values() if v["decodability_pct"] >= 95.0 and v["scorecard"]["score_out_of_7"] == 7),
        default=None,
    )
    hmax_6plus_rev95 = max(
        (v["h_in_bits"] for v in part1_sweep.values() if v["decodability_pct"] >= 95.0 and v["scorecard"]["score_out_of_7"] >= 6),
        default=None,
    )

    res = {
        "experiment": "Exp1111",
        "title": "Reversible (>=95%) Plaintext Entropy Ceiling H_max on 7 Hard Fingerprints & Candidate 8th Discriminating Fingerprint (Low-Entropy Records vs Non-Linguistic Generators vs MS 408)",
        "ms408_reference": {
            "scorecard": ms_sc,
            "fp8_heaps_hapax": ms_heaps,
            "fp8_atomic_rare_ratio": ms_atomic,
        },
        "phase_transition_summary": {
            "hmax_bits_for_fp5_pass_at_dec_ge95": hmax_fp5_rev95,
            "hmax_bits_for_6plus_of_7_at_dec_ge95": hmax_6plus_rev95,
            "hmax_bits_for_7of7_at_dec_ge95": hmax_7of7_rev95,
        },
        "part1_entropy_sweep_2to8bits": part1_sweep,
        "part2_low_entropy_vs_nonlinguistic_and_fp8": part2_showdown,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  H_max (FP5 PASS at Dec>=95%): {hmax_fp5_rev95}b | H_max (>=6/7 at Dec>=95%): {hmax_6plus_rev95}b | H_max (7/7 at Dec>=95%): {hmax_7of7_rev95}b")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp1111()
