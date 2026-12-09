#!/usr/bin/env python3
"""
Exp1107 (Layer-4 Closure of the Final Reversible Loophole — True Conditional Stem Capacity
H(Stem | Left-18, Right-18, Slot), Coupled-Table Attested-Word Encoders Across 4 Languages,
and Low-Entropy Structured Record Showdown vs 7 Hard Fingerprints):
Seals the final remaining loophole from Exp1105:
  Part 1 (True Conditional Stem Payload Upper Bound):
    Directly computes H(Word), H(Stem), H(Stem | Left-18), H(Stem | Right-18),
    H(Stem | Left-18, Right-18), and H(Stem | Left-18, Right-18, Slot) on MS 408 Stars Q20
    (N=10,291) and Full @P (N=34,705) with plug-in, Miller-Madow bias-corrected, and 5-fold
    held-out cross-entropy estimates to bound the true free stem payload (bits/word).
  Part 2 (Closing the Final Reversible Loophole — Coupled-Table Encoders on 4 Languages):
    Exp1105's Opt2 failed FP5 (h2=2.37-2.56) because affixes and stems were combined independently.
    Here we build TWO coupled encoders using MS 408's ACTUAL within-word (Left-18, Right-18) <-> Stem
    coupling table so every generated word is 100% attested in MS 408 (forcing FP5 h2<=2.10 PASS):
      - Opt3a_FrameFirst_Coupled: Draws AR(1)+seam affix frame (L,R) first, then maps plaintext rank
        into the attested stem pool S(L,R) permitted for that frame (with modulo collision if rank >= |S(L,R)|).
      - Opt3b_StemFirst_Coupled: Assigns each plaintext word a unique attested MS 408 stem s (maximizing
        reversibility), then draws (L,R) strictly from MS 408's attested affix frames Affixes(s)
        weighted by the current AR(1)+seam state.
    Evaluates all 4 languages (Shanghan Lun ZH, Shennong Bencao ZH, Old Italian, Latin Celsus)
    on exact decoding %, collision %, and all 7 hard fingerprints (FP1-FP7).
  Part 3 (Low-Entropy Structured Record Showdown, H <= 6.5 bits):
    Tests 1 authentic low-entropy real corpus (Tangtou Gejue rhymed Chinese medical verse) +
    4 structured historical-format benchmarks (Medieval Ephemeris/Alfonsine Table, Apothecary
    Dosage/Humoral Code Ledger, 360-Day Calendar Computus Table, and Coupled Non-Linguistic
    Markov Generator) on the exact same 7 hard fingerprints and conditional stem capacity.
    Explicitly distinguishes Real Corpora vs Structured Benchmarks in output.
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
from exp1095_seven_fingerprint_hard_scorecard_and_15c_human_encoders import evaluate_7_fingerprints
from exp1097_seven_fp_minimal_sufficient_spec_and_plaintext_information_survival import plaintext_info_survival


def shannon_h(items: list) -> float:
    c = Counter(items)
    n = sum(c.values())
    if n == 0:
        return 0.0
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def cond_entropy_with_mm_and_cv(targets: list[str], contexts: list, rng: np.random.Generator) -> dict:
    """Compute plug-in H(Y|X), Miller-Madow bias-corrected H_MM(Y|X), and 5-fold smoothed OOS CE."""
    n = len(targets)
    by_x = defaultdict(list)
    for y, x in zip(targets, contexts):
        by_x[x].append(y)
    h_plug = 0.0
    h_mm = 0.0
    for x, ys in by_x.items():
        nx = len(ys)
        cx = Counter(ys)
        hx = -sum((v / nx) * math.log2(v / nx) for v in cx.values())
        # Miller-Madow correction per cell: +(K_x - 1) / (2 * n_x * ln 2)
        mm_bias = (len(cx) - 1) / (2.0 * nx * math.log(2.0))
        h_plug += (nx / n) * hx
        h_mm += (nx / n) * min(hx + mm_bias, math.log2(max(len(cx), 1)) if len(cx) > 1 else hx + mm_bias)

    # 5-fold cross-validated add-alpha smoothed cross-entropy (interpolation with global unigram)
    idx = rng.permutation(n)
    folds = np.array_split(idx, 5)
    glob_vocab = len(set(targets)) + 1
    ce_sum = 0.0
    for fi in range(5):
        te = set(folds[fi].tolist())
        tr_by_x = defaultdict(Counter)
        tr_glob = Counter()
        tr_n = 0
        for i in range(n):
            if i not in te:
                tr_by_x[contexts[i]][targets[i]] += 1
                tr_glob[targets[i]] += 1
                tr_n += 1
        for i in folds[fi]:
            x, y = contexts[i], targets[i]
            cx = tr_by_x.get(x)
            p_glob = (tr_glob.get(y, 0) + 0.5) / (tr_n + 0.5 * glob_vocab)
            if cx:
                nx = sum(cx.values())
                lam = nx / (nx + 5.0)
                p_cond = cx.get(y, 0) / nx
                p = lam * p_cond + (1.0 - lam) * p_glob
            else:
                p = p_glob
            ce_sum += -math.log2(max(p, 1e-12))
    ce_5f = ce_sum / n
    return {
        "n_tokens": n,
        "n_contexts": len(by_x),
        "H_plugin_bits": round(h_plug, 3),
        "H_miller_madow_bits": round(h_mm, 3),
        "CE_5fold_oos_bits": round(ce_5f, 3),
    }


def load_hanzi_words(path: Path) -> list[str]:
    if not path.exists():
        return []
    return re.findall(r"[\u4e00-\u9fff]", path.read_text(encoding="utf-8", errors="ignore"))


def run_exp1107() -> dict:
    print("=== Exp1107 (Final Reversible Loophole Closure): Conditional Stem Capacity, Coupled-Table 4-Lang Encoders & Low-Entropy Structured Records ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    left18_v = ["<NULL>"] + sorted([p for p in r1_set if p])
    right18_v = ["<NULL>"] + sorted([s for s in r3_set if s])

    def v_decomp(w: str):
        pr, st, su = strip_with_rings(w, r1_s, r3_s)
        return (pr or "<NULL>"), (st if st else w), (su or "<NULL>")

    v_stem50 = [s for s, _ in Counter(v_decomp(w)[1] for w in all_p_ws).most_common(50)]

    # Build Q20 11-leaf template (exact same as Exp1105)
    complete_11 = ["f103", "f104", "f105", "f106", "f107", "f108", "f111", "f112", "f113", "f114", "f115"]
    bifolium_pairs = [(1, 10), (2, 9), (3, 8), (4, 7), (5, 6)]
    leaf_to_bif = {0: 0, 1: 1, 10: 1, 2: 2, 9: 2, 3: 3, 8: 3, 4: 4, 7: 4, 5: 5, 6: 5}
    leaf_map = {f: i for i, f in enumerate(complete_11)}

    q20_ll = [[] for _ in complete_11]
    q20_sd = [[] for _ in complete_11]
    cur_l, cur_f, cur_li, cur_s = [], None, None, None
    all_p_records = []  # (word, slot, is_q20)

    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        is_q20 = bool(r.section == "S" and r.quire == "T" and r.folio[:-1] in leaf_map)
        for wi, w in enumerate(ws):
            if wi == 0:
                slot = "W0_PS" if r.is_para_start_line else "W0_NX"
            elif wi == len(ws) - 1:
                slot = "Wlast"
            else:
                slot = "Int"
            all_p_records.append((w, slot, is_q20))
        if not is_q20:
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
    total_toks = sum(len(p) for lp in q20_lp for p in lp)
    q20_flat = [w for lp in q20_lp for p in lp for w in p]

    rng = np.random.default_rng(1107)

    # =========================================================================
    # PART 1: TRUE CONDITIONAL STEM PAYLOAD H(Stem | Left-18, Right-18, Slot)
    # =========================================================================
    part1 = {}
    print("\n  [Part 1: True Conditional Stem Capacity H(Stem | Left-18, Right-18, Slot)]")
    for label, recs in [
        ("MS408_StarsQ20", [x for x in all_p_records if x[2]]),
        ("MS408_Full_P", all_p_records),
    ]:
        ws_l = [x[0] for x in recs]
        slots_l = [x[1] for x in recs]
        decs = [v_decomp(w) for w in ws_l]
        l18s = [d[0] for d in decs]
        stems = [d[1] for d in decs]
        r18s = [d[2] for d in decs]
        h_w = shannon_h(ws_l)
        h_st = shannon_h(stems)
        c_l = cond_entropy_with_mm_and_cv(stems, l18s, rng)
        c_r = cond_entropy_with_mm_and_cv(stems, r18s, rng)
        c_lr = cond_entropy_with_mm_and_cv(stems, list(zip(l18s, r18s)), rng)
        c_lrs = cond_entropy_with_mm_and_cv(stems, list(zip(l18s, r18s, slots_l)), rng)
        mi_lrs_plug = round(h_st - c_lrs["H_plugin_bits"], 3)
        mi_lrs_mm = round(h_st - c_lrs["H_miller_madow_bits"], 3)
        part1[label] = {
            "n_tokens": len(ws_l),
            "n_unique_stems": len(set(stems)),
            "H_word_bits": round(h_w, 3),
            "H_stem_uncond_bits": round(h_st, 3),
            "H_stem_given_L18": c_l,
            "H_stem_given_R18": c_r,
            "H_stem_given_L18_R18": c_lr,
            "H_stem_given_L18_R18_Slot": c_lrs,
            "MI_stem_with_L18_R18_Slot_plugin": mi_lrs_plug,
            "MI_stem_with_L18_R18_Slot_mm": mi_lrs_mm,
        }
        print(
            f"    [{label:14s} N={len(ws_l):5d}] H(Word)={h_w:.3f}b | H(Stem)={h_st:.3f}b | "
            f"H(St|L18)={c_l['H_plugin_bits']:.3f} (MM {c_l['H_miller_madow_bits']:.3f}) | "
            f"H(St|R18)={c_r['H_plugin_bits']:.3f} (MM {c_r['H_miller_madow_bits']:.3f}) | "
            f"H(St|L,R)={c_lr['H_plugin_bits']:.3f} (MM {c_lr['H_miller_madow_bits']:.3f}, OOS {c_lr['CE_5fold_oos_bits']:.3f}) | "
            f"H(St|L,R,Slot)={c_lrs['H_plugin_bits']:.3f} (MM {c_lrs['H_miller_madow_bits']:.3f}, OOS {c_lrs['CE_5fold_oos_bits']:.3f}) | "
            f"MI_consumed={mi_lrs_plug:.3f}b (MM {mi_lrs_mm:.3f}b)"
        )

    # =========================================================================
    # BUILD MS 408 ATTESTED WITHIN-WORD COUPLING TABLES (for Opt3a & Opt3b)
    # =========================================================================
    # Build from full @P (prioritizing Q20 frequencies) so every generated word is 100% attested MS 408!
    frame_to_words = defaultdict(Counter)   # (L18, R18) -> Counter(word)
    stem_to_words = defaultdict(Counter)    # stem -> Counter((L18, R18, word))
    frame_to_wlast_m = defaultdict(Counter) # (L18, R18_with_m) -> Counter(word)
    q20_set_counts = Counter(q20_flat)
    all_set_counts = Counter(all_p_ws)

    for w, cnt in all_set_counts.items():
        # Weight Q20 attested words higher so frequency ranking aligns with Q20
        wt = cnt + 5 * q20_set_counts.get(w, 0)
        l18, st, r18 = v_decomp(w)
        frame_to_words[(l18, r18)][w] += wt
        stem_to_words[st][(l18, r18, w)] += wt
        if w.endswith("m"):
            frame_to_wlast_m[l18][w] += wt

    frame_ranked_words = {fr: [w for w, _ in c.most_common()] for fr, c in frame_to_words.items()}
    # Ranked attested stems (sorted by Q20 + full corpus weight)
    attested_stems_ranked = [st for st, _ in sorted(stem_to_words.items(), key=lambda kv: -sum(kv[1].values()))]
    m_words_ranked = [w for w, _ in Counter(w for w in q20_flat if w.endswith("m")).most_common()]

    # Empirical Q20 affix probabilities & seam transitions (same as Exp1105)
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

    def run_coupled_encoder(mode: str, pt_ws: list[str], rng_l: np.random.Generator):
        slice_pt = [pt_ws[i % len(pt_ws)] for i in range(total_toks)]
        uniq_pt = [w for w, _ in Counter(slice_pt).most_common()]
        pt_rank = {w: i for i, w in enumerate(uniq_pt)}
        n_types = len(uniq_pt)

        # For Opt3b: assign each plaintext word to a unique attested MS 408 stem (cycling only if > len(attested_stems_ranked))
        enc_st = {w: attested_stems_ranked[i % len(attested_stems_ranked)] for i, w in enumerate(uniq_pt)}

        lp_out, ll_out, cipher_used = [], [], []
        # Track (cipher_word -> Counter(plaintext_word)) for optimal MAP decoding ceiling
        cw_to_pt = defaultdict(Counter)
        c_idx = 0

        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.45 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.55 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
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
                        pw = slice_pt[c_idx]; c_idx += 1
                        pl_cur = pl_base.copy()
                        if wi > 0 and seg[-1]:
                            sc = seam_pref_counts.get(seg[-1][-1])
                            if sc:
                                tot_sc = sum(sc.values()) + 1.0
                                boost = np.array([(sc.get(p, 0) + 0.15) / tot_sc for p in left18_v])
                                pl_cur = pl_cur * (boost ** 2.6)
                                pl_cur /= pl_cur.sum()
                        m_flag = (is_norm and wi == ln_len - 1 and rng_l.random() < 0.25)

                        if mode == "Opt3a_FrameFirst_Coupled":
                            p_tok = left18_v[int(rng_l.choice(len(left18_v), p=pl_cur))]
                            s_tok = right18_v[int(rng_l.choice(len(right18_v), p=pr_base))]
                            if m_flag and frame_to_wlast_m.get(p_tok):
                                cands = [w for w, _ in frame_to_wlast_m[p_tok].most_common()]
                            else:
                                cands = frame_ranked_words.get((p_tok, s_tok))
                                if not cands:
                                    cands = frame_ranked_words.get((p_tok, "<NULL>")) or m_words_ranked
                            rk = pt_rank[pw]
                            w_out = cands[rk % len(cands)]
                        elif mode == "Opt3b_StemFirst_Coupled":
                            st = enc_st[pw]
                            cands_map = stem_to_words[st]
                            items = list(cands_map.items())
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
                            chosen = items[int(rng_l.choice(len(items), p=wts))][0]
                            w_out = chosen[2]
                        else:  # Coupled Non-Linguistic Markov (no plaintext)
                            p_tok = left18_v[int(rng_l.choice(len(left18_v), p=pl_cur))]
                            s_tok = right18_v[int(rng_l.choice(len(right18_v), p=pr_base))]
                            if m_flag and frame_to_wlast_m.get(p_tok):
                                items = list(frame_to_wlast_m[p_tok].items())
                            else:
                                items = list(frame_to_words.get((p_tok, s_tok), frame_to_words[(p_tok, "<NULL>")]).items())
                            wts = np.array([c for _, c in items], dtype=float); wts /= wts.sum()
                            w_out = items[int(rng_l.choice(len(items), p=wts))][0]

                        seg.append(w_out); cipher_used.append(w_out)
                        cw_to_pt[w_out][pw] += 1
                    p_lines.append(seg); p_flat.extend(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll_out.append(l_l); lp_out.append(l_p)

        # Compute optimal MAP exact word-level decoding rate & collision rate
        map_dec = {cw: c.most_common(1)[0][0] for cw, c in cw_to_pt.items()}
        exact_hits = sum(1 for p, c in zip(slice_pt, cipher_used) if map_dec[c] == p)
        # Also stem-level MAP decoding rate (for Opt3b)
        st_to_pt = defaultdict(Counter)
        for p, c in zip(slice_pt, cipher_used):
            st_to_pt[v_decomp(c)[1]][p] += 1
        st_map = {st: c.most_common(1)[0][0] for st, c in st_to_pt.items()}
        stem_hits = sum(1 for p, c in zip(slice_pt, cipher_used) if st_map[v_decomp(c)[1]] == p)
        best_dec = max(exact_hits, stem_hits)
        dec_pct = round(100.0 * best_dec / total_toks, 2)
        coll_pct = round(100.0 - dec_pct, 2)
        return lp_out, ll_out, slice_pt, cipher_used, dec_pct, coll_pct, n_types

    # MS 408 reference
    res_ms = evaluate_7_fingerprints(q20_lp, q20_ll, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, rng)
    ms_m = res_ms["metrics"]
    print(f"\n  [MS408_StarsQ20_Real] {res_ms['score_out_of_7']}/7 [{res_ms['flags']}] | h2={ms_m['fp5_h2']:.2f} len={ms_m['fp5_len']:.2f} std={ms_m['fp5_std']:.2f}")

    # =========================================================================
    # PART 2: COUPLED-TABLE ATTESTED ENCODERS ACROSS 4 REAL LANGUAGES
    # =========================================================================
    corp_dir = ROOT / "local_data/corpora_full"
    corpora = {
        "ShanghanLun_ZH": load_hanzi_words(corp_dir / "shanghan_lun.txt"),
        "Shennong_ZH": load_hanzi_words(corp_dir / "shennong_bencao.txt"),
        "OldItalian": [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and w.isascii()],
        "LatinCelsus": [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and w.isascii()],
    }

    part2 = {}
    print("\n  [Part 2: Coupled-Table Attested Encoders (Opt3a Frame-First & Opt3b Stem-First) Across 4 Languages]")
    for lang, p_ws in corpora.items():
        for md in ["Opt3a_FrameFirst_Coupled", "Opt3b_StemFirst_Coupled"]:
            key = f"{lang}_{md}"
            lp, ll, p_seq, c_seq, dec_pct, coll_pct, n_ty = run_coupled_encoder(md, p_ws, rng)
            sc = evaluate_7_fingerprints(lp, ll, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, rng)
            inf = plaintext_info_survival(p_seq, c_seq, rng)
            mm = sc["metrics"]
            failed = [f"FP{i+1}" for i, ch in enumerate(sc["flags"]) if ch == "F"]
            part2[key] = {
                "lang": lang, "mode": md, "source_type": "Real_Corpus",
                "n_plain_types": n_ty, "H_plain_bits": round(shannon_h(p_seq), 3),
                "exact_decode_pct": dec_pct, "collision_rate_pct": coll_pct,
                "scorecard": sc, "info_survival": inf,
            }
            print(
                f"    [{key:42s}] {sc['score_out_of_7']}/7 [{sc['flags']}] Fail={','.join(failed):18s} | "
                f"Dec={dec_pct:5.1f}% Coll={coll_pct:4.1f}% Info={inf['info_survival_excess_pct']:4.1f}% | "
                f"h2={mm['fp5_h2']:.2f} len={mm['fp5_len']:.2f} c2={mm['fp3_c2']:.2f}x stZ={mm['fp1_stZ']:+.2f} afZ={mm['fp1_afZ']:+.2f} ret={mm['fp7_mi_ret_pct']:.0f}%"
            )

    # =========================================================================
    # PART 3: LOW-ENTROPY STRUCTURED RECORD SHOWDOWN (H <= 6.5 bits)
    # =========================================================================
    # 1. Authentic Real Corpus: Tangtou Gejue (rhymed Classical Chinese medical formula mnemonics)
    tangtou_ws = load_hanzi_words(corp_dir / "tangtou_gejue.txt")

    # 2. Structured Historical-Format Benchmark: Medieval Astronomical Ephemeris / Alfonsine Table
    #    (Cyclic 12 signs x 30 deg / 7 planets / 5 aspects / lunar phase codes, ~48 code tokens, H ~ 4.8-5.2b)
    def gen_ephemeris_stream(n_toks: int, rng_g: np.random.Generator) -> list[str]:
        signs = [f"S{i}" for i in range(12)]
        planets = ["SOL", "LUN", "MER", "VEN", "MAR", "JUP", "SAT"]
        degs = [f"D{i}" for i in range(15)]
        aspects = ["CONJ", "SEXT", "QUAD", "TRIN", "OPP", "NONE"]
        out_s = []
        day = 0
        while len(out_s) < n_toks:
            s_idx = (day // 30) % 12
            pl = planets[day % 7]
            dg = degs[(day * 3 + rng_g.integers(0, 2)) % 15]
            asp = aspects[int(rng_g.choice(len(aspects), p=[0.18, 0.14, 0.14, 0.16, 0.12, 0.26]))]
            out_s.extend([signs[s_idx], pl, dg, asp])
            day += 1
        return out_s[:n_toks]

    # 3. Structured Historical-Format Benchmark: Apothecary Dosage & Humoral Code Ledger
    #    (5-slot structured code: [Form(6) | Grade(8) | HerbClass(16) | Dose(8) | Target(10)] = 48 codes, H ~ 5.1b)
    def gen_apothecary_code_stream(n_toks: int, rng_g: np.random.Generator) -> list[str]:
        forms = ["DEC", "UNG", "PIL", "PUL", "SYR", "EMP"]
        grades = ["CAL1", "CAL2", "FRIG1", "FRIG2", "HUM1", "HUM2", "SICC1", "SICC2"]
        herbs = [f"HB{i}" for i in range(16)]
        doses = ["DR1", "DR2", "DR3", "UNC1", "UNC2", "SCR1", "MAN1", "QSUF"]
        targets = ["CAP", "PEC", "STO", "HEP", "REN", "MAT", "VUL", "FEB", "TUS", "DOL"]
        out_s = []
        h_cur = 0
        while len(out_s) < n_toks:
            if rng_g.random() < 0.25:
                h_cur = int(rng_g.integers(0, 16))
            out_s.extend([
                forms[int(rng_g.choice(len(forms), p=[0.28, 0.20, 0.16, 0.16, 0.12, 0.08]))],
                grades[int(rng_g.choice(len(grades), p=[0.22, 0.18, 0.16, 0.12, 0.10, 0.08, 0.08, 0.06]))],
                herbs[(h_cur + int(rng_g.integers(0, 3))) % 16],
                doses[int(rng_g.choice(len(doses), p=[0.26, 0.20, 0.14, 0.14, 0.10, 0.08, 0.05, 0.03]))],
                targets[int(rng_g.choice(len(targets), p=[0.18, 0.15, 0.14, 0.11, 0.10, 0.08, 0.08, 0.06, 0.05, 0.05]))],
            ])
        return out_s[:n_toks]

    # 4. Structured Historical-Format Benchmark: 360-Day Calendar / Computus Table (42 codes, H ~ 4.7b)
    def gen_calendar_computus_stream(n_toks: int, rng_g: np.random.Generator) -> list[str]:
        months = [f"M{i+1}" for i in range(12)]
        dom_let = ["A", "B", "C", "D", "E", "F", "G"]
        lunar = [f"L{i+1}" for i in range(15)]
        feast = ["FER", "DOM", "SAN", "VIG", "OCT", "IEJ", "SOL", "EQU"]
        out_s = []
        d = 0
        while len(out_s) < n_toks:
            out_s.extend([
                months[(d // 30) % 12],
                dom_let[d % 7],
                lunar[(d % 29) % 15],
                feast[int(rng_g.choice(len(feast), p=[0.35, 0.18, 0.15, 0.10, 0.08, 0.06, 0.04, 0.04]))],
            ])
            d += 1
        return out_s[:n_toks]

    low_ent_streams = [
        ("RealCorpus_TangtouGejue_ZH", "Real_Corpus", tangtou_ws, "Opt3b_StemFirst_Coupled"),
        ("Bench_Medieval_Ephemeris_Table", "Structured_Benchmark", gen_ephemeris_stream(total_toks, rng), "Opt3b_StemFirst_Coupled"),
        ("Bench_Apothecary_Dosage_Code", "Structured_Benchmark", gen_apothecary_code_stream(total_toks, rng), "Opt3b_StemFirst_Coupled"),
        ("Bench_Calendar_Computus_Table", "Structured_Benchmark", gen_calendar_computus_stream(total_toks, rng), "Opt3b_StemFirst_Coupled"),
        ("Bench_Coupled_NonLinguistic_Markov", "Structured_Benchmark_NoPlaintext", ["DUMMY"] * total_toks, "NonLinguistic_Coupled"),
    ]

    part3 = {}
    print("\n  [Part 3: Low-Entropy Structured Record Showdown (Real Corpus vs Structured Benchmarks)]")
    for nm, src_type, stream, md in low_ent_streams:
        lp, ll, p_seq, c_seq, dec_pct, coll_pct, n_ty = run_coupled_encoder(md, stream, rng)
        sc = evaluate_7_fingerprints(lp, ll, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, rng)
        # Also measure realized conditional H(Stem | L18, R18, Slot) on the generated Voynich-like output!
        out_decs = [v_decomp(w) for w in c_seq]
        out_slots = []
        for l_l in ll:
            for p_l in l_l:
                for li_i, ln in enumerate(p_l):
                    for wi in range(len(ln)):
                        if wi == 0:
                            out_slots.append("W0_PS" if li_i == 0 else "W0_NX")
                        elif wi == len(ln) - 1:
                            out_slots.append("Wlast")
                        else:
                            out_slots.append("Int")
        out_h_cond = cond_entropy_with_mm_and_cv(
            [d[1] for d in out_decs],
            [(d[0], d[2], sl) for d, sl in zip(out_decs, out_slots)],
            rng,
        )
        inf = plaintext_info_survival(p_seq, c_seq, rng) if md != "NonLinguistic_Coupled" else None
        mm = sc["metrics"]
        failed = [f"FP{i+1}" for i, ch in enumerate(sc["flags"]) if ch == "F"]
        h_in = round(shannon_h(p_seq), 3) if md != "NonLinguistic_Coupled" else 0.0
        part3[nm] = {
            "source_type": src_type, "mode": md,
            "n_input_types": n_ty if md != "NonLinguistic_Coupled" else 0,
            "H_input_bits": h_in,
            "exact_decode_pct": dec_pct if md != "NonLinguistic_Coupled" else None,
            "collision_rate_pct": coll_pct if md != "NonLinguistic_Coupled" else None,
            "output_H_stem_cond_LRS_plugin": out_h_cond["H_plugin_bits"],
            "output_H_stem_cond_LRS_mm": out_h_cond["H_miller_madow_bits"],
            "scorecard": sc,
            "info_survival": inf,
        }
        print(
            f"    [{nm:34s} | {src_type:20s}] {sc['score_out_of_7']}/7 [{sc['flags']}] Fail={','.join(failed):16s} | "
            f"H_in={h_in:4.2f}b Dec={str(part3[nm]['exact_decode_pct']):>5s}% OutH(St|LRS)={out_h_cond['H_plugin_bits']:.2f}b | "
            f"h2={mm['fp5_h2']:.2f} len={mm['fp5_len']:.2f} c2={mm['fp3_c2']:.2f}x stZ={mm['fp1_stZ']:+.2f} afZ={mm['fp1_afZ']:+.2f} ret={mm['fp7_mi_ret_pct']:.0f}%"
        )

    out = {
        "experiment": "Exp1107",
        "title": "Conditional Stem Capacity H(Stem|L18,R18,Slot), Coupled-Table 4-Language Loophole Closure & Low-Entropy Structured Record Showdown",
        "ms408_reference": res_ms,
        "part1_conditional_stem_capacity": part1,
        "part2_coupled_table_4langs": part2,
        "part3_low_entropy_structured_records": part3,
    }
    out_path = ROOT / "results/exp1107_conditional_stem_capacity_coupled_encoder_and_low_entropy_records.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1107()
