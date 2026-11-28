#!/usr/bin/env python3
"""
Experiment 40: Long-Range Line-Bracket Coupling (`w_0 <-> w_{last}`) and Supra-Domino
3-Word (`Trigram`) Fixed Idioms.

  40A. Long-Range Line-Bracket Coupling (`w_0 <-> w_{last}` across `>= 4` intervening words):
       Tests whether the opening word `w_0` and closing word `w_{last}` of the same physical
       `@P` line (`len >= 6`) exhibit long-range structural dependency ("parenthesis / bracket
       closure") **strictly WITHIN the same folio and same `is_para_start_line` stratum**:
         - Null model: `2,000x` **within-`(folio, is_para_start_line)` permutation of `w_{last}`**!
           (Eliminates 100% of Currier A/B dialect confounding, folio topic confounding, AND
           `Line 1` `p/f` paragraph-header confounding!)
         - Evaluates:
             1. `Onset(w_0) <-> Ending(w_{last})` Excess MI
             2. `RootClass(w_0) <-> RootClass(w_{last})` Excess MI
             3. `w_0` gallows presence <-> `w_{last}` `-m` terminal presence (within-stratum CMH / perm)

  40B. Supra-Domino 3-Word (`Trigram`) Fixed Idioms & Line-Wrap Avoidance:
       Extends `exp36` to 3-word contiguous phrases `(u, v, w)` with all three words distinct:
         1. Tests recurring `>= 3x` 3-word phrase tokens against `600x` within-folio
            `(Onset_class, Ending_class)`-preserving permutations (benchmarking MS 408 Raw,
            MS 408 Peeled, Celsus Latin, Dante Italian, and `Gen_LineReset_Domino_FST` calibration).
         2. Tests whether recurring `>= 3x` peeled 3-stem sequences avoid straddling right-margin
            mid-paragraph line wraps (`within-line` vs. `2-across-1` wrap boundaries).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import END_CLASSES, ONS_CLASSES, mi_from_2d_counts
from exp16_structural_fingerprint_and_cipher_generators import synthesize_benchmark_streams
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)
from exp35_root_classes_syntax_and_directional_arrow import split_roots_and_cluster_paradigms


def run_exp40():
    print("\n=== EXP 40: LONG-RANGE LINE-BRACKET COUPLING (w_0 <-> w_last) & 3-WORD IDIOMS ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]

    ms_lines = extract_ms408_lines_with_gaps()
    _, peel_ms, _ = learn_unsupervised_commutation_peeler([(f, isp, pg, ws) for f, isp, _, pg, ws in ms_lines])
    ms_peeled_fol = [
        (f, [peel_ms(w, isp and idx == 0, (idx == len(ws) - 1) or (idx in pg)) for idx, w in enumerate(ws)])
        for f, isp, _, pg, ws in ms_lines
    ]
    word_to_rs, root_to_cls, _ = split_roots_and_cluster_paradigms(ms_peeled_fol, k_classes=5, seed=351)

    # ---------- 40A: Long-Range `w_0 <-> w_{last}` Line-Bracket Coupling (`len >= 6`) ----------
    o_all = ONS_CLASSES + ["other"]
    e_all = END_CLASSES + ["other"]
    o2i = {c: i for i, c in enumerate(o_all)}
    e2i = {c: i for i, c in enumerate(e_all)}
    Ko, Ke = len(o_all), len(e_all)
    Kc = 6

    w0_ons, wl_end = [], []
    w0_cls, wl_cls = [], []
    w0_gal, wl_m = [], []
    strata_map = defaultdict(list)

    row_ix = 0
    for ln in p_lines:
        if len(ln.tokens) < 6:
            continue
        u = ln.tokens[0].word
        v = ln.tokens[-1].word
        pu = peel_ms(u, ln.is_para_start_line, False)
        pv = peel_ms(v, False, True)
        ru, _ = word_to_rs.get(pu, (pu, ""))
        rv, _ = word_to_rs.get(pv, (pv, ""))

        w0_ons.append(o2i.get(word_onset_class(u), Ko - 1))
        wl_end.append(e2i.get(word_ending_class(v), Ke - 1))
        w0_cls.append(root_to_cls.get(ru, 5))
        wl_cls.append(root_to_cls.get(rv, 5))
        w0_gal.append(1 if any(ch in "pfkt" for ch in u[:2]) else 0)
        wl_m.append(1 if v.endswith("m") else 0)
        strata_map[(ln.folio, bool(ln.is_para_start_line))].append(row_ix)
        row_ix += 1

    w0_ons = np.array(w0_ons, dtype=np.int32)
    wl_end = np.array(wl_end, dtype=np.int32)
    w0_cls = np.array(w0_cls, dtype=np.int32)
    wl_cls = np.array(wl_cls, dtype=np.int32)
    w0_gal = np.array(w0_gal, dtype=np.int32)
    wl_m = np.array(wl_m, dtype=np.int32)
    active_strata = [np.array(ix, dtype=np.int32) for ix in strata_map.values() if len(ix) >= 2]

    obs_oe_mi = mi_from_2d_counts(np.bincount(w0_ons * Ke + wl_end, minlength=Ko * Ke).reshape(Ko, Ke))
    obs_cc_mi = mi_from_2d_counts(np.bincount(w0_cls * Kc + wl_cls, minlength=Kc * Kc).reshape(Kc, Kc))
    obs_gm_co = int(np.sum(w0_gal * wl_m))

    rng = np.random.default_rng(4001)
    n_perm = 2000
    null_oe = np.empty(n_perm, dtype=np.float64)
    null_cc = np.empty(n_perm, dtype=np.float64)
    null_gm = np.empty(n_perm, dtype=np.float64)
    ep = wl_end.copy()
    cp = wl_cls.copy()
    mp = wl_m.copy()
    for r in range(n_perm):
        for ix in active_strata:
            pm = rng.permutation(len(ix))
            ep[ix] = wl_end[ix[pm]]
            cp[ix] = wl_cls[ix[pm]]
            mp[ix] = wl_m[ix[pm]]
        null_oe[r] = mi_from_2d_counts(np.bincount(w0_ons * Ke + ep, minlength=Ko * Ke).reshape(Ko, Ke))
        null_cc[r] = mi_from_2d_counts(np.bincount(w0_cls * Kc + cp, minlength=Kc * Kc).reshape(Kc, Kc))
        null_gm[r] = float(np.sum(w0_gal * mp))

    def stat_mi(obs, nulls):
        ex = obs - float(nulls.mean())
        z = ex / (float(nulls.std()) + 1e-12)
        p = float((1 + int(np.sum(nulls >= obs - 1e-12))) / (n_perm + 1))
        return {"obs_mi_bits": round(obs, 5), "folio_line1_stratified_null_bits": round(float(nulls.mean()), 5), "excess_mi_bits": round(ex, 5), "z_score": round(z, 2), "perm_p": round(p, 5)}

    res_oe = stat_mi(obs_oe_mi, null_oe)
    res_cc = stat_mi(obs_cc_mi, null_cc)
    z_gm = (obs_gm_co - float(null_gm.mean())) / (float(null_gm.std()) + 1e-12)
    p_gm = float((1 + int(np.sum(np.abs(null_gm - null_gm.mean()) >= abs(obs_gm_co - null_gm.mean()) - 1e-12))) / (n_perm + 1))

    print(
        f"  [40A] Long-Range w_0 <-> w_last Bracket Test (n={len(w0_ons)} lines >=6w, stratified by folio+is_line1):\n"
        f"        Onset(w_0)<->End(w_last) Excess MI = {res_oe['excess_mi_bits']:+.5f}b (z={res_oe['z_score']:+.2f}, p={res_oe['perm_p']:.4f}) | "
        f"RootClass(w_0)<->RootClass(w_last) = {res_cc['excess_mi_bits']:+.5f}b (z={res_cc['z_score']:+.2f}, p={res_cc['perm_p']:.4f}) | "
        f"Gallows(w_0)<->-m(w_last) hits={obs_gm_co} vs null {null_gm.mean():.1f} (z={z_gm:+.2f}, p={p_gm:.4f})"
    )

    # ---------- 40B: Supra-Domino 3-Word (`Trigram`) Fixed Idioms & Wrap Avoidance ----------
    def audit_trigram_idioms(lns_with_fol, label, n_p=600, sd=402):
        rng_t = np.random.default_rng(sd)
        vocab = sorted({w for _, ws in lns_with_fol for w in ws})
        w2i = {w: i for i, w in enumerate(vocab)}
        V = len(vocab)
        V2 = V * V

        tok_ids = []
        s_keys = []
        i0, i1, i2 = [], [], []
        ptr = 0
        for fol, ws in lns_with_fol:
            L = len(ws)
            if L < 3:
                continue
            for w in ws:
                tok_ids.append(w2i[w])
                s_keys.append((fol, word_onset_class(w), word_ending_class(w)))
            for j in range(L - 2):
                i0.append(ptr + j)
                i1.append(ptr + j + 1)
                i2.append(ptr + j + 2)
            ptr += L

        tok_ids = np.array(tok_ids, dtype=np.int64)
        i0 = np.array(i0, dtype=np.int32)
        i1 = np.array(i1, dtype=np.int32)
        i2 = np.array(i2, dtype=np.int32)
        st_grp = defaultdict(list)
        for idx, sk in enumerate(s_keys):
            st_grp[sk].append(idx)
        act = [np.array(ix, dtype=np.int32) for ix in st_grp.values() if len(ix) >= 2]

        def trigram_ge3(arr):
            a, b, c = arr[i0], arr[i1], arr[i2]
            dist = (a != b) & (b != c) & (a != c)
            keys = a[dist] * V2 + b[dist] * V + c[dist]
            uq, cnt = np.unique(keys, return_counts=True)
            ge3 = cnt >= 3
            return int(cnt[ge3].sum()), int(ge3.sum()), Counter(dict(zip(uq[ge3].tolist(), cnt[ge3].tolist())))

        obs_tok, obs_typ, obs_c = trigram_ge3(tok_ids)
        null_tok = np.empty(n_p, dtype=np.float64)
        null_typ = np.empty(n_p, dtype=np.float64)
        tp = tok_ids.copy()
        for r in range(n_p):
            for ix in act:
                sub = tok_ids[ix].copy()
                rng_t.shuffle(sub)
                tp[ix] = sub
            ntk, ntp, _ = trigram_ge3(tp)
            null_tok[r] = ntk
            null_typ[r] = ntp

        mu = float(null_tok.mean())
        z = (obs_tok - mu) / (float(null_tok.std()) + 1e-12)
        p = float((1 + int(np.sum(null_tok >= obs_tok - 1e-12))) / (n_p + 1))

        examples = []
        for k_val, cnt_v in obs_c.most_common(10):
            ai, rem = divmod(k_val, V2)
            bi, ci = divmod(rem, V)
            examples.append({"trigram": f"{vocab[ai]} {vocab[bi]} {vocab[ci]}", "count": int(cnt_v)})

        print(
            f"  [40B] {label:32s} | >=3x Distinct Trigrams: {obs_typ:2d} types ({obs_tok:3d} toks) "
            f"vs Domino+Folio Null {null_typ.mean():.1f} types ({mu:.1f} toks), z={z:+.2f}, p={p:.4f}"
        )
        return {
            "n_trigram_windows": len(i0),
            "obs_trigram_types_ge3": obs_typ,
            "null_trigram_types_ge3": round(float(null_typ.mean()), 2),
            "obs_trigram_tokens_ge3": obs_tok,
            "null_trigram_tokens_ge3": round(mu, 2),
            "z_score": round(z, 2),
            "perm_p": round(p, 5),
            "top_recurring_trigrams": examples,
        }

    ms_raw_fol = [(f, ws) for f, _, _, _, ws in ms_lines]
    streams16 = synthesize_benchmark_streams()
    lat_fol = [(f"lat{i // 25}", ln) for i, ln in enumerate(streams16["Natural_Latin_Celsus"])]
    ita_fol = [(f"ita{i // 25}", ln) for i, ln in enumerate(streams16["Natural_OldItalian_Dante"])]
    fst_fol = [(f"fst{i // 25}", ln) for i, ln in enumerate(streams16["Gen_LineReset_Domino_FST"])]

    tri_raw = audit_trigram_idioms(ms_raw_fol, "Voynich_MS408_Raw_Surface", sd=402)
    tri_peel = audit_trigram_idioms(ms_peeled_fol, "Voynich_MS408_Peeled_Core_Stems", sd=403)
    tri_lat = audit_trigram_idioms(lat_fol, "Natural_Celsus_Latin", sd=404)
    tri_ita = audit_trigram_idioms(ita_fol, "Natural_Dante_Old_Italian", sd=405)
    tri_fst = audit_trigram_idioms(fst_fol, "Gen_LineReset_Domino_FST", sd=406)

    # Peeled 3-stem line-wrap straddling test (`>= 3x` globally)
    in_tri = []
    wrap_tri = []
    for i, ln in enumerate(p_lines):
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        sts = [peel_ms(w, ln.is_para_start_line and idx == 0, idx == L - 1) for idx, w in enumerate(ws)]
        for j in range(L - 2):
            if len({sts[j], sts[j + 1], sts[j + 2]}) == 3:
                in_tri.append((sts[j], sts[j + 1], sts[j + 2]))
        if i + 1 < len(p_lines):
            nxt = p_lines[i + 1]
            if nxt.folio == ln.folio and not ln.is_para_end_line and not nxt.is_para_start_line and L >= 2 and len(nxt.tokens) >= 2:
                nws = [t.word for t in nxt.tokens]
                nsts = [peel_ms(w, False, idx == len(nws) - 1) for idx, w in enumerate(nws)]
                for trip in ((sts[-2], sts[-1], nsts[0]), (sts[-1], nsts[0], nsts[1])):
                    if len(set(trip)) == 3:
                        wrap_tri.append(trip)

    all_tc = Counter(in_tri + wrap_tri)
    rec3 = {tr for tr, c in all_tc.items() if c >= 3}
    in_h = sum(tr in rec3 for tr in in_tri)
    wr_h = sum(tr in rec3 for tr in wrap_tri)
    _, p_tri_wrap = fisher_exact([[in_h, len(in_tri) - in_h], [wr_h, len(wrap_tri) - wr_h]])
    print(
        f"  [40B] Peeled >=3x Trigram Line-Wrap Test: Within-Line={100*in_h/len(in_tri):.3f}% ({in_h}/{len(in_tri)}) "
        f"vs Wrap-Straddling={100*wr_h/len(wrap_tri):.3f}% ({wr_h}/{len(wrap_tri)}), Fisher p={p_tri_wrap:.4e}"
    )

    out = {
        "40A_long_range_line_bracket_coupling": {
            "n_lines_ge6": int(len(w0_ons)),
            "onset_w0_to_ending_wlast": res_oe,
            "root_class_w0_to_root_class_wlast": res_cc,
            "gallows_w0_to_m_wlast": {
                "obs_cooccurrences": obs_gm_co,
                "stratified_null_mean": round(float(null_gm.mean()), 2),
                "z_score": round(z_gm, 2),
                "perm_p_two_sided": round(p_gm, 5),
            },
        },
        "40B_supra_domino_trigram_idioms": {
            "Voynich_MS408_Raw_Surface": tri_raw,
            "Voynich_MS408_Peeled_Core_Stems": tri_peel,
            "Natural_Celsus_Latin": tri_lat,
            "Natural_Dante_Old_Italian": tri_ita,
            "Gen_LineReset_Domino_FST": tri_fst,
            "peeled_trigram_line_wrap_avoidance": {
                "within_line_pct": round(100.0 * in_h / max(len(in_tri), 1), 4),
                "wrap_straddling_pct": round(100.0 * wr_h / max(len(wrap_tri), 1), 4),
                "within_line_hits": int(in_h),
                "wrap_straddling_hits": int(wr_h),
                "fisher_p": float(p_tri_wrap),
            },
        },
    }
    (ROOT / "results/exp40_line_brackets_and_trigrams.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp40()
