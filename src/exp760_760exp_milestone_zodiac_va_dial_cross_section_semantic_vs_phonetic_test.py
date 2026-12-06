#!/usr/bin/env python3
"""
Exp760 (Core Bet — 760-Experiment Milestone): Direct Cross-Section Transfer of
the Zodiac Solar-Declination V:a <-> V:e Dial to Prose & Diagrams (Layer 3-4)
=============================================================================
Using strictly vowel-neutral pre-vowel bases (from Exp758, zero V:a/V:e leakage
into the base, e.g., otar/otey -> ot, okaiin/okedy -> ok, char/chey -> ch):
  Test 1 (Zodiac @Lz -> Prose Base V:a% Transfer): Does each vowel-neutral
         base's V:a% in Zodiac @Lz predict its V:a% in prose?
  Test 2 (Same-Base V:a vs V:e Minimal-Pair Functional Split in Prose & Labels):
         Across vowel-neutral bases appearing >=10x with V:a AND >=10x with V:e,
         test paired shifts on line position, W_last, w_0, paragraph position,
         right P:qo, and diagram-label (@L) enrichment.
  Test 3 (Folio-Level |Delta V:a| vs Content-Stem Topic Distance | FolioOrder):
         Inside Herbal_A, Herbal_B, Balneo, and Stars, does |Delta V:a| track
         content-stem TF-IDF topic distance after controlling folio order?
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr, t as t_dist, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp739_unified_2x2_elemental_humoral_axis_test_across_4_sections import axis_scores
from exp758_zodiac_lz_vs_cc_same_folio_stem_vowel_flip_audit import va_ve_base_and_tag


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    r_xy, _ = spearmanr(x, y)
    r_xz, _ = spearmanr(x, z)
    r_yz, _ = spearmanr(y, z)
    denom = np.sqrt(max((1.0 - r_xz ** 2) * (1.0 - r_yz ** 2), 1e-12))
    r_p = float((r_xy - r_xz * r_yz) / denom)
    n = len(x)
    t_stat = r_p * np.sqrt(max(n - 3, 1) / max(1.0 - r_p ** 2, 1e-12))
    p_val = float(2.0 * t_dist.sf(abs(t_stat), df=max(n - 3, 1)))
    return r_p, p_val


def run_exp760() -> dict:
    print("=== Exp760 (760-Exp Milestone Core Bet): Zodiac V:a Dial Cross-Section Layer 3-4 Audit ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    zod_fols = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"}

    zod_base_ae = defaultdict(lambda: [0, 0])
    lab_base_ae = defaultdict(lambda: [0, 0])
    prose_base_ae = defaultdict(lambda: [0, 0])
    curb_base_stats = defaultdict(lambda: {"A": [], "E": []})
    cura_base_stats = defaultdict(lambda: {"A": [], "E": []})

    fol_words = defaultdict(list)
    fol_sec = {}
    all_stems = Counter()

    fol_paras = defaultdict(list)
    cur_para = []
    prev_fol = None
    for r in lines:
        if r.folio in zod_fols and r.locus_type.endswith("Lz"):
            for t in r.tokens:
                b, tg = va_ve_base_and_tag(t.word)
                if tg in ("A", "E"):
                    zod_base_ae[b][0 if tg == "A" else 1] += 1
        if r.locus_class == "L":
            for t in r.tokens:
                b, tg = va_ve_base_and_tag(t.word)
                if tg in ("A", "E"):
                    lab_base_ae[b][0 if tg == "A" else 1] += 1
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            fol_sec[r.folio] = sec
            ws = [t.word for t in r.tokens]
            fol_words[r.folio].extend(ws)
            for w in ws:
                all_stems[ms_split(w)[0]] += 1
            if r.folio != prev_fol or r.locus_type.endswith("P0"):
                if cur_para:
                    fol_paras[prev_fol].append(cur_para)
                cur_para = [ws]
                prev_fol = r.folio
            else:
                cur_para.append(ws)
    if cur_para and prev_fol:
        fol_paras[prev_fol].append(cur_para)

    for fol, paras in fol_paras.items():
        lang = meta.get(fol, {}).get("L", "?")
        target = curb_base_stats if lang == "B" else (cura_base_stats if lang == "A" else None)
        for p in paras:
            n_ln = len(p)
            for li, ws in enumerate(p):
                pq = li / max(n_ln - 1, 1) if n_ln > 1 else 0.5
                L = len(ws)
                for wi, w in enumerate(ws):
                    b, tg = va_ve_base_and_tag(w)
                    if tg not in ("A", "E"):
                        continue
                    prose_base_ae[b][0 if tg == "A" else 1] += 1
                    if target is not None and L >= 3:
                        pos = wi / (L - 1)
                        is_w0 = 1.0 if wi == 0 else 0.0
                        is_wl = 1.0 if wi == L - 1 else 0.0
                        r_qo = 1.0 if (wi + 1 < L and ws[wi + 1].startswith("qo")) else 0.0
                        target[b][tg].append((pos, is_w0, is_wl, pq, r_qo))

    # --- TEST 1: Zodiac @Lz -> Prose Vowel-Neutral Base V:a% Transfer ---
    t1_z, t1_p = [], []
    for b, (za, ze) in zod_base_ae.items():
        pa, pe = prose_base_ae[b]
        if za + ze >= 3 and pa + pe >= 10:
            t1_z.append(100.0 * za / (za + ze))
            t1_p.append(100.0 * pa / (pa + pe))
    r_t1, p_t1 = spearmanr(t1_z, t1_p) if len(t1_z) >= 5 else (0.0, 1.0)

    # --- TEST 2: Same-Base V:a vs V:e Minimal-Pair Functional Split ---
    def eval_minpairs(stats_dict, min_n=10):
        pos_d, w0_d, wl_d, pq_d, rqo_d = [], [], [], [], []
        for b, d in stats_dict.items():
            if len(d["A"]) >= min_n and len(d["E"]) >= min_n:
                a_arr = np.array(d["A"])
                e_arr = np.array(d["E"])
                pos_d.append(float(a_arr[:, 0].mean() - e_arr[:, 0].mean()))
                w0_d.append(float(100.0 * (a_arr[:, 1].mean() - e_arr[:, 1].mean())))
                wl_d.append(float(100.0 * (a_arr[:, 2].mean() - e_arr[:, 2].mean())))
                pq_d.append(float(a_arr[:, 3].mean() - e_arr[:, 3].mean()))
                rqo_d.append(float(100.0 * (a_arr[:, 4].mean() - e_arr[:, 4].mean())))
        out = {"n_bases": len(pos_d)}
        for name, arr in [("pos", pos_d), ("w0_pp", w0_d), ("wlast_pp", wl_d), ("para_q", pq_d), ("right_qo_pp", rqo_d)]:
            nz = [x for x in arr if abs(x) > 1e-9]
            pval = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
            out[name] = {"mean_diff": round(float(np.mean(arr)), 4) if arr else 0.0, "p": pval}
        return out

    t2_curb = eval_minpairs(curb_base_stats, min_n=10)
    t2_cura = eval_minpairs(cura_base_stats, min_n=5)

    # Same-base diagram-label (@L) enrichment of V:a vs V:e
    la_tot = le_tot = pa_tot = pe_tot = 0
    lab_pair_diffs = []
    for b, (la, le) in lab_base_ae.items():
        pa, pe = prose_base_ae[b]
        if la + le >= 3 and pa + pe >= 10:
            la_tot += la
            le_tot += le
            pa_tot += pa
            pe_tot += pe
            lab_pair_diffs.append(100.0 * la / (la + le) - 100.0 * pa / (pa + pe))
    or_lab_va, p_lab_va = fisher_exact([[la_tot, le_tot], [pa_tot, pe_tot]])
    nz_lp = [x for x in lab_pair_diffs if abs(x) > 1e-9]
    p_lab_wilc = float(wilcoxon(nz_lp).pvalue) if len(nz_lp) >= 5 else 1.0

    # --- TEST 3: Folio-Level |Delta V:a| vs Content-Stem Topic Distance Controlling Folio Order ---
    top30 = {w for w, _ in all_stems.most_common(30)}
    all_fols_ordered = sorted(fol_words.keys())
    fol_order_idx = {f: i for i, f in enumerate(all_fols_ordered)}

    t3_sections = {}
    for sec in ("Herbal_A", "Herbal_B", "Balneo", "Stars"):
        s_fols = [f for f in all_fols_ordered if fol_sec.get(f) == sec and len(fol_words[f]) >= 40]
        vocab = Counter()
        f_va = {}
        f_cnt = {}
        for f in s_fols:
            f_va[f] = axis_scores(fol_words[f])[0]
            c = Counter(ms_split(w)[0] for w in fol_words[f] if ms_split(w)[0] not in top30 and len(ms_split(w)[0]) >= 3)
            f_cnt[f] = c
            for k in c:
                vocab[k] += 1
        kept = [k for k, df in vocab.items() if df >= 2]
        k_idx = {k: i for i, k in enumerate(kept)}
        idf = np.array([np.log((len(s_fols) + 1) / (vocab[k] + 1)) + 1.0 for k in kept])
        vecs = {}
        for f in s_fols:
            v = np.zeros(len(kept))
            for k, cnt in f_cnt[f].items():
                if k in k_idx:
                    v[k_idx[k]] = cnt * idf[k_idx[k]]
            norm = np.linalg.norm(v)
            vecs[f] = v / norm if norm > 0 else v

        d_va, d_top, d_ord = [], [], []
        for i in range(len(s_fols)):
            for j in range(i + 1, len(s_fols)):
                f1, f2 = s_fols[i], s_fols[j]
                d_va.append(abs(f_va[f1] - f_va[f2]))
                d_top.append(1.0 - float(np.dot(vecs[f1], vecs[f2])))
                d_ord.append(abs(fol_order_idx[f1] - fol_order_idx[f2]))
        d_va = np.array(d_va)
        d_top = np.array(d_top)
        d_ord = np.array(d_ord)
        r_raw, p_raw = spearmanr(d_va, d_top)
        r_part, p_part = partial_spearman(d_va, d_top, d_ord)
        t3_sections[sec] = {
            "n_folios": len(s_fols),
            "n_pairs": len(d_va),
            "raw_r": round(float(r_raw), 4),
            "raw_p": float(p_raw),
            "partial_r_ctrl_order": round(float(r_part), 4),
            "partial_p_ctrl_order": float(p_part),
        }

    print(f"  Test 1 (Zodiac @Lz -> Prose Base V:a% Transfer, n={len(t1_z)} bases): Spearman r={r_t1:+.4f} (p={p_t1:.4f})")
    print(f"  Test 2A (Currier B Same-Base V:a - V:e, n={t2_curb['n_bases']} bases): pos={t2_curb['pos']['mean_diff']:+.4f} (p={t2_curb['pos']['p']:.2e}) | W_last={t2_curb['wlast_pp']['mean_diff']:+.1f}pp (p={t2_curb['wlast_pp']['p']:.2e}) | w_0={t2_curb['w0_pp']['mean_diff']:+.1f}pp (p={t2_curb['w0_pp']['p']:.2e}) | para_q={t2_curb['para_q']['mean_diff']:+.4f} (p={t2_curb['para_q']['p']:.3f}) | right_qo={t2_curb['right_qo_pp']['mean_diff']:+.1f}pp (p={t2_curb['right_qo_pp']['p']:.2e})")
    print(f"  Test 2B (Currier A Same-Base V:a - V:e, n={t2_cura['n_bases']} bases): pos={t2_cura['pos']['mean_diff']:+.4f} (p={t2_cura['pos']['p']:.2e}) | W_last={t2_cura['wlast_pp']['mean_diff']:+.1f}pp (p={t2_cura['wlast_pp']['p']:.2e}) | para_q={t2_cura['para_q']['mean_diff']:+.4f} (p={t2_cura['para_q']['p']:.3f})")
    print(f"  Test 2C (Same-Base @L Diagram vs Prose V:a, n={len(lab_pair_diffs)} bases): mean diff={np.mean(lab_pair_diffs):+.1f}pp (Wilc p={p_lab_wilc:.2e}) | Pooled OR={or_lab_va:.2f} (p={p_lab_va:.2e})")
    print("  Test 3 (Folio |Delta V:a| vs Content-Stem Topic Distance | FolioOrder):")
    for sec, v in t3_sections.items():
        print(f"    {sec:10s} (n={v['n_folios']:2d}): raw r={v['raw_r']:+.4f} (p={v['raw_p']:.2e}) | partial|order r={v['partial_r_ctrl_order']:+.4f} (p={v['partial_p_ctrl_order']:.2e})")

    n_sec_topic_sig = sum(1 for v in t3_sections.values() if v["partial_r_ctrl_order"] > 0.05 and v["partial_p_ctrl_order"] < 0.05)

    res = {
        "experiment": "Exp760_760Exp_Milestone_Zodiac_Va_Dial_Cross_Section_Layer3_4_Audit",
        "test1_zodiac_to_prose_base_transfer": {
            "n_shared_bases": len(t1_z),
            "spearman_r": round(float(r_t1), 4),
            "p": float(p_t1),
        },
        "test2_same_base_minimal_pairs": {
            "currier_B": t2_curb,
            "currier_A": t2_cura,
            "diagram_vs_prose_same_base": {
                "n_bases": len(lab_pair_diffs),
                "mean_diff_pp": round(float(np.mean(lab_pair_diffs)), 2) if lab_pair_diffs else 0.0,
                "wilcoxon_p": p_lab_wilc,
                "pooled_or": round(float(or_lab_va), 3),
                "pooled_fisher_p": float(p_lab_va),
            },
        },
        "test3_folio_va_vs_topic_distance": t3_sections,
        "summary": {
            "t1_zod_prose_r": round(float(r_t1), 4),
            "t1_zod_prose_p": float(p_t1),
            "t2_curb_pos_diff": t2_curb["pos"]["mean_diff"],
            "t2_curb_pos_p": t2_curb["pos"]["p"],
            "t2_curb_wlast_pp": t2_curb["wlast_pp"]["mean_diff"],
            "t2_curb_wlast_p": t2_curb["wlast_pp"]["p"],
            "t2_lab_vs_prose_or": round(float(or_lab_va), 3),
            "t2_lab_vs_prose_p": float(p_lab_va),
            "t3_n_sec_topic_sig": n_sec_topic_sig,
            "t3_herbalA_partial_r": t3_sections["Herbal_A"]["partial_r_ctrl_order"],
            "t3_stars_partial_r": t3_sections["Stars"]["partial_r_ctrl_order"],
        },
    }
    out = ROOT / "results/exp760_760exp_milestone_zodiac_va_dial_cross_section_semantic_vs_phonetic_test.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp760()
