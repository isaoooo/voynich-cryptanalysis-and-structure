#!/usr/bin/env python3
"""
Exp956 ([Hole L3-1]): Untuned Out-of-Sample Dual Stress Test of Exp953's
Unified 4-Component Model — Rare->Rare Clustering & Cross-Paragraph Echo Reset
==============================================================================
Exp953 achieved 9/9 tight horizontal + vertical matches AND predicted untuned
OOS Left-Prefix over-inflection (66.5% vs MS 408 62.5%).

Honest adversarial OOS stress test (ZERO parameter changes to Exp953):
  OOS-1 (Horizontal Rare Clumping, Exp924): On non-destructive Min-2 stripped
         streams, do non-Top-50 `Rare -> Rare` within-line bigrams cluster
         above independence (`OR` and Fisher p)? Real MS 408 has strong
         `Rare -> Rare` clumping (`OR ~ 1.3-1.4`).
  OOS-2 (Vertical Cross-Paragraph Boundary Reset, Exp886): On same-folio
         consecutive paragraphs, does `last line of P_k -> Line 0 / Line 1 of
         P_{k+1}` drop cleanly below within-paragraph body-line `Lev<=1` echo?

If Exp953 misses either untouched OOS test, we report the gap honestly.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp938_nondestructive_min2glyph_strip_zipf_and_word_order_recheck import (
    MIN_SUFS,
)
from exp939_slot_conditioned_pure_local_order_vs_1d_marginal_slot_null import (
    slot_bin,
)
from exp951_calibrated_3layer_probe_adversarial_stress_test_line0_and_lev1_echo import (
    line_lev1_hit_rate,
)


def rare_to_rare_or(lines_stripped: list[list[str]]) -> dict:
    cnt = Counter(w for l in lines_stripped for w in l)
    top50 = {w for w, _ in cnt.most_common(50)}
    rr = rc = cr = cc = 0
    for l in lines_stripped:
        for a, b in zip(l, l[1:]):
            ra = a not in top50
            rb = b not in top50
            if ra and rb:
                rr += 1
            elif ra and not rb:
                rc += 1
            elif not ra and rb:
                cr += 1
            else:
                cc += 1
    od, p = fisher_exact([[rr, rc], [cr, cc]])
    return {
        "RR": rr,
        "RC": rc,
        "CR": cr,
        "CC": cc,
        "rare_to_rare_or": round(float(od), 3),
        "fisher_p": float(f"{p:.3e}"),
    }


def cross_para_reset_stats(folio_paras: dict[str, list[list[list[str]]]]) -> dict:
    body_adj = []
    cross_l0 = []
    cross_l1 = []
    for fol, plist in folio_paras.items():
        for p in plist:
            if len(p) >= 3:
                for i in range(1, len(p) - 1):
                    body_adj.append(line_lev1_hit_rate(p[i], p[i + 1]))
        for pi in range(len(plist) - 1):
            p_prev = plist[pi]
            p_next = plist[pi + 1]
            if not p_prev or not p_next:
                continue
            cross_l0.append(line_lev1_hit_rate(p_prev[-1], p_next[0]))
            if len(p_next) >= 2:
                cross_l1.append(line_lev1_hit_rate(p_prev[-1], p_next[1]))
    m_bd = float(np.mean(body_adj))
    m_c0 = float(np.mean(cross_l0))
    m_c1 = float(np.mean(cross_l1))
    return {
        "n_body_adj": len(body_adj),
        "n_cross_para": len(cross_l0),
        "body_adj_pct": round(m_bd, 2),
        "cross_para_to_l0_pct": round(m_c0, 2),
        "cross_para_to_l1_pct": round(m_c1, 2),
        "drop_body_to_cross_l0_pp": round(m_c0 - m_bd, 2),
        "drop_body_to_cross_l1_pp": round(m_c1 - m_bd, 2),
    }


def run_exp956() -> dict:
    print("=== Exp956 ([Hole L3-1]): Untuned OOS Dual Stress Test of Exp953 4-Component Model ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    real_fol_paras = defaultdict(list)
    paras_meta = []
    cur_meta = None
    cur_p = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_p:
                real_fol_paras[cur_meta[0]].append(cur_p)
                paras_meta.append((*cur_meta, [len(ws) for ws in cur_p]))
                cur_p = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        meta = (r.folio, r.section)
        if cur_meta is None or r.folio != cur_meta[0] or r.is_para_start_line:
            if cur_p:
                real_fol_paras[cur_meta[0]].append(cur_p)
                paras_meta.append((*cur_meta, [len(ws) for ws in cur_p]))
            cur_p = [ws]
            cur_meta = meta
        else:
            cur_p.append(ws)
    if cur_p:
        real_fol_paras[cur_meta[0]].append(cur_p)
        paras_meta.append((*cur_meta, [len(ws) for ws in cur_p]))

    # Non-destructive strip helper
    def strip_nd_lines(all_lines: list[list[str]]) -> list[list[str]]:
        cnt = Counter(w for l in all_lines for w in l)
        att5 = {w for w, c in cnt.items() if c >= 5 and len(w) >= 2}
        out_l = []
        for l in all_lines:
            nl = []
            for w in l:
                rem = w
                for p in ("s", "d", "y", "t", "p", "r", "l", "f"):
                    if rem.startswith(p) and len(rem) - 1 >= 2 and rem[1:] in att5:
                        rem = rem[1:]
                        break
                for s in MIN_SUFS:
                    if rem.endswith(s) and len(rem) - len(s) >= 2:
                        rem = rem[: -len(s)]
                        break
                nl.append(rem)
            out_l.append(nl)
        return out_l

    real_lines = [l for plist in real_fol_paras.values() for p in plist for l in p]
    real_nd = strip_nd_lines(real_lines)
    oos1_real = rare_to_rare_or(real_nd)
    oos2_real = cross_para_reset_stats(real_fol_paras)

    # Generate Exp953 Unified 4-Component Model with ZERO parameter changes
    rng = np.random.default_rng(953)
    carriers = [f"k{a}{b}" for a in "aeo" for b in "lrcdtnkshpfmvyqwxz"][:50]
    ranks = np.arange(1, 51, dtype=float)
    base_p = 1.0 / (ranks ** 1.42)
    base_p /= base_p.sum()
    slot_centers = np.linspace(0.2, 3.8, 50)
    rng.shuffle(slot_centers)
    slot_probs = {sb: (base_p * np.exp(-0.20 * ((slot_centers - sb) ** 2))) for sb in range(5)}
    for sb in slot_probs:
        slot_probs[sb] /= slot_probs[sb].sum()
    succ_map = {carriers[i]: carriers[(i + 1) % 50] for i in range(50)}
    rare_pool = [f"r{i:04d}" for i in range(3600)]
    rr = np.arange(1, 3601, dtype=float)
    rare_p = 1.0 / (rr ** 1.05)
    rare_p /= rare_p.sum()
    folios_all = sorted({f for f, _, _ in paras_meta})
    folio_topics = {
        f: [rare_pool[int(idx)] for idx in rng.choice(3600, size=10, replace=False, p=rare_p)]
        for f in folios_all
    }
    header_pool = [f"h{i:04d}" for i in range(800)]
    sufs_mid = ["y", "y", "y", "r", "r", "l", "in", "dy"]
    sufs_end = ["m", "y", "y", "r", "l"]

    gen_fol_paras = defaultdict(list)
    gen_lines = []
    for fol, sec, ll_list in paras_meta:
        para_words = []
        ftopic = folio_topics[fol]
        prev_body_stems = []
        for li, nw in enumerate(ll_list):
            lw = []
            ls = []
            prev_end = None
            prev_car = None
            for wi in range(nw):
                sb = slot_bin(wi, nw)
                if li == 0 and rng.random() < 0.16:
                    st = header_pool[int(rng.integers(0, len(header_pool)))]
                    prev_car = None
                elif li >= 2 and prev_body_stems and rng.random() < 0.055:
                    st = prev_body_stems[int(rng.integers(0, len(prev_body_stems)))]
                    prev_car = st if st in succ_map else None
                else:
                    rare_prob = 0.38 if (li == 0 or wi == 0 or wi == nw - 1) else 0.26
                    if rng.random() < rare_prob:
                        if rng.random() < 0.105:
                            st = ftopic[int(rng.integers(0, len(ftopic)))]
                        else:
                            st = rare_pool[int(rng.choice(3600, p=rare_p))]
                            if rng.random() < 0.40:
                                st = st + "x"
                        prev_car = None
                    else:
                        if prev_car is not None and rng.random() < 0.13:
                            st = succ_map[prev_car]
                        else:
                            st = carriers[int(rng.choice(50, p=slot_probs[sb]))]
                        prev_car = st
                if li == 0 and wi == 0:
                    pre = "p" if rng.random() < 0.45 else ("f" if rng.random() < 0.25 else "t")
                elif wi == 0:
                    pre = "s" if rng.random() < 0.45 else ("d" if rng.random() < 0.30 else "")
                elif prev_end == "y":
                    pre = "s" if rng.random() < 0.36 else ("d" if rng.random() < 0.26 else ("r" if rng.random() < 0.16 else ""))
                elif prev_end == "r":
                    pre = "" if rng.random() < 0.85 else "o"
                else:
                    pre = "d" if rng.random() < 0.12 else ""
                suf = sufs_end[int(rng.integers(0, len(sufs_end)))] if wi == nw - 1 else sufs_mid[int(rng.integers(0, len(sufs_mid)))]
                w = pre + st + suf
                lw.append(w)
                ls.append(st)
                prev_end = w[-1]
            gen_lines.append(lw)
            para_words.append(lw)
            if li >= 1:
                prev_body_stems = ls
        gen_fol_paras[fol].append(para_words)

    gen_nd = strip_nd_lines(gen_lines)
    oos1_gen = rare_to_rare_or(gen_nd)
    oos2_gen = cross_para_reset_stats(gen_fol_paras)

    print(
        f"  [OOS-1 Rare->Rare Clumping] MS408 OR={oos1_real['rare_to_rare_or']:.3f} (p={oos1_real['fisher_p']:.2e}) | "
        f"4-Comp OR={oos1_gen['rare_to_rare_or']:.3f} (p={oos1_gen['fisher_p']:.2e})"
    )
    print(
        f"  [OOS-2 Cross-Para Reset]    MS408 Body={oos2_real['body_adj_pct']:.2f}% -> CrossL0={oos2_real['cross_para_to_l0_pct']:.2f}% ({oos2_real['drop_body_to_cross_l0_pp']:+.2f}pp), "
        f"CrossL1={oos2_real['cross_para_to_l1_pct']:.2f}% ({oos2_real['drop_body_to_cross_l1_pp']:+.2f}pp)"
    )
    print(
        f"                              4-Comp Body={oos2_gen['body_adj_pct']:.2f}% -> CrossL0={oos2_gen['cross_para_to_l0_pct']:.2f}% ({oos2_gen['drop_body_to_cross_l0_pp']:+.2f}pp), "
        f"CrossL1={oos2_gen['cross_para_to_l1_pct']:.2f}% ({oos2_gen['drop_body_to_cross_l1_pp']:+.2f}pp)"
    )

    out = {
        "experiment": "Exp956_Unified_4Comp_Untuned_OOS_Dual_Stress_Test_RareClump_and_ParaReset",
        "oos1_rare_to_rare_clumping": {
            "ms408": oos1_real,
            "model_4comp": oos1_gen,
        },
        "oos2_cross_para_vertical_reset": {
            "ms408": oos2_real,
            "model_4comp": oos2_gen,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp956_unified_4comp_untuned_oos_dual_stress_test_rareclump_and_parareset.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp956()
