#!/usr/bin/env python3
"""
Exp953 ([Hole L3-1]): Unified 4-Component Constructive Sufficiency Test
(Horizontal 3-Layer + Vertical M5: Independent Line-0 Header & 1-Line Body Echo)
================================================================================
Exp951 exposed that Exp945's 7/7 horizontal 3-layer probe still missed two
vertical-axis fingerprints of MS 408:
  - M8: Adjacent body-line (L_i -> L_{i+1}, i>=1) Lev<=1 echo (+2.89pp, z=+11.8)
  - M9: Independent Line-0 header negative gap (L0->L1 minus Body = -6.47pp)

Here we add the minimal 4th Vertical Component (M5) to Exp945:
  (V1) Independent Line-0 header register (elevated header-rare/gallows rate on
       Line 0 with zero echo into Line 1).
  (V2) 1-line rolling body-line echo (on body lines i>=2, small prob `p_echo`
       of echoing a stem from line i-1 with online L->R re-wrapping, reset at
       paragraph boundaries).

We test whether ONE unified 4-component model simultaneously passes 9/9 tight
horizontal + vertical targets AND preserves untuned out-of-sample Left-Prefix
over-inflection (~62.5%). Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp917_buffer_stripped_core_stream_seam_mi_and_line_wrap_reset_test import (
    excess_mi,
)
from exp921_stripped_bare_core_ms408_vs_stripped_latin_zipf_and_topic_structure import (
    cross_para_cohesion,
    lexicon_stats,
)
from exp938_nondestructive_min2glyph_strip_zipf_and_word_order_recheck import (
    MIN_SUFS,
)
from exp939_slot_conditioned_pure_local_order_vs_1d_marginal_slot_null import (
    eval_slot_vs_local,
    slot_bin,
)
from exp951_calibrated_3layer_probe_adversarial_stress_test_line0_and_lev1_echo import (
    eval_vertical_echo,
)


def run_exp953() -> dict:
    print("=== Exp953 ([Hole L3-1]): Unified 4-Component Model (Horizontal 3-Layer + Vertical M5) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    paras_meta = []
    cur_meta = None
    cur_ll = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_ll:
                paras_meta.append((*cur_meta, cur_ll))
                cur_ll = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        meta = (r.folio, r.section)
        if cur_meta is None or r.folio != cur_meta[0] or r.is_para_start_line:
            if cur_ll:
                paras_meta.append((*cur_meta, cur_ll))
            cur_ll = [len(ws)]
            cur_meta = meta
        else:
            cur_ll.append(len(ws))
    if cur_ll:
        paras_meta.append((*cur_meta, cur_ll))

    rng = np.random.default_rng(953)

    # Layer 2: 50 carrier stems + 1D slot preference + weak local successor
    carriers = [f"k{a}{b}" for a in "aeo" for b in "lrcdtnkshpfmvyqwxz"][:50]
    ranks = np.arange(1, 51, dtype=float)
    base_p = 1.0 / (ranks ** 1.42)
    base_p /= base_p.sum()
    slot_centers = np.linspace(0.2, 3.8, 50)
    rng.shuffle(slot_centers)
    slot_probs = {}
    for sb in range(5):
        w = base_p * np.exp(-0.20 * ((slot_centers - sb) ** 2))
        slot_probs[sb] = w / w.sum()
    succ_map = {carriers[i]: carriers[(i + 1) % 50] for i in range(50)}

    # Layer 3: Global rare pool + folio-locked topic stems
    rare_pool = [f"r{i:04d}" for i in range(3600)]
    rr = np.arange(1, 3601, dtype=float)
    rare_p = 1.0 / (rr ** 1.05)
    rare_p /= rare_p.sum()
    folios_all = sorted({f for f, _, _ in paras_meta})
    folio_topics = {
        f: [rare_pool[int(idx)] for idx in rng.choice(3600, size=10, replace=False, p=rare_p)]
        for f in folios_all
    }
    # Component 4 (V1): Independent Line-0 header vocabulary register
    header_pool = [f"h{i:04d}" for i in range(800)]

    sufs_mid = ["y", "y", "y", "r", "r", "l", "in", "dy"]
    sufs_end = ["m", "y", "y", "r", "l"]

    gen_lines = []
    gen_paras = []
    gen_stars_paras = defaultdict(list)
    stars_stem_surface = defaultdict(lambda: defaultdict(list))  # fol -> stem -> [(pre, suf, w)]
    inline_pairs = []
    wrap_pairs = []

    p_body_echo = 0.055  # Component 4 (V2): 1-line rolling body echo
    p_l0_header = 0.16   # Component 4 (V1): independent Line-0 header shift

    for fol, sec, ll_list in paras_meta:
        para_stems = []
        para_words = []
        ftopic = folio_topics[fol]
        prev_body_stems = []
        for li, nw in enumerate(ll_list):
            line_words = []
            line_stems = []
            prev_end = None
            prev_car = None
            for wi in range(nw):
                sb = slot_bin(wi, nw)
                # Vertical M5: on Line 0, draw from independent header register
                if li == 0 and rng.random() < p_l0_header:
                    st = header_pool[int(rng.integers(0, len(header_pool)))]
                    prev_car = None
                # Vertical M5: on body lines (li >= 2), 1-line rolling body stem echo
                elif li >= 2 and prev_body_stems and rng.random() < p_body_echo:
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

                # Layer 1: online L->R circumfixal onset buffer (reset at wi==0)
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
                word = pre + st + suf
                line_words.append(word)
                line_stems.append(st)
                para_stems.append(st)
                if sec == "S":
                    stars_stem_surface[fol][st].append((pre, suf, word))
                prev_end = word[-1]

            gen_lines.append(line_words)
            para_words.append(line_words)
            for a, b in zip(line_words, line_words[1:]):
                inline_pairs.append((a[-1], b[0]))
            # Update 1-line body memory ONLY from body lines (li >= 1), never from Line 0
            if li >= 1:
                prev_body_stems = line_stems
        gen_paras.append(para_words)
        for li in range(len(para_words) - 1):
            wrap_pairs.append((para_words[li][-1][-1], para_words[li + 1][0][0]))
        if sec == "S":
            gen_stars_paras[fol].append(para_stems)

    # Evaluate Horizontal 7 metrics (identical to Exp945)
    all_gen_ws = [w for ws in gen_lines for w in ws]
    cnt_g = Counter(all_gen_ws)
    att5_g = {w for w, c in cnt_g.items() if c >= 5 and len(w) >= 2}

    def strip_nd_gen(w: str) -> str:
        rem = w
        for p in ("s", "d", "y", "t", "p", "r", "l", "f"):
            if rem.startswith(p) and len(rem) - 1 >= 2 and rem[1:] in att5_g:
                rem = rem[1:]
                break
        for s in MIN_SUFS:
            if rem.endswith(s) and len(rem) - len(s) >= 2:
                rem = rem[: -len(s)]
                break
        return rem

    nd_gen_lines = [[strip_nd_gen(w) for w in ws] for ws in gen_lines]
    nd_gen_ws = [w for ws in nd_gen_lines for w in ws]
    lx_g = lexicon_stats(nd_gen_ws)
    top50_g = {w for w, _ in Counter(nd_gen_ws).most_common(50)}
    sl_g = eval_slot_vs_local(nd_gen_lines, top50_g, n_shuf=30, seed=953)
    coh_g = cross_para_cohesion(gen_stars_paras, drop_top=50, n_perm=200, seed=953)
    in_mi = excess_mi(inline_pairs, n_shuf=30, seed=953)
    wr_mi = excess_mi(wrap_pairs, n_shuf=30, seed=954)
    wr_ret = wr_mi["excess_mi"] / max(in_mi["excess_mi"], 1e-9) * 100.0

    # Evaluate Vertical 2 metrics (identical to Exp951)
    vert_g = eval_vertical_echo(gen_paras, n_shuf=30, seed=953)

    # Evaluate Untuned OOS Left-Prefix & Total Over-Inflection on Stars Rare Stems (identical to Exp947)
    stars_all_stems = Counter(st for fol in stars_stem_surface for st, occs in stars_stem_surface[fol].items() for _ in occs)
    top50_stems = {st for st, _ in stars_all_stems.most_common(50)}
    n_rep, n_left, n_right, n_any = 0, 0, 0, 0
    for fol, smap in stars_stem_surface.items():
        for st, occs in smap.items():
            if st in top50_stems or len(occs) < 2:
                continue
            n_rep += 1
            if len({p for p, _, _ in occs}) >= 2:
                n_left += 1
            if len({s for _, s, _ in occs}) >= 2:
                n_right += 1
            if len({w for _, _, w in occs}) >= 2:
                n_any += 1
    oos_left_pct = round(n_left / max(n_rep, 1) * 100.0, 2)
    oos_right_pct = round(n_right / max(n_rep, 1) * 100.0, 2)
    oos_any_pct = round(n_any / max(n_rep, 1) * 100.0, 2)

    r938 = json.loads((ROOT / "results/exp938_nondestructive_min2glyph_strip_zipf_and_word_order_recheck.json").read_text(encoding="utf-8"))
    r939 = json.loads((ROOT / "results/exp939_slot_conditioned_pure_local_order_vs_1d_marginal_slot_null.json").read_text(encoding="utf-8"))
    r951 = json.loads((ROOT / "results/exp951_calibrated_3layer_probe_adversarial_stress_test_line0_and_lev1_echo.json").read_text(encoding="utf-8"))

    ms_t = {
        "M1_top50_pct": r938["lexicon"]["MS408_NonDestruct_Min2"]["top50_cov_pct"],
        "M2_zipf_alpha": r938["lexicon"]["MS408_NonDestruct_Min2"]["zipf_alpha"],
        "M3_hapax_pct": r938["lexicon"]["MS408_NonDestruct_Min2"]["hapax_share_pct"],
        "M4_stars_topic_ratio": r938["stars_drop50_cohesion_nondestruct"]["ratio"],
        "M5_1d_slot_share_pct": r939["results"]["MS408_NonDest_Top50"]["explained_by_1d_slot_pct"],
        "M6_pure_local_pp": r939["results"]["MS408_NonDest_Top50"]["pure_local_excess_pp"],
        "M7_wrap_ret_pct": 2.1,
        "M8_body_echo_excess_pp": r951["real_ms408"]["body_echo_excess_pp"],
        "M9_l0_minus_body_pp": r951["real_ms408"]["l0_minus_body_pp"],
    }
    mod_v = {
        "M1_top50_pct": lx_g["top50_cov_pct"],
        "M2_zipf_alpha": lx_g["zipf_alpha"],
        "M3_hapax_pct": lx_g["hapax_share_pct"],
        "M4_stars_topic_ratio": coh_g["ratio"],
        "M5_1d_slot_share_pct": sl_g["explained_by_1d_slot_pct"],
        "M6_pure_local_pp": sl_g["pure_local_excess_pp"],
        "M7_wrap_ret_pct": round(wr_ret, 2),
        "M8_body_echo_excess_pp": vert_g["body_echo_excess_pp"],
        "M9_l0_minus_body_pp": vert_g["l0_minus_body_pp"],
    }
    tols = {
        "M1_top50_pct": 8.0,
        "M2_zipf_alpha": 0.15,
        "M3_hapax_pct": 8.0,
        "M4_stars_topic_ratio": 0.35,
        "M5_1d_slot_share_pct": 12.0,
        "M6_pure_local_pp": 6.0,
        "M7_wrap_ret_pct": 5.0,
        "M8_body_echo_excess_pp": 1.50,
        "M9_l0_minus_body_pp": 2.50,
    }
    within = {k: abs(mod_v[k] - ms_t[k]) <= tols[k] for k in ms_t}
    n_hit = sum(within.values())

    print(f"  Unified 4-Component Model Match: {n_hit}/9 targets within tight tolerance!")
    for k in ms_t:
        flag = "PASS" if within[k] else "MISS"
        print(f"    {k:24s}: MS408={ms_t[k]:6.2f} | 4-Comp={mod_v[k]:6.2f} | tol=+-{tols[k]:4.2f} [{flag}]")
    print(
        f"  Untuned OOS Stars Rare Inflection (n={n_rep}): LeftPre={oos_left_pct:.2f}% (MS408 62.5%), "
        f"RightSuf={oos_right_pct:.2f}% (63.0%), Any={oos_any_pct:.2f}% (83.7%)"
    )
    print(f"  Vertical Body Echo z={vert_g['body_echo_z']:+.2f} | Topic perm_p={coh_g['perm_p']:.4f}")

    out = {
        "experiment": "Exp953_Unified_4Component_Model_Horizontal_and_Vertical_M5_Sufficiency",
        "parameters_added_over_exp945": {
            "p_l0_header": p_l0_header,
            "p_body_echo": p_body_echo,
        },
        "ms408_targets": ms_t,
        "model_4comp_values": mod_v,
        "tolerances": tols,
        "within_tolerance": within,
        "n_hit_of_9": n_hit,
        "vertical_details": vert_g,
        "stars_topic_perm_p": coh_g["perm_p"],
        "inline_seam_mi_bits": in_mi["excess_mi"],
        "inline_seam_z": in_mi["z"],
        "oos_stars_over_inflection": {
            "n_repeated_rare_stems": n_rep,
            "left_prefix_pct": oos_left_pct,
            "right_suffix_pct": oos_right_pct,
            "any_surface_pct": oos_any_pct,
            "ms408_core18_ref": {"left_prefix_pct": 62.5, "right_suffix_pct": 63.0, "any_surface_pct": 83.7},
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp953_unified_4component_model_horizontal_and_vertical_m5_sufficiency.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp953()
