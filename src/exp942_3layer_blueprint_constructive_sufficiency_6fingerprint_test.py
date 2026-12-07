#!/usr/bin/env python3
"""
Exp942 ([Hole L3-1 / L4-2]): Constructive Sufficiency Test of the Exp940
3-Layer Blueprint Across All 6 Post-Reset Fingerprints
========================================================================
Tests whether an explicit, zero-memorization 3-Layer generative probe:
  - Layer 2: 50 Zipf-weighted carrier stems (65% tokens) with 1D line-slot
    preferences (W_0 / Early / Mid / Late / W_last)
  - Layer 3: Folio-locked rare topic stems (8 stems/folio) + global rare tail
    with 1-char orthographic variation (35% tokens)
  - Layer 1: Online L->R surface wrapper (context-conditioned onset buffers
    `s-/d-` on W_0 or after `-y`, bare after `-r`, resetting at line breaks)
can simultaneously match ALL 6 post-reset fingerprints of MS 408:
  F1. NonDest Min-2 Top-50 coverage (~65.1%)
  F2. NonDest Min-2 Zipf alpha (~1.395)
  F3. NonDest Min-2 Hapax share (~70.5%)
  F4. Stars Drop-50 cross-paragraph cohesion (~1.39x, p < 0.05)
  F5. 1D line-slot share of Top-50 order (>= 10% vs Latin ~0%)
  F6. Within-line Seam MI (> 0.10b) with Line-Wrap Reset (< 10% retention)

Zero historical plaintext words are claimed (constructive sufficiency probe,
not historical identification).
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


def run_exp942() -> dict:
    print("=== Exp942 ([Hole L3-1/L4-2]): 3-Layer Blueprint Constructive Sufficiency (6 Fingerprints) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    # Extract exact physical skeleton: (folio, section, list_of_paras -> list_of_line_lengths)
    paras_meta = []  # (folio, section, list[int])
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

    rng = np.random.default_rng(942)

    # Layer 2: 50 carrier stems (2-3 chars) with Zipf s=1.42 and distinct 1D slot profiles
    carriers = [f"k{a}{b}" for a in "aeo" for b in "lrcdtnkshpfmvyqwxz"][:50]
    ranks = np.arange(1, 51, dtype=float)
    base_p = 1.0 / (ranks ** 1.42)
    base_p /= base_p.sum()

    # Assign each carrier a preferred slot center in [0..4] for 1D slot ordering
    slot_centers = np.linspace(0.2, 3.8, 50)
    rng.shuffle(slot_centers)
    slot_probs = {}
    for sb in range(5):
        w = base_p * np.exp(-0.55 * ((slot_centers - sb) ** 2))
        slot_probs[sb] = w / w.sum()

    # Layer 3: Global rare vocabulary (3,500 rare stems) + per-folio 8-stem topic pool
    rare_pool = [f"r{i:04d}" for i in range(3500)]
    rr = np.arange(1, 3501, dtype=float)
    rare_p = 1.0 / (rr ** 1.05)
    rare_p /= rare_p.sum()

    folios_all = sorted({f for f, _, _ in paras_meta})
    folio_topics = {f: [rare_pool[int(idx)] for idx in rng.choice(3500, size=10, replace=False, p=rare_p)] for f in folios_all}

    # Layer 1: Online L->R surface wrapper (suffixes + causal onset buffers resetting at line wraps)
    sufs_mid = ["y", "y", "y", "r", "r", "l", "in", "dy"]
    sufs_end = ["m", "y", "y", "r", "l"]

    gen_lines = []
    gen_stars_paras = defaultdict(list)
    inline_pairs = []
    wrap_pairs = []

    for fol, sec, ll_list in paras_meta:
        para_stems = []
        para_words = []
        ftopic = folio_topics[fol]
        for li, nw in enumerate(ll_list):
            line_words = []
            prev_end = None
            for wi in range(nw):
                sb = slot_bin(wi, nw)
                # Edge/Line-0 bias for rare stems (Exp924)
                rare_prob = 0.42 if (li == 0 or wi == 0 or wi == nw - 1) else 0.30
                if rng.random() < rare_prob:
                    if rng.random() < 0.28:
                        st = ftopic[int(rng.integers(0, len(ftopic)))]
                    else:
                        st = rare_pool[int(rng.choice(3500, p=rare_p))]
                        if rng.random() < 0.42:
                            st = st + "x"  # 1-char hapax drift
                else:
                    st = carriers[int(rng.choice(50, p=slot_probs[sb]))]

                # Layer 1: causal L->R onset buffer (reset at wi==0!)
                if wi == 0:
                    pre = "s" if rng.random() < 0.48 else ("d" if rng.random() < 0.35 else "")
                elif prev_end == "y":
                    pre = "s" if rng.random() < 0.42 else ("d" if rng.random() < 0.32 else ("r" if rng.random() < 0.20 else ""))
                elif prev_end == "r":
                    pre = "" if rng.random() < 0.85 else "o"
                else:
                    pre = "d" if rng.random() < 0.15 else ""

                suf = sufs_end[int(rng.integers(0, len(sufs_end)))] if wi == nw - 1 else sufs_mid[int(rng.integers(0, len(sufs_mid)))]
                word = pre + st + suf
                line_words.append(word)
                para_stems.append(st)
                prev_end = word[-1]

            gen_lines.append(line_words)
            para_words.append(line_words)
            for a, b in zip(line_words, line_words[1:]):
                inline_pairs.append((a[-1], b[0]))
        for li in range(len(para_words) - 1):
            wrap_pairs.append((para_words[li][-1][-1], para_words[li + 1][0][0]))
        if sec == "S":
            gen_stars_paras[fol].append(para_stems)

    # Evaluate using the EXACT same non-destructive Min-2 stripper as Exp938!
    all_gen_ws = [w for ws in gen_lines for w in ws]
    cnt_g = Counter(all_gen_ws)
    att5_g = {w for w, c in cnt_g.items() if c >= 5 and len(w) >= 2}

    def strip_nd_gen(w: str) -> str:
        rem = w
        for p in ("s", "d", "y", "t", "p", "r", "l"):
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
    sl_g = eval_slot_vs_local(nd_gen_lines, top50_g, n_shuf=30, seed=942)
    coh_g = cross_para_cohesion(gen_stars_paras, drop_top=50, n_perm=200, seed=942)
    in_mi = excess_mi(inline_pairs, n_shuf=30, seed=942)
    wr_mi = excess_mi(wrap_pairs, n_shuf=30, seed=943)
    wr_ret = wr_mi["excess_mi"] / max(in_mi["excess_mi"], 1e-9) * 100.0

    # Compare against MS 408 targets (from Exp938/939/917)
    r938 = json.loads((ROOT / "results/exp938_nondestructive_min2glyph_strip_zipf_and_word_order_recheck.json").read_text(encoding="utf-8"))
    r939 = json.loads((ROOT / "results/exp939_slot_conditioned_pure_local_order_vs_1d_marginal_slot_null.json").read_text(encoding="utf-8"))

    ms_t = {
        "F1_top50_pct": r938["lexicon"]["MS408_NonDestruct_Min2"]["top50_cov_pct"],
        "F2_zipf_alpha": r938["lexicon"]["MS408_NonDestruct_Min2"]["zipf_alpha"],
        "F3_hapax_pct": r938["lexicon"]["MS408_NonDestruct_Min2"]["hapax_share_pct"],
        "F4_stars_topic_ratio": r938["stars_drop50_cohesion_nondestruct"]["ratio"],
        "F5_1d_slot_share_pct": r939["results"]["MS408_NonDest_Top50"]["explained_by_1d_slot_pct"],
        "F6_wrap_ret_pct": 2.1,
    }
    gen_v = {
        "F1_top50_pct": lx_g["top50_cov_pct"],
        "F2_zipf_alpha": lx_g["zipf_alpha"],
        "F3_hapax_pct": lx_g["hapax_share_pct"],
        "F4_stars_topic_ratio": coh_g["ratio"],
        "F5_1d_slot_share_pct": sl_g["explained_by_1d_slot_pct"],
        "F6_wrap_ret_pct": round(wr_ret, 2),
    }

    checks = {
        "F1_top50_ge_55": gen_v["F1_top50_pct"] >= 55.0,
        "F2_zipf_ge_125": gen_v["F2_zipf_alpha"] >= 1.25,
        "F3_hapax_ge_60": gen_v["F3_hapax_pct"] >= 60.0,
        "F4_topic_sig_gt120": gen_v["F4_stars_topic_ratio"] >= 1.20 and coh_g["perm_p"] < 0.05,
        "F5_1d_slot_ge_10": gen_v["F5_1d_slot_share_pct"] >= 10.0,
        "F6_inline_gt010_and_wrap_lt10": in_mi["excess_mi"] >= 0.10 and abs(wr_ret) <= 10.0,
    }
    n_pass = sum(checks.values())

    print(f"  3-Layer Constructive Probe Score: {n_pass}/6 Fingerprints Matched!")
    for k in ms_t:
        print(f"    {k:22s}: MS408={ms_t[k]:6.2f} | 3-Layer Probe={gen_v[k]:6.2f}")
    print(f"    InLine Seam MI={in_mi['excess_mi']:.4f}b (z={in_mi['z']:+.1f}) | Wrap Ret={wr_ret:+.1f}% | Topic p={coh_g['perm_p']:.4f}")

    out = {
        "experiment": "Exp942_3Layer_Blueprint_Constructive_Sufficiency_6Fingerprints",
        "ms408_targets": ms_t,
        "probe_3layer_values": gen_v,
        "probe_inline_mi": in_mi,
        "probe_wrap_mi": wr_mi,
        "probe_stars_cohesion": coh_g,
        "probe_slot_vs_local": sl_g,
        "gate_checks": checks,
        "n_gates_passed": n_pass,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp942_3layer_blueprint_constructive_sufficiency_6fingerprint_test.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp942()
