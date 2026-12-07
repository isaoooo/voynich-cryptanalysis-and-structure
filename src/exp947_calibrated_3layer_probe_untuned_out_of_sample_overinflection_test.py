#!/usr/bin/env python3
"""
Exp947 ([Hole L3-1 / L4-2]): Untuned Out-of-Sample Generalization Test of
Exp945's 7/7 Calibrated 3-Layer Probe on Dual-Sided Over-Inflection (Exp944)
============================================================================
Exp945 calibrated our 3-Layer probe to match 7 quantitative metrics of MS 408
(Top-50, Zipf alpha, Hapax, Stars Topic, 1D-Slot, Pure Local, Wrap Reset)
WITHOUT ever tuning for same-folio rare-stem over-inflection (Exp941/944).

Strict out-of-sample test (ZERO parameter changes from Exp945):
  Measure the exact untuned probe's same-folio rare-stem inflection rate
  (Total%, Left-Prefix%, Right-Suffix%, Both%) on its 25 synthetic Stars
  folios, and compare directly against MS 408 Stars (70.5% / 17.9% / 63.0%)
  and Celsus Latin (38.4% / 3.0% / 37.3%).

Zero historical plaintext words are claimed.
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
from exp938_nondestructive_min2glyph_strip_zipf_and_word_order_recheck import (
    MIN_SUFS,
)
from exp939_slot_conditioned_pure_local_order_vs_1d_marginal_slot_null import (
    slot_bin,
)
from exp944_stars_70pct_overinflection_left_prefix_vs_right_suffix_decomposition import (
    decompose_variation,
)


def run_exp947() -> dict:
    print("=== Exp947 ([Hole L3-1/L4-2]): Untuned Out-of-Sample Over-Inflection Test of Exp945 Probe ===")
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

    # Exact Exp945 generator (zero parameter changes, fresh seed=947)
    rng = np.random.default_rng(947)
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

    rare_pool = [f"r{i:04d}" for i in range(3600)]
    rr = np.arange(1, 3601, dtype=float)
    rare_p = 1.0 / (rr ** 1.05)
    rare_p /= rare_p.sum()
    folios_all = sorted({f for f, _, _ in paras_meta})
    folio_topics = {f: [rare_pool[int(idx)] for idx in rng.choice(3600, size=10, replace=False, p=rare_p)] for f in folios_all}

    sufs_mid = ["y", "y", "y", "r", "r", "l", "in", "dy"]
    sufs_end = ["m", "y", "y", "r", "l"]

    all_gen_ws = []
    gen_stars_words = defaultdict(list)

    for fol, sec, ll_list in paras_meta:
        para_w = []
        ftopic = folio_topics[fol]
        for li, nw in enumerate(ll_list):
            prev_end = None
            prev_car = None
            for wi in range(nw):
                sb = slot_bin(wi, nw)
                rare_prob = 0.40 if (li == 0 or wi == 0 or wi == nw - 1) else 0.28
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

                if wi == 0:
                    pre = "s" if rng.random() < 0.45 else ("d" if rng.random() < 0.30 else "")
                elif prev_end == "y":
                    pre = "s" if rng.random() < 0.36 else ("d" if rng.random() < 0.26 else ("r" if rng.random() < 0.16 else ""))
                elif prev_end == "r":
                    pre = "" if rng.random() < 0.85 else "o"
                else:
                    pre = "d" if rng.random() < 0.12 else ""

                suf = sufs_end[int(rng.integers(0, len(sufs_end)))] if wi == nw - 1 else sufs_mid[int(rng.integers(0, len(sufs_mid)))]
                word = pre + st + suf
                para_w.append(word)
                all_gen_ws.append(word)
                prev_end = word[-1]
        if sec == "S":
            gen_stars_words[fol].append(para_w)

    cnt_g = Counter(all_gen_ws)
    att5_g = {w for w, c in cnt_g.items() if c >= 5 and len(w) >= 2}

    def split_nd_gen(w: str) -> tuple[str, str, str]:
        pre, rem, suf = "", w, ""
        for p in ("s", "d", "y", "t", "p", "r", "l"):
            if rem.startswith(p) and len(rem) - 1 >= 2 and rem[1:] in att5_g:
                pre = p
                rem = rem[1:]
                break
        for s in MIN_SUFS:
            if rem.endswith(s) and len(rem) - len(s) >= 2:
                suf = s
                rem = rem[: -len(s)]
                break
        return pre, rem, suf

    def split_true_gen(w: str) -> tuple[str, str, str]:
        # True morphological split of generated words (pre in {s,d,r,o,""}, suf in MIN_SUFS)
        pre, rem, suf = "", w, ""
        if rem and rem[0] in ("s", "d", "r", "o") and len(rem) >= 5 and rem[1] in ("r", "k"):
            pre = rem[0]
            rem = rem[1:]
        for s in MIN_SUFS:
            if rem.endswith(s) and len(rem) - len(s) >= 3:
                suf = s
                rem = rem[: -len(s)]
                break
        return pre, rem, suf

    oos_nd = decompose_variation(gen_stars_words, split_nd_gen)
    oos_true = decompose_variation(gen_stars_words, split_true_gen)

    r944 = json.loads((ROOT / "results/exp944_stars_70pct_overinflection_left_prefix_vs_right_suffix_decomposition.json").read_text(encoding="utf-8"))
    ms_nd = r944["decomposition"]["MS408_NonDest_Min2"]
    ms_c18 = r944["decomposition"]["MS408_Core18"]
    lat_d = r944["decomposition"]["Celsus_Latin"]

    oos_nd_tot = round(100.0 - oos_nd["neither_varies_pct"], 1)
    oos_true_tot = round(100.0 - oos_true["neither_varies_pct"], 1)
    ms_nd_tot = round(100.0 - ms_nd["neither_varies_pct"], 1)
    ms_c18_tot = round(100.0 - ms_c18["neither_varies_pct"], 1)
    lat_tot = round(100.0 - lat_d["neither_varies_pct"], 1)

    print("  Out-of-Sample Same-Folio Rare-Stem Over-Inflection (ZERO parameter tuning):")
    print(f"    MS408 NonDest  : Total={ms_nd_tot:5.1f}% | LeftPre={ms_nd['prefix_varies_pct']:5.1f}% | RightSuf={ms_nd['suffix_varies_pct']:5.1f}%")
    print(f"    Probe NonDest  : Total={oos_nd_tot:5.1f}% | LeftPre={oos_nd['prefix_varies_pct']:5.1f}% | RightSuf={oos_nd['suffix_varies_pct']:5.1f}%")
    print(f"    MS408 Core18   : Total={ms_c18_tot:5.1f}% | LeftPre={ms_c18['prefix_varies_pct']:5.1f}% | RightSuf={ms_c18['suffix_varies_pct']:5.1f}%")
    print(f"    Probe TrueSplit: Total={oos_true_tot:5.1f}% | LeftPre={oos_true['prefix_varies_pct']:5.1f}% | RightSuf={oos_true['suffix_varies_pct']:5.1f}%")
    print(f"    Celsus Latin   : Total={lat_tot:5.1f}% | LeftPre={lat_d['prefix_varies_pct']:5.1f}% | RightSuf={lat_d['suffix_varies_pct']:5.1f}%")

    out = {
        "experiment": "Exp947_Calibrated_3Layer_Probe_Untuned_OOS_OverInflection",
        "ms408_nondest": {**ms_nd, "total_inflected_pct": ms_nd_tot},
        "probe_nondest_oos": {**oos_nd, "total_inflected_pct": oos_nd_tot},
        "ms408_core18": {**ms_c18, "total_inflected_pct": ms_c18_tot},
        "probe_truesplit_oos": {**oos_true, "total_inflected_pct": oos_true_tot},
        "celsus_latin": {**lat_d, "total_inflected_pct": lat_tot},
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp947_calibrated_3layer_probe_untuned_out_of_sample_overinflection_test.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp947()
