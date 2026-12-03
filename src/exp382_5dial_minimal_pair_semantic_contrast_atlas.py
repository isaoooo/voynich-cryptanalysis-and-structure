#!/usr/bin/env python3
"""
Exp382: Exact 5-Dial Minimal-Pair Semantic & Syntactic Commutation Atlas
(Holding 4 of 5 Dials 100% Identical, Flipping Only 1 Dial at a Time!).

For EVERY dial d in {P, G, V, RF, S}, finds all exact 4-dial frames shared by >= 2
distinct values of dial d (each >= 10 occurrences) and measures the exact commutation
divergence (JSD) in:
  1. Domain / Section distribution (Herbal-A, Herbal-B, Balneo, Q20-Recipes, Other)
  2. Line Position (Line-Init, Line-Medial, Line-Final)
  3. Left-Neighbor Suffix S_{t-1} (syntactic input)
  4. Right-Neighbor Prefix P_{t+1} (syntactic output)
Tests strictly blind Odd -> Even replication of commutation divergence across all 5 dials
AND compares Domain-shift vs Syntax-shift specialization per dial!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp382_5dial_minimal_pair_semantic_contrast_atlas.json"
DIAL_NAMES = ["P_Prefix", "G_Gallows", "V_Vowel", "RF_RootFinal", "S_Suffix"]


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _sec_group(sec: str, lang: str) -> str:
    if sec == "H" and lang == "A":
        return "Herbal-A"
    if sec == "H" and lang == "B":
        return "Herbal-B"
    if sec == "B":
        return "Balneo"
    if sec == "S":
        return "Q20-Recipes"
    return "Other"


def _jsd(c1: Counter, c2: Counter) -> float:
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    if n1 == 0 or n2 == 0:
        return 0.0
    keys = set(c1) | set(c2)
    j = 0.0
    for k in keys:
        p = c1[k] / n1
        q = c2[k] / n2
        m = 0.5 * (p + q)
        if p > 0:
            j += 0.5 * p * math.log2(p / m)
        if q > 0:
            j += 0.5 * q * math.log2(q / m)
    return j


def run_exp382() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect per-tuple distributions for ALL, ODD, EVEN
    def _empty_store():
        return defaultdict(lambda: {
            "n": 0,
            "sec": Counter(),
            "pos": Counter(),
            "left_S": Counter(),
            "right_P": Counter(),
        })

    st_all = _empty_store()
    st_odd = _empty_store()
    st_even = _empty_store()

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        tups = [_extract_5slots(w, sub_map) for w in ws]
        sg = _sec_group(fmeta.get(ln.folio, {}).get("I", "?"), fmeta.get(ln.folio, {}).get("L", "?"))
        is_odd = (_fnum(ln.folio) % 2 == 1)
        nw = len(tups)
        for i, tup in enumerate(tups):
            pos = "INIT" if i == 0 else ("FIN" if i == nw - 1 else "MED")
            l_s = tups[i - 1][4] if i > 0 else "BOS"
            r_p = tups[i + 1][0] if i + 1 < nw else "EOS"
            for st in (st_all, st_odd if is_odd else st_even):
                rec = st[tup]
                rec["n"] += 1
                rec["sec"][sg] += 1
                rec["pos"][pos] += 1
                rec["left_S"][l_s] += 1
                rec["right_P"][r_p] += 1

    # For each dial d, group 5-tuples by the other 4 dials (exact minimal pairs!)
    per_dial_summary = {}
    top_minimal_pairs_all = []
    for d, nm in enumerate(DIAL_NAMES):
        by_frame = defaultdict(list)
        for tup, rec in st_all.items():
            if rec["n"] >= 10:
                frame = tup[:d] + tup[d + 1:]
                by_frame[frame].append((tup[d], tup, rec))

        dom_jsds, pos_jsds, ls_jsds, rp_jsds = [], [], [], []
        odd_dom, even_dom = [], []
        odd_pos, even_pos = [], []
        pair_examples = []

        for frame, items in by_frame.items():
            if len(items) < 2:
                continue
            items.sort(key=lambda x: -x[2]["n"])
            # Evaluate top pairs within each 4-dial frame (up to top 4 variants to keep balanced)
            top_items = items[:4]
            for a_i in range(len(top_items)):
                for b_i in range(a_i + 1, len(top_items)):
                    v1, t1, r1 = top_items[a_i]
                    v2, t2, r2 = top_items[b_i]
                    jd = _jsd(r1["sec"], r2["sec"])
                    jp = _jsd(r1["pos"], r2["pos"])
                    jl = _jsd(r1["left_S"], r2["left_S"])
                    jr = _jsd(r1["right_P"], r2["right_P"])
                    dom_jsds.append(jd)
                    pos_jsds.append(jp)
                    ls_jsds.append(jl)
                    rp_jsds.append(jr)
                    # Check blind Odd->Even replication if both variants have >= 5 in Odd and >= 5 in Even
                    if (st_odd[t1]["n"] >= 5 and st_odd[t2]["n"] >= 5 and
                            st_even[t1]["n"] >= 5 and st_even[t2]["n"] >= 5):
                        odd_dom.append(_jsd(st_odd[t1]["sec"], st_odd[t2]["sec"]))
                        even_dom.append(_jsd(st_even[t1]["sec"], st_even[t2]["sec"]))
                        odd_pos.append(_jsd(st_odd[t1]["pos"], st_odd[t2]["pos"]))
                        even_pos.append(_jsd(st_even[t1]["pos"], st_even[t2]["pos"]))
                    pair_examples.append({
                        "dial": nm,
                        "frame": "|".join(frame),
                        "val1": v1, "n1": r1["n"],
                        "val2": v2, "n2": r2["n"],
                        "domain_jsd": round(jd, 4),
                        "pos_jsd": round(jp, 4),
                        "left_S_jsd": round(jl, 4),
                        "right_P_jsd": round(jr, 4),
                    })

        r_dom, p_dom = spearmanr(odd_dom, even_dom) if len(odd_dom) >= 8 else (0.0, 1.0)
        r_pos, p_pos = spearmanr(odd_pos, even_pos) if len(odd_pos) >= 8 else (0.0, 1.0)
        # Paired test: does flipping dial d shift Left-Syntax vs Right-Syntax asymmetrically?
        _, p_lr = wilcoxon(ls_jsds, rp_jsds) if len(ls_jsds) >= 10 else (0.0, 1.0)
        pair_examples.sort(key=lambda x: -(x["domain_jsd"] + x["pos_jsd"]))
        top_minimal_pairs_all.extend(pair_examples[:3])

        per_dial_summary[nm] = {
            "n_minimal_pairs": len(dom_jsds),
            "mean_domain_jsd": round(float(np.mean(dom_jsds)), 4),
            "mean_pos_jsd": round(float(np.mean(pos_jsds)), 4),
            "mean_left_S_jsd": round(float(np.mean(ls_jsds)), 4),
            "mean_right_P_jsd": round(float(np.mean(rp_jsds)), 4),
            "left_vs_right_wilcoxon_p": float(p_lr),
            "blind_odd_even_n_pairs": len(odd_dom),
            "blind_odd_even_domain_r": round(float(r_dom), 4),
            "blind_odd_even_domain_p": float(p_dom),
            "blind_odd_even_pos_r": round(float(r_pos), 4),
            "blind_odd_even_pos_p": float(p_pos),
        }

    result = {
        "experiment": "Exp382",
        "partA_5dial_minimal_pair_commutation_matrix": per_dial_summary,
        "partB_top_minimal_pair_examples": top_minimal_pairs_all,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp382 saved to {OUT_JSON}")
    for nm, v in per_dial_summary.items():
        print(f"  {nm:14s} (n={v['n_minimal_pairs']:3d}): Dom={v['mean_domain_jsd']:.4f} | Pos={v['mean_pos_jsd']:.4f} | "
              f"L_S={v['mean_left_S_jsd']:.4f} vs R_P={v['mean_right_P_jsd']:.4f} (p={v['left_vs_right_wilcoxon_p']:.2e}) | "
              f"Odd<->Even Dom r={v['blind_odd_even_domain_r']:+.3f} (p={v['blind_odd_even_domain_p']:.2e})")
    return result


if __name__ == "__main__":
    run_exp382()
