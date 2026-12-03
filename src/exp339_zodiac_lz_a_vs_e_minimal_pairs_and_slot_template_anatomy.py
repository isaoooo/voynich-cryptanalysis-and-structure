#!/usr/bin/env python3
"""
Exp339: Exact `a <-> e` Minimal Pairs & Fixed-Frame Solstice Flip Inside Zodiac `Lz` Labels (n = 344).

Following Exp336's double dissociation (Zodiac Lz Labels flip V:a/V:e at p = 3.5e-12 / 5.7e-13
while Circular Rings on the exact same 12 pages stay flat at p = 0.282 / 1.000):
  1. Part A — Exact 1-Character String Minimal Pairs (`a <-> e` ONLY) inside Zodiac Lz:
     Finds every exact word pair `(w_a, w_e)` differing ONLY by replacing `a` with `e`
     (e.g., `otaly <-> otely`, `okaly <-> okely`, `otar <-> oter`) and tests whether `w_a`
     occurs in earlier (Pre-Solstice) months than `w_e` (Post-Solstice)!
  2. Part B — Vowel-Masked 4-Slot Frame (`P + G + RF + S`) Minimal Pairs:
     Holds ALL 4 non-vowel slots strictly identical and tests whether the SAME 4-slot frame
     switches from `V:a` in Pre-Solstice (M03-M07) to `V:e` in Post-Solstice (M08-M12)!
  3. Part C — Top Prefix+Gallows Templates (`o+t`, `o+k`, etc.) Solstice Flip:
     Tests whether BOTH `o+t...` and `o+k...` templates independently execute the exact same
     `V:a -> V:e` solstice flip!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp339_zodiac_lz_a_vs_e_minimal_pairs_and_slot_template_anatomy.json"


def run_exp339() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pre_folios = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}

    # Collect (word, folio, month, is_pre, 5slot_dict) for all Zodiac Lz tokens
    lz_recs = []
    for ln in lines_obj:
        if ln.folio in ZODIAC_CALENDAR and "L" in str(ln.locus_type or ""):
            m_num = ZODIAC_CALENDAR[ln.folio][0]
            is_pre = ln.folio in pre_folios
            for t in ln.tokens:
                fts = dict(ft.split(":", 1) for ft in _extract_5slots(t.word, sub_map))
                lz_recs.append({
                    "word": t.word,
                    "folio": ln.folio,
                    "month": m_num,
                    "is_pre": is_pre,
                    "P": fts.get("P", "NONE"),
                    "G": fts.get("G", "NONE"),
                    "V": fts.get("V", "NONE"),
                    "RF": fts.get("RF", "NONE"),
                    "S": fts.get("S", "NONE"),
                })

    # Part A: Exact 1-character string minimal pairs differing ONLY by single a <-> e swap
    word_months = defaultdict(list)
    word_pre = defaultdict(int)
    word_post = defaultdict(int)
    for r in lz_recs:
        word_months[r["word"]].append(r["month"])
        if r["is_pre"]:
            word_pre[r["word"]] += 1
        else:
            word_post[r["word"]] += 1

    vocab = sorted(word_months.keys())
    vset = set(vocab)
    exact_pairs = []
    seen_pairs = set()
    for wa in vocab:
        for idx, ch in enumerate(wa):
            if ch == "a":
                we = wa[:idx] + "e" + wa[idx + 1 :]
                if we in vset and (wa, we) not in seen_pairs:
                    seen_pairs.add((wa, we))
                    ma = float(np.mean(word_months[wa]))
                    me = float(np.mean(word_months[we]))
                    exact_pairs.append({
                        "word_a": wa,
                        "word_e": we,
                        "n_a": len(word_months[wa]),
                        "n_e": len(word_months[we]),
                        "mean_month_a": round(ma, 2),
                        "mean_month_e": round(me, 2),
                        "delta_month_e_minus_a": round(me - ma, 2),
                        "a_earlier_than_e": bool(ma < me),
                        "pre_a": word_pre[wa],
                        "post_a": word_post[wa],
                        "pre_e": word_pre[we],
                        "post_e": word_post[we],
                    })
    exact_pairs.sort(key=lambda x: (x["n_a"] + x["n_e"], x["delta_month_e_minus_a"]), reverse=True)
    n_ep = len(exact_pairs)
    n_ep_earlier = sum(1 for p in exact_pairs if p["a_earlier_than_e"])
    p_ep_binom = float(binomtest(n_ep_earlier, max(1, n_ep), 0.5, alternative="greater").pvalue) if n_ep > 0 else 1.0

    # Part B: Identical 4-Slot Frame (P, G, RF, S) Minimal Pairs (holding ALL 4 non-vowel slots fixed!)
    frame_a_months = defaultdict(list)
    frame_e_months = defaultdict(list)
    frame_pre_a, frame_post_a = Counter(), Counter()
    frame_pre_e, frame_post_e = Counter(), Counter()
    for r in lz_recs:
        frame = f"P:{r['P']}|G:{r['G']}|RF:{r['RF']}|S:{r['S']}"
        if r["V"] == "a":
            frame_a_months[frame].append(r["month"])
            if r["is_pre"]:
                frame_pre_a[frame] += 1
            else:
                frame_post_a[frame] += 1
        elif r["V"] == "e":
            frame_e_months[frame].append(r["month"])
            if r["is_pre"]:
                frame_pre_e[frame] += 1
            else:
                frame_post_e[frame] += 1

    shared_frames = sorted(set(frame_a_months.keys()) & set(frame_e_months.keys()))
    frame_pairs = []
    for fr in shared_frames:
        ma = float(np.mean(frame_a_months[fr]))
        me = float(np.mean(frame_e_months[fr]))
        frame_pairs.append({
            "frame_4slot": fr,
            "n_a": len(frame_a_months[fr]),
            "n_e": len(frame_e_months[fr]),
            "mean_month_a": round(ma, 2),
            "mean_month_e": round(me, 2),
            "delta_month_e_minus_a": round(me - ma, 2),
            "a_earlier_than_e": bool(ma < me),
            "pre_a": frame_pre_a[fr],
            "post_a": frame_post_a[fr],
            "pre_e": frame_pre_e[fr],
            "post_e": frame_post_e[fr],
        })
    frame_pairs.sort(key=lambda x: (x["n_a"] + x["n_e"]), reverse=True)
    n_fp = len(frame_pairs)
    n_fp_earlier = sum(1 for p in frame_pairs if p["a_earlier_than_e"])
    p_fp_binom = float(binomtest(n_fp_earlier, max(1, n_fp), 0.5, alternative="greater").pvalue) if n_fp > 0 else 1.0

    # Pooled Fisher test strictly inside shared 4-slot frames (Pre vs Post x V:a vs V:e)
    tot_pre_a = sum(p["pre_a"] for p in frame_pairs)
    tot_post_a = sum(p["post_a"] for p in frame_pairs)
    tot_pre_e = sum(p["pre_e"] for p in frame_pairs)
    tot_post_e = sum(p["post_e"] for p in frame_pairs)
    or_fr, fp_fr = fisher_exact([[tot_pre_a, tot_pre_e], [tot_post_a, tot_post_e]])

    # Part C: Top Prefix+Gallows Templates (`P:o+G:t`, `P:o+G:k`, `P:NONE+G:t`, etc.)
    pg_counts = Counter((r["P"], r["G"]) for r in lz_recs)
    pg_rows = []
    for (p_val, g_val), tot in pg_counts.most_common(8):
        sub = [r for r in lz_recs if r["P"] == p_val and r["G"] == g_val]
        pre_s = [r for r in sub if r["is_pre"]]
        post_s = [r for r in sub if not r["is_pre"]]
        if len(pre_s) < 5 or len(post_s) < 5:
            continue
        pa = sum(1 for r in pre_s if r["V"] == "a")
        pe = sum(1 for r in pre_s if r["V"] == "e")
        qa = sum(1 for r in post_s if r["V"] == "a")
        qe = sum(1 for r in post_s if r["V"] == "e")
        or_pg, p_pg = fisher_exact([[pa, pe], [qa, qe]])
        pg_rows.append({
            "template": f"P:{p_val}+G:{g_val}",
            "n_total": tot,
            "pre_Va_pct": round(100.0 * pa / len(pre_s), 1),
            "pre_Ve_pct": round(100.0 * pe / len(pre_s), 1),
            "post_Va_pct": round(100.0 * qa / len(post_s), 1),
            "post_Ve_pct": round(100.0 * qe / len(post_s), 1),
            "a_vs_e_solstice_OR": round(float(or_pg), 2) if np.isfinite(or_pg) else 999.0,
            "fisher_p": float(p_pg),
        })

    out = {
        "experiment": "Exp339_Zodiac_Lz_A_vs_E_Minimal_Pairs_And_Fixed_Frame_Solstice_Flip",
        "n_zodiac_lz_tokens": len(lz_recs),
        "partA_exact_1char_a_e_minimal_pairs": {
            "n_pairs_found": n_ep,
            "n_a_earlier_than_e": n_ep_earlier,
            "pct_a_earlier_than_e": round(100.0 * n_ep_earlier / max(1, n_ep), 1),
            "binom_p_one_sided": p_ep_binom,
            "top_10_pairs": exact_pairs[:10],
        },
        "partB_identical_4slot_frame_a_e_minimal_pairs": {
            "n_shared_4slot_frames": n_fp,
            "n_a_earlier_than_e": n_fp_earlier,
            "pct_a_earlier_than_e": round(100.0 * n_fp_earlier / max(1, n_fp), 1),
            "binom_p_one_sided": p_fp_binom,
            "pooled_within_shared_frames_2x2": {
                "pre_a": tot_pre_a,
                "pre_e": tot_pre_e,
                "post_a": tot_post_a,
                "post_e": tot_post_e,
                "odds_ratio": round(float(or_fr), 2) if np.isfinite(or_fr) else 999.0,
                "fisher_p": float(fp_fr),
            },
            "top_10_frames": frame_pairs[:10],
        },
        "partC_top_prefix_gallows_templates": pg_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print(f"\n=== PART A: EXACT 1-CHAR (a <-> e) MINIMAL PAIRS IN ZODIAC Lz (n={n_ep} pairs) ===")
    print(f"  a earlier than e: {n_ep_earlier}/{n_ep} ({out['partA_exact_1char_a_e_minimal_pairs']['pct_a_earlier_than_e']}%, binom p={p_ep_binom:.4f})")
    for p in exact_pairs[:10]:
        print(f"    {p['word_a']:10s} (M={p['mean_month_a']:4.1f}, n={p['n_a']})  <->  {p['word_e']:10s} (M={p['mean_month_e']:4.1f}, n={p['n_e']}) | dM={p['delta_month_e_minus_a']:+4.1f}")
    print(f"\n=== PART B: IDENTICAL 4-SLOT FRAME (P+G+RF+S FIXED!) MINIMAL PAIRS (n={n_fp} frames) ===")
    print(f"  a earlier than e: {n_fp_earlier}/{n_fp} ({out['partB_identical_4slot_frame_a_e_minimal_pairs']['pct_a_earlier_than_e']}%, binom p={p_fp_binom:.5f})")
    print(f"  Pooled inside shared 4-slot frames: Pre(a={tot_pre_a}, e={tot_pre_e}) vs Post(a={tot_post_a}, e={tot_post_e}) -> OR={out['partB_identical_4slot_frame_a_e_minimal_pairs']['pooled_within_shared_frames_2x2']['odds_ratio']}, p={fp_fr:.2e}")
    for p in frame_pairs[:6]:
        print(f"    {p['frame_4slot']:32s}: M_a={p['mean_month_a']:4.1f} (n={p['n_a']:2d}) -> M_e={p['mean_month_e']:4.1f} (n={p['n_e']:2d}) | dM={p['delta_month_e_minus_a']:+4.1f}")
    print("\n=== PART C: INDEPENDENT PREFIX+GALLOWS TEMPLATES SOLSTICE FLIP ===")
    for r in pg_rows:
        print(f"    {r['template']:14s} (n={r['n_total']:3d}): Pre a={r['pre_Va_pct']:4.1f}%/e={r['pre_Ve_pct']:4.1f}% -> Post a={r['post_Va_pct']:4.1f}%/e={r['post_Ve_pct']:4.1f}% | OR={r['a_vs_e_solstice_OR']:5.1f} (p={r['fisher_p']:.2e})")
    return out


if __name__ == "__main__":
    run_exp339()
