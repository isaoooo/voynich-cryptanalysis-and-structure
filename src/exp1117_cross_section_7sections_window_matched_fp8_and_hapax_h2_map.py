#!/usr/bin/env python3
"""
Exp1117: Cross-Manuscript 7-Section & Currier A/B Window-Matched FP8 + Hapax h2
3-Factor Anatomy Map (W=2,500 & W=5,000).

Tests whether the FP8 Double Paradox (h2 <= 1.85 AND Hapax >= 60% AND Heaps beta >= 0.75)
and Exp1115's Core-Pinned h2 mechanism (ultra-low Core f>=5 h2 + normal Hapax h2 + high
Core char-3-gram closure + d<=1 neighbor structure) are CODEX-UNIVERSAL across all 7
major MS 408 sections and Currier A vs Currier B, or diverge across sections/scribes.

Sections evaluated (from data/ZL3b-n.txt, uncertain tokens excluded):
  1. Herbal_A (Currier A, Scribe 1, @P)
  2. Herbal_B (Currier B, Scribe 2/3, @P)
  3. Balneo_Q13 (Currier B, Scribe 2, @P)
  4. Stars_Q20 (Currier B, Scribe 3, @P)
  5. Pharma (Currier A, @P + all-locus check)
  6. Astro_Zodiac (Astronomical + Zodiac, @P + all-locus including labels)
  7. Cosmo (Cosmological, @P + all-locus including labels)

Windows:
  - W2500: Exact first 2,500 tokens (all sections with N >= 2,500; smaller sections
           reported at full N with explicit flag) + non-overlapping 2,500-word block stats
  - W5000: Exact first 5,000 tokens (all sections with N >= 5,000: Herbal_A, Balneo_Q13,
           Stars_Q20, plus Currier_A_All & Currier_B_All)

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
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival import is_2part_compound
from exp1113_real_corpus_closed_frame_open_noun_hybrid_fp8 import _lev1_or_0
from exp1115_ms408_hapax_h2_pinning_3factor_anatomy import analyze_3factor_h2_anatomy

OUT_JSON = ROOT / "results" / "exp1117_cross_section_7sections_window_matched_fp8_and_hapax_h2_map.json"


def _d1_and_compound_rates(words: list[str], strip_fn, top100_ge2: set[str]) -> dict:
    cnt = Counter(words)
    hapax = [w for w, c in cnt.items() if c == 1]
    core = [w for w, c in cnt.items() if c >= 5]
    core_by_len = defaultdict(list)
    for w in core:
        core_by_len[len(w)].append(w)
    n_d1 = 0
    for hw in hapax:
        lh = len(hw)
        found = False
        for dl in (-1, 0, 1):
            for cw in core_by_len.get(lh + dl, ()):
                if _lev1_or_0(hw, cw):
                    found = True
                    break
            if found:
                break
        if found:
            n_d1 += 1
    n_cmp = sum(1 for hw in hapax if is_2part_compound(strip_fn(hw), top100_ge2, allow_bridge1=True))
    return {
        "hapax_d1_to_core_pct": round(100.0 * n_d1 / max(len(hapax), 1), 2),
        "hapax_2stem_compound_pct": round(100.0 * n_cmp / max(len(hapax), 1), 2),
    }


def run_exp1117() -> dict:
    print("=== Exp1117: Cross-Manuscript 7-Section & Currier A/B Window-Matched FP8 + Hapax h2 Map ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st if st else w

    cnt_all = Counter(strip_core(w) for w in all_p_ws)
    top100_ge2 = {s for s, _ in cnt_all.most_common(100) if len(s) >= 2}

    sec_p = defaultdict(list)
    sec_all = defaultdict(list)
    currier_p = defaultdict(list)

    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        sec = r.section
        lang = r.language
        if sec == "H" and lang == "A":
            skey = "Herbal_A"
        elif sec == "H" and lang == "B":
            skey = "Herbal_B"
        elif sec == "B":
            skey = "Balneo_Q13"
        elif sec == "S":
            skey = "Stars_Q20"
        elif sec == "P":
            skey = "Pharma"
        elif sec in ("A", "Z"):
            skey = "Astro_Zodiac"
        elif sec == "C":
            skey = "Cosmo"
        else:
            skey = None

        if skey:
            sec_all[skey].extend(ws)
            if r.locus_class == "P":
                sec_p[skey].extend(ws)
        if r.locus_class == "P" and lang in ("A", "B"):
            currier_p[f"Currier_{lang}_AllP"].extend(ws)

    # Reference Hapax length weights from Stars Q20 W=5,000
    ms_cnt = Counter(sec_p["Stars_Q20"][:5000])
    ms_hl = Counter(len(w) for w, c in ms_cnt.items() if c == 1 and 4 <= len(w) <= 8)
    tot_hl = max(sum(ms_hl.values()), 1)
    ref_lw = {L: ms_hl[L] / tot_hl for L in range(4, 9)}

    def eval_window(label: str, words: list[str], target_w: int) -> dict:
        actual_n = min(len(words), target_w)
        sub = words[:actual_n]
        an = analyze_3factor_h2_anatomy(sub, ref_len_weights=ref_lw)
        d1c = _d1_and_compound_rates(sub, strip_core, top100_ge2)
        fp8 = an["fp8"]
        f1 = an["factor1_band_and_length"]
        f2 = an["factor2_core_ngram_closure"]
        f3a = an["factor3_word_position_h2"]["all_tokens"]
        out = {
            "target_window": target_w,
            "actual_n_tokens": actual_n,
            "window_full": bool(len(words) >= target_w),
            "total_section_tokens": len(words),
            "fp8": fp8,
            "band_h2": {
                "h2_all": f1["h2_all"],
                "h2_core_self": f1["h2_core_self"],
                "h2_mid_self": f1["h2_mid_self"],
                "h2_hapax_self": f1["h2_hapax_self"],
                "len_matched_core_h2": f1["len_matched_core_h2"],
                "len_matched_hapax_h2": f1["len_matched_hapax_h2"],
                "avg_len_core": f1["avg_len_core"],
                "avg_len_hapax": f1["avg_len_hapax"],
                "hapax_ce_under_core_bits": f1["hapax_cross_entropy_under_core_bits"],
            },
            "core_closure": f2,
            "position_h2_all": f3a,
            "hapax_d1_and_compound": d1c,
        }
        print(
            f"  {label:22s} (N={actual_n:5d}/{len(words):5d}) | h2={fp8['h2_char_bits']:.2f} "
            f"(Core={f1['h2_core_self']:.2f},Hpx={f1['h2_hapax_self']:.2f},LM={f1['len_matched_core_h2']:.2f}/{f1['len_matched_hapax_h2']:.2f}) | "
            f"B={fp8['heaps_beta']:.3f} Hpx={fp8['hapax_type_pct']:.1f}% FP8={str(fp8['passes_fp8_double_paradox']):5s} | "
            f"Len(C/H)={f1['avg_len_core']:.2f}/{f1['avg_len_hapax']:.2f} | "
            f"C3={f2['char3_core_closure_pct']:5.1f}% 100%C3={f2['hapax_words_100pct_core_char3_pct']:4.1f}% | "
            f"d1={d1c['hapax_d1_to_core_pct']:4.1f}% Cmp={d1c['hapax_2stem_compound_pct']:4.1f}% | "
            f"Pos(S/M/E)={f3a['start_h2']:.2f}/{f3a['medial_h2']:.2f}/{f3a['end_h2']:.2f}"
        )
        return out

    order = ["Herbal_A", "Herbal_B", "Balneo_Q13", "Stars_Q20", "Pharma", "Astro_Zodiac", "Cosmo"]

    print("\n--- Window W=2,500 (7 Sections @P, plus All-Locus for Pharma/Astro_Zodiac/Cosmo) ---")
    w2500 = {}
    for sk in order:
        ws = sec_p[sk] if len(sec_p[sk]) >= 1200 else sec_all[sk]
        tag = f"{sk}_P" if len(sec_p[sk]) >= 1200 else f"{sk}_All"
        w2500[tag] = eval_window(tag, ws, 2500)
    # Also include Pharma_All if Pharma_P < 2500
    if len(sec_p["Pharma"]) < 2500 and len(sec_all["Pharma"]) > len(sec_p["Pharma"]):
        w2500["Pharma_All"] = eval_window("Pharma_All", sec_all["Pharma"], 2500)

    print("\n--- Window W=5,000 (Large Sections + Currier A vs B Pooled) ---")
    w5000 = {}
    for sk in ("Herbal_A", "Balneo_Q13", "Stars_Q20"):
        w5000[f"{sk}_P"] = eval_window(f"{sk}_P", sec_p[sk], 5000)
    for ck in ("Currier_A_AllP", "Currier_B_AllP"):
        w5000[ck] = eval_window(ck, currier_p[ck], 5000)

    # Non-overlapping 2,500-word block distribution for Currier A vs Currier B
    print("\n--- Non-Overlapping W=2,500 Block Comparison: Currier A vs Currier B ---")
    cur_blocks = {}
    for ck in ("Currier_A_AllP", "Currier_B_AllP"):
        ws = currier_p[ck]
        n_blk = len(ws) // 2500
        b_h2, b_core, b_hpx_h2, b_beta, b_hpx, b_c3, b_d1 = [], [], [], [], [], [], []
        b_pass = 0
        for i in range(n_blk):
            sub = ws[i * 2500:(i + 1) * 2500]
            an = analyze_3factor_h2_anatomy(sub, ref_len_weights=ref_lw)
            d1c = _d1_and_compound_rates(sub, strip_core, top100_ge2)
            b_h2.append(an["fp8"]["h2_char_bits"])
            b_core.append(an["factor1_band_and_length"]["h2_core_self"])
            b_hpx_h2.append(an["factor1_band_and_length"]["h2_hapax_self"])
            b_beta.append(an["fp8"]["heaps_beta"])
            b_hpx.append(an["fp8"]["hapax_type_pct"])
            b_c3.append(an["factor2_core_ngram_closure"]["char3_core_closure_pct"])
            b_d1.append(d1c["hapax_d1_to_core_pct"])
            if an["fp8"]["passes_fp8_double_paradox"]:
                b_pass += 1
        cur_blocks[ck] = {
            "n_blocks_2500": n_blk,
            "fp8_pass_blocks": b_pass,
            "h2_mean": round(float(np.mean(b_h2)), 3),
            "h2_std": round(float(np.std(b_h2)), 3),
            "core_h2_mean": round(float(np.mean(b_core)), 3),
            "hapax_h2_mean": round(float(np.mean(b_hpx_h2)), 3),
            "heaps_beta_mean": round(float(np.mean(b_beta)), 3),
            "hapax_pct_mean": round(float(np.mean(b_hpx)), 2),
            "char3_closure_mean": round(float(np.mean(b_c3)), 2),
            "d1_to_core_mean": round(float(np.mean(b_d1)), 2),
        }
        cb = cur_blocks[ck]
        print(
            f"  {ck:16s} ({n_blk:2d} blocks) | FP8 Pass={b_pass}/{n_blk} | "
            f"h2={cb['h2_mean']:.3f}+/-{cb['h2_std']:.3f} (Core={cb['core_h2_mean']:.2f}, Hpx={cb['hapax_h2_mean']:.2f}) | "
            f"B={cb['heaps_beta_mean']:.3f} Hpx={cb['hapax_pct_mean']:.1f}% | C3={cb['char3_closure_mean']:.1f}% d1={cb['d1_to_core_mean']:.1f}%"
        )

    out = {
        "experiment": "Exp1117",
        "title": "Cross-Manuscript 7-Section & Currier A/B Window-Matched FP8 + Hapax h2 3-Factor Anatomy Map (W=2,500 & W=5,000)",
        "section_token_counts": {k: {"prose_P": len(sec_p[k]), "all_loci": len(sec_all[k])} for k in order},
        "window_2500": w2500,
        "window_5000": w5000,
        "currier_AB_2500_blocks": cur_blocks,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp1117()
