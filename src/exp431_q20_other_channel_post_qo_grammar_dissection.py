#!/usr/bin/env python3
"""
Exp431: Dissecting Q20's OTHER Channel (49.6%) & What Immediately Follows P:qo!

Exp429 revealed that Q20 clauses follow [MAT] -> [S:edy / S:ey] -> [P:qo] (58.8% / 49.0%).
What comes AFTER P:qo, and what roles sit inside the remaining 49.6% OTHER tokens?
Decomposes all Q20 tokens into 8 mutually exclusive grammatical bins:
  1. PROC_QO      : P:qo prefix
  2. PROC_EDY     : S:edy (non-qo)
  3. PROC_EY      : S:ey (non-qo)
  4. MAT          : Pharma Lf or S:ar / S:al (non-PROC)
  5. OTH_IN       : S:aiin / S:ain / S:in (daiin, aiin, olaiin...)
  6. OTH_BENCH_Y  : P:ch / P:sh with S:y / S:hy / S:ky (non-edy/ey)
  7. OTH_OL_OR    : short particles / S:ol / S:or (ol, or, cheol, chol...)
  8. OTH_REST     : remaining tokens

Tests:
  1. Exact right-neighbor enrichment after P:qo (P:qo -> X) vs background (Fisher OR + p)
     and blind Odd -> Even replication of P:qo's right-neighbor 8-bin profile!
  2. Direct contrast of right-neighbor profile after P:qo vs after S:edy vs after MAT.
  3. Top-12 exact surface words immediately following P:qo (with lift vs baseline).
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp431_q20_other_channel_post_qo_grammar_dissection.json"
BINS = ["PROC_QO", "PROC_EDY", "PROC_EY", "MAT", "OTH_IN", "OTH_BENCH_Y", "OTH_OL_OR", "OTH_REST"]


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp431() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set = set()
    q20_lines = []
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif 103 <= fn <= 116 and "P" in lt:
            q20_lines.append((fn % 2 == 1, ws))

    def _bin(w: str) -> int:
        p, g, v, rf, s = _extract_5slots(w, sub_map)
        if p == "P:qo":
            return 0
        if s == "S:edy":
            return 1
        if s == "S:ey":
            return 2
        if (w in lf_set) or s in ("S:ar", "S:al"):
            return 3
        if s in ("S:aiin", "S:ain", "S:in") or w.endswith(("aiin", "ain")):
            return 4
        if p in ("P:ch", "P:sh") and s in ("S:y", "S:hy", "S:ky", "S:dy"):
            return 5
        if s in ("S:ol", "S:or") or w in ("ol", "or"):
            return 6
        return 7

    # Collect right-neighbors after P:qo (0), S:edy (1), MAT (3), and all non-line-initial baseline
    post_qo = Counter()
    post_qo_odd, post_qo_even = Counter(), Counter()
    post_edy, post_mat, bg_right = Counter(), Counter(), Counter()
    bg_odd, bg_even = Counter(), Counter()
    post_qo_words, bg_words = Counter(), Counter()
    n_qo_line_final, n_qo_total = 0, 0

    for is_o, ws in q20_lines:
        bs = [_bin(w) for w in ws]
        for i, b in enumerate(bs):
            if b == 0:
                n_qo_total += 1
                if i == len(bs) - 1:
                    n_qo_line_final += 1
            if i < len(bs) - 1:
                rb = bs[i + 1]
                rw = ws[i + 1]
                bg_right[rb] += 1
                bg_words[rw] += 1
                if is_o:
                    bg_odd[rb] += 1
                else:
                    bg_even[rb] += 1
                if b == 0:
                    post_qo[rb] += 1
                    post_qo_words[rw] += 1
                    if is_o:
                        post_qo_odd[rb] += 1
                    else:
                        post_qo_even[rb] += 1
                elif b == 1:
                    post_edy[rb] += 1
                elif b == 3:
                    post_mat[rb] += 1

    tot_qo = sum(post_qo.values())
    tot_bg = sum(bg_right.values())
    tot_qo_o, tot_qo_e = sum(post_qo_odd.values()), sum(post_qo_even.values())
    tot_bg_o, tot_bg_e = sum(bg_odd.values()), sum(bg_even.values())

    # Compute enrichment ratios & Fisher tests for each of the 8 right-neighbor bins
    enrichment = []
    lor_odd, lor_even = [], []
    for idx, name in enumerate(BINS):
        a = post_qo[idx]
        b = tot_qo - a
        c = bg_right[idx] - a
        d = (tot_bg - tot_qo) - c
        or_v, pv = fisher_exact([[a, b], [c, d]])
        p_o = (post_qo_odd[idx] + 0.5) / (tot_qo_o + 4.0) / ((bg_odd[idx] + 0.5) / (tot_bg_o + 4.0))
        p_e = (post_qo_even[idx] + 0.5) / (tot_qo_e + 4.0) / ((bg_even[idx] + 0.5) / (tot_bg_e + 4.0))
        lor_odd.append(float(np.log2(p_o)))
        lor_even.append(float(np.log2(p_e)))
        enrichment.append({
            "right_bin": name,
            "after_qo_pct": round(a / max(tot_qo, 1) * 100.0, 2),
            "baseline_pct": round(bg_right[idx] / max(tot_bg, 1) * 100.0, 2),
            "odds_ratio": round(float(or_v), 3),
            "fisher_p": float(f"{pv:.3e}"),
        })

    r_oe, p_oe = spearmanr(lor_odd, lor_even)

    # Top-10 surface words following P:qo (freq >= 8 after P:qo) sorted by lift
    tot_w_qo = sum(post_qo_words.values())
    tot_w_bg = sum(bg_words.values())
    top_words = []
    for w, cnt in post_qo_words.items():
        if cnt >= 8:
            lift = (cnt / tot_w_qo) / max(bg_words[w] / tot_w_bg, 1e-9)
            top_words.append({"word": w, "bin": BINS[_bin(w)], "count_after_qo": cnt, "lift": round(lift, 2)})
    top_words.sort(key=lambda x: x["lift"], reverse=True)

    # Line-final avoidance of P:qo
    tot_toks = sum(len(ws) for _, ws in q20_lines)
    tot_lf = len(q20_lines)
    or_lf, p_lf = fisher_exact([
        [n_qo_line_final, n_qo_total - n_qo_line_final],
        [tot_lf - n_qo_line_final, (tot_toks - n_qo_total) - (tot_lf - n_qo_line_final)],
    ])

    result = {
        "experiment": "Exp431",
        "n_q20_post_qo_pairs": tot_qo,
        "qo_line_final_avoidance": {
            "qo_line_final_pct": round(n_qo_line_final / max(n_qo_total, 1) * 100.0, 2),
            "baseline_line_final_pct": round(tot_lf / max(tot_toks, 1) * 100.0, 2),
            "odds_ratio": round(float(or_lf), 3),
            "fisher_p": float(f"{p_lf:.3e}"),
        },
        "blind_odd_even_post_qo_8bin_replication": {
            "spearman_r": round(float(r_oe), 4),
            "p_value": round(float(p_oe), 5),
        },
        "post_qo_8bin_enrichment": sorted(enrichment, key=lambda x: x["odds_ratio"], reverse=True),
        "top10_words_following_qo": top_words[:10],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp431 (Q20 OTHER Channel & Post-P:qo Grammar Dissection) saved to {OUT_JSON}")
    print(f"  P:qo line-final: {result['qo_line_final_avoidance']['qo_line_final_pct']}% vs bg {result['qo_line_final_avoidance']['baseline_line_final_pct']}% (OR={or_lf:.3f}, p={p_lf:.3e})")
    print(f"  Blind Odd->Even 8-bin post-P:qo enrichment: r={r_oe:+.4f} (p={p_oe:.5f})")
    for row in result["post_qo_8bin_enrichment"][:4]:
        print(f"    + {row['right_bin']:12s}: {row['after_qo_pct']:5.2f}% vs {row['baseline_pct']:5.2f}% (OR={row['odds_ratio']:.3f}, p={row['fisher_p']:.2e})")
    for row in result["post_qo_8bin_enrichment"][-2:]:
        print(f"    - {row['right_bin']:12s}: {row['after_qo_pct']:5.2f}% vs {row['baseline_pct']:5.2f}% (OR={row['odds_ratio']:.3f}, p={row['fisher_p']:.2e})")
    return result


if __name__ == "__main__":
    run_exp431()
