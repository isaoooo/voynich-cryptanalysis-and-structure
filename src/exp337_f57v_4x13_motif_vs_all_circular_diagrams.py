#!/usr/bin/env python3
"""
Exp337: Comparing f57v's 4x13 Cyclic Motif (`o l d r v x k m f t r y c`) Against
All Astronomical & Cosmological Circular Diagrams (`f67r1..f69v`, `f57v`–`f86v`).

Tests whether ANY other circular diagram ring in MS 408 shares:
  1. Single-character glyph-ring structure (like f57v Ring 3's 52 single-char tokens),
  2. High circular autocorrelation / quadrant periodicity (4-fold or lag-13),
  3. High overlap with f57v Ring 3's exact 14-char key inventory (`cdfiklmoprtvxy`),
  4. Vowel-drop / Gallows+Suffix consonantal surge (like f57v Ring 3's 7.7% vowels vs 61.6% G+S).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp337_f57v_4x13_motif_vs_all_circular_diagrams.json"


def run_exp337() -> dict:
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    r3_set = set("cdfiklmoprtvxy")
    vowels = set("eoa")
    gallows = set("ktpf")
    suf_cons = set("ylrnm")

    # Scan ALL circular / ring loci (`@C*`, `+C*`, `@R*`) across the entire manuscript (n_tokens >= 8)
    ring_records = []
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        if not ("C" in lt or "R" in lt) or "L" in lt:
            continue
        ws = [t.word for t in ln.tokens]
        if len(ws) < 8:
            continue
        mean_len = float(np.mean([len(w) for w in ws]))
        pct_1char = 100.0 * sum(1 for w in ws if len(w) == 1) / len(ws)
        all_ch = [ch for w in ws for ch in w]
        n_ch = max(1, len(all_ch))
        v_pct = 100.0 * sum(1 for c in all_ch if c in vowels) / n_ch
        g_pct = 100.0 * sum(1 for c in all_ch if c in gallows) / n_ch
        s_pct = 100.0 * sum(1 for c in all_ch if c in suf_cons) / n_ch
        r3_cov_ch = 100.0 * sum(1 for c in all_ch if c in r3_set) / n_ch
        # Best circular token autocorrelation lag in [4, len//2]
        n_w = len(ws)
        best_lag, best_m = 0, 0.0
        for lag in range(4, max(5, n_w // 2 + 1)):
            m = sum(1 for i in range(n_w) if ws[i] == ws[(i + lag) % n_w]) / n_w
            if m > best_m:
                best_m = m
                best_lag = lag
        ring_records.append({
            "folio": ln.folio,
            "section": fmeta.get(ln.folio, {}).get("I", "?"),
            "line_id": str(ln.line_id),
            "locus_type": lt,
            "n_tokens": n_w,
            "mean_word_len": round(mean_len, 2),
            "pct_1char_tokens": round(pct_1char, 1),
            "vowel_eoa_pct": round(v_pct, 1),
            "gallows_plus_suf_pct": round(g_pct + s_pct, 1),
            "f57v_ring3_char_overlap_pct": round(r3_cov_ch, 1),
            "best_circular_lag": best_lag,
            "best_circular_match_pct": round(best_m * 100.0, 1),
        })

    # Rank by (pct_1char_tokens, best_circular_match_pct) and by lowest vowel_eoa_pct
    by_1char = sorted(ring_records, key=lambda x: (x["pct_1char_tokens"], x["best_circular_match_pct"]), reverse=True)
    by_period = sorted(ring_records, key=lambda x: x["best_circular_match_pct"], reverse=True)
    by_low_vowel = sorted(ring_records, key=lambda x: x["vowel_eoa_pct"])

    # Also check f67-f69 Astronomical folios specifically
    astro_f67_69 = [r for r in ring_records if r["folio"].startswith(("f67", "f68", "f69"))]
    non_f57v_rings = [r for r in ring_records if r["folio"] != "f57v"]

    out = {
        "experiment": "Exp337_f57v_4x13_Motif_Vs_All_Circular_Diagrams",
        "total_circular_rings_ge8_tokens": len(ring_records),
        "n_astro_f67_69_rings": len(astro_f67_69),
        "n_rings_with_ge50pct_1char_tokens": sum(1 for r in ring_records if r["pct_1char_tokens"] >= 50.0),
        "n_rings_with_circular_match_ge50pct": sum(1 for r in ring_records if r["best_circular_match_pct"] >= 50.0),
        "top_5_by_1char_glyph_structure": by_1char[:5],
        "top_5_by_circular_periodicity": by_period[:5],
        "top_5_lowest_vowel_rings": by_low_vowel[:5],
        "non_f57v_summary": {
            "n_rings": len(non_f57v_rings),
            "mean_vowel_pct": round(float(np.mean([r["vowel_eoa_pct"] for r in non_f57v_rings])), 1),
            "min_vowel_pct": round(float(np.min([r["vowel_eoa_pct"] for r in non_f57v_rings])), 1),
            "max_circular_match_pct": round(float(np.max([r["best_circular_match_pct"] for r in non_f57v_rings])), 1),
            "max_1char_pct": round(float(np.max([r["pct_1char_tokens"] for r in non_f57v_rings])), 1),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print(f"\n=== ALL {len(ring_records)} CIRCULAR RINGS IN MS 408 (n_tok >= 8) ===")
    print(f"  Rings with >=50% 1-char tokens: {out['n_rings_with_ge50pct_1char_tokens']}")
    print(f"  Rings with >=50% circular periodicity: {out['n_rings_with_circular_match_ge50pct']}")
    print("\n--- TOP 5 BY CIRCULAR PERIODICITY ---")
    for r in by_period[:5]:
        print(f"  {r['folio']:5s}.{r['line_id']:2s} ({r['section']}, n={r['n_tokens']:2d}): match={r['best_circular_match_pct']:5.1f}% (lag={r['best_circular_lag']:2d}) | 1-char={r['pct_1char_tokens']:5.1f}% | V={r['vowel_eoa_pct']:4.1f}% | G+S={r['gallows_plus_suf_pct']:4.1f}%")
    print("\n--- TOP 5 LOWEST VOWEL RINGS ---")
    for r in by_low_vowel[:5]:
        print(f"  {r['folio']:5s}.{r['line_id']:2s} ({r['section']}, n={r['n_tokens']:2d}): V={r['vowel_eoa_pct']:4.1f}% | G+S={r['gallows_plus_suf_pct']:4.1f}% | 1-char={r['pct_1char_tokens']:5.1f}% | match={r['best_circular_match_pct']:5.1f}%")
    print(f"\n--- NON-f57v RINGS SUMMARY (n={out['non_f57v_summary']['n_rings']}) ---")
    print(f"  {out['non_f57v_summary']}")
    return out


if __name__ == "__main__":
    run_exp337()
