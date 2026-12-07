#!/usr/bin/env python3
"""
Exp897 ([Hole L4-1 Cross-Section Control]): Does the P0_w0 Grammar Break
(Exp890/893) Occur ONLY on Plant Pages (Herbal-A/B), OR Equally in Non-Plant
Sections (Balneo & Stars)?
=============================================================================
Exp890 & Exp893 showed Herbal-A P0_w0 paragraph openers carry 25.5% gallows-
free folio-specific cores (OR=6.54) and break MS 408's standard 3-part
grammar (BPC +0.851 b/ch, <=L1 61.7% vs 97.2%).

Crucial control:
  If P0_w0 is specifically a PLANT-NAME title slot, the effect should be
  sharply stronger in Herbal-A / Herbal-B (1 plant per page) than in Balneo
  and Stars (which have NO plants!).
  Conversely, if Balneo and Stars show the EXACT SAME P0_w0 BPC surge,
  <=L1 drop, and gallows-free rarity, then P0_w0 is a universal codex-wide
  paragraph-opening morphological convention!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp893_herbalA_p0w0_and_pharma_bridge_internal_structure_vs_foreign_nouns import (
    fit_bigram_lm,
    word_bpc,
)


def map_sec5(sec: str, lang: str) -> str | None:
    if sec == "H":
        return "Herbal_A" if lang == "A" else "Herbal_B"
    return {"P": "Pharma", "B": "Balneo", "S": "Stars"}.get(sec)


def run_exp897() -> dict:
    print("=== Exp897 ([Hole L4-1 Cross-Section Control]): P0_w0 Grammar Break Across All 5 Sections ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if r.locus_class == "P"]
    r1_set, _, r3_set, gv_108 = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    alpha = "".join(sorted({c for w in all_ws for c in w}))
    bg_all, ug_all, v_all = fit_bigram_lm(all_ws)

    def gallows_free_core(w: str) -> str:
        w_ng = re.sub(r"[pftk]", "", w)
        if not w_ng:
            return w
        _, st, _ = strip_with_rings(w_ng, r1_s, r3_s)
        return st if st else w_ng

    sec_p0 = defaultdict(list)
    sec_int = defaultdict(list)
    sec_df = defaultdict(lambda: defaultdict(set))

    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        sc = map_sec5(r.section, r.language)
        if sc is None:
            continue
        ws = [t.word for t in r.tokens]
        for w in ws:
            sec_df[sc][gallows_free_core(w)].add(r.folio)
        if r.locus_type.startswith("@"):
            sec_p0[sc].append(ws[0])
            if len(ws) >= 3:
                sec_int[sc].extend(ws[1:-1])
        else:
            if len(ws) >= 3:
                sec_int[sc].extend(ws[1:-1])

    results = {}
    for sc in ("Herbal_A", "Pharma", "Herbal_B", "Balneo", "Stars"):
        p0 = sec_p0[sc]
        it = sec_int[sc]
        rare_s = {s for s, fs in sec_df[sc].items() if len(fs) <= 3}
        a = sum(1 for w in p0 if gallows_free_core(w) in rare_s)
        c = sum(1 for w in it if gallows_free_core(w) in rare_s)
        orr, pv_r = fisher_exact([[a, len(p0) - a], [c, len(it) - c]])

        b_p0 = [word_bpc(w, bg_all, ug_all, v_all) for w in p0]
        b_it = [word_bpc(w, bg_all, ug_all, v_all) for w in it]
        _, pv_b = mannwhitneyu(b_p0, b_it, alternative="two-sided")

        l1_p0 = round(100.0 * sum(1 for w in p0 if w in gv_108 or has_lev1_in_set(w, gv_108, alpha)) / max(len(p0), 1), 1)
        l1_it = round(100.0 * sum(1 for w in it[:600] if w in gv_108 or has_lev1_in_set(w, gv_108, alpha)) / max(min(len(it), 600), 1), 1)

        results[sc] = {
            "n_p0w0": len(p0),
            "mean_len": round(float(np.mean([len(w) for w in p0])), 2),
            "gallows_free_rare_pct": round(100.0 * a / max(len(p0), 1), 2),
            "int_rare_pct": round(100.0 * c / max(len(it), 1), 2),
            "rare_or": round(float(orr), 2),
            "rare_p": float(pv_r),
            "p0_bpc": round(float(np.mean(b_p0)), 3),
            "int_bpc": round(float(np.mean(b_it)), 3),
            "bpc_excess": round(float(np.mean(b_p0) - np.mean(b_it)), 3),
            "bpc_p": float(pv_b),
            "p0_lev1_pct": l1_p0,
            "int_lev1_pct": l1_it,
        }
        print(
            f"  [{sc:9s} n={len(p0):3d} len={results[sc]['mean_len']:.2f}] "
            f"GF-Rare={results[sc]['gallows_free_rare_pct']:5.1f}% vs {results[sc]['int_rare_pct']:4.1f}% (OR={orr:5.2f}) | "
            f"BPC {results[sc]['bpc_excess']:+.3f}b | <=L1={l1_p0:5.1f}% vs {l1_it:5.1f}%"
        )

    out = {
        "experiment": "Exp897_CrossSection_P0w0_Grammar_Break_HerbalA_vs_HerbalB_Balneo_Stars",
        "sections": results,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp897_cross_section_p0w0_grammar_break_herbalA_vs_herbalB_balneo_stars.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp897()
