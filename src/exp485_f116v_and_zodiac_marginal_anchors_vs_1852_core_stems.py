#!/usr/bin/env python3
"""
Exp485: Direct Audit of MS 408's Physical Anchor Folios (f116v Mixed-Script Folio,
Zodiac 12-Month Nymph Labels, and f1r Opening Folio) Against the 1,852 Dual-Peeled Core!

Tests directly from data/ZL3b-n.txt:
  1. f116v (the ONLY folio mixing Voynichese with German/Latin marginalia):
     Lists every Voynichese token on f116v, its dual-peeled stem, its exact raw & peeled
     frequency in the rest of MS 408, and its strongest section affinity.
  2. Zodiac 12-Month Nymph Labels (Lz on f70v2-f73v):
     Measures what % of Zodiac Lz peeled stems appear inside the 1,852 prose core AND
     tests whether Zodiac Lz peeled-stem vocabulary separates Pre-Solstice (Pisces-Gemini)
     vs Post-Solstice (Cancer-Sagittarius) months!
  3. f1r Opening Folio: Coverage of f1r's peeled stems in the rest of MS 408.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)

OUT_JSON = ROOT / "results" / "exp485_f116v_and_zodiac_marginal_anchors_vs_1852_core_stems.json"
PRE_SOLSTICE = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
POST_SOLSTICE = {"f72v3", "f72v2", "f72v1", "f73r", "f73v"}


def run_exp485() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Build prose reference counts (excluding f116v & Zodiac)
    prose_raw = Counter()
    prose_pl = Counter()
    sec_pl = defaultdict(Counter)

    f116v_toks = []
    f1r_toks = []
    zodiac_lz_pre, zodiac_lz_post = [], []

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.folio == "f116v":
            f116v_toks.extend(ws)
            continue
        if ln.folio == "f1r" and "P" in lt:
            f1r_toks.extend(ws)
        if ln.section == "Z" and "Lz" in lt:
            if ln.folio in PRE_SOLSTICE:
                zodiac_lz_pre.extend(ws)
            elif ln.folio in POST_SOLSTICE:
                zodiac_lz_post.extend(ws)
            continue
        if "P" in lt and len(ws) >= 3:
            sec = "Herbal_A" if (ln.section == "H" and str(ln.language) == "A") else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
            for w in ws:
                prose_raw[w] += 1
                pl = _peel(w, ROT_PREFS, CLOSE_SUFS)
                prose_pl[pl] += 1
                sec_pl[sec][pl] += 1

    # 1. Analyze f116v tokens
    f116v_dossier = []
    for w in f116v_toks:
        pl = _peel(w, ROT_PREFS, CLOSE_SUFS)
        sec_hits = {s: int(sec_pl[s][pl]) for s in ("Herbal_A", "Balneo", "Q20")}
        best_sec = max(sec_hits, key=sec_hits.get) if sum(sec_hits.values()) > 0 else "NONE"
        f116v_dossier.append({
            "word": w,
            "peeled_stem": pl,
            "raw_count_in_prose": int(prose_raw[w]),
            "peeled_count_in_prose": int(prose_pl[pl]),
            "best_section": best_sec,
            "section_counts": sec_hits,
        })

    # 2. Zodiac Lz vs prose core + Pre- vs Post-Solstice stem overlap
    all_lz = zodiac_lz_pre + zodiac_lz_post
    lz_raw_cov = sum(1 for w in all_lz if prose_raw[w] >= 1) / max(len(all_lz), 1)
    lz_pl_cov = sum(1 for w in all_lz if prose_pl[_peel(w, ROT_PREFS, CLOSE_SUFS)] >= 1) / max(len(all_lz), 1)

    pre_st = Counter(_peel(w, ROT_PREFS, CLOSE_SUFS) for w in zodiac_lz_pre)
    post_st = Counter(_peel(w, ROT_PREFS, CLOSE_SUFS) for w in zodiac_lz_post)
    # Test a-stem vs e-stem (containing 'a' vs 'e' in peeled stem!) across Pre vs Post solstice
    pre_a = sum(c for s, c in pre_st.items() if "a" in s and "e" not in s)
    pre_e = sum(c for s, c in pre_st.items() if "e" in s and "a" not in s)
    post_a = sum(c for s, c in post_st.items() if "a" in s and "e" not in s)
    post_e = sum(c for s, c in post_st.items() if "e" in s and "a" not in s)
    or_sol, p_sol = fisher_exact([[pre_a, pre_e], [post_a, post_e]])

    # 3. f1r opening folio peeled coverage
    f1r_raw_cov = sum(1 for w in f1r_toks if prose_raw[w] >= 2) / max(len(f1r_toks), 1)
    f1r_pl_cov = sum(1 for w in f1r_toks if prose_pl[_peel(w, ROT_PREFS, CLOSE_SUFS)] >= 2) / max(len(f1r_toks), 1)

    result = {
        "experiment": "Exp485",
        "f116v_anchor_audit": {
            "n_tokens": len(f116v_toks),
            "n_attested_raw_in_prose": sum(1 for d in f116v_dossier if d["raw_count_in_prose"] > 0),
            "n_attested_peeled_in_prose": sum(1 for d in f116v_dossier if d["peeled_count_in_prose"] > 0),
            "tokens": f116v_dossier,
        },
        "zodiac_lz_core_audit": {
            "n_lz_tokens": len(all_lz),
            "raw_prose_coverage_pct": round(lz_raw_cov * 100.0, 2),
            "peeled_prose_coverage_pct": round(lz_pl_cov * 100.0, 2),
            "pre_vs_post_solstice_peeled_a_vs_e": {
                "pre_a_vs_e": f"{pre_a} vs {pre_e}",
                "post_a_vs_e": f"{post_a} vs {post_e}",
                "odds_ratio": round(float(or_sol), 3),
                "fisher_p": round(float(p_sol), 5),
            },
        },
        "f1r_opening_folio_coverage": {
            "n_tokens": len(f1r_toks),
            "raw_prose_cov_pct": round(f1r_raw_cov * 100.0, 2),
            "peeled_prose_cov_pct": round(f1r_pl_cov * 100.0, 2),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp485 (f116v, Zodiac Lz & f1r Anchor Audit vs 1,852 Core) saved to {OUT_JSON}")
    f116 = result["f116v_anchor_audit"]
    print(f"  f116v (n={f116['n_tokens']}): raw_attested={f116['n_attested_raw_in_prose']}/{f116['n_tokens']} | peeled_attested={f116['n_attested_peeled_in_prose']}/{f116['n_tokens']}")
    for d in f116v_dossier[:8]:
        print(f"    {d['word']:12s} -> stem={d['peeled_stem']:8s} | raw={d['raw_count_in_prose']:3d} | peeled={d['peeled_count_in_prose']:4d} | best={d['best_section']}")
    z = result["zodiac_lz_core_audit"]
    print(f"  Zodiac Lz (n={z['n_lz_tokens']}): raw_cov={z['raw_prose_coverage_pct']}% -> peeled_cov={z['peeled_prose_coverage_pct']}% | Solstice a/e OR={z['pre_vs_post_solstice_peeled_a_vs_e']['odds_ratio']} (p={z['pre_vs_post_solstice_peeled_a_vs_e']['fisher_p']})")
    print(f"  f1r (n={len(f1r_toks)}): raw_cov={result['f1r_opening_folio_coverage']['raw_prose_cov_pct']}% -> peeled_cov={result['f1r_opening_folio_coverage']['peeled_prose_cov_pct']}%")
    return result


if __name__ == "__main__":
    run_exp485()
