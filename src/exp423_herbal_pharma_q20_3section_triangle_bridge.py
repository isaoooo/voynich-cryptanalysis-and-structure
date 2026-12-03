#!/usr/bin/env python3
"""
Exp423: The 3-Section Triangle Bridge — Herbal (Plants) <-> Pharma Lf (Plant Parts) <->
Quire-20 Recipes (f103r-f116r).

Tests whether the 48 Pharma plant-part labels (Lf) that reappear in Q20 recipes ALSO
reappear preferentially in Herbal plant pages (Herbal-A & Herbal-B), establishing a
codex-wide 3-section materia medica triangle:
  1. 2x2 Fisher Exact test: Among all 122 unique Pharma Lf labels, are those attested in
     Q20 recipes significantly enriched in Herbal prose vs Lf labels absent from Q20?
  2. Lists the Top-15 3-Section Triangle Words (attested in Pharma Lf + Herbal + Q20).
  3. Ranks the Top-10 Herbal folios most enriched in Pharma Lf vocabulary!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp423_herbal_pharma_q20_3section_triangle_bridge.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp423() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set = set()
    herbal_cnt = Counter()
    herbal_by_f = defaultdict(list)
    q20_cnt = Counter()

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif (1 <= fn <= 57 or fn in (65, 66)) and "P" in lt:
            herbal_cnt.update(ws)
            herbal_by_f[ln.folio].extend(ws)
        elif 103 <= fn <= 116 and "P" in lt:
            q20_cnt.update(ws)

    # 2x2 contingency among the 122 unique Pharma Lf labels: In Q20 vs In Herbal
    a = sum(1 for w in lf_set if w in q20_cnt and w in herbal_cnt)
    b = sum(1 for w in lf_set if w in q20_cnt and w not in herbal_cnt)
    c = sum(1 for w in lf_set if w not in q20_cnt and w in herbal_cnt)
    d = sum(1 for w in lf_set if w not in q20_cnt and w not in herbal_cnt)
    or_tri, p_tri = fisher_exact([[a, b], [c, d]])

    tri_words = sorted(
        [w for w in lf_set if w in q20_cnt and w in herbal_cnt],
        key=lambda w: herbal_cnt[w] + q20_cnt[w],
        reverse=True,
    )

    # Rank Herbal folios by fraction of tokens belonging to the 3-section triangle set
    tri_set = set(tri_words)
    herbal_folio_rows = []
    for f, ws in sorted(herbal_by_f.items()):
        if len(ws) < 40:
            continue
        hits = sum(1 for w in ws if w in tri_set)
        uniq_hits = len(set(ws) & tri_set)
        herbal_folio_rows.append({
            "folio": f,
            "currier": meta.get(f, {}).get("L", "?"),
            "n_tokens": len(ws),
            "triangle_token_share_pct": round(hits / len(ws) * 100.0, 2),
            "unique_triangle_words": uniq_hits,
        })
    herbal_folio_rows.sort(key=lambda x: x["triangle_token_share_pct"], reverse=True)

    result = {
        "experiment": "Exp423",
        "contingency_122_Lf_labels_Herbal_x_Q20": {
            "both_Herbal_and_Q20": a,
            "Q20_only": b,
            "Herbal_only": c,
            "neither": d,
            "pct_of_Q20_Lf_also_in_Herbal": round(a / max(a + b, 1) * 100.0, 2),
            "pct_of_nonQ20_Lf_in_Herbal": round(c / max(c + d, 1) * 100.0, 2),
            "odds_ratio": round(float(or_tri), 3),
            "fisher_p": float(f"{p_tri:.3e}"),
        },
        "top15_3section_triangle_words": [
            {
                "word": w,
                "herbal_count": herbal_cnt[w],
                "q20_count": q20_cnt[w],
                "five_dial": "|".join(_extract_5slots(w, sub_map)),
            }
            for w in tri_words[:15]
        ],
        "top10_herbal_folios_enriched_in_triangle_vocab": herbal_folio_rows[:10],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp423 (Herbal <-> Pharma Lf <-> Q20 3-Section Triangle) saved to {OUT_JSON}")
    ct = result["contingency_122_Lf_labels_Herbal_x_Q20"]
    print(f"  2x2 Lf Triangle: InQ20->Herbal={ct['pct_of_Q20_Lf_also_in_Herbal']:.1f}% ({a}/{a+b}) vs NonQ20->Herbal={ct['pct_of_nonQ20_Lf_in_Herbal']:.1f}% ({c}/{c+d}) | OR={ct['odds_ratio']} (p={ct['fisher_p']:.3e})")
    print(f"  Top-5 Triangle words: {[(x['word'], x['herbal_count'], x['q20_count']) for x in result['top15_3section_triangle_words'][:5]]}")
    print(f"  Top-5 Herbal folios : {[(x['folio'], x['triangle_token_share_pct']) for x in herbal_folio_rows[:5]]}")
    return result


if __name__ == "__main__":
    run_exp423()
