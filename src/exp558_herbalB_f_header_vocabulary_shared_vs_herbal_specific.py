#!/usr/bin/env python3
"""
Exp558: Anatomy of Herbal-B's Genre-Driven Line-0 f-Header Vocabulary (Shared B-Lexicon vs Herbal-A Bridge).

Prior-check context (src/check_prior_experiments.py):
  - Exp549: Line-0 p/f stems form a standardized lexicon across Balneo & Q20 (cos=0.862).
  - Exp552/555: 2x2 Davis Scribe x Genre control proved BOTH Scribe 2 (34.0% vs 16.2%, p=0.0011)
    and Scribe 3 (52.2% vs 16.1%, p=0.00013) double/triple Line-0 f-share in Herbal-B -> 100% genre.

Tests on Line-0 f-bearing peeled stems across Herbal_B, Balneo, Q20, and Herbal_A:
  1. Compare Herbal-B Line-0 f-stems against (a) Q20+Balneo f-stems and (b) Herbal-A f-stems
     (cosine similarity, Jaccard overlap, and Herbal-B exclusive f-stem rate).
  2. Test whether Herbal-B's surge comes from a few repeated canonical f-stems (e.g. fch, fched, etc.)
     or a diverse herbal-specific f-vocabulary (type-token ratio & hapax rate comparison).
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

OUT_JSON = ROOT / "results" / "exp558_herbalB_f_header_vocabulary_shared_vs_herbal_specific.json"


def _sec(ln, fm) -> str:
    fn = _fnum(ln.folio)
    if 75 <= fn <= 84:
        return "Balneo"
    if 103 <= fn <= 116:
        return "Q20"
    if fm.get("I") == "H" and fm.get("L") == "B":
        return "Herbal_B"
    if fm.get("I") == "H" and fm.get("L") == "A":
        return "Herbal_A"
    return "Other_Prose"


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1) & set(c2)
    dot = sum(c1[k] * c2[k] for k in keys)
    n1 = sum(v * v for v in c1.values()) ** 0.5
    n2 = sum(v * v for v in c2.values()) ** 0.5
    return float(dot / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def run_exp558() -> dict:
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    f_stems = defaultdict(Counter)
    paras = []
    cur, cur_fol = [], None
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3:
                paras.append((cur_fol, cur[0]))
            cur, cur_fol = [], ln.folio
        cur.append(ln)
    if len(cur) >= 3:
        paras.append((cur_fol, cur[0]))

    for fol, l0 in paras:
        sec = _sec(l0, fmeta.get(fol, {}))
        for t in l0.tokens:
            if "f" in t.word and "p" not in t.word:
                st = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
                f_stems[sec][st] += 1

    qb = f_stems["Q20"] + f_stems["Balneo"]
    hb = f_stems["Herbal_B"]
    ha = f_stems["Herbal_A"]

    def _stats(c: Counter):
        toks = sum(c.values())
        types = len(c)
        hap = sum(1 for v in c.values() if v == 1)
        fch_n = sum(v for k, v in c.items() if "fch" in k)
        return {
            "tokens": toks,
            "unique_stems": types,
            "ttr": round(types / max(toks, 1), 3),
            "hapax_pct": round(100.0 * hap / max(types, 1), 2),
            "fch_family_pct": round(100.0 * fch_n / max(toks, 1), 2),
            "top8_stems": c.most_common(8),
        }

    # Share of Herbal-B f-tokens whose stem appears in Q20+Balneo vs Herbal-A
    hb_in_qb_tok = sum(v for k, v in hb.items() if k in qb)
    hb_in_ha_tok = sum(v for k, v in hb.items() if k in ha)
    hb_excl_tok = sum(v for k, v in hb.items() if k not in qb and k not in ha)
    hb_tot = max(sum(hb.values()), 1)

    # Test if Herbal-B f-tokens share more with Q20+Balneo or Herbal-A
    or_qb_ha, p_qb_ha = fisher_exact([
        [hb_in_qb_tok, hb_tot - hb_in_qb_tok],
        [hb_in_ha_tok, hb_tot - hb_in_ha_tok],
    ])

    # Compare fch-family share in Herbal-B vs Q20+Balneo
    hb_fch = sum(v for k, v in hb.items() if "fch" in k)
    qb_fch = sum(v for k, v in qb.items() if "fch" in k)
    or_fch, p_fch = fisher_exact([[hb_fch, hb_tot - hb_fch], [qb_fch, sum(qb.values()) - qb_fch]])

    res = {
        "experiment": "Exp558",
        "title": "Herbal-B Genre-Driven Line-0 f-Header Vocabulary — Shared Currier-B vs Herbal-A Bridge",
        "prior_check": ["Exp549", "Exp552", "Exp555"],
        "section_f_profiles": {
            "Herbal_B": _stats(hb),
            "Q20_plus_Balneo": _stats(qb),
            "Herbal_A": _stats(ha),
        },
        "herbalB_f_stem_similarity": {
            "cos_HerbalB_vs_Q20Balneo": round(_cos(hb, qb), 4),
            "cos_HerbalB_vs_HerbalA": round(_cos(hb, ha), 4),
            "cos_HerbalA_vs_Q20Balneo": round(_cos(ha, qb), 4),
            "herbalB_tokens_in_Q20Balneo_pct": round(100.0 * hb_in_qb_tok / hb_tot, 2),
            "herbalB_tokens_in_HerbalA_pct": round(100.0 * hb_in_ha_tok / hb_tot, 2),
            "herbalB_exclusive_tokens_pct": round(100.0 * hb_excl_tok / hb_tot, 2),
            "qb_vs_ha_token_overlap_fisher_or": round(float(or_qb_ha), 3),
            "qb_vs_ha_token_overlap_fisher_p": round(float(p_qb_ha), 5),
            "fch_family_hb_vs_qb_fisher_or": round(float(or_fch), 3),
            "fch_family_hb_vs_qb_fisher_p": round(float(p_fch), 5),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp558()
