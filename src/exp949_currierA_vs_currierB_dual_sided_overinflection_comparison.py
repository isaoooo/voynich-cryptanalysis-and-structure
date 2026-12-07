#!/usr/bin/env python3
"""
Exp949 ([Hole L4-1 / L4-2]): Currier A vs Currier B & 5-Section Audit of
Dual-Sided Circumfix Over-Inflection (Exp944 Replication Across Codex)
========================================================================
Exp944 proved that Quire 20 Stars (Currier B) exhibits massive dual-sided
circumfix over-inflection (Core18 LeftPre 62.5% vs Latin 3.0%; NonDest
LeftPre 17.9% / RightSuf 63.0%).

Here we test whether dual-sided circumfix over-inflection is a CODEX-WIDE
invariant across BOTH Currier A (Herbal-A, Pharma) AND Currier B (Herbal-B,
Balneo, Stars), or whether it is stronger in one dialect/section.

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp938_nondestructive_min2glyph_strip_zipf_and_word_order_recheck import (
    MIN_SUFS,
)
from exp944_stars_70pct_overinflection_left_prefix_vs_right_suffix_decomposition import (
    decompose_variation,
)


def run_exp949() -> dict:
    print("=== Exp949 ([Hole L4-1/L4-2]): Currier A vs Currier B Dual-Sided Over-Inflection Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    all_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    cnt_raw = Counter(all_ws)
    att5 = {w for w, c in cnt_raw.items() if c >= 5 and len(w) >= 2}
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def split_nd(w: str) -> tuple[str, str, str]:
        pre, rem, suf = "", w, ""
        for p in ("s", "d", "y", "t", "p", "r", "l"):
            if rem.startswith(p) and len(rem) - 1 >= 2 and rem[1:] in att5:
                pre = p
                rem = rem[1:]
                break
        for s in MIN_SUFS:
            if rem.endswith(s) and len(rem) - len(s) >= 2:
                suf = s
                rem = rem[: -len(s)]
                break
        return pre, rem, suf

    def split_core(w: str) -> tuple[str, str, str]:
        pre, rem, suf = strip_with_rings(w, r1_s, r3_s)
        return pre, (rem if rem else w), suf

    # Group paragraphs by section and dialect
    sec_paras = defaultdict(lambda: defaultdict(list))
    dial_paras = defaultdict(lambda: defaultdict(list))
    cur_meta = None
    cur_p = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_p and cur_meta:
                fol, sec_tag, lang = cur_meta
                sec_paras[sec_tag][fol].append(cur_p)
                if lang in ("A", "B"):
                    dial_paras[f"Currier_{lang}"][fol].append(cur_p)
                cur_p = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        sec_tag = f"Herbal_{r.language}" if r.section == "H" else {"P": "Pharma", "B": "Balneo", "S": "Stars"}.get(r.section, r.section)
        meta = (r.folio, sec_tag, r.language)
        if cur_meta is None or r.folio != cur_meta[0] or r.is_para_start_line:
            if cur_p and cur_meta:
                fol, stg, lg = cur_meta
                sec_paras[stg][fol].append(cur_p)
                if lg in ("A", "B"):
                    dial_paras[f"Currier_{lg}"][fol].append(cur_p)
            cur_p = list(ws)
            cur_meta = meta
        else:
            cur_p.extend(ws)
    if cur_p and cur_meta:
        fol, stg, lg = cur_meta
        sec_paras[stg][fol].append(cur_p)
        if lg in ("A", "B"):
            dial_paras[f"Currier_{lg}"][fol].append(cur_p)

    results = {"NonDest_Min2": {}, "Core18": {}}
    targets = [
        ("Currier_A", dial_paras["Currier_A"]),
        ("Currier_B", dial_paras["Currier_B"]),
        ("Herbal_A", sec_paras["Herbal_A"]),
        ("Pharma", sec_paras["Pharma"]),
        ("Herbal_B", sec_paras["Herbal_B"]),
        ("Balneo", sec_paras["Balneo"]),
        ("Stars", sec_paras["Stars"]),
    ]

    for mode_name, fn in (("NonDest_Min2", split_nd), ("Core18", split_core)):
        print(f"  [{mode_name}]")
        for tname, fp in targets:
            d = decompose_variation(fp, fn)
            tot_inf = round(100.0 - d["neither_varies_pct"], 1)
            d["total_inflected_pct"] = tot_inf
            results[mode_name][tname] = d
            print(
                f"    {tname:10s} (n={d['n_instances']:3d}): Total={tot_inf:5.1f}% | "
                f"LeftPre={d['prefix_varies_pct']:5.1f}% | RightSuf={d['suffix_varies_pct']:5.1f}% | Both={d['both_vary_pct']:4.1f}%"
            )

    # Fisher test Currier A vs Currier B on Core18 LeftPre and NonDest Total
    ca_c = results["Core18"]["Currier_A"]
    cb_c = results["Core18"]["Currier_B"]
    or_pre_ab, p_pre_ab = fisher_exact(
        [
            [ca_c["prefix_varies_n"], ca_c["n_instances"] - ca_c["prefix_varies_n"]],
            [cb_c["prefix_varies_n"], cb_c["n_instances"] - cb_c["prefix_varies_n"]],
        ]
    )
    or_suf_ab, p_suf_ab = fisher_exact(
        [
            [ca_c["suffix_varies_n"], ca_c["n_instances"] - ca_c["suffix_varies_n"]],
            [cb_c["suffix_varies_n"], cb_c["n_instances"] - cb_c["suffix_varies_n"]],
        ]
    )
    print(f"  Currier A vs Currier B (Core18): LeftPre OR={or_pre_ab:.2f} (p={p_pre_ab:.3f}) | RightSuf OR={or_suf_ab:.2f} (p={p_suf_ab:.3f})")

    out = {
        "experiment": "Exp949_CurrierA_vs_CurrierB_Dual_Sided_OverInflection_Audit",
        "results": results,
        "curA_vs_curB_core18_prefix": {"or": round(float(or_pre_ab), 2), "p": float(p_pre_ab)},
        "curA_vs_curB_core18_suffix": {"or": round(float(or_suf_ab), 2), "p": float(p_suf_ab)},
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp949_currierA_vs_currierB_dual_sided_overinflection_comparison.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp949()
