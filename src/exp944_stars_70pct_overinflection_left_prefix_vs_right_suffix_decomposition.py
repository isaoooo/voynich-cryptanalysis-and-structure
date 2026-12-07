#!/usr/bin/env python3
"""
Exp944 ([Hole L4-1 / L4-2]): Left-Prefix vs Right-Suffix Decomposition of
MS 408's 70.5%-83.7% Same-Folio Rare-Stem Over-Inflection (vs Celsus Latin)
===========================================================================
Exp941 showed that MS 408 Stars' same-folio rare-stem inflection rate
(NonDest 70.5%, Core18 83.7%) vastly exceeds Celsus Latin (38.4%, OR=3.83)
and Old Italian (26.6%, OR=6.57).

This experiment decomposes EVERY folio-shared rare-stem instance into
Left-Prefix variation vs Right-Suffix variation (both NonDest Min-2 and
Core 18x18), directly compared against Celsus Latin's prefix vs suffix
variation on the identical 25-sheet layout.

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
    load_latin_benchmark,
    strip_with_rings,
)
from exp921_stripped_bare_core_ms408_vs_stripped_latin_zipf_and_topic_structure import (
    LATIN_PRES,
    LATIN_SUFS,
)
from exp938_nondestructive_min2glyph_strip_zipf_and_word_order_recheck import (
    MIN_SUFS,
)


def split_latin_parts(w: str) -> tuple[str, str, str]:
    pre, rem, suf = "", w, ""
    for s in LATIN_SUFS:
        if rem.endswith(s) and len(rem) - len(s) >= 3:
            suf = s
            rem = rem[: -len(s)]
            break
    for p in LATIN_PRES:
        if rem.startswith(p) and len(rem) - len(p) >= 3:
            pre = p
            rem = rem[len(p) :]
            break
    return pre, rem, suf


def decompose_variation(folio_paras: dict[str, list[list[str]]], split_fn) -> dict:
    all_stems = [split_fn(w)[1] for ps in folio_paras.values() for p in ps for w in p]
    top50 = {s for s, _ in Counter(all_stems).most_common(50)}

    tot = 0
    pre_v = 0
    suf_v = 0
    both_v = 0
    pre_only = 0
    suf_only = 0
    neither = 0

    for fol, ps in folio_paras.items():
        para_sets = []
        pres = defaultdict(set)
        sufs = defaultdict(set)
        for p in ps:
            pset = set()
            for w in p:
                pr, st, sf = split_fn(w)
                if st not in top50:
                    pset.add(st)
                    pres[st].add(pr)
                    sufs[st].add(sf)
            para_sets.append(pset)
        p_cnt = Counter(st for pset in para_sets for st in pset)
        for st, np_c in p_cnt.items():
            if np_c >= 2:
                tot += 1
                pv = len(pres[st]) >= 2
                sv = len(sufs[st]) >= 2
                if pv:
                    pre_v += 1
                if sv:
                    suf_v += 1
                if pv and sv:
                    both_v += 1
                elif pv:
                    pre_only += 1
                elif sv:
                    suf_only += 1
                else:
                    neither += 1

    return {
        "n_instances": tot,
        "prefix_varies_n": pre_v,
        "prefix_varies_pct": round(pre_v / max(tot, 1) * 100.0, 1),
        "suffix_varies_n": suf_v,
        "suffix_varies_pct": round(suf_v / max(tot, 1) * 100.0, 1),
        "both_vary_pct": round(both_v / max(tot, 1) * 100.0, 1),
        "prefix_only_pct": round(pre_only / max(tot, 1) * 100.0, 1),
        "suffix_only_pct": round(suf_only / max(tot, 1) * 100.0, 1),
        "neither_varies_pct": round(neither / max(tot, 1) * 100.0, 1),
    }


def run_exp944() -> dict:
    print("=== Exp944 ([Hole L4-1/L4-2]): Left-Prefix vs Right-Suffix Decomposition of Over-Inflection ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    all_ws = []
    stars_paras = defaultdict(list)
    cur_fol = None
    cur_p = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_p and cur_fol:
                stars_paras[cur_fol].append(cur_p)
                cur_p = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        all_ws.extend(ws)
        if r.section == "S":
            if r.folio != cur_fol or r.is_para_start_line:
                if cur_p and cur_fol:
                    stars_paras[cur_fol].append(cur_p)
                cur_p = list(ws)
                cur_fol = r.folio
            else:
                cur_p.extend(ws)
        else:
            if cur_p and cur_fol:
                stars_paras[cur_fol].append(cur_p)
                cur_p = []
                cur_fol = None
    if cur_p and cur_fol:
        stars_paras[cur_fol].append(cur_p)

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

    # Partition Celsus Latin into exact Stars 25-sheet layout
    stars_tot = sum(len(p) for ps in stars_paras.values() for p in ps)
    _, lat_ws = load_latin_benchmark(max_tokens=stars_tot + 500)
    lat_paras = {}
    cur = 0
    for idx, (fol, ps) in enumerate(sorted(stars_paras.items())):
        grp = []
        for p in ps:
            ch = lat_ws[cur : cur + len(p)]
            cur += len(ch)
            if ch:
                grp.append(ch)
        lat_paras[f"F{idx:02d}"] = grp

    res = {
        "MS408_NonDest_Min2": decompose_variation(stars_paras, split_nd),
        "MS408_Core18": decompose_variation(stars_paras, split_core),
        "Celsus_Latin": decompose_variation(lat_paras, split_latin_parts),
    }

    for k, v in res.items():
        print(
            f"  [{k:18s} n={v['n_instances']:3d}] LeftPreVaries={v['prefix_varies_pct']:5.1f}% | "
            f"RightSufVaries={v['suffix_varies_pct']:5.1f}% | Both={v['both_vary_pct']:4.1f}% | "
            f"PreOnly={v['prefix_only_pct']:4.1f}% | SufOnly={v['suffix_only_pct']:4.1f}%"
        )

    m_nd = res["MS408_NonDest_Min2"]
    l_st = res["Celsus_Latin"]
    or_pre, p_pre = fisher_exact(
        [
            [m_nd["prefix_varies_n"], m_nd["n_instances"] - m_nd["prefix_varies_n"]],
            [l_st["prefix_varies_n"], l_st["n_instances"] - l_st["prefix_varies_n"]],
        ]
    )
    or_suf, p_suf = fisher_exact(
        [
            [m_nd["suffix_varies_n"], m_nd["n_instances"] - m_nd["suffix_varies_n"]],
            [l_st["suffix_varies_n"], l_st["n_instances"] - l_st["suffix_varies_n"]],
        ]
    )
    print(f"  MS408 NonDest vs Latin: Left-Prefix OR={or_pre:.2f} (p={p_pre:.2e}) | Right-Suffix OR={or_suf:.2f} (p={p_suf:.2e})")

    out = {
        "experiment": "Exp944_Stars_OverInflection_LeftPrefix_vs_RightSuffix_Decomposition",
        "decomposition": res,
        "ms408_nondest_vs_latin_prefix": {"or": round(float(or_pre), 2), "p": float(p_pre)},
        "ms408_nondest_vs_latin_suffix": {"or": round(float(or_suf), 2), "p": float(p_suf)},
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp944_stars_70pct_overinflection_left_prefix_vs_right_suffix_decomposition.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp944()
