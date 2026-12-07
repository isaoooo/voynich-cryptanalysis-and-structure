#!/usr/bin/env python3
"""
Exp941 ([Hole L4-1]): Same-Folio Rare-Stem Inflection Rate —
MS 408 Stars (84.5%-88.9%) vs Celsus Latin & Old Italian (Matched 25 Sheets)
============================================================================
Exp912/929 showed that 84.5% (Lev>=2) to 88.9% (Atomic) of Stars' folio-shared
rare stems inflect into >=2 distinct surface forms across paragraphs on the
same folio.

Critical natural-language benchmark:
  Is 84.5%-88.9% same-folio inflection what real inflected medieval texts
  (Celsus Latin and Old Italian) do on identical 25-sheet paragraph layouts,
  OR is MS 408 mechanically over-inflecting rare stems compared to natural
  languages?

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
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
    strip_latin_stem,
)
from exp938_nondestructive_min2glyph_strip_zipf_and_word_order_recheck import (
    MIN_SUFS,
)

ITAL_SUFS = sorted(
    ["mente", "zione", "ando", "endo", "ato", "ata", "ati", "ate", "uto", "uta", "ito", "ita", "are", "ere", "ire", "ono", "ano", "ava", "eva", "si", "ti", "ci", "ne", "a", "e", "i", "o"],
    key=len,
    reverse=True,
)


def strip_italian_stem(w: str) -> str:
    for s in ITAL_SUFS:
        if w.endswith(s) and len(w) - len(s) >= 3:
            return w[: -len(s)]
    return w


def eval_same_folio_inflection(folio_paras: dict[str, list[list[str]]], stem_fn) -> dict:
    all_stems = [stem_fn(w) for ps in folio_paras.values() for p in ps for w in p]
    top50 = {s for s, _ in Counter(all_stems).most_common(50)}

    tot_inst = 0
    infl_inst = 0
    occ2_tot, occ2_infl = 0, 0
    ratios = []

    for fol, ps in folio_paras.items():
        para_sets = []
        stem_forms = defaultdict(set)
        stem_occ = Counter()
        for p in ps:
            pset = set()
            for w in p:
                st = stem_fn(w)
                if st not in top50:
                    pset.add(st)
                    stem_forms[st].add(w)
                    stem_occ[st] += 1
            para_sets.append(pset)
        p_cnt = Counter(st for pset in para_sets for st in pset)
        for st, np_c in p_cnt.items():
            if np_c >= 2:
                tot_inst += 1
                n_f = len(stem_forms[st])
                n_o = stem_occ[st]
                ratios.append(n_f / max(n_o, 1))
                if n_f >= 2:
                    infl_inst += 1
                if n_o == 2:
                    occ2_tot += 1
                    if n_f >= 2:
                        occ2_infl += 1

    return {
        "n_shared_folio_instances": tot_inst,
        "n_inflected_ge2_forms": infl_inst,
        "inflected_ge2_pct": round(infl_inst / max(tot_inst, 1) * 100.0, 1),
        "occ2_n": occ2_tot,
        "occ2_inflected_pct": round(occ2_infl / max(occ2_tot, 1) * 100.0, 1),
        "mean_forms_per_occ": round(float(np.mean(ratios)) if ratios else 0.0, 3),
    }


def run_exp941() -> dict:
    print("=== Exp941 ([Hole L4-1]): Same-Folio Rare-Stem Inflection Rate — MS 408 vs Latin & Old Italian ===")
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

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    def strip_nd(w: str) -> str:
        rem = w
        for p in ("s", "d", "y", "t", "p", "r", "l"):
            if rem.startswith(p) and len(rem) - 1 >= 2 and rem[1:] in att5:
                rem = rem[1:]
                break
        for s in MIN_SUFS:
            if rem.endswith(s) and len(rem) - len(s) >= 2:
                rem = rem[: -len(s)]
                break
        return rem

    # Partition Celsus Latin and Old Italian into exact Stars 25-folio paragraph layout
    stars_tot = sum(len(p) for ps in stars_paras.values() for p in ps)
    _, lat_ws = load_latin_benchmark(max_tokens=stars_tot + 500)
    it_path = ROOT / "data/corpora_compact/italian_old_words.txt"
    it_ws = re.findall(r"[a-z]+", it_path.read_text(encoding="utf-8", errors="ignore").lower())[: stars_tot + 500]

    def partition_like_stars(words: list[str]) -> dict[str, list[list[str]]]:
        out_p = {}
        cur = 0
        for idx, (fol, ps) in enumerate(sorted(stars_paras.items())):
            grp = []
            for p in ps:
                ch = words[cur : cur + len(p)]
                cur += len(ch)
                if ch:
                    grp.append(ch)
            out_p[f"F{idx:02d}"] = grp
        return out_p

    lat_paras = partition_like_stars(lat_ws)
    it_paras = partition_like_stars(it_ws)

    res = {
        "MS408_Stars_Core18": eval_same_folio_inflection(stars_paras, strip_core),
        "MS408_Stars_NonDest_Min2": eval_same_folio_inflection(stars_paras, strip_nd),
        "Celsus_Latin_25Sheets": eval_same_folio_inflection(lat_paras, strip_latin_stem),
        "Old_Italian_25Sheets": eval_same_folio_inflection(it_paras, strip_italian_stem),
    }

    for k, v in res.items():
        print(
            f"  [{k:24s}] shared={v['n_shared_folio_instances']:4d} | "
            f"Inflected>=2={v['inflected_ge2_pct']:5.1f}% | "
            f"At_occ==2: {v['occ2_inflected_pct']:5.1f}% (n={v['occ2_n']:3d}) | "
            f"Forms/Occ={v['mean_forms_per_occ']:.3f}"
        )

    m_nd = res["MS408_Stars_NonDest_Min2"]
    l_st = res["Celsus_Latin_25Sheets"]
    i_st = res["Old_Italian_25Sheets"]
    or_lat, p_lat = fisher_exact(
        [
            [m_nd["n_inflected_ge2_forms"], m_nd["n_shared_folio_instances"] - m_nd["n_inflected_ge2_forms"]],
            [l_st["n_inflected_ge2_forms"], l_st["n_shared_folio_instances"] - l_st["n_inflected_ge2_forms"]],
        ]
    )
    or_it, p_it = fisher_exact(
        [
            [m_nd["n_inflected_ge2_forms"], m_nd["n_shared_folio_instances"] - m_nd["n_inflected_ge2_forms"]],
            [i_st["n_inflected_ge2_forms"], i_st["n_shared_folio_instances"] - i_st["n_inflected_ge2_forms"]],
        ]
    )
    print(f"  MS408 NonDest vs Celsus Latin: OR={or_lat:.2f} (p={p_lat:.2e}) | vs Old Italian: OR={or_it:.2f} (p={p_it:.2e})")

    out = {
        "experiment": "Exp941_Stars_Rare_Stem_Inflection_Rate_vs_Latin_and_Old_Italian",
        "comparisons": res,
        "ms408_nondest_vs_latin": {"or": round(float(or_lat), 2), "p": float(p_lat)},
        "ms408_nondest_vs_italian": {"or": round(float(or_it), 2), "p": float(p_it)},
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp941_stars_rare_stem_inflection_rate_vs_celsus_latin_and_old_italian.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp941()
