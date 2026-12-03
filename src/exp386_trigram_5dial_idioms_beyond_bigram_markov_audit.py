#!/usr/bin/env python3
"""
Exp386: Higher-Order 3-Word (Trigram) 5-Dial Idioms Beyond 1st-Order Bigram Markov Chains
(MS 408 vs Authentic Wrapped Medieval Latin Positive Controls, Blind Odd -> Even Audit).

Tests whether MS 408 carries genuine 3-word (trigram) multi-word fixed formulas ABOVE AND
BEYOND pairwise bigram transitions:
  E_bigram_markov(t1, t2, t3) = c(t1, t2) * c(t2, t3) / max(c(t2), 1)
  Excess_Trigram_PMI = log2( c(t1, t2, t3) / E_bigram_markov(t1, t2, t3) )

Discovers excess trigrams strictly in Odd folios (cnt_odd >= 3, excess PMI >= +1.0b) and
evaluates BLIND on Even folios (observed vs bigram-Markov expected, Wilcoxon test + lift),
directly contrasted against authentic medieval Latin (Macer Floridus & Apicius) wrapped
to the exact line lengths of MS 408!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp379_5dial_vs_latin_25pair_syntax_wrap_reset_contrast import _latin_5seg

OUT_JSON = ROOT / "results" / "exp386_trigram_5dial_idioms_beyond_bigram_markov_audit.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _trigram_audit(odd_lines_tups: list, even_lines_tups: list, odd_lines_words=None, even_lines_words=None):
    def _counts(lines_tups):
        u = Counter()
        bg = Counter()
        tg = Counter()
        for tups in lines_tups:
            for t in tups:
                u[t] += 1
            for i in range(len(tups) - 1):
                bg[(tups[i], tups[i + 1])] += 1
            for i in range(len(tups) - 2):
                tg[(tups[i], tups[i + 1], tups[i + 2])] += 1
        return u, bg, tg

    u_o, bg_o, tg_o = _counts(odd_lines_tups)
    u_e, bg_e, tg_e = _counts(even_lines_tups)

    surf_map = defaultdict(Counter)
    if odd_lines_words and even_lines_words:
        for tups, ws in zip(odd_lines_tups + even_lines_tups, odd_lines_words + even_lines_words):
            for i in range(len(tups) - 2):
                surf_map[(tups[i], tups[i + 1], tups[i + 2])][(ws[i], ws[i + 1], ws[i + 2])] += 1

    # Odd-discovered excess trigrams: cnt_odd >= 3 and excess_PMI >= +1.0b over bigram Markov
    odd_cands = []
    for tri, co in tg_o.items():
        if co < 3:
            continue
        t1, t2, t3 = tri
        eo = (bg_o[(t1, t2)] * bg_o[(t2, t3)]) / max(u_o[t2], 1)
        if eo <= 0:
            continue
        pmi_o = math.log2(co / eo)
        if pmi_o >= 1.0:
            ce = tg_e[tri]
            ee = (bg_e[(t1, t2)] * bg_e[(t2, t3)]) / max(u_e[t2], 1) if u_e[t2] > 0 else 0.0
            top_surf = " ".join(surf_map[tri].most_common(1)[0][0]) if surf_map[tri] else ""
            odd_cands.append({
                "tri": tri,
                "top_surface": top_surf,
                "cnt_odd": int(co),
                "exp_odd_bg": round(eo, 3),
                "pmi_odd": round(pmi_o, 3),
                "cnt_even": int(ce),
                "exp_even_bg": round(ee, 3),
            })

    odd_cands.sort(key=lambda x: (-x["cnt_even"], -x["pmi_odd"]))
    obs_e = [x["cnt_even"] for x in odd_cands]
    exp_e = [x["exp_even_bg"] for x in odd_cands]
    obs_sum = sum(obs_e)
    exp_sum = sum(exp_e)
    lift = obs_sum / max(exp_sum, 1e-9)
    if len(obs_e) >= 5 and any(o != e for o, e in zip(obs_e, exp_e)):
        _, p_w = wilcoxon(obs_e, exp_e, alternative="greater")
    else:
        p_w = 1.0

    # Also count total exact repeated trigrams in Even that were seen >= 2 in Odd
    n_replicated_ge1 = sum(1 for x in odd_cands if x["cnt_even"] >= 1)
    return {
        "n_odd_trigrams_total": int(sum(tg_o.values())),
        "n_even_trigrams_total": int(sum(tg_e.values())),
        "n_odd_excess_trigrams": len(odd_cands),
        "n_replicated_in_even_ge1": int(n_replicated_ge1),
        "blind_even_obs_sum": int(obs_sum),
        "blind_even_bigram_exp_sum": round(exp_sum, 2),
        "blind_even_lift_over_bigram_markov": round(float(lift), 3),
        "blind_even_wilcoxon_p": float(p_w),
        "top_10_trigrams": [
            {k: v for k, v in x.items() if k != "tri"}
            for x in odd_cands[:10]
        ],
    }


def run_exp386() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ms_odd_t, ms_even_t = [], []
    ms_odd_w, ms_even_w = [], []
    line_lens = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        line_lens.append(len(ws))
        tups = [_extract_5slots(w, sub_map) for w in ws]
        if _fnum(ln.folio) % 2 == 1:
            ms_odd_t.append(tups); ms_odd_w.append(ws)
        else:
            ms_even_t.append(tups); ms_even_w.append(ws)

    ms_res = _trigram_audit(ms_odd_t, ms_even_t, ms_odd_w, ms_even_w)

    # Authentic Medieval Latin Positive Controls (wrapped to exact MS 408 line lengths, split Odd/Even lines)
    lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    lat_results = {}
    for key, label in (
        ("Macer_Floridus_DeViribusHerbarum_11c", "Latin_Macer_Wrapped"),
        ("Apicius_DeReCoquinaria_LibriI_III", "Latin_Apicius_Wrapped"),
    ):
        words = [w.lower() for w in lat["corpora"][key]["words"] if w.isalpha()]
        l_odd_t, l_even_t = [], []
        l_odd_w, l_even_w = [], []
        idx, li = 0, 0
        while idx < len(words):
            ll = line_lens[li % len(line_lens)]
            chunk = words[idx:idx + ll]
            if len(chunk) >= 3:
                tups = [_latin_5seg(w) for w in chunk]
                # Split by 25-line "folios" into Odd vs Even to match MS 408 folio split!
                if ((li // 25) % 2) == 1:
                    l_odd_t.append(tups); l_odd_w.append(chunk)
                else:
                    l_even_t.append(tups); l_even_w.append(chunk)
            idx += ll
            li += 1
        lat_results[label] = _trigram_audit(l_odd_t, l_even_t, l_odd_w, l_even_w)

    result = {
        "experiment": "Exp386",
        "MS408_5Dial_Trigrams": ms_res,
        "Latin_Controls": lat_results,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp386 saved to {OUT_JSON}")
    for nm, v in [("MS408_5Dial", ms_res)] + list(lat_results.items()):
        print(f"  {nm:22s}: OddCands={v['n_odd_excess_trigrams']:3d} | EvenRep={v['n_replicated_in_even_ge1']:2d} | "
              f"EvenObs={v['blind_even_obs_sum']:3d} vs BgExp={v['blind_even_bigram_exp_sum']:5.2f} "
              f"(lift={v['blind_even_lift_over_bigram_markov']:.2f}x, p={v['blind_even_wilcoxon_p']:.3e})")
    for row in ms_res["top_10_trigrams"][:5]:
        print(f"    MS408: {row['top_surface']:28s} | Odd={row['cnt_odd']} (exp {row['exp_odd_bg']:.2f}) -> Even={row['cnt_even']} (exp {row['exp_even_bg']:.2f})")
    return result


if __name__ == "__main__":
    run_exp386()
