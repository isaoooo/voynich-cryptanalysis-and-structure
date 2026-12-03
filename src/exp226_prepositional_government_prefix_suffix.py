#!/usr/bin/env python3
"""
Exp226: Prepositional Government Test — Conditional Mutual Information
I(Prefix ; Suffix | Exact Stem [, Exact Line Slot]) across Latin, Old Italian & MS 408.

In inflected languages such as Medieval Latin, prepositions GOVERN the grammatical case
ending of the following noun (e.g., `in/de/cum` -> ablative `-o/-a/-is`; `ad/per` ->
accusative `-um/-am`), producing strongly positive excess Conditional Mutual Information
I(Preposition ; Ending | Exact Stem) even within the SAME noun stem!
By contrast, Old Italian lacks Latin case inflection (only article gender/number agreement).

Exp226 measures excess CMI (observed minus 500x within-stratum permutation null) on:
  1. Medieval Latin (Macer + Celsus): I(Clitic ; 2-char Ending | 4-char Stem)
  2. Old Italian: I(Clitic ; 2-char Ending | 4-char Stem)
  3. MS 408 @P (Stem-Controlled): I(Prefix ; Suffix | Exact Peeled Core)
  4. MS 408 @P (Stem + Exact Line-Slot Controlled): I(Prefix ; Suffix | Peeled Core, Slot)
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix, LAT_CLITICS_10, ITA_CLITICS_10

OUT_JSON = ROOT / "results" / "exp226_prepositional_government_prefix_suffix.json"


def _extract_ms_suffix(w: str) -> str:
    for s in ("aiin", "edy", "ody", "ain", "dy", "ey", "ol", "or", "ar", "al", "in", "am", "ry", "ly"):
        if w.endswith(s) and len(w) > len(s) + 1:
            return s
    if len(w) >= 3 and w[-1] in ("y", "n", "m", "r", "l", "s", "g"):
        return w[-1]
    return "NONE"


def _cmi_given_stratum(records: list[tuple[str, str, str]], n_perm: int = 500, seed: int = 42) -> dict:
    """
    records = list of (stratum_key, prefix_label, suffix_label).
    Computes weighted CMI = sum_s P(s) * I(P; S | stratum=s) on strata with >= 4 tokens
    and >= 2 distinct prefixes & >= 2 distinct suffixes, compared against 500x within-stratum
    prefix shuffles (exact Miller-Madow / permutation bias removal!).
    """
    by_s: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for st, p, suf in records:
        by_s[st].append((p, suf))

    # Keep informative strata (n >= 4 and non-trivial variance in both P and S)
    strata = []
    for st, pairs in by_s.items():
        if len(pairs) >= 4:
            ps = [x[0] for x in pairs]
            ss = [x[1] for x in pairs]
            if len(set(ps)) >= 2 and len(set(ss)) >= 2:
                strata.append((ps, ss))

    total_n = sum(len(ps) for ps, _ in strata)
    if total_n == 0:
        return {"n_strata": 0, "n_tokens": 0, "raw_cmi_bits": 0.0, "null_cmi_bits": 0.0, "excess_cmi_bits": 0.0, "z_score": 0.0, "perm_p": 1.0}

    def _calc_mi_list(p_list: list[str], s_list: list[str]) -> float:
        n = len(p_list)
        cp = Counter(p_list)
        cs = Counter(s_list)
        cj = Counter(zip(p_list, s_list))
        mi = 0.0
        for (p, s), c in cj.items():
            mi += (c / n) * math.log2((c * n) / (cp[p] * cs[s]))
        return mi

    obs = sum((len(ps) / total_n) * _calc_mi_list(ps, ss) for ps, ss in strata)

    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_perm):
        val = 0.0
        for ps, ss in strata:
            perm_p = list(rng.permutation(ps))
            val += (len(ps) / total_n) * _calc_mi_list(perm_p, ss)
        nulls.append(val)
    arr = np.array(nulls)
    mu, sd = float(arr.mean()), float(arr.std() + 1e-12)
    excess = obs - mu
    z = excess / sd
    pval = float((np.sum(arr >= obs) + 1) / (n_perm + 1))

    return {
        "n_informative_strata": len(strata),
        "n_tokens_in_strata": total_n,
        "raw_cmi_bits": round(obs, 5),
        "null_cmi_bits": round(mu, 5),
        "excess_cmi_bits": round(excess, 5),
        "z_score": round(z, 3),
        "perm_p": round(pval, 5),
    }


def _build_clitic_ending_records(words: list[str], clitics: list[str]) -> list[tuple[str, str, str]]:
    cset = set(clitics)
    recs = []
    for i in range(1, len(words)):
        w = words[i]
        if len(w) >= 5 and w not in cset:
            prev = words[i - 1]
            p = prev if prev in cset else "NONE"
            recs.append((w[:4], p, w[-2:]))
    return recs


def run_exp226() -> dict:
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_words = [w.lower() for w in med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["words"]]
    cel_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").lower())[:25000]
    ita_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())[:25000]

    lat_recs = _build_clitic_ending_records(mac_words + cel_words, LAT_CLITICS_10)
    ita_recs = _build_clitic_ending_records(ita_words, ITA_CLITICS_10)

    res_lat = _cmi_given_stratum(lat_recs, n_perm=500, seed=42)
    res_ita = _cmi_given_stratum(ita_recs, n_perm=500, seed=42)

    # MS 408 @P: (1) controlling for exact peeled core; (2) controlling for exact peeled core + exact 5-slot
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_stem_recs = []
    ms_stemslot_recs = []
    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        L = len(toks)
        if L < 3:
            continue
        for j, w in enumerate(toks):
            core = _peel_voynich_core(w)
            if len(core) < 2:
                continue
            pfx = _extract_ms_prefix(w)
            suf = _extract_ms_suffix(w)
            slot = min(4, int((j / max(L - 1, 1)) * 5))
            ms_stem_recs.append((core, pfx, suf))
            ms_stemslot_recs.append((f"{core}|S{slot}", pfx, suf))

    res_ms_stem = _cmi_given_stratum(ms_stem_recs, n_perm=500, seed=42)
    res_ms_stemslot = _cmi_given_stratum(ms_stemslot_recs, n_perm=500, seed=42)

    res = {
        "experiment": "Exp226_Prepositional_Government_Prefix_Suffix_CMI",
        "Latin_MacerPlusCelsus_Clitic_Ending_given_Stem": res_lat,
        "OldItalian_Clitic_Ending_given_Stem": res_ita,
        "MS408_Prefix_Suffix_given_ExactCore": res_ms_stem,
        "MS408_Prefix_Suffix_given_ExactCore_And_LineSlot": res_ms_stemslot,
        "headline_metrics": {
            "latin_excess_cmi_bits": res_lat["excess_cmi_bits"],
            "latin_z": res_lat["z_score"],
            "latin_p": res_lat["perm_p"],
            "italian_excess_cmi_bits": res_ita["excess_cmi_bits"],
            "italian_z": res_ita["z_score"],
            "ms408_core_excess_cmi_bits": res_ms_stem["excess_cmi_bits"],
            "ms408_core_z": res_ms_stem["z_score"],
            "ms408_core_p": res_ms_stem["perm_p"],
            "ms408_coreslot_excess_cmi_bits": res_ms_stemslot["excess_cmi_bits"],
            "ms408_coreslot_z": res_ms_stemslot["z_score"],
            "ms408_coreslot_p": res_ms_stemslot["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp226 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp226()
