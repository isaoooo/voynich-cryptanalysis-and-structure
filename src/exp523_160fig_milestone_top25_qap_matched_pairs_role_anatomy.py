#!/usr/bin/env python3
"""
Exp523 (160-Figure Milestone): Opening the Black Box of Exp519's Blind Top-25
Root QAP Alignment — Cross-Corpus Latin Functional-Role Consistency Check!

Exp519 showed MS 408's Top-25 pure roots align blind with Latin Macer (z=+3.31
pos-anchored / +3.24 zero-pos) and Apicius (z=+3.05 / +2.07), while Vitruvius is
null (-1.15).
Here we inspect the EXACT 25 matched (MS408_Root <-> Latin_Stem) pairs for BOTH
Macer and Apicius, classify each Latin stem into objective grammatical roles
(Function/Connector, Verb/Action, Noun/Substance, Modifier/Quantity), and test:
  1. Do MS 408 Early / Mid / Late pure roots map systematically onto specific
     Latin grammatical roles?
  2. Cross-corpus role consistency: when a Voynich root is aligned independently
     to Macer AND to Apicius, do both alignments agree on its Latin grammatical
     role more often than chance (permutation test)?
  Zero historical plaintext words are claimed!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic
from exp519_pure_top25_roots_vs_latin_macer_apicius_direct_qap_attack import (
    _stem_lat, _build_top25_matrices, _qap_align_2opt,
)

OUT_JSON = ROOT / "results" / "exp523_160fig_milestone_top25_qap_matched_pairs_role_anatomy.json"

# Objective grammatical role dictionary for high-frequency 4-char Latin stems in Macer & Apicius
FUNC_STEMS = {
    "et", "in", "cum", "de", "ad", "si", "ut", "vel", "aut", "sed", "non", "nec", "ne",
    "per", "pro", "sub", "ex", "ab", "atqu", "quod", "quae", "qui", "quam", "quem", "hoc",
    "haec", "hanc", "illo", "illa", "eius", "eum", "eam", "sic", "tunc", "inde", "enim",
    "vero", "tame", "velu", "sicu", "item", "alii", "aliu", "modo", "mox", "post", "ante",
}
VERB_STEMS = {
    "est", "sunt", "sit", "fiat", "fit", "dici", "solet", "sole", "pote", "poss", "misc",
    "tere", "teri", "mitt", "adde", "coqu", "bull", "fund", "bene", "fac", "faci", "dabi",
    "dat", "dare", "bibi", "pota", "lava", "unge", "pone", "impo", "toll", "sana", "cura",
    "iuva", "vale", "habe", "esse", "feri", "frix", "assa", "trit", "perf", "suff", "inve",
    "mitt", "accip", "acci", "sume", "cape", "dilu", "deco", "inco", "perm", "cont",
}
MOD_STEMS = {
    "mult", "magn", "parv", "bene", "male", "omni", "tota", "toto", "modic", "modi",
    "paul", "plus", "minu", "fort", "leni", "cali", "frig", "sicc", "humi", "dulc",
    "amar", "acri", "albu", "nigr", "rubr", "viri", "novi", "vete", "puri", "solu",
    "tria", "duas", "unum", "una", "prim", "secu", "tert", "tant", "quan", "sati",
}


def _latin_role(stem: str) -> str:
    if stem in FUNC_STEMS:
        return "Function_Connector"
    if stem in VERB_STEMS:
        return "Verb_Action"
    if stem in MOD_STEMS:
        return "Modifier_Quantity"
    return "Noun_Substance"


def run_exp523() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    ms_parsed = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        tb = []
        for t in ln.tokens:
            blks = _split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset)
            tb.append(blks)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        ms_parsed.append(tb)

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))
    ms_lines = []
    ms_rfreq = Counter()
    ms_pos_acc = defaultdict(list)
    for tb in ms_parsed:
        n = len(tb)
        row = []
        for j, blks in enumerate(tb):
            cands = [b for b in blks if b in roots68]
            if cands:
                r = cands[-1]
                row.append(r)
                ms_rfreq[r] += 1
                ms_pos_acc[r].append(j / (n - 1))
            else:
                row.append("__OTHER__")
        ms_lines.append(row)

    ms_top25 = [r for r, _ in ms_rfreq.most_common(25)]
    (ms_o, ms_po), _ = _build_top25_matrices(ms_lines, ms_top25)

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    def _lines_from_list(raw_list):
        out_l = []
        for ln in raw_list:
            ws = [_stem_lat(w) for w in (ln if isinstance(ln, list) else re.findall(r"[A-Za-z]+", str(ln))) if len(_stem_lat(w)) >= 2]
            if len(ws) >= 3:
                out_l.append(ws)
        return out_l

    macer_lines = _lines_from_list(lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"])
    macer_top25 = [w for w, _ in Counter(w for ln in macer_lines for w in ln).most_common(25)]
    (mac_o, mac_po), _ = _build_top25_matrices(macer_lines, macer_top25)

    apic_lines = _lines_from_list(lat_data["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"])
    apic_top25 = [w for w, _ in Counter(w for ln in apic_lines for w in ln).most_common(25)]
    (api_o, api_po), _ = _build_top25_matrices(apic_lines, apic_top25)

    perm_mac = _qap_align_2opt(ms_o, mac_o, ms_po, mac_po, seed=5191, n_restarts=15, pos_weight=4.0)
    perm_api = _qap_align_2opt(ms_o, api_o, ms_po, api_po, seed=5192, n_restarts=15, pos_weight=4.0)

    pairs = []
    mac_roles, api_roles = [], []
    zone_mac_roles = defaultdict(Counter)
    for i, r in enumerate(ms_top25):
        mp = float(np.mean(ms_pos_acc[r]))
        z = "Early" if mp < 0.44 else ("Late" if mp >= 0.56 else "Mid")
        ms_m = macer_top25[perm_mac[i]]
        ms_a = apic_top25[perm_api[i]]
        rm = _latin_role(ms_m)
        ra = _latin_role(ms_a)
        mac_roles.append(rm)
        api_roles.append(ra)
        zone_mac_roles[z][rm] += 1
        pairs.append({
            "ms408_root": r,
            "ms408_mean_pos": round(mp, 3),
            "ms408_zone": z,
            "macer_matched_stem": ms_m,
            "macer_role": rm,
            "apicius_matched_stem": ms_a,
            "apicius_role": ra,
            "role_agree": bool(rm == ra),
        })

    # Exact permutation test for cross-corpus (Macer vs Apicius) role agreement
    obs_agree = sum(1 for a, b in zip(mac_roles, api_roles) if a == b)
    rng = np.random.default_rng(523)
    null_agrees = []
    arr_b = list(api_roles)
    for _ in range(1000):
        rng.shuffle(arr_b)
        null_agrees.append(sum(1 for a, b in zip(mac_roles, arr_b) if a == b))
    p_agree = float((1 + sum(1 for x in null_agrees if x >= obs_agree)) / (len(null_agrees) + 1))

    out = {
        "experiment": "Exp523",
        "milestone": "160-Figure Milestone",
        "n_top_roots": 25,
        "cross_corpus_role_agreement": {
            "obs_exact_role_matches_of_25": obs_agree,
            "obs_match_pct": round(100.0 * obs_agree / 25.0, 1),
            "null_mean_matches_of_25": round(float(np.mean(null_agrees)), 2),
            "perm_p_1000x": round(p_agree, 4),
        },
        "macer_role_counts_by_ms408_zone": {z: dict(c) for z, c in zone_mac_roles.items()},
        "top25_matched_pairs_table": pairs,
        "plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp523 (160-Fig Milestone: Top-25 QAP Matched Pairs Role Anatomy) saved to {OUT_JSON}")
    ag = out["cross_corpus_role_agreement"]
    print(f"  Cross-corpus Macer<->Apicius role agreement: {ag['obs_exact_role_matches_of_25']}/25 ({ag['obs_match_pct']}%) vs null {ag['null_mean_matches_of_25']}/25 (p={ag['perm_p_1000x']})")
    for z in ("Early", "Mid", "Late"):
        print(f"    Zone {z:5s}: {dict(zone_mac_roles[z])}")
    for row in pairs[:8]:
        print(f"    {row['ms408_root']:>4s} ({row['ms408_zone']:5s} {row['ms408_mean_pos']:.2f}) -> Macer:{row['macer_matched_stem']:5s}[{row['macer_role'][:4]}] | Apicius:{row['apicius_matched_stem']:5s}[{row['apicius_role'][:4]}] agree={row['role_agree']}")
    return out


if __name__ == "__main__":
    run_exp523()
