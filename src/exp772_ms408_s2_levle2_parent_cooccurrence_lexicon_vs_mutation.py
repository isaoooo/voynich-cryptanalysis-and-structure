#!/usr/bin/env python3
"""
Exp772 (Core Bet — Layer 3 vs Layer 4 Direct Test on MS 408's 54.9% S2 Core):
Are MS 408's S2 (Lev==1 from Top-100) Stems Independent Lexical Words or
Local Orthographic Mutations of Top-100 Parents on the Exact Same Folio/Line?
=============================================================================
Exp769 proved that 54.9% of MS 408's content stems sit in S2 (Lev<=2 from
Top-100). Here we test whether S2 (strictly Lev==1 from Top-100) tokens
co-occur with their EXACT Top-100 Lev==1 parent(s) on the:
  1. EXACT SAME FOLIO (above 200x within-section folio-shuffle null!)
  2. EXACT SAME LINE  (above 200x within-folio line-shuffle null!)
and compare MS 408 directly against Abjad Medieval Latin (Macer, Celsus,
Apicius — length-matched natural-language control)!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev
from exp770_770exp_milestone_length_matched_abjad_latin_and_lev1_control import to_abjad


def parent_coocc_test(docs_lines: list[tuple[str, list[list[str]]]], seed: int = 42) -> dict:
    """
    docs_lines: list of (section, list_of_lines), where each line is a list of stems.
    Tests whether S2 (Non-Top100, Lev==1 from Top-100) tokens co-occur with their
    exact Top-100 Lev==1 parent(s) on the SAME FOLIO (vs within-section folio shuffle)
    and SAME LINE (vs within-folio line shuffle).
    """
    rng = np.random.default_rng(seed)
    all_cnt = Counter(w for _, lns in docs_lines for ln in lns for w in ln if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100_list = [w for w, _ in all_cnt.most_common(100)]
    top100_set = set(top100_list)
    ranks31_100 = top100_set - top30

    # Map every Non-Top100 len>=3 stem to its exact Lev==1 parents in Ranks 31..100
    # (excluding Top-30 ubiquity so baseline isn't trivially saturated at ~100%!)
    parents = {}
    for s in all_cnt:
        if s in top100_set or len(s) < 3:
            continue
        ps = {t for t in ranks31_100 if lev(s, t) == 1}
        if ps:
            parents[s] = ps

    # 1. Same-Folio Parent Co-occurrence vs 200x Within-Section Folio Shuffle
    sec_fols = defaultdict(list)
    fol_p_sets = []
    fol_s2_toks = []
    for idx, (sec, lns) in enumerate(docs_lines):
        ws = [w for ln in lns for w in ln]
        fol_p_sets.append({w for w in ws if w in ranks31_100})
        s2s = [w for w in ws if w in parents]
        fol_s2_toks.append(s2s)
        sec_fols[sec].append(idx)

    n_s2_tot = sum(len(x) for x in fol_s2_toks)
    obs_fol_hits = sum(
        1 for i, s2s in enumerate(fol_s2_toks) for s in s2s if parents[s] & fol_p_sets[i]
    )
    obs_fol_rate = obs_fol_hits / max(n_s2_tot, 1)

    null_fol = []
    for _ in range(200):
        hits = 0
        for sec, idxs in sec_fols.items():
            perm = rng.permutation(idxs)
            for orig_i, shuf_i in zip(idxs, perm):
                pset = fol_p_sets[shuf_i]
                for s in fol_s2_toks[orig_i]:
                    if parents[s] & pset:
                        hits += 1
        null_fol.append(hits / max(n_s2_tot, 1))
    null_fol = np.array(null_fol)
    z_fol = float((obs_fol_rate - null_fol.mean()) / max(null_fol.std(), 1e-9))
    p_fol = float((np.sum(null_fol >= obs_fol_rate) + 1) / (len(null_fol) + 1))

    # 2. Same-Line Parent Co-occurrence vs 200x Within-Folio Line Shuffle
    obs_ln_hits = 0
    for _, lns in docs_lines:
        for ln in lns:
            pset = {w for w in ln if w in ranks31_100}
            for w in ln:
                if w in parents and (parents[w] & pset):
                    obs_ln_hits += 1
    obs_ln_rate = obs_ln_hits / max(n_s2_tot, 1)

    null_ln = []
    for _ in range(200):
        hits = 0
        for _, lns in docs_lines:
            flat = [w for ln in lns for w in ln]
            rng.shuffle(flat)
            pos = 0
            for ln in lns:
                L = len(ln)
                sub = flat[pos : pos + L]
                pos += L
                pset = {w for w in sub if w in ranks31_100}
                for w in sub:
                    if w in parents and (parents[w] & pset):
                        hits += 1
        null_ln.append(hits / max(n_s2_tot, 1))
    null_ln = np.array(null_ln)
    z_ln = float((obs_ln_rate - null_ln.mean()) / max(null_ln.std(), 1e-9))
    p_ln = float((np.sum(null_ln >= obs_ln_rate) + 1) / (len(null_ln) + 1))

    return {
        "n_s2_lev1_tokens": n_s2_tot,
        "same_folio_obs_pct": round(100.0 * obs_fol_rate, 2),
        "same_folio_null_pct": round(100.0 * float(null_fol.mean()), 2),
        "same_folio_excess_pp": round(100.0 * (obs_fol_rate - float(null_fol.mean())), 2),
        "same_folio_z": round(z_fol, 2),
        "same_folio_p": p_fol,
        "same_line_obs_pct": round(100.0 * obs_ln_rate, 2),
        "same_line_null_pct": round(100.0 * float(null_ln.mean()), 2),
        "same_line_excess_pp": round(100.0 * (obs_ln_rate - float(null_ln.mean())), 2),
        "same_line_z": round(z_ln, 2),
        "same_line_p": p_ln,
    }


def run_exp772() -> dict:
    print("=== Exp772 (Core Bet): S2 (Lev==1) Top-100 Parent Co-Occurrence — MS 408 vs Abjad Latin ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    fol_lines = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])

    ms_docs = [(fol_sec[f], fol_lines[f]) for f in sorted(fol_lines.keys()) if sum(len(l) for l in fol_lines[f]) >= 40]
    ms_res = parent_coocc_test(ms_docs, seed=42)

    lat_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_ws = [to_abjad(w) for w in lat_json["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha() and to_abjad(w)]
    apicius_ws = [to_abjad(w) for w in lat_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha() and to_abjad(w)]
    celsus_ws = [to_abjad(w) for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and to_abjad(w)]

    lat_docs = []
    for sec, ws in [("Macer", macer_ws), ("Apicius", apicius_ws), ("Celsus", celsus_ws)]:
        for i in range(0, min(len(ws) - 160, 50 * 160), 160):
            blk = ws[i : i + 160]
            lns = [blk[j : j + 8] for j in range(0, len(blk), 8)]
            lat_docs.append((sec, lns))
    lat_res = parent_coocc_test(lat_docs, seed=42)

    print(f"  MS 408 Peeled (n={ms_res['n_s2_lev1_tokens']} S2 Lev==1 toks):")
    print(f"    Same-Folio Parent Co-occ: {ms_res['same_folio_obs_pct']:.2f}% vs null {ms_res['same_folio_null_pct']:.2f}% (excess {ms_res['same_folio_excess_pp']:+.2f}pp, z={ms_res['same_folio_z']:+.2f}, p={ms_res['same_folio_p']:.4f})")
    print(f"    Same-Line  Parent Co-occ: {ms_res['same_line_obs_pct']:.2f}% vs null {ms_res['same_line_null_pct']:.2f}% (excess {ms_res['same_line_excess_pp']:+.2f}pp, z={ms_res['same_line_z']:+.2f}, p={ms_res['same_line_p']:.4f})")
    print(f"  Abjad Medieval Latin Control (n={lat_res['n_s2_lev1_tokens']} S2 Lev==1 toks):")
    print(f"    Same-Folio Parent Co-occ: {lat_res['same_folio_obs_pct']:.2f}% vs null {lat_res['same_folio_null_pct']:.2f}% (excess {lat_res['same_folio_excess_pp']:+.2f}pp, z={lat_res['same_folio_z']:+.2f}, p={lat_res['same_folio_p']:.4f})")
    print(f"    Same-Line  Parent Co-occ: {lat_res['same_line_obs_pct']:.2f}% vs null {lat_res['same_line_null_pct']:.2f}% (excess {lat_res['same_line_excess_pp']:+.2f}pp, z={lat_res['same_line_z']:+.2f}, p={lat_res['same_line_p']:.4f})")

    res = {
        "experiment": "Exp772_MS408_S2_Lev1_Parent_Cooccurrence_Lexicon_vs_Mutation",
        "ms408_peeled": ms_res,
        "abjad_latin_control": lat_res,
        "summary": {
            "ms408_fol_excess_pp": ms_res["same_folio_excess_pp"],
            "ms408_fol_z": ms_res["same_folio_z"],
            "ms408_fol_p": ms_res["same_folio_p"],
            "ms408_line_excess_pp": ms_res["same_line_excess_pp"],
            "ms408_line_z": ms_res["same_line_z"],
            "ms408_line_p": ms_res["same_line_p"],
            "latin_fol_z": lat_res["same_folio_z"],
            "latin_line_z": lat_res["same_line_z"],
        },
    }
    out = ROOT / "results/exp772_ms408_s2_levle2_parent_cooccurrence_lexicon_vs_mutation.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp772()
