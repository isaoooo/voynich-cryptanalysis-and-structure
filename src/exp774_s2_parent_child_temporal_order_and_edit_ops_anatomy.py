#!/usr/bin/env python3
"""
Exp774 (Solid 2): Temporal Order (Parent-First vs Child-First) & 1-Char Edit
Operation Anatomy of Same-Folio Co-Occurring (Top-100 Parent, S2 Child) Pairs
=============================================================================
Exp772 proved MS 408's S2 (Lev==1) stems co-occur with their exact Ranks 31..100
1-edit parent on the SAME FOLIO (+7.20pp, z=+7.19) and SAME LINE (z=+2.09).

Here we test TWO mechanistic questions on those exact co-occurring pairs:
  1. Frequency-Controlled Temporal Order (Parent-First vs Child-First):
     Does the Top-100 parent appear BEFORE the S2 child on the page MORE often
     than expected under 200x within-folio token-order shuffles (controlling
     100% for the parent's higher folio frequency)?
  2. 1-Char Edit-Operation Anatomy (Substitution vs Insertion vs Deletion):
     Do same-folio co-occurring (Parent, Child) pairs enrich specific edit
     types (e.g. single-char substitution vs insertion/deletion) compared to
     Abjad Medieval Latin?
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


def edit_type(parent: str, child: str) -> str:
    if len(child) == len(parent):
        return "SUB"
    if len(child) == len(parent) + 1:
        return "INS"
    return "DEL"


def analyze_temporal_and_ops(docs: list[list[str]], seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    all_cnt = Counter(w for ws in docs for w in ws if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}
    r31_100 = top100 - top30

    parents = {}
    for s in all_cnt:
        if s in top100 or len(s) < 3:
            continue
        ps = [t for t in r31_100 if lev(s, t) == 1]
        if ps:
            parents[s] = ps

    # Collect co-occurring (folio_idx, parent, child) triples & observed Parent-First rate
    ops = Counter()
    obs_pf = obs_tot = 0
    fol_pairs = []
    for ws in docs:
        first_pos = {}
        for idx, w in enumerate(ws):
            if w not in first_pos:
                first_pos[w] = idx
        active_p = [w for w in first_pos if w in r31_100]
        active_p_set = set(active_p)
        pairs_here = []
        for s in first_pos:
            if s in parents:
                ps = [p for p in parents[s] if p in active_p_set]
                if ps:
                    # Pick highest-frequency active parent for uniqueness
                    best_p = max(ps, key=lambda x: all_cnt[x])
                    ops[edit_type(best_p, s)] += 1
                    pairs_here.append((best_p, s))
                    obs_tot += 1
                    if first_pos[best_p] < first_pos[s]:
                        obs_pf += 1
        fol_pairs.append((ws, pairs_here))

    obs_pf_rate = obs_pf / max(obs_tot, 1)

    # 200x within-folio token-order shuffle null (controls 100% for parent/child frequencies!)
    null_pf = []
    for _ in range(200):
        pf = 0
        for ws, pairs_here in fol_pairs:
            if not pairs_here:
                continue
            sh = list(ws)
            rng.shuffle(sh)
            fp = {}
            for idx, w in enumerate(sh):
                if w not in fp:
                    fp[w] = idx
            for p, s in pairs_here:
                if fp[p] < fp[s]:
                    pf += 1
        null_pf.append(pf / max(obs_tot, 1))
    null_pf = np.array(null_pf)
    z_pf = float((obs_pf_rate - null_pf.mean()) / max(null_pf.std(), 1e-9))
    p_pf = float((np.sum(null_pf >= obs_pf_rate) + 1) / (len(null_pf) + 1))

    tot_ops = sum(ops.values())
    return {
        "n_coocc_pairs": obs_tot,
        "parent_first_obs_pct": round(100.0 * obs_pf_rate, 2),
        "parent_first_null_pct": round(100.0 * float(null_pf.mean()), 2),
        "parent_first_excess_pp": round(100.0 * (obs_pf_rate - float(null_pf.mean())), 2),
        "parent_first_z": round(z_pf, 2),
        "parent_first_p": p_pf,
        "edit_ops_pct": {k: round(100.0 * ops[k] / max(tot_ops, 1), 1) for k in ("SUB", "INS", "DEL")},
    }


def run_exp774() -> dict:
    print("=== Exp774 (Solid 2): S2 Parent-Child Temporal Order & 1-Char Edit-Op Anatomy ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_stems = defaultdict(list)
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                for t in r.tokens:
                    fol_stems[r.folio].append(ms_split(t.word)[0])

    ms_docs = [fol_stems[f] for f in sorted(fol_stems.keys()) if len(fol_stems[f]) >= 40]
    ms_res = analyze_temporal_and_ops(ms_docs, seed=42)

    lat_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_ws = [to_abjad(w) for w in lat_json["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha() and to_abjad(w)]
    apicius_ws = [to_abjad(w) for w in lat_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha() and to_abjad(w)]
    celsus_ws = [to_abjad(w) for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and to_abjad(w)]
    lat_docs = []
    for ws in (macer_ws, apicius_ws, celsus_ws):
        for i in range(0, min(len(ws) - 160, 50 * 160), 160):
            lat_docs.append(ws[i : i + 160])
    lat_res = analyze_temporal_and_ops(lat_docs, seed=42)

    print(f"  MS 408 (n={ms_res['n_coocc_pairs']} pairs): Parent-First={ms_res['parent_first_obs_pct']:.2f}% vs null {ms_res['parent_first_null_pct']:.2f}% (exc {ms_res['parent_first_excess_pp']:+.2f}pp, z={ms_res['parent_first_z']:+.2f}, p={ms_res['parent_first_p']:.3f}) | Ops={ms_res['edit_ops_pct']}")
    print(f"  Latin  (n={lat_res['n_coocc_pairs']} pairs): Parent-First={lat_res['parent_first_obs_pct']:.2f}% vs null {lat_res['parent_first_null_pct']:.2f}% (exc {lat_res['parent_first_excess_pp']:+.2f}pp, z={lat_res['parent_first_z']:+.2f}, p={lat_res['parent_first_p']:.3f}) | Ops={lat_res['edit_ops_pct']}")

    res = {
        "experiment": "Exp774_S2_Parent_Child_Temporal_Order_and_Edit_Ops_Anatomy",
        "ms408_peeled": ms_res,
        "abjad_latin_control": lat_res,
        "summary": {
            "ms408_pf_z": ms_res["parent_first_z"],
            "ms408_pf_p": ms_res["parent_first_p"],
            "ms408_sub_pct": ms_res["edit_ops_pct"]["SUB"],
            "ms408_ins_pct": ms_res["edit_ops_pct"]["INS"],
            "ms408_del_pct": ms_res["edit_ops_pct"]["DEL"],
            "latin_sub_pct": lat_res["edit_ops_pct"]["SUB"],
            "latin_ins_pct": lat_res["edit_ops_pct"]["INS"],
        },
    }
    out = ROOT / "results/exp774_s2_parent_child_temporal_order_and_edit_ops_anatomy.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp774()
