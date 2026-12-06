#!/usr/bin/env python3
"""
Exp788 (Solid 1): Anatomy of MS 408's 69.9% Stem Hapax Tail — Are Manuscript-Wide
Hapaxes One-Off Local Mutations of Active Same-Folio Stems?
=================================================================================
Exp785 & Exp787 showed MS 408 combines tight per-parent branching (11.1 ch/par)
with a 69.9% manuscript-wide stem hapax rate (V=2,441).

Here we dissect ALL manuscript-wide stem hapaxes (count==1 across the whole
5-section corpus, len>=3) in MS 408 vs length-matched Abjad Medieval Latin:
  1. Tier breakdown of hapaxes: S2_L1 (Lev==1 from Top-100), S2_L2 (Lev==2), S3 (Lev>2).
  2. Same-Folio Lev==1 Neighbor Excess: What % of manuscript-wide hapaxes sit at
     Lev==1 from an active stem on the EXACT SAME FOLIO, vs 200x within-section
     folio shuffle?
  3. Nearest-Neighbor Tier: When a hapax has a Lev==1 same-folio neighbor, is
     that neighbor a Top-100 core, a recurring S2 stem, or another hapax?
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


def audit_hapax_tail(docs_lines: list[tuple[str, list[list[str]]]], label: str, seed: int = 788) -> dict:
    rng = np.random.default_rng(seed)
    all_cnt = Counter(w for _, lns in docs_lines for ln in lns for w in ln if len(w) >= 3)
    top100 = {w for w, _ in all_cnt.most_common(100)}
    hapaxes = {w for w, c in all_cnt.items() if c == 1}

    # Tier breakdown of hapaxes
    t_cnt = Counter()
    for h in hapaxes:
        if any(lev(h, t) == 1 for t in top100):
            t_cnt["S2_L1"] += 1
        elif any(lev(h, t) == 2 for t in top100):
            t_cnt["S2_L2"] += 1
        else:
            t_cnt["S3"] += 1

    # Collect per-folio hapax list and per-folio non-hapax active stems
    sec_idx = defaultdict(list)
    fol_haps = []
    fol_nonhap = []
    for i, (sec, lns) in enumerate(docs_lines):
        sec_idx[sec].append(i)
        ws = [w for ln in lns for w in ln if len(w) >= 3]
        fol_haps.append([w for w in ws if w in hapaxes])
        fol_nonhap.append({w for w in ws if w not in hapaxes})

    # Precompute all Lev==1 non-hapax neighbors for every hapax (for fast 200x permutation)
    all_nonhap = {w for w, c in all_cnt.items() if c >= 2}
    hap_l1_nbrs = {}
    for h in hapaxes:
        lh = len(h)
        nbrs = {w for w in all_nonhap if abs(len(w) - lh) <= 1 and lev(h, w) == 1}
        hap_l1_nbrs[h] = nbrs

    def score_l1(perm_map: list[int]) -> float:
        hits = tot = 0
        for i in range(len(docs_lines)):
            act = fol_nonhap[perm_map[i]]
            for h in fol_haps[i]:
                tot += 1
                if hap_l1_nbrs[h] & act:
                    hits += 1
        return 100.0 * hits / max(tot, 1)

    obs = score_l1(list(range(len(docs_lines))))
    n_perm = 200
    nulls = []
    for _ in range(n_perm):
        pm = list(range(len(docs_lines)))
        for idxs in sec_idx.values():
            sh = list(idxs)
            rng.shuffle(sh)
            for a, b in zip(idxs, sh):
                pm[a] = b
        nulls.append(score_l1(pm))
    nulls = np.array(nulls)
    nm, ns = float(nulls.mean()), float(nulls.std(ddof=1))
    z = (obs - nm) / max(ns, 1e-9)
    p_val = float((np.sum(nulls >= obs) + 1) / (n_perm + 1))

    # Breakdown of same-folio Lev==1 neighbor tier (Top-100 vs Recurring non-Top100)
    n_hit_t100 = n_hit_rec_only = 0
    for i in range(len(docs_lines)):
        act = fol_nonhap[i]
        for h in fol_haps[i]:
            ov = hap_l1_nbrs[h] & act
            if ov:
                if ov & top100:
                    n_hit_t100 += 1
                else:
                    n_hit_rec_only += 1
    tot_hits = max(n_hit_t100 + n_hit_rec_only, 1)

    n_h = len(hapaxes)
    out = {
        "n_hapaxes": n_h,
        "hapax_pct_of_V": round(100.0 * n_h / max(len(all_cnt), 1), 1),
        "tier_pct": {
            "S2_L1": round(100.0 * t_cnt["S2_L1"] / max(n_h, 1), 1),
            "S2_L2": round(100.0 * t_cnt["S2_L2"] / max(n_h, 1), 1),
            "S3": round(100.0 * t_cnt["S3"] / max(n_h, 1), 1),
        },
        "same_folio_lev1_obs_pct": round(obs, 2),
        "same_folio_lev1_null_pct": round(nm, 2),
        "same_folio_lev1_excess_pp": round(obs - nm, 2),
        "same_folio_lev1_z": round(z, 2),
        "same_folio_lev1_p": round(p_val, 4),
        "hit_neighbor_top100_pct": round(100.0 * n_hit_t100 / tot_hits, 1),
        "hit_neighbor_rec_s2_only_pct": round(100.0 * n_hit_rec_only / tot_hits, 1),
    }
    print(
        f"  [{label:11s}] n_hap={n_h:4d} ({out['hapax_pct_of_V']:4.1f}% of V) | "
        f"Tiers L1/L2/S3={out['tier_pct']['S2_L1']}%/{out['tier_pct']['S2_L2']}%/{out['tier_pct']['S3']}% | "
        f"SameFol Lev==1: Obs={obs:.2f}% vs Null={nm:.2f}% ({obs-nm:+.2f}pp, z={z:+.2f}, p={p_val:.4f}) | "
        f"Nbr: Top100={out['hit_neighbor_top100_pct']}% / RecS2={out['hit_neighbor_rec_s2_only_pct']}%"
    )
    return out


def run_exp788() -> dict:
    print("=== Exp788 (Solid 1): Anatomy of MS 408's 69.9% Stem Hapax Tail vs Abjad Latin ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lines = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])

    valid_fols = [f for f in sorted(fol_lines.keys()) if len(fol_lines[f]) >= 6 and sum(len(l) for l in fol_lines[f]) >= 40]
    ms_docs = [(fol_sec[f], fol_lines[f]) for f in valid_fols]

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

    ms_r = audit_hapax_tail(ms_docs, "MS 408", seed=788)
    lt_r = audit_hapax_tail(lat_docs, "Abjad Latin", seed=789)

    res = {
        "experiment": "Exp788_Anatomy_of_MS408_69pct_Stem_Hapax_Tail",
        "ms408": ms_r,
        "abjad_latin": lt_r,
    }
    out_p = ROOT / "results/exp788_anatomy_of_ms408_69pct_stem_hapax_tail.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp788()
