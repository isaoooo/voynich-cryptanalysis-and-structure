#!/usr/bin/env python3
"""
Exp908 ([Hole L4-1]): Actual Inventory & Cross-Section Bridge of Stars' 4.59x
Ortho-Distant Rare Stems (Lev >= 3 & Lev >= 2 from Top-50)
=============================================================================
Exp905 discovered that in Quire 20 Stars, orthographically distant rare stems
(Lev >= 3 from Top-50) show 4.59x (p = 1.56e-5) within-folio cross-paragraph
cohesion (4.37x even at paragraph distance >= 3, vs 0.40x on FacingSpread).

Crucial Layer-4 dissection:
  1. WHICH exact stems drive this 4.59x (Lev>=3) and 2.42x (Lev>=2) surge?
     Are they spread across many Stars folios or concentrated in 1-2 folios?
  2. Do these Stars same-folio-shared rare stems ALSO appear in Herbal-A,
     Herbal-B, Pharma prose/labels (@Lf/@Lc), or Balneo (real cross-section
     botanical/medical vocabulary), OR are they strictly folio-local coinages
     trapped inside a single Stars folio?
  3. Compare against Stars non-shared Lev>=3 / Lev>=2 stems occurring >=2x.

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
    strip_with_rings,
)
from exp882_illustration_collision_gap_and_shortline_physical_constraint_audit import (
    clean_toks,
)
from exp905_stars_leaf_cohesion_ortho_distant_lev3_vs_lev2_family_test import (
    folio_num_side,
    lev,
)


def run_exp908() -> dict:
    print("=== Exp908 ([Hole L4-1]): Stars 4.59x Lev>=3 Shared Rare Stems — Actual Inventory & Cross-Section Bridge ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if r.locus_class == "P"]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    stem_freq = Counter(ms_stem(w) for w in all_ws)
    top50 = [s for s, _ in stem_freq.most_common(50)]
    top50_set = set(top50)
    lev_cache = {}

    def get_lev(s: str) -> int:
        if s not in lev_cache:
            lev_cache[s] = 0 if s in top50_set else min(lev(s, t) for t in top50)
        return lev_cache[s]

    # Build cross-section presence sets (Herbal_A, Herbal_B, Pharma_All, Pharma_Lf, Balneo)
    sec_stems = {
        "Herbal_A": set(),
        "Herbal_B": set(),
        "Pharma_All": set(),
        "Pharma_Lf": set(),
        "Balneo": set(),
        "Zodiac_Astro": set(),
    }
    for r in lines:
        if not r.tokens:
            continue
        sts = [ms_stem(t.word) for t in r.tokens]
        if r.section == "H" and r.language == "A" and r.locus_class == "P":
            sec_stems["Herbal_A"].update(sts)
        elif r.section == "H" and r.language == "B" and r.locus_class == "P":
            sec_stems["Herbal_B"].update(sts)
        elif r.section == "P":
            sec_stems["Pharma_All"].update(sts)
            if r.locus_class == "L":
                sec_stems["Pharma_Lf"].update(sts)
        elif r.section == "B" and r.locus_class == "P":
            sec_stems["Balneo"].update(sts)
        elif r.section in ("Z", "A", "C"):
            sec_stems["Zodiac_Astro"].update(sts)

    stars_fols_set = {
        r.folio for r in lines if r.locus_class == "P" and r.section == "S" and r.tokens
    }

    by_fol = defaultdict(list)
    for ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines():
        if ln.startswith("#") or not ln.startswith("<"):
            continue
        m = re.match(r"^<(f\d+[rv]\d*)\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if fol not in stars_fols_set or (",@P" not in loc and ",+P" not in loc):
            continue
        ws = [w for w in clean_toks(body) if re.match(r"^[a-z]+$", w)]
        if not ws:
            continue
        is_new = ("<%>" in body) or (",@P" in loc)
        by_fol[fol].append((is_new, ws))

    fol_paras = {}
    for fol in sorted(by_fol.keys(), key=lambda f: (folio_num_side(f)[0], folio_num_side(f)[1], f)):
        cur, ps = [], []
        for is_new, ws in by_fol[fol]:
            if is_new and cur:
                if len(cur) >= 12:
                    ps.append(cur)
                cur = []
            cur.extend(ws)
        if len(cur) >= 12:
            ps.append(cur)
        if len(ps) >= 2:
            fol_paras[fol] = ps

    # For each Stars stem: count total Stars freq, number of Stars folios, and whether it appears in >=2 paras on the SAME folio
    stars_stem_freq = Counter()
    stars_stem_fols = defaultdict(set)
    stars_stem_samefol_shared_fols = defaultdict(set)
    stars_stem_surface = defaultdict(Counter)

    for fol, ps in fol_paras.items():
        para_cnt = Counter()
        for p in ps:
            seen_in_p = set()
            for w in p:
                st = ms_stem(w)
                stars_stem_freq[st] += 1
                stars_stem_fols[st].add(fol)
                stars_stem_surface[st][w] += 1
                seen_in_p.add(st)
            for st in seen_in_p:
                para_cnt[st] += 1
        for st, c in para_cnt.items():
            if c >= 2:
                stars_stem_samefol_shared_fols[st].add(fol)

    def summarize_stratum(min_d: int) -> dict:
        shared = sorted(
            [st for st, fls in stars_stem_samefol_shared_fols.items() if get_lev(st) >= min_d],
            key=lambda s: (-len(stars_stem_samefol_shared_fols[s]), -stars_stem_freq[s], s),
        )
        # Control: Stars stems at min_d with freq >= 2 that NEVER repeat across 2 paras on the same folio
        ctrl = sorted(
            [
                st
                for st, fq in stars_stem_freq.items()
                if get_lev(st) >= min_d and fq >= 2 and st not in stars_stem_samefol_shared_fols
            ]
        )
        all_other_secs = (
            sec_stems["Herbal_A"]
            | sec_stems["Herbal_B"]
            | sec_stems["Pharma_All"]
            | sec_stems["Balneo"]
            | sec_stems["Zodiac_Astro"]
        )

        def rates(st_list: list[str]) -> dict:
            n = max(len(st_list), 1)
            return {
                "n_stems": len(st_list),
                "mean_stars_freq": round(float(np.mean([stars_stem_freq[s] for s in st_list])), 2) if st_list else 0.0,
                "mean_stars_folios": round(float(np.mean([len(stars_stem_fols[s]) for s in st_list])), 2) if st_list else 0.0,
                "single_stars_folio_pct": round(sum(1 for s in st_list if len(stars_stem_fols[s]) == 1) / n * 100.0, 1),
                "in_any_other_sec_pct": round(sum(1 for s in st_list if s in all_other_secs) / n * 100.0, 1),
                "in_Herbal_A_pct": round(sum(1 for s in st_list if s in sec_stems["Herbal_A"]) / n * 100.0, 1),
                "in_Herbal_B_pct": round(sum(1 for s in st_list if s in sec_stems["Herbal_B"]) / n * 100.0, 1),
                "in_Pharma_All_pct": round(sum(1 for s in st_list if s in sec_stems["Pharma_All"]) / n * 100.0, 1),
                "in_Balneo_pct": round(sum(1 for s in st_list if s in sec_stems["Balneo"]) / n * 100.0, 1),
            }

        sh_r = rates(shared)
        ct_r = rates(ctrl)
        # Fisher test: Stars-folio-exclusive rate (1 Stars folio & 0 other sections)
        sh_trapped = sum(1 for s in shared if len(stars_stem_fols[s]) == 1 and s not in all_other_secs)
        ct_trapped = sum(1 for s in ctrl if len(stars_stem_fols[s]) == 1 and s not in all_other_secs)
        _, p_trapped = fisher_exact([[sh_trapped, len(shared) - sh_trapped], [ct_trapped, len(ctrl) - ct_trapped]])
        sh_in_other = sum(1 for s in shared if s in all_other_secs)
        ct_in_other = sum(1 for s in ctrl if s in all_other_secs)
        _, p_other = fisher_exact([[sh_in_other, len(shared) - sh_in_other], [ct_in_other, len(ctrl) - ct_in_other]])

        fols_contributing = sorted({f for s in shared for f in stars_stem_samefol_shared_fols[s]})
        top_examples = [
            {
                "stem": s,
                "lev_from_top50": get_lev(s),
                "stars_freq": stars_stem_freq[s],
                "n_stars_folios": len(stars_stem_fols[s]),
                "shared_on_folios": sorted(stars_stem_samefol_shared_fols[s]),
                "in_other_secs": [k for k, v in sec_stems.items() if s in v],
                "top_surface": [w for w, _ in stars_stem_surface[s].most_common(3)],
            }
            for s in shared[:15]
        ]
        print(
            f"  [Lev>={min_d}] Shared={len(shared)} stems across {len(fols_contributing)}/25 folios | "
            f"Trapped(1fol,0other)={sh_trapped}/{len(shared)} ({sh_trapped/max(len(shared),1)*100:.1f}%) vs Ctrl {ct_trapped}/{len(ctrl)} ({ct_trapped/max(len(ctrl),1)*100:.1f}%, p={p_trapped:.3e}) | "
            f"InOtherSec={sh_r['in_any_other_sec_pct']:.1f}% vs Ctrl {ct_r['in_any_other_sec_pct']:.1f}% (p={p_other:.3e}) | "
            f"HB={sh_r['in_Herbal_B_pct']:.1f}% HA={sh_r['in_Herbal_A_pct']:.1f}% B={sh_r['in_Balneo_pct']:.1f}%"
        )
        return {
            "n_folios_contributing": len(fols_contributing),
            "shared_rates": sh_r,
            "control_freq2_nonshared_rates": ct_r,
            "trapped_single_folio_pct": round(sh_trapped / max(len(shared), 1) * 100.0, 1),
            "ctrl_trapped_single_folio_pct": round(ct_trapped / max(len(ctrl), 1) * 100.0, 1),
            "trapped_fisher_p": float(p_trapped),
            "in_other_sec_fisher_p": float(p_other),
            "top_examples": top_examples,
        }

    s3 = summarize_stratum(3)
    s2 = summarize_stratum(2)

    res = {
        "experiment": "Exp908_Stars_Lev3_Shared_Rare_Stems_Inventory_and_CrossSection_Bridge",
        "Lev3plus": s3,
        "Lev2plus": s2,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp908_stars_lev3_459x_shared_rare_stems_actual_inventory_and_cross_section_bridge.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp908()
