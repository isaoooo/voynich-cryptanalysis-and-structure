#!/usr/bin/env python3
"""
Exp918 ([Hole L4-1]): Does Stripping Verified Buffer Onsets (s/d/y/t/p/r/l)
Sharpen Pharma Label->Prose Matching & Stars Cross-Paragraph Cohesion?
===========================================================================
Semantic acid test for the Exp914 onset buffers:
  If `s-/d-/y-/t-/p-/r-/l-` are genuinely NON-SEMANTIC context/boundary wrappers
  around underlying content words, then stripping ONLY attested buffer onsets
  (without touching suffixes or stems!) should:
    1. LIFT Pharma `@Lf/@Lc` Label -> Same-Folio Prose word matching (which was
       NULL on raw exact words in Exp881, p=0.985!)
    2. LIFT or PRESERVE Stars within-folio cross-paragraph rare-word cohesion
       (Drop Top-20 & Drop Top-50 on whole words!).
  Conversely, if stripping them destroys semantic distinctions, both bridges
  should degrade.

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp882_illustration_collision_gap_and_shortline_physical_constraint_audit import (
    clean_toks,
)


def jacc(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def run_exp918() -> dict:
    print("=== Exp918 ([Hole L4-1]): Buffer-Stripped Core Words -> Pharma Label Bridge & Stars Cohesion ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    cnt = Counter(all_ws)
    att5 = {w for w, c in cnt.items() if c >= 5 and len(w) >= 2}

    prefs_7 = ("s", "d", "y", "t", "p", "r", "l")

    def strip_buf(w: str) -> str:
        for p in prefs_7:
            if w.startswith(p) and len(w) > len(p) + 1 and w[len(p) :] in att5:
                return w[len(p) :]
        return w

    # 1. Pharma Label (@Lf/@Lc) -> Same-Folio Prose (@P) matching (Raw Words vs Buffer-Stripped Words)
    pharma_lbl = defaultdict(list)
    pharma_prose = defaultdict(list)
    for r in lines:
        if r.section != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if r.locus_class == "L":
            pharma_lbl[r.folio].extend(ws)
        elif r.locus_class == "P":
            pharma_prose[r.folio].extend(ws)

    ph_fols = sorted(set(pharma_lbl) & set(pharma_prose))
    pharma_out = {}
    for mode, fn in [("Raw_Words", lambda w: w), ("BufferStripped_7", strip_buf)]:
        lbl_sets = {f: {fn(w) for w in pharma_lbl[f]} for f in ph_fols}
        pro_sets = {f: {fn(w) for w in pharma_prose[f]} for f in ph_fols}
        same_rates = []
        diff_rates = []
        for f1 in ph_fols:
            if not lbl_sets[f1]:
                continue
            same_rates.append(len(lbl_sets[f1] & pro_sets[f1]) / len(lbl_sets[f1]) * 100.0)
            for f2 in ph_fols:
                if f1 != f2:
                    diff_rates.append(len(lbl_sets[f1] & pro_sets[f2]) / len(lbl_sets[f1]) * 100.0)
        p_val = float(mannwhitneyu(same_rates, diff_rates, alternative="greater").pvalue)
        pharma_out[mode] = {
            "n_folios": len(same_rates),
            "same_folio_hit_pct": round(float(np.mean(same_rates)), 2),
            "diff_folio_hit_pct": round(float(np.mean(diff_rates)), 2),
            "excess_pp": round(float(np.mean(same_rates) - np.mean(diff_rates)), 2),
            "mw_p": p_val,
        }
        print(
            f"  [Pharma Label->Prose {mode:16s}] Same={pharma_out[mode]['same_folio_hit_pct']:.2f}% "
            f"vs Diff={pharma_out[mode]['diff_folio_hit_pct']:.2f}% (exc={pharma_out[mode]['excess_pp']:+.2f}pp, p={p_val:.4f})"
        )

    # 2. Stars Within-Folio Cross-Paragraph Rare-Word Cohesion (Raw Words vs Buffer-Stripped Words)
    stars_fols_set = {r.folio for r in lines if r.locus_class == "P" and r.section == "S" and r.tokens}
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
    for fol, seq in sorted(by_fol.items()):
        cur, ps = [], []
        for is_new, ws in seq:
            if is_new and cur:
                if len(cur) >= 12:
                    ps.append(cur)
                cur = []
            cur.extend(ws)
        if len(cur) >= 12:
            ps.append(cur)
        if len(ps) >= 2:
            fol_paras[fol] = ps

    stars_out = {}
    for mode, fn in [("Raw_Words", lambda w: w), ("BufferStripped_7", strip_buf)]:
        mcnt = Counter(fn(w) for w in all_ws)
        top50 = {w for w, _ in mcnt.most_common(50)}
        sets_by_fol = {
            f: [{fn(w) for w in p if fn(w) not in top50} for p in ps]
            for f, ps in fol_paras.items()
        }
        same_j, diff_j = [], []
        sfols = list(sets_by_fol.keys())
        for f, ps in sets_by_fol.items():
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    same_j.append(jacc(ps[i], ps[j]))
        rng = np.random.default_rng(918)
        for _ in range(3000):
            i1, i2 = rng.choice(len(sfols), size=2, replace=False)
            p1 = sets_by_fol[sfols[i1]][int(rng.integers(len(sets_by_fol[sfols[i1]])))]
            p2 = sets_by_fol[sfols[i2]][int(rng.integers(len(sets_by_fol[sfols[i2]])))]
            diff_j.append(jacc(p1, p2))
        sm, dm = float(np.mean(same_j)), float(np.mean(diff_j))
        pv = float(mannwhitneyu(same_j, diff_j, alternative="greater").pvalue)
        stars_out[mode] = {
            "same_jacc": round(sm, 5),
            "diff_jacc": round(dm, 5),
            "ratio": round(sm / max(dm, 1e-9), 3),
            "mw_p": pv,
        }
        print(
            f"  [Stars DropTop50 Words {mode:16s}] Same={sm:.5f} vs Diff={dm:.5f} "
            f"({stars_out[mode]['ratio']:.3f}x, p={pv:.3e})"
        )

    res = {
        "experiment": "Exp918_Buffer_Stripped_Core_Pharma_Bridge_and_Stars_Cohesion",
        "pharma_label_to_prose": pharma_out,
        "stars_cross_paragraph_drop50_words": stars_out,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp918_buffer_stripped_core_pharma_label_bridge_and_stars_cohesion_test.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp918()
