#!/usr/bin/env python3
"""
Exp890 ([Hole L2-2 Resolution]): Herbal-A P0_w0 (64.9% Folio-Specific) —
True Plant-Title Slot vs Ornamental Gallows (p/f/t/k) Peeling Artifact?
=============================================================================
Exp888 found that 64.89% of Herbal-A P0_w0 paragraph-initial words carry
folio-specific (<=3f) stems vs 9.22% interior (OR=18.20, p=2.2e-38).

Skeptic's check: P0_w0 words heavily carry ornamental gallows (p, f, t, k).
If standard R1/R3 stripping leaves p/f/t/k attached to the stem, a common
stem like 'chol' dressed as 'pchol' would falsely look folio-unique!

Decisive tests on Herbal-A (95 folios):
  1. Aggressive Gallows-Stripped Core: strip ALL gallows (p, f, t, k) and
     common prefixes/suffixes before computing Herbal-A folio df<=3.
  2. Strictly Zero-Gallows P0_w0 ONLY: restrict to P0_w0 words with ZERO
     p/f/t/k anywhere in the word vs zero-gallows interior words.
  3. Same-Page Body Echo: does a page's gallows-stripped P0_w0 core reappear
     in the REST of that same plant page's prose more often than on other
     Herbal-A pages? (1,000x folio permutation test)
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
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


def run_exp890() -> dict:
    print("=== Exp890 ([Hole L2-2 Resolution]): Herbal-A P0_w0 True Title vs Gallows Artifact ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def std_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    def gallows_free_core(w: str) -> str:
        # Remove all gallows chars (p, f, t, k) and strip R1/R3 affixes
        w_ng = re.sub(r"[pftk]", "", w)
        if not w_ng:
            return w
        _, st, _ = strip_with_rings(w_ng, r1_s, r3_s)
        return st if st else w_ng

    ha_folios = sorted({r.folio for r in lines if r.section == "H" and r.language == "A"})
    ha_set = set(ha_folios)

    # Collect P0_w0 and interior words per Herbal-A folio
    p0_by_fol = defaultdict(list)
    body_by_fol = defaultdict(list)
    all_p0, all_int = [], []

    for r in lines:
        if r.folio not in ha_set or r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens]
        if r.locus_type.startswith("@"):
            p0_by_fol[r.folio].append(ws[0])
            all_p0.append(ws[0])
            if len(ws) >= 3:
                all_int.extend(ws[1:-1])
            body_by_fol[r.folio].extend(ws[1:])
        else:
            if len(ws) >= 3:
                all_int.extend(ws[1:-1])
            body_by_fol[r.folio].extend(ws)

    # Document frequencies under std_stem vs gallows_free_core
    df_std = defaultdict(set)
    df_ng = defaultdict(set)
    for fol in ha_folios:
        for w in p0_by_fol[fol] + body_by_fol[fol]:
            df_std[std_stem(w)].add(fol)
            df_ng[gallows_free_core(w)].add(fol)

    rare_std = {s for s, fs in df_std.items() if len(fs) <= 3}
    rare_ng = {s for s, fs in df_ng.items() if len(fs) <= 3}

    def test_rate(p0_ws, int_ws, fn, rare_set, label):
        a = sum(1 for w in p0_ws if fn(w) in rare_set)
        c = sum(1 for w in int_ws if fn(w) in rare_set)
        orr, pv = fisher_exact([[a, len(p0_ws) - a], [c, len(int_ws) - c]])
        print(
            f"  [{label:26s}] P0_w0(n={len(p0_ws):3d}): {100*a/max(len(p0_ws),1):5.2f}% vs "
            f"Int(n={len(int_ws):4d}): {100*c/max(len(int_ws),1):5.2f}% | OR={orr:5.2f}, p={pv:.2e}"
        )
        return {
            "p0_n": len(p0_ws),
            "p0_rare_pct": round(100.0 * a / max(len(p0_ws), 1), 2),
            "int_rare_pct": round(100.0 * c / max(len(int_ws), 1), 2),
            "or": round(float(orr), 3),
            "p": float(pv),
        }

    t1 = test_rate(all_p0, all_int, std_stem, rare_std, "01_Std_Peel_Baseline")
    t2 = test_rate(all_p0, all_int, gallows_free_core, rare_ng, "02_Gallows_Stripped_Core")

    # Test 3: Strictly Zero-Gallows words ONLY (no p/f/t/k anywhere!)
    p0_zg = [w for w in all_p0 if not re.search(r"[pftk]", w)]
    int_zg = [w for w in all_int if not re.search(r"[pftk]", w)]
    t3 = test_rate(p0_zg, int_zg, std_stem, rare_std, "03_ZeroGallows_Words_Only")

    # Test 4: Same-Page Body Echo of Gallows-Stripped P0_w0 Core (1,000x folio permutation)
    valid_fols = [f for f in ha_folios if p0_by_fol[f] and body_by_fol[f]]
    p0_cores = [[gallows_free_core(w) for w in p0_by_fol[f]] for f in valid_fols]
    body_sets = [{gallows_free_core(w) for w in body_by_fol[f]} for f in valid_fols]

    def echo_rate(perm):
        h = tot = 0
        for i, pj in enumerate(perm):
            bs = body_sets[pj]
            for c in p0_cores[i]:
                tot += 1
                if c in bs:
                    h += 1
        return 100.0 * h / max(tot, 1)

    rng = np.random.default_rng(890)
    n_f = len(valid_fols)
    obs_echo = echo_rate(list(range(n_f)))
    null_echo = [echo_rate(rng.permutation(n_f).tolist()) for _ in range(1000)]
    mu_e = float(np.mean(null_echo))
    sd_e = max(float(np.std(null_echo)), 1e-6)
    z_e = (obs_echo - mu_e) / sd_e
    p_e = (sum(1 for x in null_echo if x >= obs_echo) + 1) / 1001.0
    print(f"  [04_SamePage_Body_Echo     ] P0_w0 core in own folio: {obs_echo:.2f}% vs Null {mu_e:.2f}% (+{obs_echo-mu_e:.2f}pp, z={z_e:+.2f}, p={p_e:.4f})")

    out = {
        "experiment": "Exp890_HerbalA_P0w0_Gallows_Stripped_True_Title_vs_Ornament_Decider",
        "baseline_std_peel": t1,
        "gallows_stripped_core": t2,
        "zero_gallows_words_only": t3,
        "same_page_body_echo": {
            "n_folios": n_f,
            "obs_pct": round(obs_echo, 2),
            "null_pct": round(mu_e, 2),
            "excess_pp": round(obs_echo - mu_e, 2),
            "z": round(z_e, 2),
            "p": round(p_e, 5),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp890_herbalA_p0w0_gallows_stripped_true_title_vs_ornament_decider.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp890()
