#!/usr/bin/env python3
"""
Exp934 ([Hole L4-2 / L3-1]): Ablating `-aiin/-in/-m` (`i`/`m`) & 1-Char
Particles from MS 408's Top-50 Directed Core Grammar
========================================================================
Exp931 showed that MS 408's Top-50 bare-core stems have genuine L->R bigram
antisymmetry (+10.42pp, z=+21.5 vs Latin +48.63pp), led by `r->i` (77.0%),
`s->i` (82.3%), `a->l` (69.2%), `a->r` (67.5%), and `i->m` (100.0%).

Crucial ablation:
  Is that +10.42pp directedness purely the `s/r -> aiin` (`i`/`m`) particle
  frame in disguise, or does genuine directed syntax survive among multi-char
  (len>=2) Top-50 core stems (`ch, sh, ol, or, al, ar, ee, ed, ...`)?

Stages tested:
  00_All_Top50
  01_Drop_i_m        (remove `i` and `m` stems)
  02_Drop_i_m_s_r    (remove `i`, `m`, `s`, `r`)
  03_LenGe2_Top50    (strictly multi-char len>=2 Top-50 core stems)
  vs Latin_LenGe2_Top50 (matched multi-char Top-50 Celsus Latin stems)

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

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
from exp931_top50_carrier_core_directed_transition_grammar_and_asymmetry import (
    bigram_antisymmetry,
)


def run_exp934() -> dict:
    print("=== Exp934 ([Hole L4-2/L3-1]): Ablating i/m/s/r & 1-Char Particles from Top-50 Directed Core ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    raw_lines = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if ws:
            raw_lines.append(ws)

    all_ws = [w for ws in raw_lines for w in ws]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    core_lines = [[strip_core(w) for w in ws] for ws in raw_lines]
    cnt = Counter(w for ws in core_lines for w in ws)
    top50 = {s for s, _ in cnt.most_common(50)}

    subsets = [
        ("00_All_Top50", top50),
        ("01_Drop_i_m", top50 - {"i", "m"}),
        ("02_Drop_i_m_s_r", top50 - {"i", "m", "s", "r"}),
        ("03_LenGe2_Top50", {s for s in top50 if len(s) >= 2}),
    ]

    results = {}
    base_exc = None
    for idx, (name, sub) in enumerate(subsets):
        res = bigram_antisymmetry(core_lines, sub, min_pair=5, n_shuf=50, seed=934 + idx)
        if base_exc is None:
            base_exc = res["excess_pp"]
        res["n_stems_in_set"] = len(sub)
        res["retained_of_all_pct"] = round(res["excess_pp"] / max(base_exc, 1e-9) * 100.0, 1)
        results[name] = res
        print(
            f"  [{name:18s} k={len(sub):2d}] obs={res['obs_antisym_pct']:5.2f}% vs shuf={res['shuffle_mean_pct']:5.2f}% "
            f"-> excess={res['excess_pp']:+6.2f}pp (z={res['z']:+5.1f}, {res['retained_of_all_pct']:5.1f}% of All)"
        )

    # Latin Len>=2 Top-50 control
    _, lat_ws = load_latin_benchmark(max_tokens=len(all_ws))
    lat_stems = [strip_latin_stem(w) for w in lat_ws[: len(all_ws)]]
    ltop50_ge2 = {s for s, _ in Counter(lat_stems).most_common(50) if len(s) >= 2}
    lat_lines = [lat_stems[i : i + 9] for i in range(0, len(lat_stems), 9)]
    lat_res = bigram_antisymmetry(lat_lines, ltop50_ge2, min_pair=5, n_shuf=50, seed=940)
    lat_res["n_stems_in_set"] = len(ltop50_ge2)
    print(
        f"  [Latin_LenGe2_Top50 k={len(ltop50_ge2):2d}] obs={lat_res['obs_antisym_pct']:5.2f}% vs shuf={lat_res['shuffle_mean_pct']:5.2f}% "
        f"-> excess={lat_res['excess_pp']:+6.2f}pp (z={lat_res['z']:+5.1f})"
    )

    out = {
        "experiment": "Exp934_Top50_Carrier_Directedness_Ablation_Dropping_aiin_Particles",
        "ms408_ablations": results,
        "latin_lenge2_top50": lat_res,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp934_top50_carrier_directedness_ablation_dropping_aiin_in_particles.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp934()
