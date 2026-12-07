#!/usr/bin/env python3
"""
Exp886 ([Hole L3-1 Resolution]): Anatomy of MS 408's Adjacent-Line Lev==1
Echo (+2.49pp, z=+7.60) — Same-Stem Inflection vs 1-Char Stem Copy-Mutation
=============================================================================
Exp883 revealed MS 408's core paradox:
  - Paragraph cohesion (D2 = 0.243) matches real Celsus Latin (0.264),
    ruling out memoryless tables (M1), pure self-citation (M2), and grilles (M3).
  - YET MS 408 has a strong first-occurrence adjacent-line Lev==1 excess
    (+2.49pp, z=+7.60) that Celsus Latin lacks (+0.15pp, z=+1.03)!

Here we decompose EVERY adjacent-line first-occurrence Lev==1 hit into TWO
mutually exclusive physical causes (comparing MS 408 vs Celsus Latin, and
comparing strictly Within-Paragraph vs Across-Paragraph boundaries):
  - Class A (Same Peeled Stem, Affix-Only 1-Char Difference):
      Paradigm / inflectional variation on the SAME topic stem
      (e.g., chedy <-> shedy, chol <-> shol, daiin <-> dain).
  - Class B (Different Peeled Stem, 1-Char Stem Mutation):
      Copy-mutation / scribal self-citation where the stem itself mutates.
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    split_latin_3ring,
    strip_with_rings,
)
from exp881_pharma_sameblock_and_samefolio_label_to_prose_1to1_test import lev1


def two_prop_z(h1: int, n1: int, h2: int, n2: int) -> float:
    p1 = h1 / max(n1, 1)
    p2 = h2 / max(n2, 1)
    pp = (h1 + h2) / max(n1 + n2, 1)
    se = math.sqrt(max(pp * (1.0 - pp) * (1.0 / max(n1, 1) + 1.0 / max(n2, 1)), 1e-12))
    return (p1 - p2) / se


def run_decomposition(folios_paras, stem_fn, rng: np.random.Generator, name: str) -> dict:
    # Track Class A (Same-Stem Affix Lev==1) vs Class B (Diff-Stem Mutation Lev==1)
    # Separately for Within-Paragraph (Line i-1 -> Line i) and Cross-Paragraph (Para k end -> Para k+1 start)
    stats = {
        "in_para": {"tot": 0, "obs_A": 0, "ctrl_A": 0, "obs_B": 0, "ctrl_B": 0},
        "cross_para": {"tot": 0, "obs_A": 0, "ctrl_A": 0, "obs_B": 0, "ctrl_B": 0},
    }
    examples_A, examples_B = [], []

    for paras in folios_paras:
        # Flatten lines with paragraph index
        tagged = [(pi, ln) for pi, p in enumerate(paras) for ln in p if ln]
        if len(tagged) < 5:
            continue
        seen = set()
        for li, (pi, ln) in enumerate(tagged):
            if li > 0:
                prev_pi, prev_ln = tagged[li - 1]
                bucket = "in_para" if pi == prev_pi else "cross_para"
                prev_set = set(prev_ln)
                cands = [k for k in range(len(tagged)) if abs(k - li) >= 2]
                rand_set = set(tagged[cands[int(rng.integers(0, len(cands)))]][1]) if cands else prev_set
                for w in ln:
                    if w in seen:
                        continue
                    st_w = stem_fn(w)
                    stats[bucket]["tot"] += 1

                    # Check prev_set
                    hit_a = hit_b = False
                    for pw in prev_set:
                        if pw != w and lev1(w, pw):
                            if stem_fn(pw) == st_w:
                                hit_a = True
                                if len(examples_A) < 12 and bucket == "in_para":
                                    examples_A.append(f"{pw}->{w} (st={st_w})")
                            else:
                                hit_b = True
                                if len(examples_B) < 12 and bucket == "in_para":
                                    examples_B.append(f"{pw}->{w} ({stem_fn(pw)}->{st_w})")
                    if hit_a:
                        stats[bucket]["obs_A"] += 1
                    if hit_b:
                        stats[bucket]["obs_B"] += 1

                    # Check rand_set
                    ca = cb = False
                    for rw in rand_set:
                        if rw != w and lev1(w, rw):
                            if stem_fn(rw) == st_w:
                                ca = True
                            else:
                                cb = True
                    if ca:
                        stats[bucket]["ctrl_A"] += 1
                    if cb:
                        stats[bucket]["ctrl_B"] += 1
            seen.update(ln)

    out = {"corpus": name}
    for bk in ("in_para", "cross_para"):
        d = stats[bk]
        n = max(d["tot"], 1)
        oa, ca = 100.0 * d["obs_A"] / n, 100.0 * d["ctrl_A"] / n
        ob, cb = 100.0 * d["obs_B"] / n, 100.0 * d["ctrl_B"] / n
        za = two_prop_z(d["obs_A"], n, d["ctrl_A"], n)
        zb = two_prop_z(d["obs_B"], n, d["ctrl_B"], n)
        out[bk] = {
            "n_first_occ": d["tot"],
            "ClassA_SameStem_obs_pct": round(oa, 2),
            "ClassA_SameStem_ctrl_pct": round(ca, 2),
            "ClassA_excess_pp": round(oa - ca, 2),
            "ClassA_z": round(za, 2),
            "ClassB_DiffStem_obs_pct": round(ob, 2),
            "ClassB_DiffStem_ctrl_pct": round(cb, 2),
            "ClassB_excess_pp": round(ob - cb, 2),
            "ClassB_z": round(zb, 2),
        }
        print(
            f"  [{name:12s} | {bk:10s} n={d['tot']:5d}] "
            f"ClassA(SameStem): {oa:5.2f}% vs {ca:5.2f}% ({oa-ca:+5.2f}pp, z={za:+5.2f}) | "
            f"ClassB(DiffStem): {ob:5.2f}% vs {cb:5.2f}% ({ob-cb:+5.2f}pp, z={zb:+5.2f})"
        )
    out["sample_ClassA"] = examples_A[:8]
    out["sample_ClassB"] = examples_B[:8]
    return out


def run_exp886() -> dict:
    print("=== Exp886 ([Hole L3-1 Resolution]): Adjacent-Line Lev==1 Echo — Same-Stem Inflection vs Stem Mutation ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if r.locus_class == "P"]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    def lat_stem(w: str) -> str:
        _, st, _ = split_latin_3ring(w)
        return st

    by_fol = defaultdict(list)
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        by_fol[r.folio].append((r.locus_type.startswith("@"), [t.word for t in r.tokens]))

    ms_struct, shape_spec = [], []
    for fol, seq in sorted(by_fol.items()):
        paras, cur = [], []
        for is_new, ws in seq:
            if is_new and cur:
                paras.append(cur)
                cur = []
            cur.append(ws)
        if cur:
            paras.append(cur)
        if sum(len(p) for p in paras) >= 6:
            ms_struct.append(paras)
            shape_spec.append([[len(ln) for ln in p] for p in paras])

    _, lat_words = load_latin_benchmark(max_tokens=33000)
    lat_struct = []
    pos = 0
    for paras in shape_spec:
        f_out = []
        for p in paras:
            p_out = []
            for l_len in p:
                p_out.append([lat_words[(pos + k) % len(lat_words)] for k in range(l_len)])
                pos += l_len
            f_out.append(p_out)
        lat_struct.append(f_out)

    rng = np.random.default_rng(886)
    ms_res = run_decomposition(ms_struct, ms_stem, rng, "MS408_Real")
    lat_res = run_decomposition(lat_struct, lat_stem, rng, "Celsus_Latin")

    # Compute share of Class A vs Class B in MS 408 in_para excess
    exc_a = max(ms_res["in_para"]["ClassA_excess_pp"], 0.0)
    exc_b = max(ms_res["in_para"]["ClassB_excess_pp"], 0.0)
    share_b = round(100.0 * exc_b / max(exc_a + exc_b, 1e-6), 1)
    print(f"  MS 408 In-Para Excess Breakdown: ClassA(SameStem)={exc_a:+.2f}pp vs ClassB(DiffStem)={exc_b:+.2f}pp (DiffStem share={share_b}%)")

    out = {
        "experiment": "Exp886_AdjacentLine_Lev1_Echo_Inflection_vs_Stem_Mutation_Anatomy",
        "ms408": ms_res,
        "celsus_latin": lat_res,
        "ms408_in_para_diff_stem_share_pct": share_b,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp886_adjacent_line_lev1_echo_inflection_vs_stem_mutation_anatomy.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp886()
