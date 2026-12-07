#!/usr/bin/env python3
"""
Exp899 ([Hole L4-1]): Do Two DIFFERENT Paragraphs on the EXACT SAME Folio
Share Rare Content Stems More Often Than Different Folios of the Same Section?
(MS 408 vs Real Celsus Latin Medical Prose)
=============================================================================
Exp883 showed MS 408 has strong within-paragraph cohesion (D2 = 0.243).
Now we test one level higher:
  When a single folio contains >=2 SEPARATE paragraphs (e.g., two paragraphs
  on the same Herbal-A plant page, or on the same Balneo/Stars page), do those
  different paragraphs share RARE content stems (Drop Top-20 & Drop Top-50)
  MORE OFTEN than two paragraphs on DIFFERENT folios of the EXACT SAME section?

Compared directly against matched-shape Celsus Latin medical prose (pseudo-
folios grouped into consecutive medical topics).
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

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


def jacc(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def map_sec(sec: str, lang: str) -> str | None:
    if sec == "H":
        return "Herbal_A" if lang == "A" else "Herbal_B"
    return {"P": "Pharma", "B": "Balneo", "S": "Stars"}.get(sec)


def run_exp899() -> dict:
    print("=== Exp899 ([Hole L4-1]): Within-Folio Cross-Paragraph Rare-Stem Cohesion vs Celsus Latin ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if r.locus_class == "P"]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    stem_freq = Counter(ms_stem(w) for w in all_ws)
    top20 = {s for s, _ in stem_freq.most_common(20)}
    top50 = {s for s, _ in stem_freq.most_common(50)}

    # Map folio -> section from parse_ivtff, then parse raw <%> paragraph markers from ZL3b-n.txt
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sc = map_sec(r.section, r.language)
            if sc is not None:
                fol_sec[r.folio] = sc

    import re as _re
    from exp882_illustration_collision_gap_and_shortline_physical_constraint_audit import clean_toks

    sec_fol_paras = defaultdict(lambda: defaultdict(list))
    by_fol = defaultdict(list)
    for ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines():
        if ln.startswith("#") or not ln.startswith("<"):
            continue
        m = _re.match(r"^<(f\d+[rv]\d*)\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if fol not in fol_sec or (",@P" not in loc and ",+P" not in loc):
            continue
        ws = clean_toks(body)
        if not ws:
            continue
        is_new = ("<%>" in body) or (",@P" in loc)
        by_fol[fol].append((is_new, ws))

    for fol, seq in sorted(by_fol.items()):
        sc = fol_sec[fol]
        cur = []
        for is_new, ws in seq:
            if is_new and cur:
                if len(cur) >= 12:
                    sec_fol_paras[sc][fol].append(cur)
                cur = []
            cur.extend(ws)
        if len(cur) >= 12:
            sec_fol_paras[sc][fol].append(cur)

    rng = np.random.default_rng(899)

    def eval_section(fol_paras_dict: dict, stem_fn, drop_set: set[str]) -> dict:
        same_j, diff_j = [], []
        fols = [f for f, ps in fol_paras_dict.items() if len(ps) >= 2]
        if len(fols) < 3:
            return {"n_same_pairs": 0, "same_jacc": 0.0, "diff_jacc": 0.0, "ratio": 1.0, "p": 1.0}
        sets_by_fol = {
            f: [{stem_fn(w) for w in p if stem_fn(w) not in drop_set} for p in fol_paras_dict[f]]
            for f in fols
        }
        for fi, f in enumerate(fols):
            ps = sets_by_fol[f]
            other_f = [of for of in fols if of != f]
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    same_j.append(jacc(ps[i], ps[j]))
                    of = other_f[int(rng.integers(0, len(other_f)))]
                    op = sets_by_fol[of][int(rng.integers(0, len(sets_by_fol[of])))]
                    diff_j.append(jacc(ps[i], op))
        ms = float(np.mean(same_j))
        md = float(np.mean(diff_j))
        _, pv = mannwhitneyu(same_j, diff_j, alternative="greater")
        return {
            "n_same_pairs": len(same_j),
            "same_jacc": round(ms, 4),
            "diff_jacc": round(md, 4),
            "ratio": round(ms / max(md, 1e-6), 3),
            "p": float(pv),
        }

    ms_results = {}
    for label, dset in [("Drop_Top20", top20), ("Drop_Top50", top50)]:
        ms_results[label] = {}
        print(f"  --- MS 408 ({label}) ---")
        for sc in ("Herbal_A", "Balneo", "Stars"):
            r = eval_section(sec_fol_paras[sc], ms_stem, dset)
            ms_results[label][sc] = r
            print(f"    [{sc:9s} n={r['n_same_pairs']:3d}] SameFolio={r['same_jacc']:.4f} vs DiffFolio={r['diff_jacc']:.4f} ({r['ratio']:.2f}x, p={r['p']:.4e})")

    # Matched Celsus Latin control: 33,000 words -> 110 pseudo-folios x 3 paragraphs of 100 words each
    _, lat_ws = load_latin_benchmark(max_tokens=33000)
    lat_stem = lambda w: split_latin_3ring(w)[1]
    lat_freq = Counter(lat_stem(w) for w in lat_ws)
    lat_t20 = {s for s, _ in lat_freq.most_common(20)}
    lat_t50 = {s for s, _ in lat_freq.most_common(50)}

    lat_fol_paras = {}
    for fi in range(100):
        base = fi * 300
        lat_fol_paras[f"L{fi}"] = [lat_ws[base : base + 100], lat_ws[base + 100 : base + 200], lat_ws[base + 200 : base + 300]]

    lat_res = {}
    print("  --- Celsus Latin Control (Consecutive Medical Passages) ---")
    for label, dset in [("Drop_Top20", lat_t20), ("Drop_Top50", lat_t50)]:
        r = eval_section(lat_fol_paras, lat_stem, dset)
        lat_res[label] = r
        print(f"    [Latin {label:10s} n={r['n_same_pairs']:3d}] SameFolio={r['same_jacc']:.4f} vs DiffFolio={r['diff_jacc']:.4f} ({r['ratio']:.2f}x, p={r['p']:.4e})")

    out = {
        "experiment": "Exp899_WithinFolio_CrossParagraph_RareStem_Cohesion_vs_Latin",
        "ms408": ms_results,
        "celsus_latin": lat_res,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp899_within_folio_cross_paragraph_rare_stem_cohesion_vs_latin.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp899()
