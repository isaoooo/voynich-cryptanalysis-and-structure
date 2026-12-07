#!/usr/bin/env python3
"""
Exp831 (Solid 2 — Track A): Projecting Astro (f67-f70), f57v & Rosettes (<fRos>)
onto the Orthogonal 2x2 Botanical-Compounding Plane (D1 V:a/V:e x D2 ok-/ot-)
=============================================================================
Exp829 proved that 18/19 (94.7%, p=0.0001) of MS 408's astronomical diagram
counts across f57v, Astro f67-f70, and Zodiac 12 folios match canonical 15c
European Folding Medical Almanac integers {12, 15, 24, 28, 29, 30, 52}.

Here we project these non-Zodiac astronomical & cosmological diagrams zero-shot
onto MS 408's orthogonal 2x2 (D1 x D2) Botanical-Compounding plane and measure
their zero-shot coverage by the Odd-prose 108-entry volvelle:
  - Astro f67-f70 Labels (@L) & Circular Rings (@C)
  - f57v 4-Ring Wheel (all multi-char tokens)
  - Rosettes (<fRos> / f85v2) & Cosmological (f85r/f86v)
comparing directly against Zodiac Summer/Winter, f58r/v, Pharma, and Balneo!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def run_exp831() -> dict:
    print("=== Exp831 (Solid 2 — Track A): Astro f67-f70, f57v & Rosettes on Orthogonal 2x2 Plane ===")
    r817 = json.loads((ROOT / "results/exp817_815exp_milestone_all_lengths_l3_to_l8_108entry_volvelle_blueprint.json").read_text(encoding="utf-8"))
    bp = r817["concrete_108entry_blueprint"]
    gen_vocab = {p + st + s for p in bp["ring1_18_prefixes"] for st in bp["ring2_72_stems"] for s in bp["ring3_18_suffixes"]}
    alpha_str = "".join(sorted({c for w in gen_vocab for c in w}))

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    buckets = defaultdict(list)

    for r in lines:
        if not r.tokens:
            continue
        ws = [t.word for t in r.tokens if len(t.word) >= 2]
        if r.folio == "f57v":
            buckets["f57v_Wheel"].extend(ws)
        elif r.section == "A":
            if r.locus_class == "L":
                buckets["Astro_f67_70_Labels"].extend(ws)
            else:
                buckets["Astro_f67_70_Rings"].extend(ws)
        elif r.section == "C":
            buckets["Cosmo_f67_86"].extend(ws)

    # Parse <fRos> directly from ZL3b-n.txt (non-numeric folio header)
    for ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("<fRos."):
            parts = ln.split(">", 1)
            if len(parts) == 2:
                txt = re.sub(r"<[^>]*>", "", parts[1])
                txt = re.sub(r"\{[^}]*\}", "", txt)
                for w in re.split(r"[.\s,=]+", txt):
                    w = re.sub(r"[^a-z]", "", w.lower())
                    if len(w) >= 2:
                        buckets["Rosettes_fRos"].append(w)

    # Load Exp822 reference anchors for direct 2D distance comparison
    r822 = json.loads((ROOT / "results/exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies.json").read_text(encoding="utf-8"))
    refs = {
        "Zodiac_Summer": (r822["domains"]["Label_Lz_Sum"]["d1_va_pct"], r822["domains"]["Label_Lz_Sum"]["d2_ok_pct"]),
        "Zodiac_Winter": (r822["domains"]["Label_Lz_Win"]["d1_va_pct"], r822["domains"]["Label_Lz_Win"]["d2_ok_pct"]),
        "Pharma_Prose": (r822["domains"]["Prose_Pharma"]["d1_va_pct"], r822["domains"]["Prose_Pharma"]["d2_ok_pct"]),
        "Balneo_Prose": (r822["domains"]["Prose_Balneo"]["d1_va_pct"], r822["domains"]["Prose_Balneo"]["d2_ok_pct"]),
        "Herbal_A": (r822["domains"]["Prose_Herbal_A"]["d1_va_pct"], r822["domains"]["Prose_Herbal_A"]["d2_ok_pct"]),
        "f58rv": (r822["domains"]["Prose_f58rv"]["d1_va_pct"], r822["domains"]["Prose_f58rv"]["d2_ok_pct"]),
    }

    groups = {}
    for k in ("f57v_Wheel", "Astro_f67_70_Labels", "Astro_f67_70_Rings", "Rosettes_fRos", "Cosmo_f67_86"):
        ws = buckets[k]
        va = sum(1 for w in ws if classify_d1(w) == "VA")
        ve = sum(1 for w in ws if classify_d1(w) == "VE")
        ok = sum(1 for w in ws if w.startswith("ok") and len(w) >= 3)
        ot = sum(1 for w in ws if w.startswith("ot") and len(w) >= 3)
        d1 = 100.0 * va / max(va + ve, 1)
        d2 = 100.0 * ok / max(ok + ot, 1)
        exact_n = sum(1 for w in ws if w in gen_vocab)
        l1_n = sum(1 for w in ws if w not in gen_vocab and has_lev1_in_set(w, gen_vocab, alpha_str))
        exact_pct = 100.0 * exact_n / max(len(ws), 1)
        lev1_pct = 100.0 * (exact_n + l1_n) / max(len(ws), 1)
        nearest_ref = min(refs.items(), key=lambda kv: ((d1 - kv[1][0]) ** 2 + (d2 - kv[1][1]) ** 2) ** 0.5)[0]
        quad = ("DRY" if d1 >= 65.0 else "WET") + "_" + ("OK" if d2 >= 55.0 else "OT")
        groups[k] = {
            "n_tok": len(ws),
            "va": va, "ve": ve, "d1_va_pct": round(d1, 1),
            "ok": ok, "ot": ot, "d2_ok_pct": round(d2, 1),
            "quadrant": quad,
            "nearest_reference": nearest_ref,
            "volvelle_exact_pct": round(exact_pct, 1),
            "volvelle_lev1_pct": round(lev1_pct, 1),
        }
        print(
            f"  [{k:20s}] n={len(ws):4d} | D1={d1:5.1f}% | D2(ok-)={d2:5.1f}% | {quad:7s} | "
            f"NN={nearest_ref:13s} | 108-Wheel Exact={exact_pct:4.1f}% / <=L1={lev1_pct:4.1f}%"
        )

    # Test Astro (Labels+Rings) vs Cosmo/Rosettes on D1 and D2
    a_va = groups["Astro_f67_70_Labels"]["va"] + groups["Astro_f67_70_Rings"]["va"]
    a_ve = groups["Astro_f67_70_Labels"]["ve"] + groups["Astro_f67_70_Rings"]["ve"]
    c_va = groups["Rosettes_fRos"]["va"] + groups["Cosmo_f67_86"]["va"]
    c_ve = groups["Rosettes_fRos"]["ve"] + groups["Cosmo_f67_86"]["ve"]
    or_d1, p_d1 = fisher_exact([[a_va, a_ve], [c_va, c_ve]])

    a_ok = groups["Astro_f67_70_Labels"]["ok"] + groups["Astro_f67_70_Rings"]["ok"]
    a_ot = groups["Astro_f67_70_Labels"]["ot"] + groups["Astro_f67_70_Rings"]["ot"]
    c_ok = groups["Rosettes_fRos"]["ok"] + groups["Cosmo_f67_86"]["ok"]
    c_ot = groups["Rosettes_fRos"]["ot"] + groups["Cosmo_f67_86"]["ot"]
    or_d2, p_d2 = fisher_exact([[a_ok, a_ot], [c_ok, c_ot]])
    print(f"  Astro(f67-70) vs Cosmo+Rosettes: D1 OR={or_d1:.2f} (p={p_d1:.2e}) | D2(ok-) OR={or_d2:.2f} (p={p_d2:.2e})")

    res = {
        "experiment": "Exp831_Astro_f67_f70_and_Rosettes_on_Orthogonal_2x2_Plane",
        "groups": groups,
        "astro_vs_cosmo_rosettes": {
            "d1_or": round(float(or_d1), 3), "d1_p": float(p_d1),
            "d2_or": round(float(or_d2), 3), "d2_p": float(p_d2),
        },
    }
    out_p = ROOT / "results/exp831_astro_f67_f70_and_rosettes_on_orthogonal_2x2_plane.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp831()
