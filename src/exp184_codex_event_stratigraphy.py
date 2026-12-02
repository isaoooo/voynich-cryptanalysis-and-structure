#!/usr/bin/env python3
"""
Exp184: Codex Event Stratigraphy — Facing-Page Mirror-Offset Transfer & Ink-vs-Paint
Physical Overlap Order.

Consumes `data/ms408_stratigraphy_descriptors_v780.json` and runs:
  - 184A: Facing-Page Mirror-Offset Transfer Test:
          Tests whether physically touching facing openings (`f_k v <-> flipped f_{k+1} r`)
          have significantly higher mirror-offset residual correlation than non-facing
          `(verso, recto)` pairs inside the SAME quire (using strict within-quire recto
          label permutation — zero pair-independence assumption!).
  - 184B: Ink-vs-Paint Physical Overlap Order:
          Tests whether dark pen-ink strokes intersecting colored pigment exhibit positive
          chromatic bleed (`overlap_ink_chroma > clean_ink_chroma`, indicating paint applied
          over ink) and compares bleed intensity across Herbal A, Herbal B, Balneological,
          and Pharmaceutical sections.
"""
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "data" / "ms408_stratigraphy_descriptors_v780.json"
OUT_JSON = ROOT / "results" / "exp184_codex_event_stratigraphy.json"


def run_exp184() -> dict:
    raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    vr_pairs = raw["within_quire_vr_mirror_pairs"]
    overlap = raw["illustrated_ink_paint_overlap"]

    # --- 184A: Within-Quire Block Permutation for Facing-Page Mirror Offset ---
    by_q = defaultdict(dict)
    for row in vr_pairs:
        by_q[row["quire"]][(row["verso_num"], row["recto_num"])] = row["mirror_offset_corr"]

    facing_vals = [r["mirror_offset_corr"] for r in vr_pairs if r["is_facing_opening"]]
    non_facing_vals = [r["mirror_offset_corr"] for r in vr_pairs if not r["is_facing_opening"]]
    obs_f = float(np.mean(facing_vals))
    obs_nf = float(np.mean(non_facing_vals))
    obs_diff = obs_f - obs_nf

    # Exact within-quire recto-label permutation (zero pair-independence assumption)
    rng = np.random.default_rng(42)
    q_structs = []
    for q, mp in sorted(by_q.items()):
        vs = sorted(set(k[0] for k in mp))
        rs = sorted(set(k[1] for k in mp))
        if len(vs) >= 3 and len(rs) >= 3:
            q_structs.append((q, vs, rs, mp))

    null_diffs = []
    for _ in range(3000):
        f_sim, nf_sim = [], []
        for q, vs, rs, mp in q_structs:
            perm_r = rng.permutation(rs)
            rmap = {old_r: int(new_r) for old_r, new_r in zip(rs, perm_r)}
            for nv in vs:
                for nr in rs:
                    if (nv, nr) not in mp:
                        continue
                    val = mp[(nv, nr)]
                    if rmap[nr] == nv + 1:
                        f_sim.append(val)
                    else:
                        nf_sim.append(val)
        if f_sim and nf_sim:
            null_diffs.append(float(np.mean(f_sim) - np.mean(nf_sim)))
    null_arr = np.array(null_diffs)
    p_mirror = float((np.sum(null_arr >= obs_diff) + 1) / (len(null_arr) + 1))
    z_mirror = (obs_diff - float(null_arr.mean())) / max(float(null_arr.std()), 1e-9)

    # Top strongest facing openings & lowest (potential rebinding/missing-leaf) openings
    facing_rows = sorted([r for r in vr_pairs if r["is_facing_opening"]], key=lambda x: -x["mirror_offset_corr"])

    # --- 184B: Ink-vs-Paint Overlap Stratigraphy ---
    all_excess = np.array([v["chroma_excess_ov_minus_clean"] for v in overlap.values()], dtype=np.float64)
    all_bleed = np.array([v["paint_over_ink_bleed_ratio"] for v in overlap.values()], dtype=np.float64)
    n_pos_excess = int(np.sum(all_excess > 0))
    # Exact sign-flip permutation test for mean(chroma_excess) > 0
    obs_ex = float(all_excess.mean())
    ge_ex = 0
    for _ in range(5000):
        signs = rng.choice([-1.0, 1.0], size=len(all_excess))
        if float(np.mean(all_excess * signs)) >= obs_ex:
            ge_ex += 1
    p_paint_over_ink = round((ge_ex + 1) / 5001, 5)

    by_sec = defaultdict(list)
    for fol, v in overlap.items():
        key = f"{v['section']}_{v['currier_lang']}" if v["section"] == "H" else v["section"]
        by_sec[key].append(v)

    sec_summary = {}
    for sk, lst in sorted(by_sec.items()):
        exs = [x["chroma_excess_ov_minus_clean"] for x in lst]
        bls = [x["paint_over_ink_bleed_ratio"] for x in lst]
        sec_summary[sk] = {
            "n_folios": len(lst),
            "mean_chroma_excess": round(float(np.mean(exs)), 3),
            "pct_folios_positive_excess": round(100.0 * sum(1 for e in exs if e > 0) / len(exs), 1),
            "mean_bleed_ratio": round(float(np.mean(bls)), 4),
        }

    out = {
        "experiment": "Exp184_Codex_Event_Stratigraphy_MirrorOffset_and_InkPaintOrder",
        "184A_facing_page_mirror_offset_transfer": {
            "n_facing_openings": len(facing_vals),
            "n_within_quire_nonfacing_pairs": len(non_facing_vals),
            "mean_facing_mirror_corr": round(obs_f, 5),
            "mean_nonfacing_mirror_corr": round(obs_nf, 5),
            "delta": round(obs_diff, 5),
            "within_quire_block_z": round(z_mirror, 3),
            "within_quire_block_perm_p": round(p_mirror, 5),
            "top5_strongest_openings": facing_rows[:5],
            "bottom5_weakest_openings": facing_rows[-5:],
        },
        "184B_ink_vs_paint_overlap_stratigraphy": {
            "n_illustrated_folios": len(overlap),
            "mean_chroma_excess_ov_minus_clean": round(obs_ex, 3),
            "pct_folios_paint_over_ink_positive": round(100.0 * n_pos_excess / max(len(all_excess), 1), 2),
            "mean_bleed_ratio": round(float(all_bleed.mean()), 4),
            "sign_flip_perm_p": p_paint_over_ink,
            "by_section": sec_summary,
        },
        "headline_metrics": {
            "n_facing_openings": len(facing_vals),
            "mirror_offset_delta": round(obs_diff, 5),
            "mirror_offset_block_z": round(z_mirror, 3),
            "mirror_offset_block_p": round(p_mirror, 5),
            "n_overlap_folios": len(overlap),
            "paint_over_ink_mean_chroma_excess": round(obs_ex, 3),
            "paint_over_ink_pct_positive": round(100.0 * n_pos_excess / max(len(all_excess), 1), 2),
            "paint_over_ink_perm_p": p_paint_over_ink,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Exp184 saved ->", OUT_JSON.name)
    print(json.dumps(out["headline_metrics"], indent=2))
    print("By section:", json.dumps(sec_summary, indent=2))
    return out


if __name__ == "__main__":
    run_exp184()
