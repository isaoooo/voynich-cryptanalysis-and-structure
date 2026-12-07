#!/usr/bin/env python3
"""
Exp864 (Solid 2 — Track A): Do Circular Diagram Rings (@Cc/@Cr on Astro,
Zodiac, and f57v) Obey the Exact Same 108-Slot Volvelle & 18x18 R3->R1 Seam
Rule as Linear Prose?
=============================================================================
Exp858 & Exp860 established the universal 18x18 R3(t)->R1(t+1) seam domino
rule on linear prose. Here we train the 108-slot wheel and 18x18 seam PMI
strictly on LINEAR PROSE (Class P ONLY — ZERO circular ring tokens!) and
test ZERO-SHOT on ALL Circular Rings (Class C) across:
  1. Astro f67/f70 Rings
  2. Lunar/Solar f68-f69 Rings
  3. Zodiac f70v-f73v Rings
  4. Cosmo f57v Rings
measuring both zero-shot <=Lev1/+2-Part reach AND within-ring R3(t)->R1(t+1)
seam PMI compliance (vs 500x within-ring shuffle), plus circular wrap-around
closure (last -> first token of each ring)!
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp813_universal_otv_okv_paradigm_12month_solar_and_6label_test import ZODIAC_DECL
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def run_exp864() -> dict:
    print("=== Exp864 (Solid 2 — Track A): Circular Rings Zero-Shot 108-Volvelle & R3->R1 Seam Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    # Train 108-slot wheel & 18x18 R3->R1 seam PMI strictly on LINEAR PROSE (Class P ONLY!)
    prose_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens]
    r1_l, r2_l, r3_l, gv = extract_volvelle_108(prose_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_l if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_l if s], key=len, reverse=True)
    left_p = {p + st for p in r1_l for st in r2_l if len(p + st) >= 2}
    right_p = {st + s for st in r2_l for s in r3_l if len(st + s) >= 2}
    alpha_str = "".join(sorted({c for w in prose_ws for c in w}))

    tr_pair, tr_r3, tr_r1, tr_n = Counter(), Counter(), Counter(), 0
    for r in lines:
        if r.locus_class != "P" or len(r.tokens) < 2:
            continue
        ts = [strip_with_rings(t.word, r1_s, r3_s) for t in r.tokens]
        for j in range(len(ts) - 1):
            tr_pair[(ts[j][2], ts[j + 1][0])] += 1
            tr_r3[ts[j][2]] += 1
            tr_r1[ts[j + 1][0]] += 1
            tr_n += 1

    def seam_pmi(s_cur: str, p_nxt: str) -> float:
        exp = (tr_r3[s_cur] * tr_r1[p_nxt]) / max(tr_n, 1)
        return math.log2((tr_pair[(s_cur, p_nxt)] + 0.5) / (exp + 0.5))

    def is_2part(w: str) -> bool:
        for i in range(2, len(w) - 1):
            a, b = w[:i], w[i:]
            if (a in gv and b in gv) or (a in left_p and b in right_p):
                return True
        return False

    # Collect Circular Rings (Class C) grouped by section
    ring_groups = defaultdict(list)
    for r in lines:
        if r.locus_class != "C" or len(r.tokens) < 2:
            continue
        fol = r.folio
        ws = [t.word for t in r.tokens]
        if fol == "f57v":
            ring_groups["04_Cosmo_f57v_Rings"].append(ws)
        elif fol.startswith("f67") or fol in ("f70r1", "f70r2"):
            ring_groups["01_Astro_f67_70_Rings"].append(ws)
        elif fol.startswith("f68") or fol.startswith("f69"):
            ring_groups["02_Lunar_f68_69_Rings"].append(ws)
        elif fol in ZODIAC_DECL:
            ring_groups["03_Zodiac_Rings"].append(ws)

    rng = np.random.default_rng(864)
    all_rings = [ws for g in ring_groups.values() for ws in g]
    ring_groups["00_ALL_Circular_Rings"] = all_rings

    group_res = {}
    for gname in sorted(ring_groups.keys()):
        rlist = ring_groups[gname]
        ws = [w for ln in rlist for w in ln]
        n = max(len(ws), 1)
        ex_n = sum(1 for w in ws if w in gv)
        l1_n = sum(1 for w in ws if w not in gv and has_lev1_in_set(w, gv, alpha_str))
        c2_n = sum(1 for w in ws if w not in gv and not has_lev1_in_set(w, gv, alpha_str) and is_2part(w))

        ts_list = [[strip_with_rings(w, r1_s, r3_s) for w in ln] for ln in rlist]
        obs_inl = [seam_pmi(lt[j][2], lt[j + 1][0]) for lt in ts_list for j in range(len(lt) - 1)]
        obs_cls = [seam_pmi(lt[-1][2], lt[0][0]) for lt in ts_list if len(lt) >= 4]
        obs_m = float(np.mean(obs_inl)) if obs_inl else 0.0
        cls_m = float(np.mean(obs_cls)) if obs_cls else 0.0

        null_ms, null_cls = [], []
        for _ in range(500):
            sc, cc = [], []
            for lt in ts_list:
                perm = [lt[i] for i in rng.permutation(len(lt))]
                for j in range(len(perm) - 1):
                    sc.append(seam_pmi(perm[j][2], perm[j + 1][0]))
                if len(perm) >= 4:
                    cc.append(seam_pmi(perm[-1][2], perm[0][0]))
            null_ms.append(float(np.mean(sc)) if sc else 0.0)
            null_cls.append(float(np.mean(cc)) if cc else 0.0)

        z_inl = (obs_m - float(np.mean(null_ms))) / (float(np.std(null_ms)) + 1e-9)
        p_inl = (sum(1 for v in null_ms if v >= obs_m) + 1) / 501.0
        z_cls = (cls_m - float(np.mean(null_cls))) / (float(np.std(null_cls)) + 1e-9)
        p_cls = (sum(1 for v in null_cls if v >= cls_m) + 1) / 501.0

        group_res[gname] = {
            "n_rings": len(rlist),
            "n_tok": len(ws),
            "exact_pct": round(100.0 * ex_n / n, 1),
            "lev1_pct": round(100.0 * (ex_n + l1_n) / n, 1),
            "with_2part_pct": round(100.0 * (ex_n + l1_n + c2_n) / n, 1),
            "within_ring_seam_pmi": round(obs_m, 4),
            "within_ring_seam_z": round(float(z_inl), 2),
            "within_ring_seam_p": round(float(p_inl), 4),
            "closure_last_to_first_pmi": round(cls_m, 4),
            "closure_z": round(float(z_cls), 2),
            "closure_p": round(float(p_cls), 4),
        }
        print(
            f"  [{gname:22s}] rings={len(rlist):2d} n={len(ws):4d} | <=L1={group_res[gname]['lev1_pct']:5.1f}% +2P={group_res[gname]['with_2part_pct']:5.1f}% | "
            f"Within-Ring Seam z={z_inl:+5.2f} (p={p_inl:.4f}) | Closure z={z_cls:+5.2f} (p={p_cls:.4f})"
        )

    res = {
        "experiment": "Exp864_Circular_Rings_vs_Linear_Prose_R3_to_R1_Seam_Audit",
        "groups": group_res,
    }
    out_p = ROOT / "results/exp864_circular_rings_vs_linear_prose_r3_to_r1_seam_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp864()
