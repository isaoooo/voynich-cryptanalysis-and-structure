#!/usr/bin/env python3
"""
Exp1050 (Layer-4 Pivot — 3x3 Horizontal Zone Transition Matrix under R0 vs R1 vs R2 vs R3:
Testing Vertical-Echo Ablation Bias vs True Spatial Diagonal Shift Across Stars, Balneo & Herbal-B):
In Exp1047, under R3 (line-position fixed effects + vertical Lev<=1 echo removed), the Left-18
within-paragraph 1-line inertia appeared ONLY on the diagonal Left(i) -> Right(i+1) (p=9.71e-4)
while Vertical Left->Left (p=0.473), Right->Right (p=0.222), and Wrap Right->Left (p=0.453) were NULL.

Here we directly test whether that diagonal signal is:
  (A) An ABLATION ARTIFACT caused by vertical Lev<=1 echo removal selectively deleting more tokens
      in vertically aligned cells (L->L, M->M, R->R) than in diagonal cells (L->R), OR
  (B) A genuine spatial Left->Right prefix shift already present in R0 (raw) and R1 (pos-only)!
We compute the full 3x3 horizontal zone matrix (Left, Mid, Right of line i -> Left, Mid, Right
of line i+1) for WP_L1 - WP_L2+ AND exact token deletion rates under R0, R1, R2, and R3 in
Stars, plus R0 & R3 cross-section checks in Balneo and Herbal-B.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1044_stars_left18_within_para_line_decay_pos_and_echo_ablation import lev_le_1, cos_sim


def split_3zones(ws: list[str], pis: list[int]) -> list[tuple[list[str], list[int]]]:
    n = len(ws)
    a = n // 3
    b = (2 * n) // 3
    return [(ws[:a], pis[:a]), (ws[a:b], pis[a:b]), (ws[b:], pis[b:])]


def eval_section_3x3(unit_lines: list[tuple[str, list[dict]]], D: int, regimes: list[tuple[str, bool, bool]]) -> dict:
    # Compute global slot deltas for each of the 3 zones (L, M, R)
    slot_z = [defaultdict(list) for _ in range(3)]
    for _, lns in unit_lines:
        for x in lns:
            zs = split_3zones(x["words"], x["p_idxs"])
            for zi, (zws, zps) in enumerate(zs):
                v = np.zeros(D)
                for pi in zps:
                    v[pi] += 1.0 / len(zps)
                slot_z[zi][x["slot"]].append(v)
    delta_z = []
    for zi in range(3):
        all_v = [v for vs in slot_z[zi].values() for v in vs]
        g_mu = np.mean(all_v, axis=0)
        delta_z.append({s: np.mean(vs, axis=0) - g_mu for s, vs in slot_z[zi].items()})

    znames = ["L", "M", "R"]
    out_reg = {}
    for rname, use_pos, use_echo in regimes:
        cells = {(a, b): {"l1": [], "l2": [], "del_l1": 0, "tot_l1": 0, "del_l2": 0, "tot_l2": 0} for a in range(3) for b in range(3)}
        for _, lns in unit_lines:
            if len(lns) < 4:
                continue
            # Per-unit mean per zone
            mu_z = []
            for zi in range(3):
                vs = []
                for x in lns:
                    _, zps = split_3zones(x["words"], x["p_idxs"])[zi]
                    v = np.zeros(D)
                    for pi in zps:
                        v[pi] += 1.0 / len(zps)
                    vs.append(v)
                mu_z.append(np.mean(vs, axis=0))

            for i in range(len(lns)):
                zsi = split_3zones(lns[i]["words"], lns[i]["p_idxs"])
                vsi = []
                for zi, (_, zps) in enumerate(zsi):
                    v = np.zeros(D)
                    for pi in zps:
                        v[pi] += 1.0 / len(zps)
                    vsi.append(v - mu_z[zi] - (delta_z[zi][lns[i]["slot"]] if use_pos else 0.0))
                for j in range(i + 1, len(lns)):
                    if lns[j]["pid"] != lns[i]["pid"]:
                        break
                    is_l1 = (lns[j]["li"] - lns[i]["li"] == 1)
                    zsj = split_3zones(lns[j]["words"], lns[j]["p_idxs"])
                    for a in range(3):
                        src_w = zsi[a][0]
                        for b in range(3):
                            tgt_w, tgt_p = zsj[b]
                            if use_echo:
                                kept = [pi for w, pi in zip(tgt_w, tgt_p) if not any(lev_le_1(w, sw) for sw in src_w)]
                                n_del = len(tgt_p) - len(kept)
                                if is_l1:
                                    cells[(a, b)]["del_l1"] += n_del
                                    cells[(a, b)]["tot_l1"] += len(tgt_p)
                                else:
                                    cells[(a, b)]["del_l2"] += n_del
                                    cells[(a, b)]["tot_l2"] += len(tgt_p)
                                if len(kept) < 1:
                                    continue
                                vt = np.zeros(D)
                                for pi in kept:
                                    vt[pi] += 1.0 / len(kept)
                            else:
                                vt = np.zeros(D)
                                for pi in tgt_p:
                                    vt[pi] += 1.0 / len(tgt_p)
                            vt = vt - mu_z[b] - (delta_z[b][lns[j]["slot"]] if use_pos else 0.0)
                            c = cos_sim(vsi[a], vt)
                            cells[(a, b)]["l1" if is_l1 else "l2"].append(c)

        mat = {}
        for a in range(3):
            for b in range(3):
                key = f"{znames[a]}->{znames[b]}"
                d = cells[(a, b)]
                _, p_mw = mannwhitneyu(d["l1"], d["l2"], alternative="two-sided") if (len(d["l1"]) >= 5 and len(d["l2"]) >= 5) else (0, 1.0)
                mat[key] = {
                    "n_l1": len(d["l1"]),
                    "l1_mean": round(float(np.mean(d["l1"])), 4) if d["l1"] else 0.0,
                    "l2_mean": round(float(np.mean(d["l2"])), 4) if d["l2"] else 0.0,
                    "diff": round(float(np.mean(d["l1"]) - np.mean(d["l2"])), 4) if (d["l1"] and d["l2"]) else 0.0,
                    "p_mw": float(f"{p_mw:.4e}"),
                    "echo_del_l1_pct": round(100.0 * d["del_l1"] / max(1, d["tot_l1"]), 2) if use_echo else 0.0,
                    "echo_del_l2_pct": round(100.0 * d["del_l2"] / max(1, d["tot_l2"]), 2) if use_echo else 0.0,
                }
        out_reg[rname] = mat
    return out_reg


def run_exp1050() -> dict:
    print("=== Exp1050 (Layer-4 Pivot): 3x3 Horizontal Zone R0 vs R3 Ablation-Bias & Cross-Section Check ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    D = len(pref_list)

    sec_fol_paras = defaultdict(lambda: defaultdict(list))
    cur = None
    for r in lines:
        if r.locus_class != "P":
            continue
        if r.section == "S":
            sec = "Stars"
        elif r.section == "B":
            sec = "Balneo"
        elif r.section == "H" and r.language == "B":
            sec = "Herbal_B"
        else:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None:
                sec_fol_paras[cur["sec"]][cur["folio"]].append(cur["lines"])
            cur = {"folio": r.folio, "sec": sec, "lines": []}
        ps = [p_idx[p] if p in p_idx else p_idx[""] for w in ws for p, _, _ in [strip_with_rings(w, r1_s, r3_s)]]
        cur["lines"].append({"words": ws, "p_idxs": ps})
    if cur is not None:
        sec_fol_paras[cur["sec"]][cur["folio"]].append(cur["lines"])

    def build_units(sec: str, concat_rv: bool) -> list[tuple[str, list[dict]]]:
        units = []
        if concat_rv:
            lnums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in sec_fol_paras[sec] if int(re.search(r"(\d+)", f).group(1)) >= 103})
            for ln in lnums:
                fr, fv = f"f{ln}r", f"f{ln}v"
                if fr not in sec_fol_paras[sec] or fv not in sec_fol_paras[sec]:
                    continue
                lns, pid = [], 0
                for f in (fr, fv):
                    for pr in sec_fol_paras[sec][f]:
                        pid += 1
                        m_pr = len(pr)
                        for li, item in enumerate(pr):
                            if len(item["words"]) < 6:
                                continue
                            slot = "L0" if li == 0 else ("L_last" if li == m_pr - 1 else ("L1" if li == 1 else "L_mid"))
                            lns.append({"pid": pid, "li": li, "slot": slot, "words": item["words"], "p_idxs": item["p_idxs"]})
                units.append((f"leaf{ln}", lns))
        else:
            for fol, paras in sorted(sec_fol_paras[sec].items()):
                lns, pid = [], 0
                for pr in paras:
                    pid += 1
                    m_pr = len(pr)
                    for li, item in enumerate(pr):
                        if len(item["words"]) < 6:
                            continue
                        slot = "L0" if li == 0 else ("L_last" if li == m_pr - 1 else ("L1" if li == 1 else "L_mid"))
                        lns.append({"pid": pid, "li": li, "slot": slot, "words": item["words"], "p_idxs": item["p_idxs"]})
                if len(lns) >= 4:
                    units.append((fol, lns))
        return units

    stars_res = eval_section_3x3(
        build_units("Stars", True),
        D,
        [("R0_Raw", False, False), ("R1_PosOnly", True, False), ("R2_NoEchoOnly", False, True), ("R3_Joint_Pos_NoEcho", True, True)],
    )
    bal_res = eval_section_3x3(build_units("Balneo", False), D, [("R0_Raw", False, False), ("R3_Joint_Pos_NoEcho", True, True)])
    hb_res = eval_section_3x3(build_units("Herbal_B", False), D, [("R0_Raw", False, False), ("R3_Joint_Pos_NoEcho", True, True)])

    for rname in ("R0_Raw", "R1_PosOnly", "R2_NoEchoOnly", "R3_Joint_Pos_NoEcho"):
        m = stars_res[rname]
        print(f"  [Stars {rname}]")
        for a in ("L", "M", "R"):
            row_s = " | ".join(
                f"{a}->{b}: {m[f'{a}->{b}']['diff']:+.4f} (p={m[f'{a}->{b}']['p_mw']:.1e}, del={m[f'{a}->{b}']['echo_del_l1_pct']:.1f}%)"
                for b in ("L", "M", "R")
            )
            print(f"    {row_s}")

    for sname, sres in [("Balneo", bal_res), ("Herbal_B", hb_res)]:
        for rname in ("R0_Raw", "R3_Joint_Pos_NoEcho"):
            m = sres[rname]
            print(
                f"  [{sname:8s} {rname:19s}] L->L={m['L->L']['diff']:+.4f} (p={m['L->L']['p_mw']:.1e}) | "
                f"L->R={m['L->R']['diff']:+.4f} (p={m['L->R']['p_mw']:.1e}) | "
                f"R->L={m['R->L']['diff']:+.4f} (p={m['R->L']['p_mw']:.1e}) | "
                f"R->R={m['R->R']['diff']:+.4f} (p={m['R->R']['p_mw']:.1e})"
            )

    out = {
        "experiment": "Exp1050",
        "title": "3x3 Horizontal Zone R0 vs R3 Ablation-Bias Diagnostic & Cross-Section Check (Stars, Balneo, Herbal-B)",
        "Stars": stars_res,
        "Balneo": bal_res,
        "Herbal_B": hb_res,
    }
    out_path = ROOT / "results/exp1050_stars_3x3_horizontal_zone_r0_vs_r3_ablation_bias_and_cross_section.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1050()
