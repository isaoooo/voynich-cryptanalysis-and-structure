#!/usr/bin/env python3
"""
Exp1044 (Layer-4 Pivot — Causal Dissection of Stars Within-Paragraph Left-18 Line Decay:
Line-Position Fixed Effects vs Vertical Copy / Lev<=1 Echo Ablation):
In Exp1041, inside Stars paragraphs, Right-18 (p=0.60) and Top-50 (p=0.96) stayed completely flat
across lines, whereas Left-18 decayed line-by-line (WP_L1=+0.0938 > WP_L2+=+0.0412, p=3.10e-4).

We isolate the exact cause via 4 nested regimes on the exact same 11 full Stars leaves:
  R0 (Baseline Raw):        Within-leaf demeaned Left-18 cosine (reproducing Exp1041)
  R1 (Line-Pos Residual):   Subtract structural line-position mean (L0, L1, L_mid, L_last)
                            removing fixed L0 gallows / L1 o- / L2+ qo- templates!
  R2 (No-Vertical-Echo):    For EVERY line pair (L_i, L_j), delete from L_j any token that is an
                            exact copy OR within Levenshtein distance <= 1 of any token in L_i!
  R3 (Joint R1 + R2):       BOTH vertical copy/Lev<=1 echo removed AND line-position fixed effects
                            subtracted simultaneously!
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


def lev_le_1(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                diff += 1
                if diff > 1:
                    return False
        return True
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diff = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diff += 1
            if diff > 1:
                return False
            j += 1
    return True


def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def run_exp1044() -> dict:
    print("=== Exp1044 (Layer-4 Pivot): Stars Left-18 Within-Para Line Decay — Fixed-Pos & Vertical-Echo Ablation ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}

    # Group Stars lines into paragraphs per folio
    fol_paras = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None:
                fol_paras[cur["folio"]].append(cur["lines"])
            cur = {"folio": r.folio, "lines": []}
        ps = []
        for w in ws:
            p, _, _ = strip_with_rings(w, r1_s, r3_s)
            ps.append(p_idx[p] if p in p_idx else p_idx[""])
        cur["lines"].append({"words": ws, "p_idxs": ps})
    if cur is not None:
        fol_paras[cur["folio"]].append(cur["lines"])

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in fol_paras if int(re.search(r"(\d+)", f).group(1)) >= 103})

    # Assign structural line position slot (L0, L1, L_mid, L_last) and build per-leaf line lists
    leaf_lines = []
    pos_vecs = defaultdict(list)
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr not in fol_paras or fv not in fol_paras:
            continue
        lns = []
        pid = 0
        for f in (fr, fv):
            for pr in fol_paras[f]:
                pid += 1
                m_pr = len(pr)
                for li, item in enumerate(pr):
                    if len(item["words"]) < 4:
                        continue
                    slot = "L0" if li == 0 else ("L_last" if li == m_pr - 1 else ("L1" if li == 1 else "L_mid"))
                    vp = np.zeros(18, dtype=float)
                    for pi in item["p_idxs"]:
                        vp[pi] += 1.0 / len(item["p_idxs"])
                    lns.append({"para_id": pid, "slot": slot, "words": item["words"], "p_idxs": item["p_idxs"], "vp": vp})
                    pos_vecs[slot].append(vp)
        leaf_lines.append(lns)

    # Global structural line-position mean (centered around overall mean)
    all_vp = np.vstack([x["vp"] for lns in leaf_lines for x in lns])
    grand_mu = all_vp.mean(axis=0)
    slot_shift = {sl: np.mean(vs, axis=0) - grand_mu for sl, vs in pos_vecs.items()}

    def vec_no_echo(target_words: list[str], target_pidxs: list[int], ref_words: list[str]) -> tuple[np.ndarray, int]:
        kept = [pi for w, pi in zip(target_words, target_pidxs) if not any(lev_le_1(w, rw) for rw in ref_words)]
        if len(kept) < 2:
            return np.zeros(18), len(kept)
        v = np.zeros(18, dtype=float)
        for pi in kept:
            v[pi] += 1.0 / len(kept)
        return v, len(kept)

    regimes = {
        "R0_Raw_Baseline": {"wp1": [], "wp2p": [], "xp1": []},
        "R1_LinePos_Residual": {"wp1": [], "wp2p": [], "xp1": []},
        "R2_No_Vertical_Echo": {"wp1": [], "wp2p": [], "xp1": []},
        "R3_Joint_Pos_and_NoEcho": {"wp1": [], "wp2p": [], "xp1": []},
    }
    echo_drop_stats = {"wp1_kept": 0, "wp1_tot": 0, "wp2p_kept": 0, "wp2p_tot": 0}

    for lns in leaf_lines:
        leaf_mu = np.mean([x["vp"] for x in lns], axis=0)
        leaf_mu_pos = np.mean([x["vp"] - slot_shift[x["slot"]] for x in lns], axis=0)
        m = len(lns)
        for i in range(m):
            xi = lns[i]
            ui_r0 = xi["vp"] - leaf_mu
            ui_r1 = (xi["vp"] - slot_shift[xi["slot"]]) - leaf_mu_pos
            for j in range(i + 1, m):
                xj = lns[j]
                same_p = (xi["para_id"] == xj["para_id"])
                if not same_p and j > i + 1:
                    continue
                bucket = "wp1" if (same_p and j == i + 1) else ("wp2p" if same_p else "xp1")

                uj_r0 = xj["vp"] - leaf_mu
                uj_r1 = (xj["vp"] - slot_shift[xj["slot"]]) - leaf_mu_pos
                regimes["R0_Raw_Baseline"][bucket].append(cos_sim(ui_r0, uj_r0))
                regimes["R1_LinePos_Residual"][bucket].append(cos_sim(ui_r1, uj_r1))

                # Remove exact & Lev<=1 echoes of xi from xj
                vj_ne, n_kept = vec_no_echo(xj["words"], xj["p_idxs"], xi["words"])
                if bucket in ("wp1", "wp2p"):
                    echo_drop_stats[f"{bucket}_kept"] += n_kept
                    echo_drop_stats[f"{bucket}_tot"] += len(xj["words"])
                if n_kept >= 2:
                    uj_r2 = vj_ne - leaf_mu
                    uj_r3 = (vj_ne - slot_shift[xj["slot"]]) - leaf_mu_pos
                    regimes["R2_No_Vertical_Echo"][bucket].append(cos_sim(ui_r0, uj_r2))
                    regimes["R3_Joint_Pos_and_NoEcho"][bucket].append(cos_sim(ui_r1, uj_r3))

    summary = {}
    for rname, d in regimes.items():
        _, p_wp = mannwhitneyu(d["wp1"], d["wp2p"], alternative="two-sided")
        _, p_xp = mannwhitneyu(d["wp1"], d["xp1"], alternative="two-sided")
        diff_wp = float(np.mean(d["wp1"]) - np.mean(d["wp2p"]))
        diff_xp = float(np.mean(d["wp1"]) - np.mean(d["xp1"]))
        summary[rname] = {
            "wp_lag1_mean": round(float(np.mean(d["wp1"])), 4),
            "wp_lag2plus_mean": round(float(np.mean(d["wp2p"])), 4),
            "wp1_minus_wp2p": round(diff_wp, 4),
            "p_wp1_vs_wp2p": float(f"{p_wp:.4e}"),
            "cross_para_lag1_mean": round(float(np.mean(d["xp1"])), 4),
            "wp1_minus_xp1": round(diff_xp, 4),
            "p_wp1_vs_xp1": float(f"{p_xp:.4e}"),
        }
        print(
            f"  [{rname:23s}] WP_L1={np.mean(d['wp1']):+.4f} vs WP_L2+={np.mean(d['wp2p']):+.4f} "
            f"(diff={diff_wp:+.4f}, p={p_wp:.2e}) | Cross_L1={np.mean(d['xp1']):+.4f} (WP1vXP1 p={p_xp:.2e})"
        )

    wp1_echo_pct = 100.0 * (1.0 - echo_drop_stats["wp1_kept"] / max(1, echo_drop_stats["wp1_tot"]))
    wp2_echo_pct = 100.0 * (1.0 - echo_drop_stats["wp2p_kept"] / max(1, echo_drop_stats["wp2p_tot"]))
    print(f"  Vertical Lev<=1 Echo Rate Removed: WP_L1={wp1_echo_pct:.2f}% vs WP_L2+={wp2_echo_pct:.2f}%")

    out = {
        "experiment": "Exp1044",
        "title": "Stars Within-Paragraph Left-18 Line Decay Dissection: Line-Position Fixed Effects vs Vertical Lev<=1 Echo",
        "vertical_echo_removed_pct": {
            "wp_lag1_pct": round(wp1_echo_pct, 2),
            "wp_lag2plus_pct": round(wp2_echo_pct, 2),
        },
        "ablation_regimes": summary,
    }
    out_path = ROOT / "results/exp1044_stars_left18_within_para_line_decay_pos_and_echo_ablation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1044()
