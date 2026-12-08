#!/usr/bin/env python3
"""
Exp1047 (Layer-4 Pivot — Anatomy of Surviving Stars Left-18 R3 1-Line Inertia:
Per-Prefix Decomposition, Left/Right Half-Line & Wrap-Around Flow, and Cross-Para Reset Test):
In Exp1044, even after removing BOTH structural line-position fixed effects (L0/L1/L_mid/L_last)
AND 100% of vertical exact/Lev<=1 token copies (R3), a genuine 1-line Left-18 prefix inertia
survived inside Stars paragraphs (WP_L1 - WP_L2+ = +0.0359, p=0.0211), while the Cross_L1 cliff
collapsed (WP_L1 vs Cross_L1 p=0.3956 NULL).

Here we dissect that surviving R3 signal in 3 ways:
  Part A (Cross-Paragraph Reset Test): Under R0, R1, R2, and R3, directly test whether Cross_L1
         (last line of para p -> first line of para p+1) is significantly HIGHER than BG_DiffPara
         (same-leaf lines from non-adjacent paragraphs). Does Left-18 inertia reset at paragraph
         breaks or persist across them?
  Part B (Per-Prefix Breakdown & Leave-One-Out): Under R3, compute per-prefix lag-1 vs lag-2+
         residual covariance (with MW p & BH-FDR q) and Leave-One-Prefix-Out ablation to check
         whether 1-2 prefixes (e.g. qo-, ch-, sh-) drive the signal or all Left-18 share it.
  Part C (Horizontal Half-Line & Line-Wrap Test): Split each line into Left-half and Right-half
         under R3 and compare:
           - Vertical Left->Left (L(i)->L(i+1))
           - Vertical Right->Right (R(i)->R(i+1))
           - Sequential Line-Wrap Right->Left (R(i)->L(i+1))
           - Anti-diagonal Control Left->Right (L(i)->R(i+1))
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


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.zeros(m)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return [float(f"{x:.4e}") for x in q]


def run_exp1047() -> dict:
    print("=== Exp1047 (Layer-4 Pivot): Stars Left-18 R3 Anatomy — Cross-Para Reset, Per-Prefix & Half-Line Wrap ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    D = len(pref_list)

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
                    v = np.zeros(D)
                    for pi in item["p_idxs"]:
                        v[pi] += 1.0 / len(item["p_idxs"])
                    pos_vecs[slot].append(v)
                    lns.append({
                        "pid": pid,
                        "li": li,
                        "slot": slot,
                        "words": item["words"],
                        "p_idxs": item["p_idxs"],
                        "vec": v,
                    })
        leaf_lines.append((ln, lns))

    global_mean = np.mean([v for vs in pos_vecs.values() for v in vs], axis=0)
    slot_delta = {s: np.mean(vs, axis=0) - global_mean for s, vs in pos_vecs.items()}

    def vec_no_echo(src_words: list[str], tgt_words: list[str], tgt_pidxs: list[int]) -> np.ndarray | None:
        kept = [pi for w, pi in zip(tgt_words, tgt_pidxs) if not any(lev_le_1(w, sw) for sw in src_words)]
        if len(kept) < 2:
            return None
        v = np.zeros(D)
        for pi in kept:
            v[pi] += 1.0 / len(kept)
        return v

    # Part A: Cross_L1 vs BG_DiffPara across R0, R1, R2, R3
    part_a = {}
    for reg_name, use_pos, use_echo in [
        ("R0_Raw", False, False),
        ("R1_PosOnly", True, False),
        ("R2_NoEchoOnly", False, True),
        ("R3_Joint_Pos_NoEcho", True, True),
    ]:
        xp1_s, bg_s, wp1_s, wp2p_s = [], [], [], []
        for _, lns in leaf_lines:
            raw_M = np.array([x["vec"] for x in lns])
            leaf_mu = raw_M.mean(axis=0)
            for i in range(len(lns)):
                vi = lns[i]["vec"] - leaf_mu - (slot_delta[lns[i]["slot"]] if use_pos else 0.0)
                # WP pairs & XP1
                for j in range(i + 1, len(lns)):
                    pid_diff = lns[j]["pid"] - lns[i]["pid"]
                    if pid_diff == 0:
                        vj_raw = vec_no_echo(lns[i]["words"], lns[j]["words"], lns[j]["p_idxs"]) if use_echo else lns[j]["vec"]
                        if vj_raw is None:
                            continue
                        vj = vj_raw - leaf_mu - (slot_delta[lns[j]["slot"]] if use_pos else 0.0)
                        c = cos_sim(vi, vj)
                        if j == i + 1:
                            wp1_s.append(c)
                        else:
                            wp2p_s.append(c)
                    elif j == i + 1 and pid_diff == 1:
                        vj_raw = vec_no_echo(lns[i]["words"], lns[j]["words"], lns[j]["p_idxs"]) if use_echo else lns[j]["vec"]
                        if vj_raw is None:
                            continue
                        vj = vj_raw - leaf_mu - (slot_delta[lns[j]["slot"]] if use_pos else 0.0)
                        xp1_s.append(cos_sim(vi, vj))
                    elif pid_diff >= 2 and (j - i) % 5 == 0:
                        # Subsampled non-adjacent diff-para background on same leaf (deterministic stride)
                        vj_raw = vec_no_echo(lns[i]["words"], lns[j]["words"], lns[j]["p_idxs"]) if use_echo else lns[j]["vec"]
                        if vj_raw is None:
                            continue
                        vj = vj_raw - leaf_mu - (slot_delta[lns[j]["slot"]] if use_pos else 0.0)
                        bg_s.append(cos_sim(vi, vj))
        _, p_xp_vs_bg = mannwhitneyu(xp1_s, bg_s, alternative="two-sided")
        _, p_wp1_vs_wp2p = mannwhitneyu(wp1_s, wp2p_s, alternative="two-sided")
        part_a[reg_name] = {
            "n_wp1": len(wp1_s),
            "n_xp1": len(xp1_s),
            "n_bg": len(bg_s),
            "wp1_mean": round(float(np.mean(wp1_s)), 4),
            "wp2p_mean": round(float(np.mean(wp2p_s)), 4),
            "p_wp1_vs_wp2p": float(f"{p_wp1_vs_wp2p:.4e}"),
            "xp1_mean": round(float(np.mean(xp1_s)), 4),
            "bg_mean": round(float(np.mean(bg_s)), 4),
            "xp1_minus_bg": round(float(np.mean(xp1_s) - np.mean(bg_s)), 4),
            "p_xp1_vs_bg": float(f"{p_xp_vs_bg:.4e}"),
        }
        print(
            f"  [Part A] {reg_name:20s}: XP1={part_a[reg_name]['xp1_mean']:+.4f} vs BG={part_a[reg_name]['bg_mean']:+.4f} "
            f"(diff={part_a[reg_name]['xp1_minus_bg']:+.4f}, p={p_xp_vs_bg:.3e}) | WP1-WP2+ p={p_wp1_vs_wp2p:.3e}"
        )

    # Part B: Per-prefix decomposition & Leave-One-Prefix-Out under R3
    pref_wp1 = [[] for _ in range(D)]
    pref_wp2p = [[] for _ in range(D)]
    r3_pairs_wp1 = []
    r3_pairs_wp2p = []
    for _, lns in leaf_lines:
        raw_M = np.array([x["vec"] for x in lns])
        leaf_mu = raw_M.mean(axis=0)
        for i in range(len(lns)):
            vi = lns[i]["vec"] - leaf_mu - slot_delta[lns[i]["slot"]]
            for j in range(i + 1, len(lns)):
                if lns[j]["pid"] != lns[i]["pid"]:
                    break
                vj_raw = vec_no_echo(lns[i]["words"], lns[j]["words"], lns[j]["p_idxs"])
                if vj_raw is None:
                    continue
                vj = vj_raw - leaf_mu - slot_delta[lns[j]["slot"]]
                prod = vi * vj
                if j == i + 1:
                    r3_pairs_wp1.append((vi, vj))
                    for d in range(D):
                        pref_wp1[d].append(float(prod[d]))
                else:
                    r3_pairs_wp2p.append((vi, vj))
                    for d in range(D):
                        pref_wp2p[d].append(float(prod[d]))

    pvals_b = []
    per_pref = []
    for d in range(D):
        m1, m2 = float(np.mean(pref_wp1[d])), float(np.mean(pref_wp2p[d]))
        _, p_mw = mannwhitneyu(pref_wp1[d], pref_wp2p[d], alternative="two-sided")
        # Leave-One-Prefix-Out cosine delta
        mask = np.ones(D, dtype=bool)
        mask[d] = False
        l1_loo = [cos_sim(u[mask], v[mask]) for u, v in r3_pairs_wp1]
        l2_loo = [cos_sim(u[mask], v[mask]) for u, v in r3_pairs_wp2p]
        _, p_loo = mannwhitneyu(l1_loo, l2_loo, alternative="two-sided")
        pvals_b.append(float(p_mw))
        per_pref.append({
            "prefix": pref_list[d] if pref_list[d] else "<EMPTY>",
            "wp1_cov": round(m1, 5),
            "wp2p_cov": round(m2, 5),
            "diff": round(m1 - m2, 5),
            "p_mw": float(f"{p_mw:.4e}"),
            "loo_diff": round(float(np.mean(l1_loo) - np.mean(l2_loo)), 4),
            "loo_p": float(f"{p_loo:.4e}"),
        })
    qvals_b = bh_fdr(pvals_b)
    for row, qv in zip(per_pref, qvals_b):
        row["q_bh"] = qv
    per_pref_sorted = sorted(per_pref, key=lambda x: x["diff"], reverse=True)
    print("  [Part B] Top-6 R3 Per-Prefix Drivers (WP_L1 - WP_L2+):")
    for row in per_pref_sorted[:6]:
        print(
            f"    {row['prefix']:8s}: diff={row['diff']:+.5f} (p={row['p_mw']:.2e}, q={row['q_bh']:.2e}) | "
            f"LOO_diff={row['loo_diff']:+.4f} (LOO_p={row['loo_p']:.3e})"
        )

    # Part C: Horizontal Half-Line & Line-Wrap Test under R3 (lines with len >= 6)
    def half_vec(ws: list[str], pis: list[int], ref_ws: list[str] | None) -> np.ndarray | None:
        if ref_ws is not None:
            kept = [pi for w, pi in zip(ws, pis) if not any(lev_le_1(w, sw) for sw in ref_ws)]
        else:
            kept = list(pis)
        if len(kept) < 2:
            return None
        v = np.zeros(D)
        for pi in kept:
            v[pi] += 1.0 / len(kept)
        return v

    # Compute slot means for left-half and right-half separately
    slot_L, slot_R = defaultdict(list), defaultdict(list)
    for _, lns in leaf_lines:
        for x in lns:
            if len(x["words"]) < 6:
                continue
            mid = len(x["words"]) // 2
            vl = half_vec(x["words"][:mid], x["p_idxs"][:mid], None)
            vr = half_vec(x["words"][mid:], x["p_idxs"][mid:], None)
            if vl is not None and vr is not None:
                slot_L[x["slot"]].append(vl)
                slot_R[x["slot"]].append(vr)
    gL = np.mean([v for vs in slot_L.values() for v in vs], axis=0)
    gR = np.mean([v for vs in slot_R.values() for v in vs], axis=0)
    dL = {s: np.mean(vs, axis=0) - gL for s, vs in slot_L.items()}
    dR = {s: np.mean(vs, axis=0) - gR for s, vs in slot_R.items()}

    channels = {
        "Vert_Left_to_Left": {"l1": [], "l2": []},
        "Vert_Right_to_Right": {"l1": [], "l2": []},
        "Wrap_Right_to_Left": {"l1": [], "l2": []},
        "Diag_Left_to_Right": {"l1": [], "l2": []},
    }
    for _, lns in leaf_lines:
        long_lns = [x for x in lns if len(x["words"]) >= 6]
        if len(long_lns) < 4:
            continue
        muL = np.mean([half_vec(x["words"][:len(x["words"]) // 2], x["p_idxs"][:len(x["words"]) // 2], None) for x in long_lns], axis=0)
        muR = np.mean([half_vec(x["words"][len(x["words"]) // 2:], x["p_idxs"][len(x["words"]) // 2:], None) for x in long_lns], axis=0)
        for i in range(len(long_lns)):
            mi = len(long_lns[i]["words"]) // 2
            wLi, pLi = long_lns[i]["words"][:mi], long_lns[i]["p_idxs"][:mi]
            wRi, pRi = long_lns[i]["words"][mi:], long_lns[i]["p_idxs"][mi:]
            vLi = half_vec(wLi, pLi, None) - muL - dL[long_lns[i]["slot"]]
            vRi = half_vec(wRi, pRi, None) - muR - dR[long_lns[i]["slot"]]
            for j in range(i + 1, len(long_lns)):
                if long_lns[j]["pid"] != long_lns[i]["pid"]:
                    break
                mj = len(long_lns[j]["words"]) // 2
                wLj, pLj = long_lns[j]["words"][:mj], long_lns[j]["p_idxs"][:mj]
                wRj, pRj = long_lns[j]["words"][mj:], long_lns[j]["p_idxs"][mj:]
                key_lag = "l1" if (long_lns[j]["li"] - long_lns[i]["li"] == 1) else "l2"
                for cname, src_w, src_v, tgt_w, tgt_p, mu_t, d_t in [
                    ("Vert_Left_to_Left", wLi, vLi, wLj, pLj, muL, dL[long_lns[j]["slot"]]),
                    ("Vert_Right_to_Right", wRi, vRi, wRj, pRj, muR, dR[long_lns[j]["slot"]]),
                    ("Wrap_Right_to_Left", wRi, vRi, wLj, pLj, muL, dL[long_lns[j]["slot"]]),
                    ("Diag_Left_to_Right", wLi, vLi, wRj, pRj, muR, dR[long_lns[j]["slot"]]),
                ]:
                    vt_raw = half_vec(tgt_w, tgt_p, src_w)
                    if vt_raw is None:
                        continue
                    vt = vt_raw - mu_t - d_t
                    channels[cname][key_lag].append(cos_sim(src_v, vt))

    part_c = {}
    for cname, d in channels.items():
        _, p_mw = mannwhitneyu(d["l1"], d["l2"], alternative="two-sided")
        part_c[cname] = {
            "n_l1": len(d["l1"]),
            "n_l2": len(d["l2"]),
            "l1_mean": round(float(np.mean(d["l1"])), 4),
            "l2_mean": round(float(np.mean(d["l2"])), 4),
            "diff": round(float(np.mean(d["l1"]) - np.mean(d["l2"])), 4),
            "p_mw": float(f"{p_mw:.4e}"),
        }
        print(
            f"  [Part C] {cname:20s}: L1={part_c[cname]['l1_mean']:+.4f} vs L2+={part_c[cname]['l2_mean']:+.4f} "
            f"(diff={part_c[cname]['diff']:+.4f}, p={p_mw:.3e})"
        )

    out = {
        "experiment": "Exp1047",
        "title": "Stars Left-18 R3 Surviving 1-Line Inertia: Cross-Para Reset, Per-Prefix Decomposition & Half-Line Wrap",
        "part_a_cross_para_reset": part_a,
        "part_b_per_prefix_r3": per_pref_sorted,
        "part_c_half_line_r3": part_c,
    }
    out_path = ROOT / "results/exp1047_stars_left18_r3_prefix_halfline_and_cross_para_reset_test.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1047()
