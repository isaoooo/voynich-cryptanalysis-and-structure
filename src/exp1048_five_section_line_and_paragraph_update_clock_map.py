#!/usr/bin/env python3
"""
Exp1048 (Layer-4 Pivot — Five-Section Cross-Manuscript Line-Level & Paragraph-Level Update-Clock Map):
After establishing a sharp double dissociation between Stars (discrete paragraph-entry clock;
flat R18/T50 within paragraphs) and Balneo (continuous elapsed word-count clock; continuous
line-by-line decay across all 4 dials with ZERO paragraph-boundary cliff, matching authentic Latin
Celsus/Apicius), we map ALL 5 major MS 408 prose sections on a single unified pipeline:
  1. Stars    (S, Currier B, Scribe 3)
  2. Balneo   (B, Currier B, Scribe 2)
  3. Herbal-A (H, Currier A, Scribe 1)
  4. Herbal-B (H, Currier B, Scribe 2/3)
  5. Pharma   (P, Currier A/B)

Primary Axis (Line-Level, high power in ALL 5 sections even with few paragraphs per folio):
  For L18, T50, R18, C86 (both Raw R0 and Line-Position-Residualized R1):
    - Within-Paragraph 1-Line Decay:  WP_L1 vs WP_L2+
    - Paragraph-Boundary Cliff:       WP_L1 vs Cross_L1
    - Cross-Paragraph Line Flow:      Cross_L1 vs BG_DiffPara

Secondary Axis (Paragraph-Level Lag-2 Word-Count Clock):
  Endpoint-controlled partial Spearman rho(Lag-2 cos, intervening para tokens) + exact N_lag2.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    r, p = spearmanr(ex, ey)
    return float(r), float(p)


def run_exp1048() -> dict:
    print("=== Exp1048 (Layer-4 Pivot): Five-Section Cross-Manuscript Line & Paragraph Update-Clock Map ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50 = [st for st, _ in stem_cnt.most_common(50)]
    t50_idx = {st: i for i, st in enumerate(top50)}

    def feat_vecs(ws: list[str]) -> dict[str, np.ndarray]:
        vl, vt, vr = np.zeros(18), np.zeros(50), np.zeros(18)
        n = len(ws)
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            vl[p_idx[p] if p in p_idx else p_idx[""]] += 1.0 / n
            vr[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
            st = rem if rem else w
            if st in t50_idx:
                vt[t50_idx[st]] += 1.0 / n
        return {"L18": vl, "T50": vt, "R18": vr, "C86": np.concatenate([vl, vt, vr])}

    # Group paragraphs by 5 major sections -> folio -> list of paragraphs (each is list of line word-lists)
    sec_fol_paras = defaultdict(lambda: defaultdict(list))
    cur = None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.section == "H":
            sec5 = "Herbal_A" if r.language == "A" else ("Herbal_B" if r.language == "B" else None)
        elif r.section == "S":
            sec5 = "Stars"
        elif r.section == "B":
            sec5 = "Balneo"
        elif r.section == "P":
            sec5 = "Pharma"
        else:
            sec5 = None
        if sec5 is None:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None:
                sec_fol_paras[cur["sec5"]][cur["folio"]].append(cur["lines"])
            cur = {"folio": r.folio, "sec5": sec5, "lines": []}
        cur["lines"].append(ws)
    if cur is not None:
        sec_fol_paras[cur["sec5"]][cur["folio"]].append(cur["lines"])

    sec_order = ["Stars", "Balneo", "Herbal_A", "Herbal_B", "Pharma"]
    out_secs = {}

    for sec5 in sec_order:
        fol_map = sec_fol_paras[sec5]
        # Build unit blocks (per folio; for Stars also check folio-level so all 5 sections use identical folio unit)
        unit_lines = []
        slot_vecs = {k: defaultdict(list) for k in ("L18", "T50", "R18", "C86")}
        para_blocks = {k: [] for k in ("L18", "T50", "R18", "C86")}

        for fol, paras in sorted(fol_map.items()):
            # Line-level items
            lns = []
            pid = 0
            p_vecs = {k: [] for k in ("L18", "T50", "R18", "C86")}
            p_lens = []
            for pr in paras:
                pid += 1
                m_pr = len(pr)
                p_ws = [w for lw in pr for w in lw]
                if len(p_ws) >= 8:
                    fv_p = feat_vecs(p_ws)
                    for k in p_vecs:
                        p_vecs[k].append(fv_p[k])
                    p_lens.append(len(p_ws))
                for li, lw in enumerate(pr):
                    if len(lw) < 4:
                        continue
                    slot = "L0" if li == 0 else ("L_last" if li == m_pr - 1 else ("L1" if li == 1 else "L_mid"))
                    fv = feat_vecs(lw)
                    for k in slot_vecs:
                        slot_vecs[k][slot].append(fv[k])
                    lns.append({"pid": pid, "li": li, "slot": slot, "fv": fv})
            if len(lns) >= 4:
                unit_lines.append((fol, lns))
            if len(p_lens) >= 3:
                for k in para_blocks:
                    M = np.array(p_vecs[k])
                    para_blocks[k].append((M - M.mean(axis=0, keepdims=True), np.array(p_lens)))

        # Compute line-position slot deltas for R1
        slot_delta = {}
        for k in ("L18", "T50", "R18", "C86"):
            all_v = [v for vs in slot_vecs[k].values() for v in vs]
            g_mu = np.mean(all_v, axis=0)
            slot_delta[k] = {s: np.mean(vs, axis=0) - g_mu for s, vs in slot_vecs[k].items()}

        line_res = {}
        for reg_label, use_pos in [("R0_Raw", False), ("R1_LinePos_Resid", True)]:
            line_res[reg_label] = {}
            for k in ("L18", "T50", "R18", "C86"):
                wp1, wp2p, xp1, bg = [], [], [], []
                for _, lns in unit_lines:
                    mu = np.mean([x["fv"][k] for x in lns], axis=0)
                    vs = [x["fv"][k] - mu - (slot_delta[k][x["slot"]] if use_pos else 0.0) for x in lns]
                    for i in range(len(lns)):
                        for j in range(i + 1, len(lns)):
                            pdiff = lns[j]["pid"] - lns[i]["pid"]
                            if pdiff == 0:
                                c = cos_sim(vs[i], vs[j])
                                if j == i + 1:
                                    wp1.append(c)
                                else:
                                    wp2p.append(c)
                            elif j == i + 1 and pdiff == 1:
                                xp1.append(cos_sim(vs[i], vs[j]))
                            elif pdiff >= 1 and (j - i) % 3 == 0:
                                bg.append(cos_sim(vs[i], vs[j]))
                def safe_mw(a, b):
                    if len(a) < 5 or len(b) < 5:
                        return 1.0
                    _, p = mannwhitneyu(a, b, alternative="two-sided")
                    return float(f"{p:.4e}")
                line_res[reg_label][k] = {
                    "n_wp1": len(wp1),
                    "n_wp2p": len(wp2p),
                    "n_xp1": len(xp1),
                    "n_bg": len(bg),
                    "wp1": round(float(np.mean(wp1)), 4) if wp1 else 0.0,
                    "wp2p": round(float(np.mean(wp2p)), 4) if wp2p else 0.0,
                    "wp_decay": round(float(np.mean(wp1) - np.mean(wp2p)), 4) if (wp1 and wp2p) else 0.0,
                    "p_wp1_vs_wp2p": safe_mw(wp1, wp2p),
                    "xp1": round(float(np.mean(xp1)), 4) if xp1 else 0.0,
                    "bg": round(float(np.mean(bg)), 4) if bg else 0.0,
                    "p_wp1_vs_xp1": safe_mw(wp1, xp1),
                    "p_xp1_vs_bg": safe_mw(xp1, bg),
                }

        # Secondary Axis: Paragraph-level Lag-2 Word-Count Clock
        para_clock = {}
        for k in ("L18", "T50", "R18", "C86"):
            s_l2, mt, et = [], [], []
            for M, tl in para_blocks[k]:
                for i in range(len(M) - 2):
                    s_l2.append(cos_sim(M[i], M[i + 2]))
                    mt.append(tl[i + 1])
                    et.append(tl[i] + tl[i + 2])
            if len(s_l2) >= 10:
                rho, p_r = partial_spearman(np.array(s_l2), np.array(mt), np.array(et))
                para_clock[k] = {"n_lag2": len(s_l2), "partial_rho": round(rho, 4), "partial_p": float(f"{p_r:.4e}")}
            else:
                para_clock[k] = {"n_lag2": len(s_l2), "partial_rho": None, "partial_p": None}

        out_secs[sec5] = {
            "n_folios_lines": len(unit_lines),
            "line_level": line_res,
            "para_word_clock": para_clock,
        }
        r1_c86 = line_res["R1_LinePos_Resid"]["C86"]
        r1_l18 = line_res["R1_LinePos_Resid"]["L18"]
        r1_r18 = line_res["R1_LinePos_Resid"]["R18"]
        pc86 = para_clock["C86"]
        print(
            f"  {sec5:9s} (F={len(unit_lines):3d}, WP1={r1_c86['n_wp1']:4d}, XP1={r1_c86['n_xp1']:3d}): "
            f"[R1 C86] WP_decay={r1_c86['wp_decay']:+.4f} (p={r1_c86['p_wp1_vs_wp2p']:.2e}) | "
            f"XP1={r1_c86['xp1']:+.4f} (cliff p={r1_c86['p_wp1_vs_xp1']:.2e}, >BG p={r1_c86['p_xp1_vs_bg']:.2e}) | "
            f"[R1 L18/R18 p={r1_l18['p_wp1_vs_wp2p']:.2e}/{r1_r18['p_wp1_vs_wp2p']:.2e}] | "
            f"[ParaClock N={pc86['n_lag2']:3d}, rho={pc86['partial_rho']}, p={pc86['partial_p']}]"
        )

    out = {
        "experiment": "Exp1048",
        "title": "Five-Section Cross-Manuscript Line-Level & Paragraph-Level Update-Clock Map (Stars, Balneo, Herbal-A, Herbal-B, Pharma)",
        "sections": out_secs,
    }
    out_path = ROOT / "results/exp1048_five_section_line_and_paragraph_update_clock_map.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1048()
