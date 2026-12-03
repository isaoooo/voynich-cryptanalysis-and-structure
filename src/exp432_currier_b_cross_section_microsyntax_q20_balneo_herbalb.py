#!/usr/bin/env python3
"""
Exp432: Is the [MAT] -> [S:edy] -> [P:qo] Directed Micro-Syntax Universal Across Currier B?
(Direct Comparison of Q20 Recipes vs. Balneo f75r-f84v vs. Herbal-B).

Tests whether the rigid 4-channel micro-syntax discovered in Q20 recipes (Exp429):
  - S:edy -> P:qo (2.14x), S:ey -> P:qo (1.86x), MAT -> S:edy (1.58x)
  - 4x4 transition matrix among (PROC_QO, PROC_EDY, PROC_EY, MAT)
  - Paragraph phase split (S:edy early vs S:ey late)
holds identically in Balneo (f75r-f84v, Scribe 2) and Herbal-B, or is unique to Q20 recipes!
"""
import json
import random
import sys
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp432_currier_b_cross_section_microsyntax_q20_balneo_herbalb.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _trans_4x4(lines_ch: list[list[int]]) -> np.ndarray:
    m = np.zeros((4, 4))
    for seq in lines_ch:
        for i in range(len(seq) - 1):
            a, b = seq[i], seq[i + 1]
            if a < 4 and b < 4:
                m[a, b] += 1
    rs = m.sum(axis=1, keepdims=True)
    return np.divide(m, np.where(rs > 0, rs, 1.0))


def _pair_asym(lines_seq: list[list[int]], a: int, b: int) -> tuple[int, int, float]:
    ab = sum(1 for seq in lines_seq for i in range(len(seq) - 1) if seq[i] == a and seq[i + 1] == b)
    ba = sum(1 for seq in lines_seq for i in range(len(seq) - 1) if seq[i] == b and seq[i + 1] == a)
    return ab, ba, (ab - ba) / max(ab + ba, 1)


def run_exp432() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set = set()
    sec_lines = {"Q20_Recipes": [], "Balneo": [], "Herbal_B": []}
    sec_paras = {"Q20_Recipes": [], "Balneo": [], "Herbal_B": []}
    cur_p = {k: [] for k in sec_lines}

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif "P" in lt:
            key = None
            if 103 <= fn <= 116:
                key = "Q20_Recipes"
            elif 75 <= fn <= 84:
                key = "Balneo"
            elif ln.section == "H" and str(ln.language) == "B":
                key = "Herbal_B"
            if key:
                sec_lines[key].append(ws)
                if ln.is_para_start_line and cur_p[key]:
                    sec_paras[key].append(cur_p[key])
                    cur_p[key] = []
                cur_p[key].extend(ws)
    for k in sec_lines:
        if cur_p[k]:
            sec_paras[k].append(cur_p[k])

    def _subchan(w: str) -> int:
        p, g, v, rf, s = _extract_5slots(w, sub_map)
        if p == "P:qo":
            return 0  # PROC_QO
        if s == "S:edy":
            return 1  # PROC_EDY
        if s == "S:ey":
            return 2  # PROC_EY
        if (w in lf_set) or s in ("S:ar", "S:al"):
            return 3  # MAT
        return 4      # OTHER

    sec_out = {}
    mats = {}
    for s_idx, (sec, wlines) in enumerate(sec_lines.items()):
        ch_lines = [[_subchan(w) for w in ws] for ws in wlines]
        m4 = _trans_4x4(ch_lines)
        mats[sec] = m4
        edy_qo, qo_edy, asym_eq = _pair_asym(ch_lines, 1, 0)
        ey_qo, qo_ey, asym_yq = _pair_asym(ch_lines, 2, 0)
        mat_edy, edy_mat, asym_me = _pair_asym(ch_lines, 3, 1)

        rng = random.Random(4320 + s_idx)
        n_eq, n_yq, n_me = [], [], []
        for _ in range(1000):
            sh = []
            for seq in ch_lines:
                s2 = list(seq)
                rng.shuffle(s2)
                sh.append(s2)
            n_eq.append(_pair_asym(sh, 1, 0)[2])
            n_yq.append(_pair_asym(sh, 2, 0)[2])
            n_me.append(_pair_asym(sh, 3, 1)[2])

        p_eq = (1 + sum(x >= asym_eq - 1e-12 for x in n_eq)) / 1001.0
        p_yq = (1 + sum(x >= asym_yq - 1e-12 for x in n_yq)) / 1001.0
        p_me = (1 + sum(x >= asym_me - 1e-12 for x in n_me)) / 1001.0

        # Paragraph position of EDY vs EY
        pos_edy, pos_ey = [], []
        for p in sec_paras[sec]:
            L = len(p)
            if L < 10:
                continue
            for i, w in enumerate(p):
                c = _subchan(w)
                if c == 1:
                    pos_edy.append(i / max(L - 1, 1))
                elif c == 2:
                    pos_ey.append(i / max(L - 1, 1))
        _, p_phase = mannwhitneyu(pos_edy, pos_ey, alternative="two-sided") if (len(pos_edy) >= 5 and len(pos_ey) >= 5) else (0.0, 1.0)

        sec_out[sec] = {
            "n_lines": len(wlines),
            "n_tokens": sum(len(ws) for ws in wlines),
            "EDY_to_QO_vs_rev": {"fwd": edy_qo, "rev": qo_edy, "ratio": round(edy_qo / max(qo_edy, 1), 2), "asym": round(asym_eq, 4), "perm_p_gt": round(float(p_eq), 4)},
            "EY_to_QO_vs_rev": {"fwd": ey_qo, "rev": qo_ey, "ratio": round(ey_qo / max(qo_ey, 1), 2), "asym": round(asym_yq, 4), "perm_p_gt": round(float(p_yq), 4)},
            "MAT_to_EDY_vs_rev": {"fwd": mat_edy, "rev": edy_mat, "ratio": round(mat_edy / max(edy_mat, 1), 2), "asym": round(asym_me, 4), "perm_p_gt": round(float(p_me), 4)},
            "phase_EDY_vs_EY": {
                "mean_pos_EDY": round(float(np.mean(pos_edy)), 4) if pos_edy else None,
                "mean_pos_EY": round(float(np.mean(pos_ey)), 4) if pos_ey else None,
                "mw_p": float(f"{p_phase:.3e}"),
            },
            "matrix_4x4": [[round(float(x), 4) for x in r] for r in m4],
        }

    r_qb, p_qb = spearmanr(mats["Q20_Recipes"].ravel(), mats["Balneo"].ravel())
    r_qh, p_qh = spearmanr(mats["Q20_Recipes"].ravel(), mats["Herbal_B"].ravel())
    r_bh, p_bh = spearmanr(mats["Balneo"].ravel(), mats["Herbal_B"].ravel())

    result = {
        "experiment": "Exp432",
        "cross_section_4x4_alignment": {
            "Q20_vs_Balneo": {"spearman_r": round(float(r_qb), 4), "p_value": float(f"{p_qb:.3e}")},
            "Q20_vs_Herbal_B": {"spearman_r": round(float(r_qh), 4), "p_value": float(f"{p_qh:.3e}")},
            "Balneo_vs_Herbal_B": {"spearman_r": round(float(r_bh), 4), "p_value": float(f"{p_bh:.3e}")},
        },
        "sections": sec_out,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp432 (Currier-B Cross-Section Micro-Syntax Universality) saved to {OUT_JSON}")
    print(f"  4x4 Matrix Alignment: Q20<->Balneo r={r_qb:+.4f} (p={p_qb:.2e}) | Q20<->Herbal-B r={r_qh:+.4f} (p={p_qh:.2e}) | Balneo<->Herbal-B r={r_bh:+.4f} (p={p_bh:.2e})")
    for sec, d in sec_out.items():
        print(f"  {sec:12s}: EDY->QO={d['EDY_to_QO_vs_rev']['ratio']:.2f}x (p={d['EDY_to_QO_vs_rev']['perm_p_gt']:.4f}) | EY->QO={d['EY_to_QO_vs_rev']['ratio']:.2f}x (p={d['EY_to_QO_vs_rev']['perm_p_gt']:.4f}) | MAT->EDY={d['MAT_to_EDY_vs_rev']['ratio']:.2f}x (p={d['MAT_to_EDY_vs_rev']['perm_p_gt']:.4f}) | EDY/EY pos={d['phase_EDY_vs_EY']['mean_pos_EDY']}/{d['phase_EDY_vs_EY']['mean_pos_EY']} (p={d['phase_EDY_vs_EY']['mw_p']:.2e})")
    return result


if __name__ == "__main__":
    run_exp432()
