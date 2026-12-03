#!/usr/bin/env python3
"""
Exp427: Quire-20 Recipe Two-Channel Structural Decomposition — Procedural Chain
(PROC: P:qo / S:edy / S:ey) vs. Material/Ingredient Slot (MAT: Pharma Lf / S:ar / S:al).

Tests across all Quire-20 recipes (f103r-f116r):
  1. Within-line 3x3 transition dynamics (PROC / MAT / OTHER): Do PROC and MAT alternate
     or self-cluster compared to 1,000x within-line shuffled null?
  2. Blind Odd -> Even folio replication of the 3x3 PROC/MAT/OTHER transition matrix!
  3. Paragraph Progression Curve across 5 Quintiles (Q1 Start -> Q5 End): Do PROC and MAT
     exhibit opposite or staged trajectories across recipe paragraphs?
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp427_q20_recipe_two_channel_process_vs_ingredient_alternation.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _trans_3x3(lines_ch: list[list[int]]) -> np.ndarray:
    m = np.zeros((3, 3))
    for seq in lines_ch:
        for i in range(len(seq) - 1):
            m[seq[i], seq[i + 1]] += 1
    rs = m.sum(axis=1, keepdims=True)
    return np.divide(m, np.where(rs > 0, rs, 1.0))


def run_exp427() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set = set()
    q20_lines = []
    q20_paras = []
    cur_p = []

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif 103 <= fn <= 116 and "P" in lt:
            q20_lines.append((fn % 2 == 1, ws))
            if ln.is_para_start_line and cur_p:
                q20_paras.append(cur_p)
                cur_p = []
            cur_p.extend(ws)
    if cur_p:
        q20_paras.append(cur_p)

    # Channel classifier: 0=PROC (P:qo or S:edy or S:ey), 1=MAT (Lf or S:ar or S:al), 2=OTHER
    def _chan(w: str) -> int:
        p, g, v, rf, s = _extract_5slots(w, sub_map)
        if p == "P:qo" or s in ("S:edy", "S:ey"):
            return 0
        if (w in lf_set) or s in ("S:ar", "S:al"):
            return 1
        return 2

    odd_ch = [[_chan(w) for w in ws] for is_o, ws in q20_lines if is_o]
    even_ch = [[_chan(w) for w in ws] for is_o, ws in q20_lines if not is_o]
    all_ch = odd_ch + even_ch

    m_odd = _trans_3x3(odd_ch)
    m_even = _trans_3x3(even_ch)
    m_all = _trans_3x3(all_ch)
    r_oe, p_oe = spearmanr(m_odd.ravel(), m_even.ravel())

    # 1,000x within-line shuffled null for PROC->PROC self-clustering and PROC<->MAT switching
    rng = random.Random(427)
    obs_pp = float(m_all[0, 0])
    obs_pm = float(m_all[0, 1])
    obs_mp = float(m_all[1, 0])
    null_pp, null_pm, null_mp = [], [], []
    for _ in range(1000):
        sh_lines = []
        for seq in all_ch:
            s2 = list(seq)
            rng.shuffle(s2)
            sh_lines.append(s2)
        ms = _trans_3x3(sh_lines)
        null_pp.append(float(ms[0, 0]))
        null_pm.append(float(ms[0, 1]))
        null_mp.append(float(ms[1, 0]))

    p_pp = (1 + sum(x >= obs_pp - 1e-12 for x in null_pp)) / 1001.0
    p_mp_less = (1 + sum(x <= obs_mp + 1e-12 for x in null_mp)) / 1001.0

    # Quintile progression across Q20 paragraphs (Q1..Q5)
    q_cnt = [Counter() for _ in range(5)]
    for p in q20_paras:
        L = len(p)
        if L < 10:
            continue
        for i, w in enumerate(p):
            q = min(int(i / L * 5), 4)
            q_cnt[q][_chan(w)] += 1

    quintiles = []
    for q in range(5):
        tot = sum(q_cnt[q].values())
        quintiles.append({
            "quintile": f"Q{q + 1}",
            "PROC_pct": round(q_cnt[q][0] / max(tot, 1) * 100.0, 2),
            "MAT_pct": round(q_cnt[q][1] / max(tot, 1) * 100.0, 2),
            "OTHER_pct": round(q_cnt[q][2] / max(tot, 1) * 100.0, 2),
        })

    result = {
        "experiment": "Exp427",
        "channel_shares_all_q20": {
            "PROC_pct": round(sum(s.count(0) for s in all_ch) / sum(len(s) for s in all_ch) * 100.0, 2),
            "MAT_pct": round(sum(s.count(1) for s in all_ch) / sum(len(s) for s in all_ch) * 100.0, 2),
            "OTHER_pct": round(sum(s.count(2) for s in all_ch) / sum(len(s) for s in all_ch) * 100.0, 2),
        },
        "blind_odd_even_3x3_replication": {
            "spearman_r": round(float(r_oe), 4),
            "p_value": round(float(p_oe), 5),
        },
        "within_line_transition_vs_1000x_shuffle": {
            "PROC_to_PROC_obs": round(obs_pp, 4),
            "PROC_to_PROC_null": round(float(np.mean(null_pp)), 4),
            "PROC_to_PROC_perm_p_gt": round(float(p_pp), 4),
            "MAT_to_PROC_obs": round(obs_mp, 4),
            "MAT_to_PROC_null": round(float(np.mean(null_mp)), 4),
            "MAT_to_PROC_perm_p_lt": round(float(p_mp_less), 4),
            "matrix_3x3_all": [[round(float(x), 4) for x in r] for r in m_all],
        },
        "paragraph_quintile_progression": quintiles,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp427 (Q20 Two-Channel PROC vs MAT Alternation) saved to {OUT_JSON}")
    print(f"  Shares : PROC={result['channel_shares_all_q20']['PROC_pct']}% | MAT={result['channel_shares_all_q20']['MAT_pct']}% | OTHER={result['channel_shares_all_q20']['OTHER_pct']}%")
    print(f"  Odd->Even 3x3 : r={r_oe:+.4f} (p={p_oe:.5f}) | PROC->PROC={obs_pp:.4f} vs null {np.mean(null_pp):.4f} (p={p_pp:.4f}) | MAT->PROC={obs_mp:.4f} vs null {np.mean(null_mp):.4f} (p_lt={p_mp_less:.4f})")
    print(f"  Quintiles MAT%: {[q['MAT_pct'] for q in quintiles]} | PROC%: {[q['PROC_pct'] for q in quintiles]}")
    return result


if __name__ == "__main__":
    run_exp427()
