#!/usr/bin/env python3
"""
Exp429: Quire-20 PROC Sub-Channel Phase Staging & Directed Micro-Syntax
(P:qo vs. S:edy vs. S:ey vs. MAT across f103r-f116r Recipe Paragraphs).

Decomposes the Exp427 PROC channel (37.14% of Q20 tokens) into orthogonal sub-channels:
  - PROC_QO  : P:qo prefix (regardless of suffix)
  - PROC_EDY : S:edy suffix without P:qo
  - PROC_EY  : S:ey suffix without P:qo
  - MAT      : Pharma Lf or S:ar / S:al (non-PROC)
  - OTHER    : remaining tokens

Tests:
  1. Paragraph-position staging (normalized position 0..1 & Q1..Q5 quintiles, Kruskal-Wallis H + pairwise MW).
  2. Paragraph-start (first 3 tokens) vs. Paragraph-end (last 3 tokens) Fisher exact enrichment.
  3. Directed within-line 4x4 transition asymmetry among (PROC_QO, PROC_EDY, PROC_EY, MAT)
     vs. 1,000x within-line shuffle AND blind Odd -> Even folio replication!
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, kruskal, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp429_q20_proc_subclasses_paragraph_phase_staging.json"
LABELS = ["PROC_QO", "PROC_EDY", "PROC_EY", "MAT", "OTHER"]


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _trans_4x4(lines_ch: list[list[int]]) -> np.ndarray:
    """Transition probabilities among the 4 core channels (0..3) ignoring OTHER (4) or direct adjacent."""
    m = np.zeros((4, 4))
    for seq in lines_ch:
        for i in range(len(seq) - 1):
            a, b = seq[i], seq[i + 1]
            if a < 4 and b < 4:
                m[a, b] += 1
    rs = m.sum(axis=1, keepdims=True)
    return np.divide(m, np.where(rs > 0, rs, 1.0))


def run_exp429() -> dict:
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

    # 1. Paragraph position distributions & quintiles
    pos_by_ch = {i: [] for i in range(5)}
    q_cnt = [Counter() for _ in range(5)]
    start_cnt, end_cnt = Counter(), Counter()
    tot_start, tot_end = 0, 0

    for p in q20_paras:
        L = len(p)
        if L < 10:
            continue
        chs = [_subchan(w) for w in p]
        for i, c in enumerate(chs):
            pos = i / max(L - 1, 1)
            pos_by_ch[c].append(pos)
            q_cnt[min(int(i / L * 5), 4)][c] += 1
        for c in chs[:3]:
            start_cnt[c] += 1
            tot_start += 1
        for c in chs[-3:]:
            end_cnt[c] += 1
            tot_end += 1

    kw_h, kw_p = kruskal(pos_by_ch[0], pos_by_ch[1], pos_by_ch[2], pos_by_ch[3])
    _, p_qo_vs_mat = mannwhitneyu(pos_by_ch[0], pos_by_ch[3], alternative="two-sided")
    _, p_edy_vs_ey = mannwhitneyu(pos_by_ch[1], pos_by_ch[2], alternative="two-sided")

    phase_summary = {}
    for idx in range(4):
        lbl = LABELS[idx]
        or_se, pv_se = fisher_exact([
            [start_cnt[idx], tot_start - start_cnt[idx]],
            [end_cnt[idx], tot_end - end_cnt[idx]],
        ])
        phase_summary[lbl] = {
            "n_tokens": len(pos_by_ch[idx]),
            "mean_para_pos": round(float(np.mean(pos_by_ch[idx])), 4),
            "quintile_pcts": [round(q_cnt[q][idx] / max(sum(q_cnt[q].values()), 1) * 100.0, 2) for q in range(5)],
            "para_start3_pct": round(start_cnt[idx] / max(tot_start, 1) * 100.0, 2),
            "para_end3_pct": round(end_cnt[idx] / max(tot_end, 1) * 100.0, 2),
            "start_vs_end_OR": round(float(or_se), 3),
            "start_vs_end_p": float(f"{pv_se:.3e}"),
        }

    # 2. Directed within-line 4x4 transition & asymmetry + blind Odd->Even
    odd_ch = [[_subchan(w) for w in ws] for is_o, ws in q20_lines if is_o]
    even_ch = [[_subchan(w) for w in ws] for is_o, ws in q20_lines if not is_o]
    all_ch = odd_ch + even_ch

    m_odd = _trans_4x4(odd_ch)
    m_even = _trans_4x4(even_ch)
    m_all = _trans_4x4(all_ch)
    r_oe, p_oe = spearmanr(m_odd.ravel(), m_even.ravel())

    # Raw directed pair counts for key asymmetries: (QO->EDY vs EDY->QO) and (QO->EY vs EY->QO)
    def _pair_asym(lines_seq: list[list[int]], a: int, b: int) -> tuple[int, int, float]:
        ab = sum(1 for seq in lines_seq for i in range(len(seq) - 1) if seq[i] == a and seq[i + 1] == b)
        ba = sum(1 for seq in lines_seq for i in range(len(seq) - 1) if seq[i] == b and seq[i + 1] == a)
        return ab, ba, (ab - ba) / max(ab + ba, 1)

    qo_edy, edy_qo, asym_qo_edy = _pair_asym(all_ch, 0, 1)
    qo_ey, ey_qo, asym_qo_ey = _pair_asym(all_ch, 0, 2)
    edy_mat, mat_edy, asym_edy_mat = _pair_asym(all_ch, 1, 3)

    rng = random.Random(429)
    null_qo_edy, null_qo_ey, null_edy_mat = [], [], []
    for _ in range(1000):
        sh = []
        for seq in all_ch:
            s2 = list(seq)
            rng.shuffle(s2)
            sh.append(s2)
        null_qo_edy.append(_pair_asym(sh, 0, 1)[2])
        null_qo_ey.append(_pair_asym(sh, 0, 2)[2])
        null_edy_mat.append(_pair_asym(sh, 1, 3)[2])

    p_asym_qo_edy = (1 + sum(abs(x) >= abs(asym_qo_edy) - 1e-12 for x in null_qo_edy)) / 1001.0
    p_asym_qo_ey = (1 + sum(abs(x) >= abs(asym_qo_ey) - 1e-12 for x in null_qo_ey)) / 1001.0
    p_asym_edy_mat = (1 + sum(abs(x) >= abs(asym_edy_mat) - 1e-12 for x in null_edy_mat)) / 1001.0

    result = {
        "experiment": "Exp429",
        "n_q20_paragraphs_ge10": sum(1 for p in q20_paras if len(p) >= 10),
        "kruskal_wallis_4channel_position": {
            "H": round(float(kw_h), 3),
            "p_value": float(f"{kw_p:.3e}"),
            "mw_p_QO_vs_MAT": float(f"{p_qo_vs_mat:.3e}"),
            "mw_p_EDY_vs_EY": float(f"{p_edy_vs_ey:.3e}"),
        },
        "phase_staging_by_subchannel": phase_summary,
        "blind_odd_even_4x4_replication": {
            "spearman_r": round(float(r_oe), 4),
            "p_value": float(f"{p_oe:.3e}"),
        },
        "directed_asymmetry_vs_1000x_shuffle": {
            "QO_to_EDY_vs_rev": {"fwd": qo_edy, "rev": edy_qo, "asym": round(asym_qo_edy, 4), "perm_p_2sided": round(float(p_asym_qo_edy), 4)},
            "QO_to_EY_vs_rev": {"fwd": qo_ey, "rev": ey_qo, "asym": round(asym_qo_ey, 4), "perm_p_2sided": round(float(p_asym_qo_ey), 4)},
            "EDY_to_MAT_vs_rev": {"fwd": edy_mat, "rev": mat_edy, "asym": round(asym_edy_mat, 4), "perm_p_2sided": round(float(p_asym_edy_mat), 4)},
            "matrix_4x4_all": [[round(float(x), 4) for x in r] for r in m_all],
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp429 (Q20 PROC Sub-Channel Phase Staging & Micro-Syntax) saved to {OUT_JSON}")
    print(f"  KW 4-channel pos H={kw_h:.2f} (p={kw_p:.3e}) | Mean pos: QO={phase_summary['PROC_QO']['mean_para_pos']}, EDY={phase_summary['PROC_EDY']['mean_para_pos']}, EY={phase_summary['PROC_EY']['mean_para_pos']}, MAT={phase_summary['MAT']['mean_para_pos']}")
    print(f"  Odd->Even 4x4: r={r_oe:+.4f} (p={p_oe:.3e})")
    print(f"  Asym QO->EDY={qo_edy}/{edy_qo} ({asym_qo_edy:+.3f}, p={p_asym_qo_edy:.4f}) | QO->EY={qo_ey}/{ey_qo} ({asym_qo_ey:+.3f}, p={p_asym_qo_ey:.4f}) | EDY->MAT={edy_mat}/{mat_edy} ({asym_edy_mat:+.3f}, p={p_asym_edy_mat:.4f})")
    return result


if __name__ == "__main__":
    run_exp429()
