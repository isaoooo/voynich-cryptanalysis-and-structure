#!/usr/bin/env python3
"""
Exp448: Dissecting Herbal-A's 2.17x Vertical Adjacent-Line Prefix Anti-Repetition (Exp445) —
Is There a Fixed Vertical Field Order (e.g. P:o -> P:ch -> P:d) Across Consecutive Lines,
or Pure Non-Repeating Rotation?

Exp445 discovered that consecutive lines (i, i+1) on the same Herbal-A page repeat the same
w0 prefix only 5.46% of the time vs. 11.84% within-folio shuffled null (2.17x anti-repetition!).
Tests across all Herbal-A folios (f1r-f57r):
  1. Exact 6x6 vertical transition matrix of w0 prefixes (P:o, P:ch, P:sh, P:d, P:qo, P:other)
     from line i -> line i+1, compared to 1,000x within-folio line-order shuffles!
  2. Diagonal anti-repetition check for EVERY individual prefix (which prefixes refuse to
     repeat vertically on consecutive lines?).
  3. Blind Odd -> Even folio replication of the OFF-DIAGONAL vertical transition matrix
     (does line i's prefix predict WHICH different prefix starts line i+1, or is it symmetric
     anti-repetition without a fixed column order?).
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp448_herbalA_vertical_prefix_rotation_order_audit.json"
P_CATS = ["P:o", "P:ch", "P:sh", "P:d", "P:qo", "P:other"]


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _map_p(p: str) -> int:
    return P_CATS.index(p) if p in P_CATS else 5


def _trans_6x6(folios_seq: list[list[int]]) -> np.ndarray:
    m = np.zeros((6, 6))
    for seq in folios_seq:
        for i in range(len(seq) - 1):
            m[seq[i], seq[i + 1]] += 1
    rs = m.sum(axis=1, keepdims=True)
    return np.divide(m, np.where(rs > 0, rs, 1.0))


def run_exp448() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    folio_p = defaultdict(list)
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.section == "H" and "P" in lt and str(ln.language) == "A" and len(ws) >= 4:
            # Exclude paragraph-start line so gallows P0_w0 doesn't confound vertical body-line rotation
            if not ln.is_para_start_line:
                folio_p[ln.folio].append(_map_p(_extract_5slots(ws[0], sub_map)[0]))

    odd_seqs = [v for f, v in sorted(folio_p.items()) if len(v) >= 3 and _fnum(f) % 2 == 1]
    even_seqs = [v for f, v in sorted(folio_p.items()) if len(v) >= 3 and _fnum(f) % 2 == 0]
    all_seqs = odd_seqs + even_seqs

    m_odd = _trans_6x6(odd_seqs)
    m_even = _trans_6x6(even_seqs)
    m_all = _trans_6x6(all_seqs)

    # Full 36-cell vs Off-diagonal 30-cell Odd->Even replication
    r_all_oe, p_all_oe = spearmanr(m_odd.ravel(), m_even.ravel())
    off_mask = ~np.eye(6, dtype=bool)
    r_off_oe, p_off_oe = spearmanr(m_odd[off_mask], m_even[off_mask])

    # 1,000x within-folio line-order shuffle for per-prefix diagonal anti-repetition & asymmetry
    rng = random.Random(448)
    obs_diag = np.diag(m_all)
    obs_mean_diag = float(np.mean(obs_diag[:5]))  # excluding P:other
    null_diags = []
    for _ in range(1000):
        sh = []
        for s in all_seqs:
            s2 = list(s)
            rng.shuffle(s2)
            sh.append(s2)
        null_diags.append(np.diag(_trans_6x6(sh)))
    null_diags = np.array(null_diags)
    p_mean_diag_lt = (1 + sum(float(np.mean(row[:5])) <= obs_mean_diag + 1e-12 for row in null_diags)) / 1001.0

    per_prefix = []
    for i in range(5):
        obs_d = float(obs_diag[i])
        nul_d = float(np.mean(null_diags[:, i]))
        p_lt = (1 + sum(x <= obs_d + 1e-12 for x in null_diags[:, i])) / 1001.0
        per_prefix.append({
            "prefix": P_CATS[i],
            "obs_repeat_pct": round(obs_d * 100.0, 2),
            "null_repeat_pct": round(nul_d * 100.0, 2),
            "ratio_obs_over_null": round(obs_d / max(nul_d, 1e-9), 3),
            "perm_p_lt_antirepeat": round(float(p_lt), 4),
        })

    # Directed vertical asymmetry check: max |M[i,j] - M[j,i]| on raw counts
    raw_m = np.zeros((6, 6))
    for seq in all_seqs:
        for i in range(len(seq) - 1):
            raw_m[seq[i], seq[i + 1]] += 1
    asym_pairs = []
    for i in range(5):
        for j in range(i + 1, 5):
            ab, ba = int(raw_m[i, j]), int(raw_m[j, i])
            if ab + ba >= 15:
                asym_pairs.append({
                    "pair": f"{P_CATS[i]}->{P_CATS[j]}",
                    "fwd": ab,
                    "rev": ba,
                    "ratio": round(ab / max(ba, 1), 2),
                })
    asym_pairs.sort(key=lambda x: abs(np.log(max(x["ratio"], 1e-3))), reverse=True)

    result = {
        "experiment": "Exp448",
        "n_herbalA_folios_ge3_body_lines": len(all_seqs),
        "body_line_diagonal_antirepeat": {
            "mean_5prefix_obs_pct": round(obs_mean_diag * 100.0, 2),
            "mean_5prefix_null_pct": round(float(np.mean(null_diags[:, :5])) * 100.0, 2),
            "perm_p_lt_antirepeat": round(float(p_mean_diag_lt), 4),
            "per_prefix": per_prefix,
        },
        "blind_odd_even_vertical_6x6": {
            "all_36cells_r": round(float(r_all_oe), 4),
            "all_36cells_p": float(f"{p_all_oe:.3e}"),
            "off_diagonal_30cells_r": round(float(r_off_oe), 4),
            "off_diagonal_30cells_p": float(f"{p_off_oe:.3e}"),
        },
        "top5_vertical_directed_pairs": asym_pairs[:5],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp448 (Herbal-A Vertical Prefix Rotation & Order Audit) saved to {OUT_JSON}")
    bd = result["body_line_diagonal_antirepeat"]
    print(f"  Body-line 5-prefix self-repeat: {bd['mean_5prefix_obs_pct']}% vs null {bd['mean_5prefix_null_pct']}% (anti-repeat p={bd['perm_p_lt_antirepeat']:.4f})")
    for row in per_prefix:
        print(f"    {row['prefix']:5s}: {row['obs_repeat_pct']:5.2f}% vs {row['null_repeat_pct']:5.2f}% ({row['ratio_obs_over_null']:.2f}x, p_lt={row['perm_p_lt_antirepeat']:.4f})")
    oe = result["blind_odd_even_vertical_6x6"]
    print(f"  Odd->Even 6x6: all 36 r={oe['all_36cells_r']:+.4f} (p={oe['all_36cells_p']:.2e}) | off-diag 30 r={oe['off_diagonal_30cells_r']:+.4f} (p={oe['off_diagonal_30cells_p']:.2e})")
    return result


if __name__ == "__main__":
    run_exp448()
