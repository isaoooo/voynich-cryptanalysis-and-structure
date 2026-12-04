#!/usr/bin/env python3
"""
Exp446: Strict Confound Control & Blind Odd->Even Replication of Exp443's BH-FDR Survivor:
Herbal-A w0 S:ol vs. Objective Beinecke PDF `green_foliage_pct` (n=87 Scribe-1 Herbal-A Folios).

Tests whether Exp443's sole BH-FDR survivor (w0 S:ol vs green_foliage_pct, r=-0.3694, q=0.0275)
is a genuine visual-text link or a quire/layout/scribe confound:
  1. Partial Spearman correlation controlling simultaneously for:
       - folio_number (codicological drift across Quire 1..8),
       - n_lines_on_folio (layout / text-area confound), AND
       - total_illustration_pct (drawing size confound)!
  2. Blind Odd-folio vs. Even-folio split replication (does r < 0 hold independently in BOTH
     Odd folios AND Even folios?).
  3. Within-folio control: Does MEDIAL S:ol also correlate with green_foliage_pct, or is the
     signal specific to w0 line-opening headers?
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp446_herbalA_w0_sol_vs_green_foliage_confound_and_split.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _partial_spearman(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> tuple[float, float]:
    """Rank-transform x, y, and covs, residualize x and y against covs via OLS, then correlate."""
    def _rank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v)
        r = np.empty_like(v, dtype=float)
        r[order] = np.arange(len(v), dtype=float)
        return r

    rx = _rank(x)
    ry = _rank(y)
    C = np.column_stack([np.ones(len(x))] + [_rank(covs[:, j]) for j in range(covs.shape[1])])
    bx, _, _, _ = np.linalg.lstsq(C, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(C, ry, rcond=None)
    res_x = rx - C @ bx
    res_y = ry - C @ by
    r_v, p_v = spearmanr(res_x, res_y)
    return float(r_v), float(p_v)


def run_exp446() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    v_folios = vdesc.get("folios", {})
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    s1_w0 = defaultdict(list)
    s1_med = defaultdict(list)
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.section == "H" and "P" in lt and str(ln.language) == "A" and str(ln.hand) == "1" and len(ws) >= 4:
            s1_w0[ln.folio].append(ws[0])
            s1_med[ln.folio].extend(ws[1:-1])

    folios = sorted(f for f in s1_w0 if f in v_folios and len(s1_w0[f]) >= 5)
    w0_sol = np.array([sum(1 for w in s1_w0[f] if _extract_5slots(w, sub_map)[4] == "S:ol") / len(s1_w0[f]) for f in folios])
    med_sol = np.array([sum(1 for w in s1_med[f] if _extract_5slots(w, sub_map)[4] == "S:ol") / max(len(s1_med[f]), 1) for f in folios])
    green = np.array([float(v_folios[f]["features_16d"]["green_foliage_pct"]) for f in folios])
    fnums = np.array([_fnum(f) for f in folios], dtype=float)
    n_lns = np.array([len(s1_w0[f]) for f in folios], dtype=float)
    tot_ill = np.array([float(v_folios[f]["features_16d"]["total_illustration_pct"]) for f in folios])

    r_raw, p_raw = spearmanr(w0_sol, green)
    r_ctrl_fnum, p_ctrl_fnum = _partial_spearman(w0_sol, green, fnums[:, None])
    r_ctrl_all3, p_ctrl_all3 = _partial_spearman(w0_sol, green, np.column_stack([fnums, n_lns, tot_ill]))
    r_med, p_med = spearmanr(med_sol, green)

    odd_mask = np.array([_fnum(f) % 2 == 1 for f in folios], dtype=bool)
    even_mask = ~odd_mask
    r_odd, p_odd = spearmanr(w0_sol[odd_mask], green[odd_mask])
    r_even, p_even = spearmanr(w0_sol[even_mask], green[even_mask])

    result = {
        "experiment": "Exp446",
        "n_scribe1_herbalA_folios": len(folios),
        "raw_w0_sol_vs_green": {"spearman_r": round(float(r_raw), 4), "p_value": round(float(p_raw), 5)},
        "controlled_for_folio_order": {"partial_r": round(r_ctrl_fnum, 4), "p_value": round(p_ctrl_fnum, 5)},
        "controlled_for_folio_lines_and_illus_area": {"partial_r": round(r_ctrl_all3, 4), "p_value": round(p_ctrl_all3, 5)},
        "split_half_replication": {
            "odd_folios": {"n": int(odd_mask.sum()), "spearman_r": round(float(r_odd), 4), "p_value": round(float(p_odd), 5)},
            "even_folios": {"n": int(even_mask.sum()), "spearman_r": round(float(r_even), 4), "p_value": round(float(p_even), 5)},
        },
        "medial_sol_control": {"spearman_r": round(float(r_med), 4), "p_value": round(float(p_med), 5)},
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp446 (Confound Control & Split Replication of w0 S:ol vs green_foliage_pct) saved to {OUT_JSON}")
    print(f"  Raw (n={len(folios)})         : r={r_raw:+.4f} (p={p_raw:.5f})")
    print(f"  Ctrl Folio-Order     : r={r_ctrl_fnum:+.4f} (p={p_ctrl_fnum:.5f})")
    print(f"  Ctrl Folio+Lines+Ill : r={r_ctrl_all3:+.4f} (p={p_ctrl_all3:.5f})")
    print(f"  Odd / Even Split     : Odd r={r_odd:+.4f} (p={p_odd:.4f}) | Even r={r_even:+.4f} (p={p_even:.4f})")
    print(f"  Medial S:ol Control  : r={r_med:+.4f} (p={p_med:.5f})")
    return result


if __name__ == "__main__":
    run_exp446()
