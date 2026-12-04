#!/usr/bin/env python3
"""
Exp452: Is Vertical Adjacent-Line Anti-Repetition Strictly a Left-Margin (w0) Phenomenon,
or Does It Also Occur at Line-Medial (w_mid) and Right-Margin (w_last)?

Tests BOTH Herbal-A (Scribe 1) and Balneo (Scribe 2) body lines across 3 horizontal positions:
  1. Left Margin (w0)      : core-5 prefix & suffix vertical repeat vs. 1,000x within-folio line shuffle
  2. Line Medial (w_mid)   : middle word (w[L//2]) prefix & suffix vertical repeat
  3. Right Margin (w_last) : line-final word prefix & suffix vertical repeat!
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp452_vertical_antirepeat_left_margin_w0_vs_right_margin_wlast_and_medial.json"
CORE5_P = {"P:o", "P:ch", "P:sh", "P:d", "P:qo"}


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _eval_pos(folio_vals: list[list[str]], filter_set: set[str] | None, seed: int) -> dict:
    grps = [g for g in folio_vals if len(g) >= 3]

    def _rate(gs: list[list[str]]) -> float:
        tot = hit = 0
        for g in gs:
            for i in range(len(g) - 1):
                if filter_set is None or g[i] in filter_set:
                    tot += 1
                    if g[i] == g[i + 1]:
                        hit += 1
        return hit / max(tot, 1)

    obs = _rate(grps)
    rng = random.Random(seed)
    nulls = []
    for _ in range(1000):
        g_sh = []
        for g in grps:
            g2 = list(g)
            rng.shuffle(g2)
            g_sh.append(g2)
        nulls.append(_rate(g_sh))
    p_lt = (1 + sum(x <= obs + 1e-12 for x in nulls)) / 1001.0
    return {
        "obs_pct": round(obs * 100.0, 2),
        "null_pct": round(float(np.mean(nulls)) * 100.0, 2),
        "ratio": round(obs / max(float(np.mean(nulls)), 1e-9), 3),
        "perm_p_lt": round(float(p_lt), 4),
    }


def run_exp452() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    data = {
        "Herbal_A_S1": defaultdict(lambda: {"w0_p": [], "mid_p": [], "end_p": [], "w0_s": [], "end_s": []}),
        "Balneo_S2": defaultdict(lambda: {"w0_p": [], "mid_p": [], "end_p": [], "w0_s": [], "end_s": []}),
    }

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 5 or ln.is_para_start_line:
            continue
        sec = None
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            sec = "Herbal_A_S1"
        elif 75 <= fn <= 84 and str(ln.hand) == "2":
            sec = "Balneo_S2"
        if sec is None:
            continue
        s0 = _extract_5slots(ws[0], sub_map)
        sm = _extract_5slots(ws[len(ws) // 2], sub_map)
        se = _extract_5slots(ws[-1], sub_map)
        d = data[sec][ln.folio]
        d["w0_p"].append(s0[0])
        d["mid_p"].append(sm[0])
        d["end_p"].append(se[0])
        d["w0_s"].append(s0[4])
        d["end_s"].append(se[4])

    out = {"experiment": "Exp452"}
    for s_idx, sec in enumerate(("Herbal_A_S1", "Balneo_S2")):
        fvals = list(data[sec].values())
        out[sec] = {
            "Left_w0_Prefix": _eval_pos([d["w0_p"] for d in fvals], CORE5_P, 4520 + s_idx * 10 + 1),
            "Medial_wMid_Prefix": _eval_pos([d["mid_p"] for d in fvals], CORE5_P, 4520 + s_idx * 10 + 2),
            "Right_wLast_Prefix": _eval_pos([d["end_p"] for d in fvals], CORE5_P, 4520 + s_idx * 10 + 3),
            "Left_w0_Suffix": _eval_pos([d["w0_s"] for d in fvals], None, 4520 + s_idx * 10 + 4),
            "Right_wLast_Suffix": _eval_pos([d["end_s"] for d in fvals], None, 4520 + s_idx * 10 + 5),
        }

    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp452 (Vertical Anti-Repetition: Left w0 vs Medial vs Right w_last) saved to {OUT_JSON}")
    for sec in ("Herbal_A_S1", "Balneo_S2"):
        print(f"  {sec}:")
        for k, v in out[sec].items():
            print(f"    {k:20s}: {v['obs_pct']:5.2f}% vs {v['null_pct']:5.2f}% ({v['ratio']:.2f}x, p_lt={v['perm_p_lt']:.4f})")
    return out


if __name__ == "__main__":
    run_exp452()
