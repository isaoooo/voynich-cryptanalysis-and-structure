#!/usr/bin/env python3
"""
Exp453: Vertical Memory Depth of the Left-Margin (w0) Anti-Repetition Rule —
Lag-1 (line i -> i+1) vs. Lag-2 (i -> i+2) vs. Lag-3 (i -> i+3) vs. Lag-4!

Tests on BOTH Herbal-A (Scribe 1) and Balneo (Scribe 2) body lines whether the scribe's
vertical prefix avoidance is:
  - Pure Lag-1 visual inhibition (only avoids the immediately preceding line, flat at lag-2..4), OR
  - Oscillatory / periodic (rebounds > 1.0x at lag-2!), OR
  - Multi-line memory (suppresses repeats across lag-1 AND lag-2)!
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

OUT_JSON = ROOT / "results" / "exp453_vertical_antirepeat_lag1_vs_lag2_vs_lag3_memory_decay.json"
CORE5_P = {"P:o", "P:ch", "P:sh", "P:d", "P:qo"}


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _eval_lags(folio_seqs: list[list[str]], seed: int) -> dict:
    grps = [g for g in folio_seqs if len(g) >= 5]

    def _lag_rates(gs: list[list[str]]) -> list[float]:
        out = []
        for lag in range(1, 5):
            tot = hit = 0
            for g in gs:
                for i in range(len(g) - lag):
                    if g[i] in CORE5_P:
                        tot += 1
                        if g[i] == g[i + lag]:
                            hit += 1
            out.append(hit / max(tot, 1))
        return out

    obs = _lag_rates(grps)
    rng = random.Random(seed)
    nulls = []
    for _ in range(1000):
        g_sh = []
        for g in grps:
            g2 = list(g)
            rng.shuffle(g2)
            g_sh.append(g2)
        nulls.append(_lag_rates(g_sh))
    nulls = np.array(nulls)

    res = {}
    for k in range(4):
        n_mean = float(np.mean(nulls[:, k]))
        p_lt = (1 + sum(x <= obs[k] + 1e-12 for x in nulls[:, k])) / 1001.0
        p_gt = (1 + sum(x >= obs[k] - 1e-12 for x in nulls[:, k])) / 1001.0
        res[f"lag_{k + 1}"] = {
            "obs_pct": round(obs[k] * 100.0, 2),
            "null_pct": round(n_mean * 100.0, 2),
            "ratio": round(obs[k] / max(n_mean, 1e-9), 3),
            "perm_p_lt_antirepeat": round(float(p_lt), 4),
            "perm_p_gt_rebound": round(float(p_gt), 4),
        }
    return res


def run_exp453() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ha_f, bal_f = defaultdict(list), defaultdict(list)
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4 or ln.is_para_start_line:
            continue
        p0 = _extract_5slots(ws[0], sub_map)[0]
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            ha_f[ln.folio].append(p0)
        elif 75 <= fn <= 84 and str(ln.hand) == "2":
            bal_f[ln.folio].append(p0)

    result = {
        "experiment": "Exp453",
        "Herbal_A_S1": _eval_lags(list(ha_f.values()), seed=4531),
        "Balneo_S2": _eval_lags(list(bal_f.values()), seed=4532),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp453 (Vertical Left-Margin Memory Depth: Lag-1..Lag-4) saved to {OUT_JSON}")
    for sec in ("Herbal_A_S1", "Balneo_S2"):
        print(f"  {sec}:")
        for lag, d in result[sec].items():
            print(f"    {lag}: {d['obs_pct']:5.2f}% vs {d['null_pct']:5.2f}% ({d['ratio']:.2f}x | p_lt={d['perm_p_lt_antirepeat']:.4f}, p_gt={d['perm_p_gt_rebound']:.4f})")
    return result


if __name__ == "__main__":
    run_exp453()
