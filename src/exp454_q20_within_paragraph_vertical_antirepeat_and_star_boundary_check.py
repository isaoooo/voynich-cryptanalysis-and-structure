#!/usr/bin/env python3
"""
Exp454: Why Did Q20 Recipes (Scribe 3) Show No Vertical Anti-Repetition in Exp450?
Strict Within-Paragraph & Across-Starred-Recipe Boundary Audit on f103r-f116r!

Tests 3 mutually exclusive hypotheses on Quire-20 (f103r-f116r):
  1. Strictly WITHIN the same starred recipe paragraph (body lines only, >= 3 body lines):
     Does Scribe 3 avoid repeating w0 prefixes inside a single recipe, or is it truly null?
  2. Across consecutive STARRED RECIPE OPENERS (P0_w0 of recipe k vs P0_w0 of recipe k+1 on
     the same folio): Does Scribe 3 avoid starting two consecutive recipes with the same
     gallows / prefix?
  3. Direct comparison of Q20 Scribe 3 vs Balneo Scribe 2 STRICTLY within-paragraph!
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

OUT_JSON = ROOT / "results" / "exp454_q20_within_paragraph_vertical_antirepeat_and_star_boundary_check.json"
CORE5_P = {"P:o", "P:ch", "P:sh", "P:d", "P:qo"}


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _eval_grps(grps: list[list[str]], filter_set: set[str] | None, seed: int) -> dict:
    valid = [g for g in grps if len(g) >= 2]
    if not valid:
        return {"n_groups": 0, "n_pairs": 0, "obs_pct": 0.0, "null_pct": 0.0, "ratio": 1.0, "perm_p_lt": 1.0}

    def _rate(gs: list[list[str]]) -> float:
        tot = hit = 0
        for g in gs:
            for i in range(len(g) - 1):
                if filter_set is None or g[i] in filter_set:
                    tot += 1
                    if g[i] == g[i + 1]:
                        hit += 1
        return hit / max(tot, 1)

    obs = _rate(valid)
    rng = random.Random(seed)
    nulls = []
    # Note: for groups of size 2, within-group shuffle is invariant; so also pool-shuffle within folio!
    # Here we filter valid >= 3 for strict within-group shuffle.
    valid3 = [g for g in grps if len(g) >= 3]
    obs3 = _rate(valid3)
    for _ in range(1000):
        g_sh = []
        for g in valid3:
            g2 = list(g)
            rng.shuffle(g2)
            g_sh.append(g2)
        nulls.append(_rate(g_sh))
    p_lt = (1 + sum(x <= obs3 + 1e-12 for x in nulls)) / 1001.0
    return {
        "n_groups_ge3": len(valid3),
        "n_adj_pairs_ge3": sum(len(g) - 1 for g in valid3),
        "obs_pct": round(obs3 * 100.0, 2),
        "null_pct": round(float(np.mean(nulls)) * 100.0, 2),
        "ratio": round(obs3 / max(float(np.mean(nulls)), 1e-9), 3),
        "perm_p_lt": round(float(p_lt), 4),
    }


def run_exp454() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    q20_paras_body = []
    bal_paras_body = []
    q20_p0_pref_by_f = defaultdict(list)
    q20_p0_gal_by_f = defaultdict(list)

    cur_q20, cur_bal = [], []
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4:
            continue
        p0, g0, _, _, _ = _extract_5slots(ws[0], sub_map)
        if 103 <= fn <= 116:
            if ln.is_para_start_line:
                if cur_q20:
                    q20_paras_body.append(cur_q20)
                    cur_q20 = []
                q20_p0_pref_by_f[ln.folio].append(p0)
                q20_p0_gal_by_f[ln.folio].append(g0)
            else:
                cur_q20.append(p0)
        elif 75 <= fn <= 84:
            if ln.is_para_start_line:
                if cur_bal:
                    bal_paras_body.append(cur_bal)
                    cur_bal = []
            else:
                cur_bal.append(p0)
    if cur_q20:
        q20_paras_body.append(cur_q20)
    if cur_bal:
        bal_paras_body.append(cur_bal)

    result = {
        "experiment": "Exp454",
        "Q20_within_paragraph_body_core5": _eval_grps(q20_paras_body, CORE5_P, seed=4541),
        "Balneo_within_paragraph_body_core5": _eval_grps(bal_paras_body, CORE5_P, seed=4542),
        "Q20_consecutive_recipe_P0_prefix": _eval_grps(list(q20_p0_pref_by_f.values()), None, seed=4543),
        "Q20_consecutive_recipe_P0_gallows": _eval_grps(list(q20_p0_gal_by_f.values()), None, seed=4544),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp454 (Q20 Within-Paragraph & Recipe-Opener Vertical Anti-Repetition Audit) saved to {OUT_JSON}")
    for k, v in result.items():
        if k == "experiment":
            continue
        print(f"  {k:36s}: {v['obs_pct']:5.2f}% vs {v['null_pct']:5.2f}% ({v['ratio']:.2f}x, p_lt={v['perm_p_lt']:.4f}, n_grp={v['n_groups_ge3']})")
    return result


if __name__ == "__main__":
    run_exp454()
