#!/usr/bin/env python3
"""
Exp450 (450-Experiment Milestone): Codex-Wide Vertical Adjacent-Line Opening-Prefix
Anti-Repetition Scan Across ALL 5 Scribes & ALL 6 Major Sections!

Exp448 discovered that Herbal-A (Scribe 1) body lines anti-repeat opening prefixes 3.93x
(3.23% vs 12.71% null, p=0.0010). Is this conscious "never repeat the previous line's
opening prefix" rule ONLY Scribe 1's habit, OR is it a PAN-MANUSCRIPT rule obeyed by
Scribe 2 (Balneo), Scribe 3 (Q20 Recipes), Herbal-B, Pharma, and Astro/Cosmo?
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

OUT_JSON = ROOT / "results" / "exp450_450exp_milestone_codex_wide_vertical_antirepeat_by_scribe.json"
CORE5 = {"P:o", "P:ch", "P:sh", "P:d", "P:qo"}


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _eval_antirepeat(folio_seqs: list[list[str]], seed: int) -> dict:
    grps = [g for g in folio_seqs if len(g) >= 3]
    if not grps:
        return {"n_folios": 0, "n_pairs": 0, "obs_pct": 0.0, "null_pct": 0.0, "ratio": 1.0, "perm_p_lt": 1.0}

    def _rate(gs: list[list[str]]) -> tuple[float, float]:
        tot = hit = c5_tot = c5_hit = 0
        for g in gs:
            for i in range(len(g) - 1):
                tot += 1
                if g[i] == g[i + 1]:
                    hit += 1
                if g[i] in CORE5:
                    c5_tot += 1
                    if g[i] == g[i + 1]:
                        c5_hit += 1
        return hit / max(tot, 1), c5_hit / max(c5_tot, 1)

    obs_all, obs_c5 = _rate(grps)
    rng = random.Random(seed)
    null_all, null_c5 = [], []
    for _ in range(1000):
        g_sh = []
        for g in grps:
            g2 = list(g)
            rng.shuffle(g2)
            g_sh.append(g2)
        na, nc = _rate(g_sh)
        null_all.append(na)
        null_c5.append(nc)

    p_all_lt = (1 + sum(x <= obs_all + 1e-12 for x in null_all)) / 1001.0
    p_c5_lt = (1 + sum(x <= obs_c5 + 1e-12 for x in null_c5)) / 1001.0
    return {
        "n_folios": len(grps),
        "n_adj_pairs": sum(len(g) - 1 for g in grps),
        "all_prefix_obs_pct": round(obs_all * 100.0, 2),
        "all_prefix_null_pct": round(float(np.mean(null_all)) * 100.0, 2),
        "all_prefix_ratio": round(obs_all / max(float(np.mean(null_all)), 1e-9), 3),
        "all_prefix_perm_p_lt": round(float(p_all_lt), 4),
        "core5_obs_pct": round(obs_c5 * 100.0, 2),
        "core5_null_pct": round(float(np.mean(null_c5)) * 100.0, 2),
        "core5_ratio": round(obs_c5 / max(float(np.mean(null_c5)), 1e-9), 3),
        "core5_perm_p_lt": round(float(p_c5_lt), 4),
    }


def run_exp450() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    sec_folios = defaultdict(lambda: defaultdict(list))
    scribe_folios = defaultdict(lambda: defaultdict(list))

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4 or ln.is_para_start_line:
            continue
        p0 = _extract_5slots(ws[0], sub_map)[0]
        hand = str(ln.hand or "?")
        if hand in ("1", "2", "3", "4", "5"):
            scribe_folios[f"Scribe_{hand}"][ln.folio].append(p0)
        if 103 <= fn <= 116:
            sec_folios["Q20_Recipes_B"][ln.folio].append(p0)
        elif 75 <= fn <= 84:
            sec_folios["Balneo_B"][ln.folio].append(p0)
        elif ln.section == "H" and str(ln.language) == "B":
            sec_folios["Herbal_B"][ln.folio].append(p0)
        elif ln.section == "H" and str(ln.language) == "A":
            sec_folios["Herbal_A"][ln.folio].append(p0)
        elif 88 <= fn <= 102:
            sec_folios["Pharma_Prose_A"][ln.folio].append(p0)
        elif ln.section in ("A", "C", "Z"):
            sec_folios["Astro_Cosmo_Prose"][ln.folio].append(p0)

    sec_out = {}
    for idx, sec in enumerate(["Herbal_A", "Herbal_B", "Balneo_B", "Q20_Recipes_B", "Pharma_Prose_A", "Astro_Cosmo_Prose"]):
        sec_out[sec] = _eval_antirepeat(list(sec_folios[sec].values()), seed=4500 + idx)

    scribe_out = {}
    for idx, sc in enumerate(["Scribe_1", "Scribe_2", "Scribe_3", "Scribe_4", "Scribe_5"]):
        scribe_out[sc] = _eval_antirepeat(list(scribe_folios[sc].values()), seed=4550 + idx)

    n_sec_sig = sum(1 for d in sec_out.values() if d["core5_perm_p_lt"] < 0.05)
    n_scr_sig = sum(1 for d in scribe_out.values() if d["core5_perm_p_lt"] < 0.05)

    result = {
        "experiment": "Exp450",
        "n_sections_antirepeat_sig_lt005": f"{n_sec_sig}/{len(sec_out)}",
        "n_scribes_antirepeat_sig_lt005": f"{n_scr_sig}/{len(scribe_out)}",
        "by_section": sec_out,
        "by_scribe": scribe_out,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp450 (450-Exp Milestone: Codex-Wide Vertical Prefix Anti-Repetition by Section & Scribe) saved to {OUT_JSON}")
    print(f"  Sections sig (<0.05): {n_sec_sig}/{len(sec_out)} | Scribes sig (<0.05): {n_scr_sig}/{len(scribe_out)}")
    for sec, d in sec_out.items():
        print(f"    {sec:18s}: core5={d['core5_obs_pct']:5.2f}% vs {d['core5_null_pct']:5.2f}% ({d['core5_ratio']:.2f}x, p_lt={d['core5_perm_p_lt']:.4f})")
    for sc, d in scribe_out.items():
        print(f"    {sc:18s}: core5={d['core5_obs_pct']:5.2f}% vs {d['core5_null_pct']:5.2f}% ({d['core5_ratio']:.2f}x, p_lt={d['core5_perm_p_lt']:.4f})")
    return result


if __name__ == "__main__":
    run_exp450()
