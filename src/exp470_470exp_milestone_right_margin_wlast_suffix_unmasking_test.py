#!/usr/bin/env python3
"""
Exp470 (470-Experiment Milestone): Unmasking the Right Margin (wLast) —
Does Peeling Line-Closing Suffixes (-m, -g, -y, -r, -l, -n, -in, -dy, -ey, -ol, -or)
Collapse wLast Hapaxes and Unmask Same-Folio Stems Across All 3 Major Sections?

Tests on Herbal-A (S1), Balneo (S2), and Q20 Recipes (S3):
  1. Global Hapax Collapse: What % of wLast global hapaxes ending in -m/-g or common
     line-closing suffixes collapse onto attested (freq >= 2) corpus words when stripped,
     compared to wMid global hapaxes?
  2. Strictly Unmasked Same-Folio Stem Echo (mirroring Exp467):
     For wLast words that NEVER appear raw anywhere in their own folio's interior
     (w0..wLast-1), when we peel the closing suffix, does the unmasked stem echo inside
     its OWN folio's interior above 1000x cross-folio shuffled null?
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp470_470exp_milestone_right_margin_wlast_suffix_unmasking_test.json"
CLOSE_SUFS = ("aiin", "edy", "ain", "iin", "ey", "dy", "ol", "or", "al", "ar", "in", "am", "om", "ym", "m", "g", "y", "r", "l", "n", "s")


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _peel_closing_suffix(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return w[:-len(s)]
    return w


def _eval_section(folio_wlast: dict[str, list[str]], folio_int: dict[str, set[str]], attested_ge2: set[str], global_wc: Counter, seed: int) -> dict:
    folios = sorted(f for f in folio_wlast if len(folio_wlast[f]) >= 3 and len(folio_int[f]) >= 10)
    int_peeled = {f: {_peel_closing_suffix(w) for w in folio_int[f]} for f in folios}

    # 1. Global hapax collapse of wLast (especially -m/-g endings!)
    wlast_all = [w for f in folios for w in folio_wlast[f]]
    wlast_hap = [w for w in wlast_all if global_wc[w] == 1]
    mg_hap = [w for w in wlast_hap if w.endswith(("m", "g"))]

    # Test collapsing -m/-g by replacing final m/g with {r, l, n, y, ""}
    mg_collapse = 0
    mg_examples = []
    for w in mg_hap:
        base = w[:-1]
        cands = [base + rep for rep in ("", "r", "l", "n", "y", "s")]
        hit = next((c for c in cands if c in attested_ge2), None)
        if hit:
            mg_collapse += 1
            if len(mg_examples) < 8:
                mg_examples.append(f"{w}->{hit}")

    # General suffix peel collapse of all wLast hapaxes onto attested words (or stems of attested words)
    all_hap_collapse = sum(1 for w in wlast_hap if _peel_closing_suffix(w) in attested_ge2)

    # 2. Strictly unmasked same-folio stem echo (1000x cross-folio shuffle)
    def _rates(f_order_int):
        raw_h = raw_t = 0
        unm_h = unm_t = 0
        for f, fi in zip(folios, f_order_int):
            b_raw = folio_int[fi]
            b_pl = int_peeled[fi]
            for w in folio_wlast[f]:
                raw_t += 1
                if w in b_raw:
                    raw_h += 1
                else:
                    pl = _peel_closing_suffix(w)
                    if pl != w and len(pl) >= 3:
                        unm_t += 1
                        if pl in b_pl:
                            unm_h += 1
        return raw_h / max(raw_t, 1), unm_h / max(unm_t, 1), raw_t, unm_t

    obs_raw, obs_unm, n_raw, n_unm = _rates(folios)
    rng = random.Random(seed)
    null_raw, null_unm = [], []
    for _ in range(1000):
        fi_sh = list(folios)
        rng.shuffle(fi_sh)
        nr, nu, _, _ = _rates(fi_sh)
        null_raw.append(nr)
        null_unm.append(nu)

    nr_m, nu_m = float(np.mean(null_raw)), float(np.mean(null_unm))
    p_raw = (1 + sum(x >= obs_raw - 1e-12 for x in null_raw)) / 1001.0
    p_unm = (1 + sum(x >= obs_unm - 1e-12 for x in null_unm)) / 1001.0

    return {
        "n_folios": len(folios),
        "wLast_hapax_collapse": {
            "n_wLast_hapaxes": len(wlast_hap),
            "n_mg_hapaxes": len(mg_hap),
            "mg_swap_collapse_pct": round(100.0 * mg_collapse / max(len(mg_hap), 1), 2),
            "mg_examples": mg_examples,
            "general_peel_to_attested_pct": round(100.0 * all_hap_collapse / max(len(wlast_hap), 1), 2),
        },
        "raw_wLast_same_folio_echo": {
            "n_wLast": n_raw,
            "obs_pct": round(obs_raw * 100.0, 2),
            "cross_folio_null_pct": round(nr_m * 100.0, 2),
            "ratio": round(obs_raw / max(nr_m, 1e-9), 3),
            "perm_p_gt": round(float(p_raw), 4),
        },
        "strictly_unmasked_peeled_wLast_same_folio_echo": {
            "n_unmasked_wLast": n_unm,
            "obs_pct": round(obs_unm * 100.0, 2),
            "cross_folio_null_pct": round(nu_m * 100.0, 2),
            "ratio": round(obs_unm / max(nu_m, 1e-9), 3),
            "perm_p_gt": round(float(p_unm), 4),
        },
    }


def run_exp470() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    global_wc = Counter(t.word for ln in lines_obj for t in ln.tokens)
    attested_ge2 = {w for w, c in global_wc.items() if c >= 2}

    sec_wl = {"Herbal_A_S1": defaultdict(list), "Balneo_S2": defaultdict(list), "Q20_Recipes_S3": defaultdict(list)}
    sec_in = {"Herbal_A_S1": defaultdict(set), "Balneo_S2": defaultdict(set), "Q20_Recipes_S3": defaultdict(set)}

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4 or ln.is_para_start_line:
            continue
        sec = None
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            sec = "Herbal_A_S1"
        elif 75 <= fn <= 84 and str(ln.hand) == "2":
            sec = "Balneo_S2"
        elif 103 <= fn <= 116 and str(ln.hand) == "3":
            sec = "Q20_Recipes_S3"
        if sec:
            sec_wl[sec][ln.folio].append(ws[-1])
            for w in ws[:-1]:
                sec_in[sec][ln.folio].add(w)

    result = {
        "experiment": "Exp470",
        "Herbal_A_S1": _eval_section(sec_wl["Herbal_A_S1"], sec_in["Herbal_A_S1"], attested_ge2, global_wc, seed=4701),
        "Balneo_S2": _eval_section(sec_wl["Balneo_S2"], sec_in["Balneo_S2"], attested_ge2, global_wc, seed=4702),
        "Q20_Recipes_S3": _eval_section(sec_wl["Q20_Recipes_S3"], sec_in["Q20_Recipes_S3"], attested_ge2, global_wc, seed=4703),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp470 (470-Exp Milestone: Right-Margin wLast Unmasking) saved to {OUT_JSON}")
    for sec in ("Herbal_A_S1", "Balneo_S2", "Q20_Recipes_S3"):
        d = result[sec]
        hc = d["wLast_hapax_collapse"]
        un = d["strictly_unmasked_peeled_wLast_same_folio_echo"]
        rw = d["raw_wLast_same_folio_echo"]
        print(f"  {sec:15s}: -m/-g collapse={hc['mg_swap_collapse_pct']:5.1f}% (n={hc['n_mg_hapaxes']}) | Raw={rw['ratio']:.2f}x (p={rw['perm_p_gt']:.4f}) | Unmasked Peel={un['obs_pct']:5.2f}% vs {un['cross_folio_null_pct']:5.2f}% ({un['ratio']:.2f}x, p={un['perm_p_gt']:.4f})")
    return result


if __name__ == "__main__":
    run_exp470()
