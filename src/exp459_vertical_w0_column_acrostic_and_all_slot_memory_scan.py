#!/usr/bin/env python3
"""
Exp459: Treating the Left-Margin w0 Column as an Autonomous Vertical Stream —
All 5 Dials (P, G, V, RF, S), Peeled-Root Vertical Continuity & Vertical Acrostic Entropy!

Tests on Herbal-A (Scribe 1) and Balneo (Scribe 2) body lines:
  1. All 5 dials down the left-margin w0 column (Prefix P, Gallows G, Vowel V,
     Root-Final RF, Suffix S): which dials anti-repeat, which are neutral, and
     which repeat vertically? (1000x within-folio shuffle)
  2. Peeled-Root Vertical Continuity: stripping the rotating prefix from w0,
     do adjacent lines share the same peeled root MORE or LESS than chance?
  3. Vertical First-Letter Acrostic Test: reading the 1st character of every line
     vertically down each folio, compare its character IoC and bigram H2 against
     random within-folio line shuffles.
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp459_vertical_w0_column_acrostic_and_all_slot_memory_scan.json"
PREFIXES = ("qok", "qot", "qo", "ch", "sh", "ok", "ot", "ol", "or", "da", "yk", "yt", "o", "d", "y", "s")


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _strip_prefix(w: str) -> str:
    for p in ("qo", "ch", "sh", "o", "d", "y", "s"):
        if w.startswith(p) and len(w) > len(p) + 1:
            return w[len(p):]
    return w


def _eval_repeat(grps: list[list[str]], seed: int, skip_vals: set[str] = None) -> dict:
    skip_vals = skip_vals or set()
    gs = [g for g in grps if len(g) >= 4]

    def _rate(seqs):
        tot = hit = 0
        for g in seqs:
            for i in range(len(g) - 1):
                if g[i] not in skip_vals and g[i + 1] not in skip_vals:
                    tot += 1
                    if g[i] == g[i + 1]:
                        hit += 1
        return hit / max(tot, 1), tot

    obs, n_pairs = _rate(gs)
    rng = random.Random(seed)
    nulls = []
    for _ in range(1000):
        sh = []
        for g in gs:
            g2 = list(g)
            rng.shuffle(g2)
            sh.append(g2)
        nulls.append(_rate(sh)[0])
    arr = np.array(nulls)
    nm = float(np.mean(arr))
    p_lt = (1 + sum(x <= obs + 1e-12 for x in arr)) / 1001.0
    p_gt = (1 + sum(x >= obs - 1e-12 for x in arr)) / 1001.0
    return {
        "n_pairs": n_pairs,
        "obs_pct": round(obs * 100.0, 2),
        "null_pct": round(nm * 100.0, 2),
        "ratio": round(obs / max(nm, 1e-9), 3),
        "perm_p_lt": round(float(p_lt), 4),
        "perm_p_gt": round(float(p_gt), 4),
    }


def _vertical_h2(grps: list[list[str]]) -> float:
    bg = Counter()
    uni = Counter()
    for g in grps:
        for i in range(len(g) - 1):
            a, b = g[i], g[i + 1]
            bg[(a, b)] += 1
            uni[a] += 1
    tot = sum(bg.values())
    if tot == 0:
        return 0.0
    h2 = 0.0
    for (a, b), c in bg.items():
        h2 -= (c / tot) * math.log2(c / uni[a])
    return float(h2)


def _eval_section(folio_words: dict[str, list[tuple[str, tuple]]], seed_base: int) -> dict:
    dial_names = ["D1_Prefix", "D2_Gallows", "D3_Vowel", "D4_RootFinal", "D5_Suffix"]
    dials_out = {}
    for di, dname in enumerate(dial_names):
        seqs = [[slots[di] for _, slots in rows] for _, rows in sorted(folio_words.items())]
        skip = {"G:none"} if di == 1 else set()
        dials_out[dname] = _eval_repeat(seqs, seed=seed_base + di, skip_vals=skip)

    # Peeled root (strip prefix) adjacent repeat
    root_seqs = [[_strip_prefix(w) for w, _ in rows] for _, rows in sorted(folio_words.items())]
    peeled_root_res = _eval_repeat(root_seqs, seed=seed_base + 10)

    # Vertical 1st-character H2 vs within-folio shuffle
    ch_seqs = [[w[0] for w, _ in rows] for _, rows in sorted(folio_words.items()) if len(rows) >= 4]
    obs_h2 = _vertical_h2(ch_seqs)
    rng = random.Random(seed_base + 20)
    null_h2s = []
    for _ in range(1000):
        sh = []
        for g in ch_seqs:
            g2 = list(g)
            rng.shuffle(g2)
            sh.append(g2)
        null_h2s.append(_vertical_h2(sh))
    p_h2_lt = (1 + sum(x <= obs_h2 + 1e-12 for x in null_h2s)) / 1001.0
    p_h2_gt = (1 + sum(x >= obs_h2 - 1e-12 for x in null_h2s)) / 1001.0

    # Vertical 1st-char IoC
    all_c = [c for g in ch_seqs for c in g]
    n_c = len(all_c)
    cc = Counter(all_c)
    ioc = sum(v * (v - 1) for v in cc.values()) / max(n_c * (n_c - 1), 1)

    return {
        "n_folios": len(ch_seqs),
        "all_5_dials_vertical_lag1": dials_out,
        "peeled_root_vertical_lag1": peeled_root_res,
        "vertical_first_char_acrostic": {
            "vertical_IoC": round(float(ioc), 4),
            "obs_bigram_H2_bits": round(obs_h2, 4),
            "shuffle_null_H2_bits": round(float(np.mean(null_h2s)), 4),
            "delta_H2_bits": round(obs_h2 - float(np.mean(null_h2s)), 4),
            "perm_p_H2_lt_structured": round(float(p_h2_lt), 4),
            "perm_p_H2_gt_antirepeat": round(float(p_h2_gt), 4),
        },
    }


def run_exp459() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ha_f, bal_f = defaultdict(list), defaultdict(list)
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4 or ln.is_para_start_line:
            continue
        w0 = ws[0]
        slots = _extract_5slots(w0, sub_map)
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            ha_f[ln.folio].append((w0, slots))
        elif 75 <= fn <= 84 and str(ln.hand) == "2":
            bal_f[ln.folio].append((w0, slots))

    result = {
        "experiment": "Exp459",
        "Herbal_A_S1": _eval_section(ha_f, seed_base=4590),
        "Balneo_S2": _eval_section(bal_f, seed_base=4690),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp459 (Vertical w0 Column 5-Dial & Acrostic Scan) saved to {OUT_JSON}")
    for sec in ("Herbal_A_S1", "Balneo_S2"):
        d = result[sec]
        print(f"  {sec}:")
        for dn, dv in d["all_5_dials_vertical_lag1"].items():
            print(f"    {dn:13s}: {dv['obs_pct']:5.2f}% vs {dv['null_pct']:5.2f}% ({dv['ratio']:.2f}x | p_lt={dv['perm_p_lt']:.4f}, p_gt={dv['perm_p_gt']:.4f})")
        pr = d["peeled_root_vertical_lag1"]
        print(f"    Peeled_Root  : {pr['obs_pct']:5.2f}% vs {pr['null_pct']:5.2f}% ({pr['ratio']:.2f}x | p_lt={pr['perm_p_lt']:.4f}, p_gt={pr['perm_p_gt']:.4f})")
        ac = d["vertical_first_char_acrostic"]
        print(f"    Acrostic 1stC: IoC={ac['vertical_IoC']:.4f} | H2={ac['obs_bigram_H2_bits']:.4f}b vs null={ac['shuffle_null_H2_bits']:.4f}b (delta={ac['delta_H2_bits']:+.4f}b, p_lt={ac['perm_p_H2_lt_structured']:.4f})")
    return result


if __name__ == "__main__":
    run_exp459()
