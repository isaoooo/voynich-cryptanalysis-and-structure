#!/usr/bin/env python3
"""
Exp461: Horizontal (Inline w_i -> w_{i+1}) vs. Vertical (Left-Margin w0(k) -> w0(k+1))
Prefix Flow Showdown — Is the Clockwise Loop P:o -> P:qo -> P:ch -> P:o Vertical-Only
or Shared With Horizontal Syntax?

Tests on BOTH Herbal-A (Scribe 1) and Balneo (Scribe 2):
  1. Horizontal inline prefix lag-1 self-repetition (obs vs 1000x within-line shuffle).
  2. Horizontal inline directed pairwise asymmetry chi2 (vs 1000x line-reversal flip null)
     and the exact direction of the 3 loop edges (P:o->P:qo, P:qo->P:ch, P:ch->P:o).
  3. Direct Spearman correlation between Horizontal (inline) and Vertical (left-margin)
     10-pair directed net-flux vectors and 20-cell off-diagonal transition matrices!
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp461_horizontal_inline_vs_vertical_margin_directed_loop_comparison.json"
CORE5 = ["P:o", "P:ch", "P:sh", "P:d", "P:qo"]
CORE5_SET = set(CORE5)


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _bin_p(p: str) -> str:
    return p if p in CORE5_SET else "OTHER"


def _analyze_seqs(seqs: list[list[str]], seed: int) -> dict:
    # 1. Self-repeat rate (Core5)
    def _self_rep(gs):
        tot = hit = 0
        for g in gs:
            for i in range(len(g) - 1):
                if g[i] in CORE5_SET:
                    tot += 1
                    if g[i] == g[i + 1]:
                        hit += 1
        return hit / max(tot, 1)

    obs_sr = _self_rep(seqs)
    rng_s = random.Random(seed)
    sr_nulls = []
    for _ in range(1000):
        sh = []
        for g in seqs:
            g2 = list(g)
            rng_s.shuffle(g2)
            sh.append(g2)
        sr_nulls.append(_self_rep(sh))
    sr_nm = float(np.mean(sr_nulls))
    sr_p_lt = (1 + sum(x <= obs_sr + 1e-12 for x in sr_nulls)) / 1001.0

    # 2. Directed pairwise asymmetry
    def _flux(gs):
        tr = Counter()
        for g in gs:
            for i in range(len(g) - 1):
                a, b = g[i], g[i + 1]
                if a in CORE5_SET and b in CORE5_SET and a != b:
                    tr[(a, b)] += 1
        chi2 = 0.0
        norm_flux = {}
        for i in range(len(CORE5)):
            for j in range(i + 1, len(CORE5)):
                a, b = CORE5[i], CORE5[j]
                ab, ba = tr[(a, b)], tr[(b, a)]
                norm_flux[(a, b)] = (ab - ba) / max(ab + ba, 1)
                if ab + ba > 0:
                    chi2 += ((ab - ba) ** 2) / (ab + ba)
        return float(chi2), norm_flux, tr

    obs_chi2, obs_nflux, obs_tr = _flux(seqs)
    rng_f = random.Random(seed + 100)
    flip_nulls = []
    for _ in range(1000):
        rev = [list(reversed(g)) if rng_f.random() < 0.5 else list(g) for g in seqs]
        flip_nulls.append(_flux(rev)[0])
    p_dir = (1 + sum(x >= obs_chi2 - 1e-12 for x in flip_nulls)) / 1001.0

    return {
        "n_sequences": len(seqs),
        "self_repeat": {
            "obs_pct": round(obs_sr * 100.0, 2),
            "null_pct": round(sr_nm * 100.0, 2),
            "ratio": round(obs_sr / max(sr_nm, 1e-9), 3),
            "perm_p_lt": round(float(sr_p_lt), 4),
        },
        "directed_asymmetry": {
            "obs_chi2": round(obs_chi2, 3),
            "flip_null_mean_chi2": round(float(np.mean(flip_nulls)), 3),
            "perm_p_directed": round(float(p_dir), 4),
            "loop_edges": {
                "P:o->P:qo": {"fwd": int(obs_tr[("P:o", "P:qo")]), "rev": int(obs_tr[("P:qo", "P:o")])},
                "P:qo->P:ch": {"fwd": int(obs_tr[("P:qo", "P:ch")]), "rev": int(obs_tr[("P:ch", "P:qo")])},
                "P:ch->P:o": {"fwd": int(obs_tr[("P:ch", "P:o")]), "rev": int(obs_tr[("P:o", "P:ch")])},
            },
        },
        "_norm_flux": obs_nflux,
        "_trans": obs_tr,
    }


def run_exp461() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ha_vert, bal_vert = defaultdict(list), defaultdict(list)
    ha_horiz, bal_horiz = [], []

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4 or ln.is_para_start_line:
            continue
        ps = [_bin_p(_extract_5slots(w, sub_map)[0]) for w in ws]
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            ha_vert[ln.folio].append(ps[0])
            ha_horiz.append(ps)
        elif 75 <= fn <= 84 and str(ln.hand) == "2":
            bal_vert[ln.folio].append(ps[0])
            bal_horiz.append(ps)

    out = {"experiment": "Exp461"}
    off20 = [(a, b) for a in CORE5 for b in CORE5 if a != b]
    keys10 = [(CORE5[i], CORE5[j]) for i in range(len(CORE5)) for j in range(i + 1, len(CORE5))]

    for sec, v_dict, h_seqs, sd in (
        ("Herbal_A_S1", ha_vert, ha_horiz, 4610),
        ("Balneo_S2", bal_vert, bal_horiz, 4620),
    ):
        v_seqs = [g for f, g in sorted(v_dict.items()) if len(g) >= 5]
        v_res = _analyze_seqs(v_seqs, seed=sd)
        h_res = _analyze_seqs(h_seqs, seed=sd + 1)

        r20, p20 = spearmanr([v_res["_trans"][k] for k in off20], [h_res["_trans"][k] for k in off20])
        r10, p10 = spearmanr([v_res["_norm_flux"][k] for k in keys10], [h_res["_norm_flux"][k] for k in keys10])

        # Clean internal keys
        for d in (v_res, h_res):
            del d["_norm_flux"]
            del d["_trans"]

        out[sec] = {
            "vertical_left_margin": v_res,
            "horizontal_inline": h_res,
            "vertical_vs_horizontal_alignment": {
                "offdiag_20cell_spearman_r": round(float(r20), 4),
                "offdiag_20cell_p": float(p20),
                "directed_10flux_spearman_r": round(float(r10), 4),
                "directed_10flux_p": round(float(p10), 4),
            },
        }

    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp461 (Horizontal Inline vs Vertical Margin Prefix Flow) saved to {OUT_JSON}")
    for sec in ("Herbal_A_S1", "Balneo_S2"):
        d = out[sec]
        v = d["vertical_left_margin"]
        h = d["horizontal_inline"]
        al = d["vertical_vs_horizontal_alignment"]
        print(f"  {sec}:")
        print(f"    Vertical  self-rep={v['self_repeat']['ratio']:.2f}x (p={v['self_repeat']['perm_p_lt']}) | dir chi2={v['directed_asymmetry']['obs_chi2']:.2f} (p={v['directed_asymmetry']['perm_p_directed']})")
        print(f"      V loop: o->qo={v['directed_asymmetry']['loop_edges']['P:o->P:qo']} | qo->ch={v['directed_asymmetry']['loop_edges']['P:qo->P:ch']} | ch->o={v['directed_asymmetry']['loop_edges']['P:ch->P:o']}")
        print(f"    Horizontal self-rep={h['self_repeat']['ratio']:.2f}x (p={h['self_repeat']['perm_p_lt']}) | dir chi2={h['directed_asymmetry']['obs_chi2']:.2f} (p={h['directed_asymmetry']['perm_p_directed']})")
        print(f"      H loop: o->qo={h['directed_asymmetry']['loop_edges']['P:o->P:qo']} | qo->ch={h['directed_asymmetry']['loop_edges']['P:qo->P:ch']} | ch->o={h['directed_asymmetry']['loop_edges']['P:ch->P:o']}")
        print(f"    V vs H alignment: 20-cell r={al['offdiag_20cell_spearman_r']:+.4f} (p={al['offdiag_20cell_p']:.3e}) | 10-flux r={al['directed_10flux_spearman_r']:+.4f} (p={al['directed_10flux_p']:.4f})")
    return out


if __name__ == "__main__":
    run_exp461()
