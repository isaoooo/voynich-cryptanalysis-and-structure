#!/usr/bin/env python3
"""
Exp710 (Solid 1): Why Was Currier A's Strictly Interior Stem Order Negative (-0.275b) in Exp707?
================================================================================================
Exp707 found that removing line edges (w_0, w_{L-1}) collapsed MS 408's interior stem order
to -0.035b overall (-0.275b in Currier A, +0.051b in Currier B, vs Latin +0.62..+0.95b).

This experiment isolates the exact cause of the negative sign in Currier A by testing:
  1. Adjacent same-stem repetition rate (Observed vs Within-Line Shuffle ratio & z),
  2. Top-50 high-frequency stems ONLY (zero OOV sparsity; mapping all rare stems to <RARE>),
  3. Asymmetric train/test shuffle control (Train Intact -> Test Intact vs Train Intact -> Test Shuf).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp707_ms408_stem_order_edge_vs_interior_decomposition import wb_interior_only_ce


def analyze_interior_stems(name: str, lines: list[list[str]], seed: int = 710) -> dict:
    int_stems = [[ms_split(w)[0] for w in ln[1:-1]] for ln in lines if len(ln) >= 5]

    # 1. Adjacent exact same-stem repetition vs within-line shuffle
    def _adj_rep(seqs):
        rep, tot = 0, 0
        for ln in seqs:
            for i in range(len(ln) - 1):
                tot += 1
                if ln[i] == ln[i + 1]:
                    rep += 1
        return rep / max(1, tot)

    obs_rep = _adj_rep(int_stems)
    rng = np.random.default_rng(seed)
    sh_reps = [_adj_rep([list(rng.permutation(ln)) for ln in int_stems]) for _ in range(100)]
    mu_r, sd_r = float(np.mean(sh_reps)), float(np.std(sh_reps))
    rep_ratio = obs_rep / mu_r if mu_r > 1e-9 else 1.0
    rep_z = (obs_rep - mu_r) / sd_r if sd_r > 1e-9 else 0.0

    # 2. Asymmetric eval (Train Intact -> Test Shuf minus Test Intact) on FULL stems
    tr, te = int_stems[0::2], int_stems[1::2]
    h_ti_te = wb_interior_only_ce(tr, te)
    h_ti_ts = float(np.mean([wb_interior_only_ce(tr, [list(rng.permutation(x)) for x in te]) for _ in range(20)]))
    asym_full = round(h_ti_ts - h_ti_te, 4)

    # 3. Top-50 high-frequency stems ONLY (eliminates rare/OOV sparsity completely)
    top50 = {w for w, _ in Counter(w for ln in tr for w in ln).most_common(50)}
    tr50 = [[w if w in top50 else "<R>" for w in ln] for ln in tr]
    te50 = [[w if w in top50 else "<R>" for w in ln] for ln in te]
    h50_int = wb_interior_only_ce(tr50, te50)
    h50_sh_both = float(np.mean([wb_interior_only_ce([list(rng.permutation(x)) for x in tr50], [list(rng.permutation(x)) for x in te50]) for _ in range(20)]))
    h50_sh_te = float(np.mean([wb_interior_only_ce(tr50, [list(rng.permutation(x)) for x in te50]) for _ in range(20)]))

    return {
        "name": name,
        "n_lines": len(int_stems),
        "adj_same_stem_obs_pct": round(100.0 * obs_rep, 2),
        "adj_same_stem_shuf_pct": round(100.0 * mu_r, 2),
        "adj_same_stem_ratio": round(rep_ratio, 3),
        "adj_same_stem_z": round(rep_z, 2),
        "full_vocab_asym_order_bits": asym_full,
        "top50_sym_order_bits": round(h50_sh_both - h50_int, 4),
        "top50_asym_order_bits": round(h50_sh_te - h50_int, 4),
    }


def run_exp710() -> dict:
    print("=== Exp710: Diagnosing Currier A's Negative Interior Stem Order (-0.275b) ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    ms_all, ms_A, ms_B = [], [], []
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            ms_all.append(ws)
            if fol_dial.get(fol) == "A":
                ms_A.append(ws)
            elif fol_dial.get(fol) == "B":
                ms_B.append(ws)

    res = {
        "MS408_All": analyze_interior_stems("MS408_All", ms_all, seed=7101),
        "MS408_Currier_A": analyze_interior_stems("MS408_Currier_A", ms_A, seed=7102),
        "MS408_Currier_B": analyze_interior_stems("MS408_Currier_B", ms_B, seed=7103),
    }
    for k, v in res.items():
        print(
            f"  {k:16s}: adjRep={v['adj_same_stem_obs_pct']:.2f}% vs shuf {v['adj_same_stem_shuf_pct']:.2f}% "
            f"(rat={v['adj_same_stem_ratio']:.2f}, z={v['adj_same_stem_z']:+.2f}) | "
            f"AsymFull={v['full_vocab_asym_order_bits']:+.4f}b | Top50Sym={v['top50_sym_order_bits']:+.4f}b"
        )

    out = {
        "experiment": "Exp710_CurrierA_Negative_Interior_Stem_Order_Cause",
        "results": res,
        "summary": {
            "curA_adj_rep_ratio": res["MS408_Currier_A"]["adj_same_stem_ratio"],
            "curA_adj_rep_z": res["MS408_Currier_A"]["adj_same_stem_z"],
            "curA_top50_sym_bits": res["MS408_Currier_A"]["top50_sym_order_bits"],
            "curB_top50_sym_bits": res["MS408_Currier_B"]["top50_sym_order_bits"],
            "all_top50_sym_bits": res["MS408_All"]["top50_sym_order_bits"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp710_currierA_negative_interior_stem_order_cause.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp710()
