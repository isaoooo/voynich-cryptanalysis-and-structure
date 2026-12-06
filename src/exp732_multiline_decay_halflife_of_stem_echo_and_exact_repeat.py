#!/usr/bin/env python3
"""
Exp732 (Solid 2): Multi-Line Decay Curve & Half-Life of Stem Orthographic Echo & Exact Repeat
=============================================================================================
Exp729 discovered a double dissociation at physical line breaks: affixes reset 100%, whereas
stem orthographic echo retains 34-49% and exact repeat retains 58-91% into Line i+1.
Here we measure the full multi-line decay curve across dLine = 0, 1, 2, 3, 4, 5+ strictly
inside paragraphs (>= 6 lines) in Currier B and Currier A, computing exact line-order
permutation z-scores and the exponential half-life (in lines) of the scribe's stem memory!
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps
from exp723_currierB_sameline_pairs_orthographic_echo_vs_lexical_audit import is_ortho_close


def decay_curve(name: str, para_lines: dict[str, list[list[str]]], n_shuf: int = 80, seed: int = 732) -> dict:
    rng = np.random.default_rng(seed)
    ortho_cache: dict[tuple[str, str], int] = {}

    def fast_close(a: str, b: str) -> int:
        k = (a, b) if a <= b else (b, a)
        v = ortho_cache.get(k)
        if v is None:
            v = 1 if is_ortho_close(a, b) else 0
            ortho_cache[k] = v
        return v

    d0_c = d0_r = d0_t = 0
    para_mats = []
    for lns in para_lines.values():
        nL = len(lns)
        for li in lns:
            for a_idx in range(len(li)):
                for b_idx in range(a_idx + 1, len(li)):
                    a, b = li[a_idx], li[b_idx]
                    d0_t += 1
                    if a == b:
                        d0_r += 1
                    elif fast_close(a, b):
                        d0_c += 1
        mc = np.zeros((nL, nL), dtype=np.int64)
        mr = np.zeros((nL, nL), dtype=np.int64)
        mt = np.zeros((nL, nL), dtype=np.int64)
        for i in range(nL):
            li = lns[i]
            for j in range(i + 1, nL):
                lj = lns[j]
                cc = rr = tt = 0
                for a in li:
                    for b in lj:
                        tt += 1
                        if a == b:
                            rr += 1
                        elif fast_close(a, b):
                            cc += 1
                mc[i, j] = mc[j, i] = cc
                mr[i, j] = mr[j, i] = rr
                mt[i, j] = mt[j, i] = tt
        para_mats.append((nL, mc, mr, mt))

    def eval_lags(perms: list[np.ndarray]) -> tuple[dict[int, float], dict[int, float]]:
        # Lags 1, 2, 3, 4, 5 (5 means >=5)
        cc = {k: 0 for k in (1, 2, 3, 4, 5)}
        rr = {k: 0 for k in (1, 2, 3, 4, 5)}
        tt = {k: 0 for k in (1, 2, 3, 4, 5)}
        for (nL, mc, mr, mt), p in zip(para_mats, perms):
            for i in range(nL):
                pi = p[i]
                for j in range(i + 1, nL):
                    d = j - i
                    b = d if d < 5 else 5
                    pj = p[j]
                    cc[b] += int(mc[pi, pj])
                    rr[b] += int(mr[pi, pj])
                    tt[b] += int(mt[pi, pj])
        close_r = {0: 100.0 * d0_c / max(d0_t - d0_r, 1)}
        rep_r = {0: 100.0 * d0_r / max(d0_t, 1)}
        for b in (1, 2, 3, 4, 5):
            close_r[b] = 100.0 * cc[b] / max(tt[b] - rr[b], 1)
            rep_r[b] = 100.0 * rr[b] / max(tt[b], 1)
        return close_r, rep_r

    obs_c, obs_r = eval_lags([np.arange(nL) for nL, _, _, _ in para_mats])
    null_c = {b: [] for b in (1, 2, 3, 4)}
    null_r = {b: [] for b in (1, 2, 3, 4)}
    for _ in range(n_shuf):
        sc, sr = eval_lags([rng.permutation(nL) for nL, _, _, _ in para_mats])
        for b in (1, 2, 3, 4):
            null_c[b].append(sc[b] - sc[5])
            null_r[b].append(sr[b] - sr[5])

    lags_out = {}
    for b in (0, 1, 2, 3, 4, 5):
        exc_c = obs_c[b] - obs_c[5]
        exc_r = obs_r[b] - obs_r[5]
        if b in (1, 2, 3, 4):
            zc = (exc_c - float(np.mean(null_c[b]))) / max(float(np.std(null_c[b])), 1e-12)
            zr = (exc_r - float(np.mean(null_r[b]))) / max(float(np.std(null_r[b])), 1e-12)
            pc = (sum(1 for x in null_c[b] if x >= exc_c) + 1) / (n_shuf + 1)
            pr = (sum(1 for x in null_r[b] if x >= exc_r) + 1) / (n_shuf + 1)
        else:
            zc = zr = 0.0
            pc = pr = 1.0
        lags_out[f"d{b}" if b < 5 else "d5p"] = {
            "close_pct": round(obs_c[b], 3),
            "close_exc_pp": round(exc_c, 3),
            "close_z": round(float(zc), 2),
            "close_p": round(float(pc), 4),
            "rep_pct": round(obs_r[b], 3),
            "rep_exc_pp": round(exc_r, 3),
            "rep_z": round(float(zr), 2),
            "rep_p": round(float(pr), 4),
        }

    # Estimate half-life in lines from d0 -> d1 -> d2 excess decay
    e0_c = max(obs_c[0] - obs_c[5], 1e-6)
    e1_c = max(obs_c[1] - obs_c[5], 1e-6)
    hl_close = round(math.log(2.0) / max(math.log(e0_c / e1_c), 0.05), 2) if e1_c < e0_c else 10.0

    e0_r = max(obs_r[0] - obs_r[5], 1e-6)
    e2_r = max(obs_r[2] - obs_r[5], 1e-6)
    hl_rep = round(2.0 * math.log(2.0) / max(math.log(e0_r / e2_r), 0.05), 2) if e2_r < e0_r else 10.0

    print(
        f"  {name:10s} (n={len(para_lines):3d} paras>=6L): "
        f"Close exc d0={lags_out['d0']['close_exc_pp']:+.2f} d1={lags_out['d1']['close_exc_pp']:+.2f}(z={lags_out['d1']['close_z']:+.1f}) "
        f"d2={lags_out['d2']['close_exc_pp']:+.2f}(z={lags_out['d2']['close_z']:+.1f}) d3={lags_out['d3']['close_exc_pp']:+.2f}(z={lags_out['d3']['close_z']:+.1f}) | t1/2={hl_close:.2f}L"
    )
    print(
        f"             ExactRep exc d0={lags_out['d0']['rep_exc_pp']:+.2f} d1={lags_out['d1']['rep_exc_pp']:+.2f}(z={lags_out['d1']['rep_z']:+.1f}) "
        f"d2={lags_out['d2']['rep_exc_pp']:+.2f}(z={lags_out['d2']['rep_z']:+.1f}) d3={lags_out['d3']['rep_exc_pp']:+.2f}(z={lags_out['d3']['rep_z']:+.1f}) | t1/2={hl_rep:.2f}L"
    )
    return {
        "name": name,
        "n_paras_ge6lines": len(para_lines),
        "lags": lags_out,
        "halflife_lines_close": hl_close,
        "halflife_lines_rep": hl_rep,
    }


def run_exp732() -> dict:
    print("=== Exp732: Multi-Line Decay Curve & Half-Life of Stem Echo & Exact Repeat ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    para_A, para_B = defaultdict(list), defaultdict(list)
    for pid, fol, toks, seps in recs:
        d = fol_dial.get(fol)
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            st = [ms_split(w)[0] for w in ws[1:-1]]
            if d == "B":
                para_B[pid].append(st)
            elif d == "A":
                para_A[pid].append(st)
    para_B = {k: v for k, v in para_B.items() if len(v) >= 6}
    para_A = {k: v for k, v in para_A.items() if len(v) >= 6}

    rB = decay_curve("Currier_B", para_B, n_shuf=80, seed=7321)
    rA = decay_curve("Currier_A", para_A, n_shuf=80, seed=7322)

    out = {
        "experiment": "Exp732_MultiLine_Decay_HalfLife_of_Stem_Echo_and_Exact_Repeat",
        "results": {"Currier_B": rB, "Currier_A": rA},
        "summary": {
            "curB_halflife_close_lines": rB["halflife_lines_close"],
            "curB_halflife_rep_lines": rB["halflife_lines_rep"],
            "curB_d1_rep_z": rB["lags"]["d1"]["rep_z"],
            "curB_d2_rep_z": rB["lags"]["d2"]["rep_z"],
            "curB_d3_rep_z": rB["lags"]["d3"]["rep_z"],
            "curA_halflife_close_lines": rA["halflife_lines_close"],
            "curA_halflife_rep_lines": rA["halflife_lines_rep"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp732_multiline_decay_halflife_of_stem_echo_and_exact_repeat.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp732()
