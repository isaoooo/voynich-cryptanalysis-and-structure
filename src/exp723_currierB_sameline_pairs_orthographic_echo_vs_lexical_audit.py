#!/usr/bin/env python3
"""
Exp723 (Solid 2): Are Currier-B Same-Line Stem Pairs Orthographic Echo or Lexical?
==================================================================================
Exp719 found blind Odd->Even replication of Currier B same-line stem pairs (r=+0.273,
p=6.9e-14), but the top pairs included orthographically close stems like pch+p & pch+fch.
This experiment partitions all 727 shared pairs into Orthographically Close (Levenshtein<=2
or shared 2-char prefix) vs Strictly Distant (Lev>=3 and no shared 2-char prefix), and
reruns Exp716's within-paragraph permutation test excluding all Lev<=2 pairs!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps
from exp719_currierB_within_para_sameline_top_stem_pairs import build_sameline_loglift


def lev_dist(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def is_ortho_close(a: str, b: str) -> bool:
    if lev_dist(a, b) <= 2:
        return True
    if len(a) >= 2 and len(b) >= 2 and a[:2] == b[:2]:
        return True
    return False


def distant_sameline_excess(para_lines: dict[str, list[list[str]]], top_set: set[str], n_shuf: int = 80, seed: int = 723) -> dict:
    rng = np.random.default_rng(seed)

    def score_distant(pl: dict[str, list[list[str]]]) -> float:
        pair_c = Counter()
        marg_c = Counter()
        n_lns = 0
        for lns in pl.values():
            for ln in lns:
                u = sorted({w for w in ln if w in top_set})
                if len(u) < 2:
                    continue
                n_lns += 1
                for w in u:
                    marg_c[w] += 1
                for i in range(len(u)):
                    for j in range(i + 1, len(u)):
                        if not is_ortho_close(u[i], u[j]):
                            pair_c[(u[i], u[j])] += 1
        vals = []
        for (a, b), c in pair_c.items():
            exp = marg_c[a] * marg_c[b] / max(n_lns, 1)
            if exp >= 2.0:
                vals.append(np.log2((c + 0.5) / (exp + 0.5)))
        return float(np.mean(vals)) if vals else 0.0

    obs = score_distant(para_lines)
    nulls = []
    for _ in range(n_shuf):
        sh_pl = {}
        for pid, lns in para_lines.items():
            lens = [len(ln) for ln in lns]
            pool = [w for ln in lns for w in ln]
            rng.shuffle(pool)
            out_lns, idx = [], 0
            for L in lens:
                out_lns.append(pool[idx : idx + L])
                idx += L
            sh_pl[pid] = out_lns
        nulls.append(score_distant(sh_pl))
    mu, sd = float(np.mean(nulls)), float(np.std(nulls))
    z = (obs - mu) / sd if sd > 1e-12 else 0.0
    p = (sum(1 for x in nulls if x >= obs) + 1) / (n_shuf + 1)
    return {"obs": round(obs, 4), "null_mean": round(mu, 4), "excess": round(obs - mu, 4), "perm_z": round(float(z), 2), "perm_p": round(float(p), 4)}


def run_exp723() -> dict:
    print("=== Exp723: Currier-B Same-Line Pairs — Orthographic Echo vs Strictly Distant Stems ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    fols_B = sorted({fol for _, fol, _, _ in recs if fol_dial.get(fol) == "B"})
    odd_B = {f for i, f in enumerate(fols_B) if i % 2 == 0}

    lns_all, lns_odd, lns_even = [], [], []
    para_B = defaultdict(list)
    for pid, fol, toks, seps in recs:
        if fol_dial.get(fol) != "B":
            continue
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            st = [ms_split(w)[0] for w in ws[1:-1]]
            lns_all.append(st)
            (lns_odd if fol in odd_B else lns_even).append(st)
            para_B[pid].append(st)
    para_B = {k: v for k, v in para_B.items() if len(v) >= 2}

    top45 = [w for w, _ in Counter(w for ln in lns_all for w in ln).most_common(45)]
    ll_all = build_sameline_loglift(lns_all, top45, min_exp=3.0)
    ll_odd = build_sameline_loglift(lns_odd, top45, min_exp=1.5)
    ll_even = build_sameline_loglift(lns_even, top45, min_exp=1.5)
    shared = sorted(set(ll_odd.keys()) & set(ll_even.keys()))

    close_pairs = [k for k in shared if is_ortho_close(k[0], k[1])]
    dist_pairs = [k for k in shared if not is_ortho_close(k[0], k[1])]

    r_close, p_close = spearmanr([ll_odd[k] for k in close_pairs], [ll_even[k] for k in close_pairs])
    r_dist, p_dist = spearmanr([ll_odd[k] for k in dist_pairs], [ll_even[k] for k in dist_pairs])

    top5_dist = sorted(
        [{"pair": f"{k[0]}+{k[1]}", "lev": lev_dist(k[0], k[1]), "log2_lift": round(ll_all.get(k, 0.0), 3), "odd": round(ll_odd[k], 3), "even": round(ll_even[k], 3)} for k in dist_pairs],
        key=lambda x: -x["log2_lift"],
    )[:5]

    perm_dist = distant_sameline_excess(para_B, set(top45), n_shuf=80, seed=723)

    print(f"  Ortho-Close pairs (n={len(close_pairs)}): blind O->E r={r_close:+.4f}, p={p_close:.2e}")
    print(f"  Strictly Distant pairs (n={len(dist_pairs)}): blind O->E r={r_dist:+.4f}, p={p_dist:.2e}")
    print(f"  Within-Para Strictly Distant permutation: exc={perm_dist['excess']:+.4f}, z={perm_dist['perm_z']:+.2f}, p={perm_dist['perm_p']:.4f}")
    print(f"  Top-5 Strictly Distant pairs: {[(x['pair'], x['lev'], x['log2_lift']) for x in top5_dist]}")

    out = {
        "experiment": "Exp723_CurrierB_SameLine_Pairs_Orthographic_Echo_vs_Lexical_Audit",
        "ortho_close_pairs": {"n": len(close_pairs), "oe_r": round(float(r_close), 4), "oe_p": float(p_close)},
        "strictly_distant_pairs": {"n": len(dist_pairs), "oe_r": round(float(r_dist), 4), "oe_p": float(p_dist)},
        "within_para_strictly_distant_perm": perm_dist,
        "top5_strictly_distant_pairs": top5_dist,
        "summary": {
            "distant_n": len(dist_pairs),
            "distant_oe_r": round(float(r_dist), 4),
            "distant_oe_p": float(p_dist),
            "distant_within_para_z": perm_dist["perm_z"],
            "distant_within_para_p": perm_dist["perm_p"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp723_currierB_sameline_pairs_orthographic_echo_vs_lexical_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp723()
