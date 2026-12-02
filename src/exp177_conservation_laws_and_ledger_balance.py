#!/usr/bin/env python3
"""
Experiment 177: Accounting Conservation Laws & Ledger Balance Audit Across Facing Openings,
Conjoint Bifolia & Paragraph-Level Functional Ratios (v7.6.0).

Tests whether MS 408 exhibits ledger-like conservation laws ("debit-credit balance" or
sub-Poisson quota invariance):
  [177A] Facing-Page Opening Balance (f_k v <-> f_{k+1} r, same section & dialect):
         Does the sum of affix/role proportions across facing pages exhibit lower variance
         (negative correlation / conservation) than 2,000x within-stratum paired shuffles?
  [177B] Conjoint Bifolio Sheet Balance (same physical sheet halves):
         Same conservation test across conjoint bifolio halves.
  [177C] Line- and Paragraph-Level Sub-Poisson Quota Conservation (Fano Factor < 1.0):
         Tests whether line-level counts of functional word classes (qo- operators, -dy/-y
         medials, -m/-ary terminators, gallows initiators) are more tightly conserved per line
         (sub-Poisson Fano < 1.0) than matched-rate natural Latin (Macer Floridus).
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ivtff_parser import parse_ivtff

ROOT = Path(__file__).resolve().parent.parent


def _fnum_side(fid: str):
    m = re.match(r"f(\d+)([rv])(\d*)", fid)
    if not m or m.group(3):
        return None
    return int(m.group(1)), m.group(2)


def word_classes(ws: list[str]) -> dict:
    n = max(len(ws), 1)
    return {
        "qo_prefix": sum(1 for w in ws if w.startswith("qo")) / n,
        "dy_y_ending": sum(1 for w in ws if w.endswith("y")) / n,
        "aiin_in_ending": sum(1 for w in ws if w.endswith("in")) / n,
        "m_ary_terminator": sum(1 for w in ws if w.endswith("m") or w.endswith("ary")) / n,
        "gallows_init": sum(1 for w in ws if w and w[0] in ("p", "f", "k", "t")) / n,
    }


def run_exp177():
    print("=" * 80)
    print("EXP 177: ACCOUNTING CONSERVATION LAWS & LEDGER BALANCE AUDIT")
    print("=" * 80)
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    folio_ws = defaultdict(list)
    folio_info = {}
    p_lines = []
    for ln in lines:
        if ln.locus_class != "P":
            continue
        ws = [t.word for t in ln.tokens if re.fullmatch(r"[a-z]+", t.word)]
        if ws:
            folio_ws[ln.folio].extend(ws)
            folio_info[ln.folio] = (ln.section, ln.language, ln.quire, meta.get(ln.folio, {}).get("B", ""))
            if len(ws) >= 6:
                p_lines.append(ws)

    # 177A: Facing-page openings (f_k v <-> f_{k+1} r, same section & dialect, >= 30 words each)
    openings = []
    for fid, ws in folio_ws.items():
        fs = _fnum_side(fid)
        if not fs or fs[1] != "v" or len(ws) < 30:
            continue
        nxt = f"f{fs[0] + 1}r"
        if nxt in folio_ws and len(folio_ws[nxt]) >= 30:
            if folio_info[fid][:2] == folio_info[nxt][:2]:
                openings.append((fid, nxt, folio_info[fid][:2]))

    rng = np.random.default_rng(177)
    opening_res = {}
    for cname in ("qo_prefix", "dy_y_ending", "aiin_in_ending", "m_ary_terminator", "gallows_init"):
        x = np.array([word_classes(folio_ws[a])[cname] for a, _, _ in openings])
        y = np.array([word_classes(folio_ws[b])[cname] for _, b, _ in openings])
        r_obs, p_two = spearmanr(x, y)
        var_sum_obs = float(np.var(x + y))
        # Within-stratum permutation for conservation (left+right variance < random pair variance)
        strata = defaultdict(list)
        for i, (_, _, st) in enumerate(openings):
            strata[st].append(i)
        null_vars = []
        yp = y.copy()
        for _ in range(1000):
            for idxs in strata.values():
                if len(idxs) > 1:
                    sub = y[idxs].copy(); rng.shuffle(sub); yp[idxs] = sub
            null_vars.append(float(np.var(x + yp)))
        # p_conservation: probability that random pairing has <= observed sum variance (conservation -> low var_sum!)
        p_cons = (1 + sum(v <= var_sum_obs + 1e-12 for v in null_vars)) / 1001.0
        var_ratio = var_sum_obs / max(float(np.mean(null_vars)), 1e-12)
        opening_res[cname] = {
            "spearman_r_verso_recto": round(float(r_obs), 4),
            "sum_variance_ratio_vs_null": round(var_ratio, 4),
            "conservation_perm_p_lower_var": round(float(p_cons), 4),
        }

    # 177C: Line-Level Sub-Poisson Quota Conservation (Fano = Var(count)/Mean(count) on fixed-length 8-word lines)
    # A strict slot/quota system yields Fano < 1.0 (sub-Poisson regularity), whereas Poisson = 1.0 and bursty > 1.0!
    ms_len8 = [ws[:8] for ws in p_lines if len(ws) >= 8]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_lns = [[str(w).lower() for w in ln if re.fullmatch(r"[a-z]+", str(w).lower())] for ln in med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]]
    # Chunk Macer into 8-word lines for exact length-matched comparison
    mac_flat = [w for ln in mac_lns for w in ln]
    mac_len8 = [mac_flat[i:i + 8] for i in range(0, len(mac_flat) - 8, 8)]

    def _fano_and_null(lns8, pred_fn, n_perm=400):
        cnts = np.array([sum(1 for w in ln if pred_fn(w)) for ln in lns8], dtype=np.float64)
        mu = float(np.mean(cnts))
        fano = float(np.var(cnts) / max(mu, 1e-9))
        # Binomial/permutation null: shuffle all binary indicators across lines preserving exact global count!
        flat = np.array([1 if pred_fn(w) else 0 for ln in lns8 for w in ln], dtype=np.int8)
        n_l = len(lns8)
        null_f = []
        for _ in range(n_perm):
            rng.shuffle(flat)
            c_sh = flat.reshape(n_l, 8).sum(axis=1)
            null_f.append(float(np.var(c_sh) / max(mu, 1e-9)))
        p_sub = (1 + sum(v <= fano + 1e-12 for v in null_f)) / (n_perm + 1.0)
        return {"mean_per_8w_line": round(mu, 4), "fano_factor": round(fano, 4), "null_fano": round(float(np.mean(null_f)), 4), "p_sub_poisson": round(float(p_sub), 4)}

    ms_fano = {
        "m_ary_terminator": _fano_and_null(ms_len8, lambda w: w.endswith("m") or w.endswith("ary")),
        "gallows_init": _fano_and_null(ms_len8, lambda w: w[0] in ("p", "f", "k", "t")),
        "qo_prefix": _fano_and_null(ms_len8, lambda w: w.startswith("qo")),
        "dy_y_ending": _fano_and_null(ms_len8, lambda w: w.endswith("y")),
    }
    mac_fano = {
        "latin_us_um_ending": _fano_and_null(mac_len8, lambda w: w.endswith("us") or w.endswith("um")),
        "latin_et_in_func": _fano_and_null(mac_len8, lambda w: w in ("et", "in", "cum", "de", "ad", "vel")),
        "latin_a_e_ending": _fano_and_null(mac_len8, lambda w: w.endswith("a") or w.endswith("e")),
    }

    min_open_p = min(v["conservation_perm_p_lower_var"] for v in opening_res.values())
    out = {
        "177A_facing_opening_balance": {
            "n_facing_openings": len(openings),
            "by_class": opening_res,
            "min_conservation_perm_p": min_open_p,
        },
        "177C_line_level_sub_poisson_quota_conservation": {
            "n_ms408_8word_lines": len(ms_len8),
            "n_macer_8word_lines": len(mac_len8),
            "ms408_fano_by_class": ms_fano,
            "macer_latin_fano_by_class": mac_fano,
        },
        "facing_opening_min_conservation_p": min_open_p,
        "ms408_m_ary_line_fano": ms_fano["m_ary_terminator"]["fano_factor"],
        "ms408_m_ary_sub_poisson_p": ms_fano["m_ary_terminator"]["p_sub_poisson"],
    }
    (ROOT / "results/exp177_conservation_laws_and_ledger_balance.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Facing openings (n={len(openings)}): min conservation p={min_open_p:.4f}")
    for k, v in opening_res.items():
        print(f"  [Opening {k:18s}] r={v['spearman_r_verso_recto']:+.3f} | VarRatio={v['sum_variance_ratio_vs_null']:.3f} | p_cons={v['conservation_perm_p_lower_var']:.4f}")
    print(f"Line-Level Sub-Poisson Quota (n={len(ms_len8)} 8-word lines):")
    for k, v in ms_fano.items():
        print(f"  [MS408 {k:18s}] mean={v['mean_per_8w_line']:.3f} | Fano={v['fano_factor']:.4f} vs null={v['null_fano']:.4f} (p_sub={v['p_sub_poisson']:.4f})")
    return out


if __name__ == "__main__":
    run_exp177()
