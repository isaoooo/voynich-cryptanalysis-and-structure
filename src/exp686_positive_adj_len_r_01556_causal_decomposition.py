#!/usr/bin/env python3
"""
Exp686 (Breakthrough 1): Causal Decomposition of MS 408's Positive Adjacent Word-Length Correlation
(adj_len_r = +0.1556, p = 3.45e-135 — Opposite Sign to Every European Natural Language)
==================================================================================================
In Exp683, every natural language control (Normal & Syllable-Split Latin/Italian) showed NEGATIVE
adjacent word-length correlation (-0.033 to -0.120), whereas MS 408 showed strongly POSITIVE
r = +0.1556 (p = 3.45e-135).

This experiment decomposes +0.1556 along 4 orthogonal axes:
  1. Hierarchical Scale: Global -> Section-demeaned -> Folio-demeaned -> Line-demeaned (vs 200x
     within-line shuffle null to eliminate finite-line -1/(L-1) bias!) -> Position-slot-demeaned.
  2. Spatial Decay & Line-Wrap Reset: Within-line lag 1, 2, 3, 4 vs Across Line-Wrap
     (W_last(k) -> W_0(k+1)) and Adjacent-Line Mean Length r(mean_len_k, mean_len_{k+1}).
  3. Mechanism Ablation: Remove exact repeats (d=0), remove near-duplicates (Lev<=1), restrict to
     strict interior (W_1..W_{L-2}), and peel affixes (stems-only vs affixes-only).
  4. Universality & Blind Replication: Currier A vs Currier B, Odd vs Even folios, and 5 Scribes.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def lev_le1(a: str, b: str) -> bool:
    """Fast exact check whether Levenshtein distance(a, b) <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(x != y for x, y in zip(a, b)) <= 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diffs = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def peel_stem(w: str) -> str:
    s = w
    for p in ("qok", "qot", "qo", "ch", "sh", "ok", "ot", "o", "d", "y"):
        if s.startswith(p) and len(s) - len(p) >= 2:
            s = s[len(p):]
            break
    for sf in ("aiin", "ain", "edy", "ody", "dy", "ey", "hy", "ky", "ly", "ry", "in", "ol", "or", "al", "ar", "am", "om", "m", "y"):
        if s.endswith(sf) and len(s) - len(sf) >= 1:
            s = s[:-len(sf)]
            break
    return s


def safe_spearman(x, y):
    if len(x) < 10:
        return 0.0, 1.0
    r, p = spearmanr(x, y)
    if np.isnan(r):
        return 0.0, 1.0
    return float(r), float(p)


def safe_pearson(x, y):
    if len(x) < 10:
        return 0.0, 1.0
    r, p = pearsonr(x, y)
    if np.isnan(r):
        return 0.0, 1.0
    return float(r), float(p)


def run_exp686() -> dict:
    lines, _, folio_meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]

    # Collect per-section, per-folio, per-line, per-slot means
    sec_lens = defaultdict(list)
    fol_lens = defaultdict(list)
    slot_lens = defaultdict(list)  # 5 relative position bins + W0 + Wlast
    for ln in p_lines:
        ws = [t.word for t in ln.tokens]
        sec = folio_meta.get(ln.folio, {}).get("I", "?")
        L = len(ws)
        for j, w in enumerate(ws):
            wl = len(w)
            sec_lens[sec].append(wl)
            fol_lens[ln.folio].append(wl)
            slot = "W0" if j == 0 else ("WL" if j == L - 1 else f"B{min(2, int(3 * j / L))}")
            slot_lens[slot].append(wl)

    sec_mean = {k: float(np.mean(v)) for k, v in sec_lens.items()}
    fol_mean = {k: float(np.mean(v)) for k, v in fol_lens.items()}
    slot_mean = {k: float(np.mean(v)) for k, v in slot_lens.items()}

    # 1. Scale decomposition (raw, section-demeaned, folio-demeaned, slot-demeaned, folio+slot-demeaned, line-demeaned)
    raw_a, raw_b = [], []
    sec_a, sec_b = [], []
    fol_a, fol_b = [], []
    slt_a, slt_b = [], []
    fsl_a, fsl_b = [], []
    lnd_a, lnd_b = [], []

    # 2. Lag 1..4 & across line-wrap & adjacent-line mean length
    lag_pairs = {k: ([], []) for k in (1, 2, 3, 4)}
    wrap_a, wrap_b = [], []
    wrap_fol_a, wrap_fol_b = [], []
    adj_line_mean_a, adj_line_mean_b = [], []
    adj_line_fol_a, adj_line_fol_b = [], []

    # 3. Ablations
    no_exact_a, no_exact_b = [], []
    no_lev1_a, no_lev1_b = [], []
    int_a, int_b = [], []
    int_fol_a, int_fol_b = [], []
    stem_a, stem_b = [], []
    affix_a, affix_b = [], []

    # 4. Stratification by Dialect, Parity, Scribe
    by_dial = defaultdict(lambda: ([], []))
    by_parity = defaultdict(lambda: ([], []))
    by_scribe = defaultdict(lambda: ([], []))

    # Group lines by folio for wrap / adjacent-line analysis
    folio_order = sorted({ln.folio for ln in p_lines})
    folio_idx = {f: i for i, f in enumerate(folio_order)}

    line_len_lists = []
    for idx, ln in enumerate(p_lines):
        ws = [t.word for t in ln.tokens]
        ls = [len(w) for w in ws]
        L = len(ws)
        if L >= 3:
            line_len_lists.append(ls)
        sec = folio_meta.get(ln.folio, {}).get("I", "?")
        dial = folio_meta.get(ln.folio, {}).get("L", "?")
        scr = folio_meta.get(ln.folio, {}).get("H", "?")
        par = "Odd" if (folio_idx[ln.folio] % 2 == 0) else "Even"
        sm = sec_mean[sec]
        fm = fol_mean[ln.folio]
        lm = float(np.mean(ls))

        slots = ["W0" if j == 0 else ("WL" if j == L - 1 else f"B{min(2, int(3 * j / L))}") for j in range(L)]

        for k in (1, 2, 3, 4):
            for j in range(L - k):
                lag_pairs[k][0].append(ls[j])
                lag_pairs[k][1].append(ls[j + k])

        for j in range(L - 1):
            a, b = ws[j], ws[j + 1]
            la, lb = ls[j], ls[j + 1]
            sa, sb = slot_mean[slots[j]], slot_mean[slots[j + 1]]
            raw_a.append(la); raw_b.append(lb)
            sec_a.append(la - sm); sec_b.append(lb - sm)
            fol_a.append(la - fm); fol_b.append(lb - fm)
            slt_a.append(la - sa); slt_b.append(lb - sa)
            fsl_a.append(la - fm - sa); fsl_b.append(lb - fm - sa)
            if L >= 3:
                lnd_a.append(la - lm); lnd_b.append(lb - lm)

            if a != b:
                no_exact_a.append(la); no_exact_b.append(lb)
            if not lev_le1(a, b):
                no_lev1_a.append(la); no_lev1_b.append(lb)
            if 1 <= j and j + 1 <= L - 2:
                int_a.append(la); int_b.append(lb)
                int_fol_a.append(la - fm); int_fol_b.append(lb - fm)

            pa, pb = peel_stem(a), peel_stem(b)
            stem_a.append(len(pa)); stem_b.append(len(pb))
            affix_a.append(la - len(pa)); affix_b.append(lb - len(pb))

            if dial in ("A", "B"):
                by_dial[dial][0].append(la); by_dial[dial][1].append(lb)
            by_parity[par][0].append(la); by_parity[par][1].append(lb)
            if scr in ("1", "2", "3", "4", "5"):
                by_scribe[f"Hand_{scr}"][0].append(la); by_scribe[f"Hand_{scr}"][1].append(lb)

        # Across line-wrap (same folio, continuing paragraph: next line is NOT para start)
        if idx + 1 < len(p_lines) and p_lines[idx + 1].folio == ln.folio and not p_lines[idx + 1].is_para_start_line:
            nxt_ws = [t.word for t in p_lines[idx + 1].tokens]
            nxt_ls = [len(w) for w in nxt_ws]
            wrap_a.append(ls[-1]); wrap_b.append(nxt_ls[0])
            wrap_fol_a.append(ls[-1] - fm); wrap_fol_b.append(nxt_ls[0] - fm)
            adj_line_mean_a.append(lm); adj_line_mean_b.append(float(np.mean(nxt_ls)))
            adj_line_fol_a.append(lm - fm); adj_line_fol_b.append(float(np.mean(nxt_ls)) - fm)

    # 200x within-line shuffle null for line-demeaned & global lag-1..4!
    rng = np.random.default_rng(686)
    n_shuf = 200
    obs_lnd_r, _ = safe_pearson(lnd_a, lnd_b)
    shuf_lnd_rs = []
    shuf_raw_rs = {k: [] for k in (1, 2, 3, 4)}
    for _ in range(n_shuf):
        sa_l, sb_l = [], []
        slags = {k: ([], []) for k in (1, 2, 3, 4)}
        for ls in line_len_lists:
            perm = ls.copy()
            rng.shuffle(perm)
            lm = float(np.mean(perm))
            L = len(perm)
            for j in range(L - 1):
                sa_l.append(perm[j] - lm)
                sb_l.append(perm[j + 1] - lm)
            for k in (1, 2, 3, 4):
                for j in range(L - k):
                    slags[k][0].append(perm[j])
                    slags[k][1].append(perm[j + k])
        r_sh, _ = safe_pearson(sa_l, sb_l)
        shuf_lnd_rs.append(r_sh)
        for k in (1, 2, 3, 4):
            rk, _ = safe_spearman(slags[k][0], slags[k][1])
            shuf_raw_rs[k].append(rk)

    mean_shuf_lnd = float(np.mean(shuf_lnd_rs))
    std_shuf_lnd = float(np.std(shuf_lnd_rs))
    z_lnd = (obs_lnd_r - mean_shuf_lnd) / std_shuf_lnd if std_shuf_lnd > 0 else 0.0
    p_lnd_perm = float((1 + sum(v >= obs_lnd_r for v in shuf_lnd_rs)) / (n_shuf + 1))

    # Build clean result dict
    scales = {}
    for label, xa, xb in [
        ("Global_Raw", raw_a, raw_b),
        ("Section_Demeaned", sec_a, sec_b),
        ("Folio_Demeaned", fol_a, fol_b),
        ("Slot_Demeaned", slt_a, slt_b),
        ("Folio_Plus_Slot_Demeaned", fsl_a, fsl_b),
    ]:
        rs, ps = safe_spearman(xa, xb)
        rp, pp = safe_pearson(xa, xb)
        scales[label] = {"n": len(xa), "spearman_r": round(rs, 4), "spearman_p": float(f"{ps:.3e}"), "pearson_r": round(rp, 4)}

    scales["Line_Demeaned_vs_WithinLineShuffle"] = {
        "n": len(lnd_a),
        "obs_pearson_r": round(obs_lnd_r, 4),
        "shuf_null_mean_r": round(mean_shuf_lnd, 4),
        "excess_delta_r": round(obs_lnd_r - mean_shuf_lnd, 4),
        "perm_z": round(float(z_lnd), 2),
        "perm_p": round(p_lnd_perm, 4),
    }

    lags = {}
    for k in (1, 2, 3, 4):
        obs_rk, obs_pk = safe_spearman(lag_pairs[k][0], lag_pairs[k][1])
        null_rk = float(np.mean(shuf_raw_rs[k]))
        std_rk = float(np.std(shuf_raw_rs[k]))
        zk = (obs_rk - null_rk) / std_rk if std_rk > 0 else 0.0
        lags[f"lag_{k}"] = {
            "n": len(lag_pairs[k][0]),
            "obs_r": round(obs_rk, 4),
            "obs_p": float(f"{obs_pk:.3e}"),
            "within_line_shuf_r": round(null_rk, 4),
            "excess_over_line_shuf": round(obs_rk - null_rk, 4),
            "perm_z": round(float(zk), 2),
        }

    wr_r, wr_p = safe_spearman(wrap_a, wrap_b)
    wrf_r, wrf_p = safe_spearman(wrap_fol_a, wrap_fol_b)
    al_r, al_p = safe_spearman(adj_line_mean_a, adj_line_mean_b)
    alf_r, alf_p = safe_spearman(adj_line_fol_a, adj_line_fol_b)

    line_wrap = {
        "Across_LineWrap_Raw": {"n": len(wrap_a), "spearman_r": round(wr_r, 4), "p": float(f"{wr_p:.3e}")},
        "Across_LineWrap_FolioDemeaned": {"n": len(wrap_fol_a), "spearman_r": round(wrf_r, 4), "p": float(f"{wrf_p:.3e}")},
        "AdjLine_MeanLen_Raw": {"n": len(adj_line_mean_a), "spearman_r": round(al_r, 4), "p": float(f"{al_p:.3e}")},
        "AdjLine_MeanLen_FolioDemeaned": {"n": len(adj_line_fol_a), "spearman_r": round(alf_r, 4), "p": float(f"{alf_p:.3e}")},
    }

    ablations = {}
    for label, xa, xb in [
        ("No_Exact_Repeats_d0", no_exact_a, no_exact_b),
        ("No_NearDup_Lev_le1", no_lev1_a, no_lev1_b),
        ("Interior_Only_W1_to_WLm1", int_a, int_b),
        ("Interior_FolioDemeaned", int_fol_a, int_fol_b),
        ("Peeled_Stems_Only", stem_a, stem_b),
        ("Stripped_Affix_Len_Only", affix_a, affix_b),
    ]:
        rs, ps = safe_spearman(xa, xb)
        ablations[label] = {"n": len(xa), "spearman_r": round(rs, 4), "p": float(f"{ps:.3e}")}

    stratification = {}
    for grp_name, d in [("Dialect", by_dial), ("Parity", by_parity), ("Scribe", by_scribe)]:
        stratification[grp_name] = {}
        for k, (xa, xb) in sorted(d.items()):
            rs, ps = safe_spearman(xa, xb)
            stratification[grp_name][k] = {"n": len(xa), "spearman_r": round(rs, 4), "p": float(f"{ps:.3e}")}

    # Share of global r explained by Folio+Slot vs Within-Line local coupling
    raw_r = scales["Global_Raw"]["spearman_r"]
    fol_r = scales["Folio_Demeaned"]["spearman_r"]
    fsl_r = scales["Folio_Plus_Slot_Demeaned"]["spearman_r"]
    retention_after_folio_pct = round(100.0 * fol_r / raw_r, 1) if raw_r > 0 else 0.0
    retention_after_fol_slot_pct = round(100.0 * fsl_r / raw_r, 1) if raw_r > 0 else 0.0

    out = {
        "experiment": "Exp686 (Breakthrough 1): Causal Decomposition of MS 408's Positive Adjacent Word-Length Correlation (r=+0.1556)",
        "scale_decomposition": scales,
        "lag_decay": lags,
        "line_wrap_and_adj_lines": line_wrap,
        "ablations": ablations,
        "stratification": stratification,
        "summary": {
            "global_raw_r": raw_r,
            "folio_demeaned_r": fol_r,
            "folio_plus_slot_demeaned_r": fsl_r,
            "retention_after_folio_pct": retention_after_folio_pct,
            "retention_after_fol_slot_pct": retention_after_fol_slot_pct,
            "within_line_excess_delta_r": scales["Line_Demeaned_vs_WithinLineShuffle"]["excess_delta_r"],
            "within_line_perm_z": scales["Line_Demeaned_vs_WithinLineShuffle"]["perm_z"],
            "across_wrap_raw_r": line_wrap["Across_LineWrap_Raw"]["spearman_r"],
            "across_wrap_fol_r": line_wrap["Across_LineWrap_FolioDemeaned"]["spearman_r"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp686_positive_adj_len_r_01556_causal_decomposition.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=" * 88)
    print("EXP686 — CAUSAL DECOMPOSITION OF MS 408's POSITIVE adj_len_r (+0.1556)")
    print("=" * 88)
    for k, v in scales.items():
        print(f"  Scale {k:34s}: {v}")
    print("\nLag decay (vs 200x within-line shuffle):")
    for k, v in lags.items():
        print(f"  {k}: obs={v['obs_r']:+.4f} (shuf={v['within_line_shuf_r']:+.4f}, excess={v['excess_over_line_shuf']:+.4f}, z={v['perm_z']:+.2f})")
    print("\nLine-wrap & Adjacent-Line:")
    for k, v in line_wrap.items():
        print(f"  {k:32s}: r={v['spearman_r']:+.4f} (p={v['p']:.2e}, n={v['n']})")
    print("\nAblations:")
    for k, v in ablations.items():
        print(f"  {k:28s}: r={v['spearman_r']:+.4f} (p={v['p']:.2e}, n={v['n']})")
    print("\nStratification:")
    for grp, d in stratification.items():
        print(f"  {grp}: " + ", ".join(f"{k}={v['spearman_r']:+.4f}" for k, v in d.items()))
    return out


if __name__ == "__main__":
    run_exp686()
