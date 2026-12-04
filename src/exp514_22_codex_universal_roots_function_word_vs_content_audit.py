#!/usr/bin/env python3
"""
Exp514: Are MS 408's 22 Codex-Universal Roots Grammatical Function Words or
Cross-Domain Content Words? — Burstiness, Folio-Dispersion & Context Entropy Audit!

Exp510 partitioned the 68 standalone roots into 46 Section-Specialists (15 Herbal-A,
25 Q20, 6 Balneo) and 22 Codex_Universal roots (ai, sh, eo, ta, ee, da, ...).
We test whether the 22 Codex_Universal roots behave like:
  (A) Grammatical Function Words (low within-folio burstiness/Fano, low folio IDF,
      high neighbor context entropy, spread evenly across folios), OR
  (B) Cross-Domain Content Words (high within-folio burstiness / clustering).
We compare the 22 Universals vs 46 Specialists on Mann-Whitney U and test Blind
Odd -> Even replication of within-folio burstiness and line-position preference!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp514_22_codex_universal_roots_function_word_vs_content_audit.json"


def _sec(folio: str) -> str:
    n = _fnum(folio)
    if n <= 57:
        return "Herbal_A"
    if 75 <= n <= 84:
        return "Balneo"
    if 103 <= n <= 116:
        return "Q20"
    return "Other"


def _entropy(cnt: Counter) -> float:
    tot = sum(cnt.values())
    if tot <= 0:
        return 0.0
    return float(-sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0))


def _fano_within_present_folios(folio_counts: dict, all_folios: list) -> float:
    vals = np.array([folio_counts.get(f, 0) for f in all_folios], dtype=float)
    mu = float(np.mean(vals))
    if mu <= 1e-9:
        return 1.0
    return float(np.var(vals) / mu)


def run_exp514() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    # Pass 1: identify top-97 and 68 standalone roots
    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    sec_tot = Counter()
    sec_blk = defaultdict(Counter)
    folio_blk_all = defaultdict(Counter)
    folio_blk_odd = defaultdict(Counter)
    folio_blk_even = defaultdict(Counter)
    pos_all = defaultdict(list)
    pos_odd = defaultdict(list)
    pos_even = defaultdict(list)
    next_nbr = defaultdict(Counter)
    prev_nbr = defaultdict(Counter)
    all_folios_set = set()
    odd_folios_set = set()
    even_folios_set = set()

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        if ln.section == "H" and str(ln.language) == "A":
            sec = "Herbal_A"
        elif 75 <= fn <= 84:
            sec = "Balneo"
        elif 103 <= fn <= 116:
            sec = "Q20"
        else:
            sec = "Other"
        is_odd = (fn % 2 == 1)
        all_folios_set.add(ln.folio)
        (odd_folios_set if is_odd else even_folios_set).add(ln.folio)
        n = len(ln.tokens)
        line_right_roots = []
        for j, t in enumerate(ln.tokens):
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            blks = _split_atomic(pl, pos, cset)
            rel = j / (n - 1)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                r_lbl = "STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")
                role_cnt[b][r_lbl] += 1
                if sec in ("Herbal_A", "Balneo", "Q20"):
                    sec_tot[sec] += 1
                    sec_blk[b][sec] += 1
            # Map token to its rightmost/standalone root for folio & context stats
            rt = blks[-1]
            line_right_roots.append(rt)
            folio_blk_all[rt][ln.folio] += 1
            (folio_blk_odd if is_odd else folio_blk_even)[rt][ln.folio] += 1
            pos_all[rt].append(rel)
            (pos_odd if is_odd else pos_even)[rt].append(rel)

        for j in range(len(line_right_roots) - 1):
            a, b = line_right_roots[j], line_right_roots[j + 1]
            next_nbr[a][b] += 1
            prev_nbr[b][a] += 1

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = [
        b for b in top97
        if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50)
    ]

    # Exact Exp510 domain classification (lift >= 1.50)
    tot_prose_3 = sum(sec_tot[d] for d in ("Herbal_A", "Balneo", "Q20"))
    base_rates = {d: sec_tot[d] / max(tot_prose_3, 1) for d in ("Herbal_A", "Balneo", "Q20")}
    univ22, spec46 = [], []
    for r in roots68:
        c3 = {d: sec_blk[r][d] for d in ("Herbal_A", "Balneo", "Q20")}
        s3 = max(sum(c3.values()), 1)
        enrich = {d: (c3[d] / s3) / max(base_rates[d], 1e-9) for d in ("Herbal_A", "Balneo", "Q20")}
        if max(enrich.values()) >= 1.50:
            spec46.append(r)
        else:
            univ22.append(r)

    all_folios = sorted(all_folios_set)
    odd_folios = sorted(odd_folios_set)
    even_folios = sorted(even_folios_set)
    n_all_f = len(all_folios)

    def _stats(r: str) -> dict:
        df = len(folio_blk_all[r])
        idf = math.log2(n_all_f / max(df, 1))
        fano_all = _fano_within_present_folios(folio_blk_all[r], all_folios)
        fano_odd = _fano_within_present_folios(folio_blk_odd[r], odd_folios)
        fano_even = _fano_within_present_folios(folio_blk_even[r], even_folios)
        h_ctx = 0.5 * (_entropy(next_nbr[r]) + _entropy(prev_nbr[r]))
        mpos = float(np.mean(pos_all[r])) if pos_all[r] else 0.5
        spos = float(np.std(pos_all[r])) if pos_all[r] else 0.3
        return {
            "root": r,
            "count": int(sum(folio_blk_all[r].values())),
            "folio_df": df,
            "folio_cov_pct": round(100.0 * df / n_all_f, 1),
            "folio_idf_bits": round(idf, 3),
            "fano_burstiness": round(fano_all, 3),
            "fano_odd": round(fano_odd, 3),
            "fano_even": round(fano_even, 3),
            "context_entropy_bits": round(h_ctx, 3),
            "mean_pos": round(mpos, 4),
            "pos_std": round(spos, 4),
            "pos_odd": round(float(np.mean(pos_odd[r])), 4) if pos_odd[r] else 0.5,
            "pos_even": round(float(np.mean(pos_even[r])), 4) if pos_even[r] else 0.5,
        }

    u_rows = [_stats(r) for r in univ22]
    s_rows = [_stats(r) for r in spec46]

    # Classify each of the 22 Universals by median burstiness & folio coverage
    med_fano_u = float(np.median([x["fano_burstiness"] for x in u_rows]))
    for x in u_rows:
        if x["folio_cov_pct"] >= 50.0 and x["fano_burstiness"] < 3.0:
            x["profile"] = "FUNCTION_LIKE_EVEN"
        elif x["fano_burstiness"] >= 3.0:
            x["profile"] = "BURSTY_CROSS_DOMAIN"
        else:
            x["profile"] = "MODERATE_SHARED"

    u_rows.sort(key=lambda x: x["folio_cov_pct"], reverse=True)

    mw_idf = mannwhitneyu([x["folio_idf_bits"] for x in u_rows], [x["folio_idf_bits"] for x in s_rows], alternative="less")
    mw_ctx = mannwhitneyu([x["context_entropy_bits"] for x in u_rows], [x["context_entropy_bits"] for x in s_rows], alternative="greater")
    mw_fano = mannwhitneyu([x["fano_burstiness"] for x in u_rows], [x["fano_burstiness"] for x in s_rows], alternative="two-sided")

    r_fano_oe, p_fano_oe = spearmanr([x["fano_odd"] for x in u_rows], [x["fano_even"] for x in u_rows])
    r_pos_oe, p_pos_oe = spearmanr([x["pos_odd"] for x in u_rows], [x["pos_even"] for x in u_rows])

    prof_cnt = Counter(x["profile"] for x in u_rows)

    out = {
        "experiment": "Exp514",
        "n_universal_roots": len(u_rows),
        "n_specialist_roots": len(s_rows),
        "universal_vs_specialist_comparison": {
            "universal_mean_folio_cov_pct": round(float(np.mean([x["folio_cov_pct"] for x in u_rows])), 2),
            "specialist_mean_folio_cov_pct": round(float(np.mean([x["folio_cov_pct"] for x in s_rows])), 2),
            "universal_mean_idf_bits": round(float(np.mean([x["folio_idf_bits"] for x in u_rows])), 3),
            "specialist_mean_idf_bits": round(float(np.mean([x["folio_idf_bits"] for x in s_rows])), 3),
            "mw_p_idf_univ_lt_spec": float(f"{mw_idf.pvalue:.3e}") if mw_idf.pvalue < 1e-4 else round(float(mw_idf.pvalue), 5),
            "universal_mean_ctx_entropy_bits": round(float(np.mean([x["context_entropy_bits"] for x in u_rows])), 3),
            "specialist_mean_ctx_entropy_bits": round(float(np.mean([x["context_entropy_bits"] for x in s_rows])), 3),
            "mw_p_ctx_univ_gt_spec": float(f"{mw_ctx.pvalue:.3e}") if mw_ctx.pvalue < 1e-4 else round(float(mw_ctx.pvalue), 5),
            "universal_mean_fano": round(float(np.mean([x["fano_burstiness"] for x in u_rows])), 3),
            "specialist_mean_fano": round(float(np.mean([x["fano_burstiness"] for x in s_rows])), 3),
            "mw_p_fano_two_sided": float(f"{mw_fano.pvalue:.3e}") if mw_fano.pvalue < 1e-4 else round(float(mw_fano.pvalue), 5),
        },
        "blind_odd_even_universal22_replication": {
            "fano_burstiness_spearman_r": round(float(r_fano_oe), 4),
            "fano_burstiness_p": float(f"{p_fano_oe:.3e}") if p_fano_oe < 1e-4 else round(float(p_fano_oe), 5),
            "mean_line_pos_spearman_r": round(float(r_pos_oe), 4),
            "mean_line_pos_p": float(f"{p_pos_oe:.3e}") if p_pos_oe < 1e-4 else round(float(p_pos_oe), 5),
        },
        "universal22_profile_counts": dict(prof_cnt),
        "universal22_atlas": u_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp514 (22 Codex-Universal Roots Audit) saved to {OUT_JSON}")
    c = out["universal_vs_specialist_comparison"]
    print(f"  Folio cov: Univ {c['universal_mean_folio_cov_pct']}% vs Spec {c['specialist_mean_folio_cov_pct']}% (IDF p={c['mw_p_idf_univ_lt_spec']})")
    print(f"  Ctx H:     Univ {c['universal_mean_ctx_entropy_bits']}b vs Spec {c['specialist_mean_ctx_entropy_bits']}b (p={c['mw_p_ctx_univ_gt_spec']})")
    print(f"  Fano:      Univ {c['universal_mean_fano']} vs Spec {c['specialist_mean_fano']} (p={c['mw_p_fano_two_sided']}) | Profiles={dict(prof_cnt)}")
    print(f"  Odd->Even: Fano r={r_fano_oe:+.4f} (p={p_fano_oe:.3e}) | LinePos r={r_pos_oe:+.4f} (p={p_pos_oe:.3e})")
    return out


if __name__ == "__main__":
    run_exp514()
