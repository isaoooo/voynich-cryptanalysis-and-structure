#!/usr/bin/env python3
"""
Experiment 70: Cross-Scribe (`Leave-One-Scribe-Out`) Functional Role Transfer, Zero-5-Slot-Assumption
Robustness (`K = 3..8`, Unclustered Continuous & Top-50-Excluded), and Closed-vs-Open Lexical
Anatomy (`AI1` `Exp69` & `Exp67` Critiques, `AI2` #2).

Directly tests three fundamental questions on `exp67`'s functional stem roles:
  [70A] Leave-One-Scribe-Out (`LOSO`) Transfer Across Davis's 5 Paleographic Hands (`S1`–`S5`):
    - Holds out an entire human scribe (`Scribe 1, 2, 3, 4, 5` in `ZL3b-n.txt` `$H` metadata)
      completely from commutation peeling and role clustering, then tests whether the held-out
      scribe deploys those stems in the same functional line positions (`Spearman r` + `3,000x`
      permutation `p`-value + non-decreasing forward transition share).

  [70B] Zero-5-Slot-Assumption & Rare-Stem Robustness (`Odd Quires -> Blind Held-Out Even Quires`):
    1. **Unclustered `K`-Free Continuous Prediction**: Predicts Even-Quire stem mean position
       directly from Odd-Quire continuous mean position (zero K-means, zero 5-slot binning).
    2. **Cluster-Count Sweep (`K = 3, 4, 5, 6, 7, 8`)**: Verifies stability across `K`.
    3. **Top-50 Frequent-Stem Exclusion**: Deletes the `50` most frequent Odd-Quire stems and
       evaluates strictly on medium/low-frequency stems (`rank > 50`) in Blind Even Quires.

  [70C] Closed-Class Operator (`R0–R1`) vs. Open-Class Nominal (`R3–R4`) Anatomy (`AI2` #2):
    - Measures across each role `R0..R4`: Type-Token Ratio (`TTR`), cross-section mutual-information
      specialization (`I(Stem; Section)` / `Section Specificity`), Currier `A <-> B` shared-stem
      retention, and `@L` label share.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp67_functional_root_roles_and_transcriber_stability import (
    ROLE_NAMES,
    _induce_roles_from_lines,
    _kmeans_deterministic,
)


def _induce_k_roles(p_lines_meta: list[tuple], k: int = 5, min_count: int = 8, seed: int = 7001):
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(p_lines_meta)
    stem_tot = Counter()
    stem_p0 = Counter()
    stem_early = Counter()
    stem_mid = Counter()
    stem_late = Counter()
    stem_end = Counter()
    stem_pos_sum = defaultdict(float)
    stem_suf = defaultdict(Counter)

    for _, is_ps, _, ws in p_lines_meta:
        L = len(ws)
        if L < 2:
            continue
        for idx, w in enumerate(ws):
            is_p0 = bool(is_ps and idx == 0)
            is_e = bool(idx == L - 1)
            st = peel_fn(w, is_p0, is_e)
            if len(st) < 2:
                continue
            rpos = idx / max(L - 1, 1)
            stem_tot[st] += 1
            stem_pos_sum[st] += rpos
            if is_p0:
                stem_p0[st] += 1
            elif is_e:
                stem_end[st] += 1
            elif rpos < 0.36:
                stem_early[st] += 1
            elif rpos < 0.68:
                stem_mid[st] += 1
            else:
                stem_late[st] += 1
            stem_suf[st][w[-2:] if len(w) >= 2 else w] += 1

    eligible = sorted([st for st, c in stem_tot.items() if c >= min_count])
    feats, mean_pos = [], []
    for st in eligible:
        c = float(stem_tot[st])
        sc = stem_suf[st]
        stot = float(sum(sc.values()))
        sh = -sum((v / stot) * math.log2(v / stot) for v in sc.values())
        feats.append([
            stem_p0[st] / c,
            stem_early[st] / c,
            stem_mid[st] / c,
            stem_late[st] / c,
            stem_end[st] / c,
            sh,
        ])
        mean_pos.append(stem_pos_sum[st] / c)

    X = np.array(feats, dtype=np.float64)
    Xz = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    raw_lbls = _kmeans_deterministic(Xz, k=k, seed=seed)
    mp = np.array(mean_pos, dtype=np.float64)
    cl_means = [float(mp[raw_lbls == c].mean()) if np.any(raw_lbls == c) else 0.5 for c in range(k)]
    order_map = {old_c: new_r for new_r, old_c in enumerate(np.argsort(cl_means))}
    role_map = {st: int(order_map[int(raw_lbls[i])]) for i, st in enumerate(eligible)}
    cont_pos_map = {st: float(mean_pos[i]) for i, st in enumerate(eligible)}
    return peel_fn, role_map, cont_pos_map, stem_tot


def run_exp70() -> dict:
    print("=" * 72)
    print("EXP 70: LEAVE-ONE-SCRIBE-OUT ROLES, K-FREE AUDIT & OPEN/CLOSED ANATOMY")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # ------------------------------------------------------------------
    # [70A] Leave-One-Scribe-Out (`LOSO`) Transfer Across Davis S1..S5
    # ------------------------------------------------------------------
    by_scribe = defaultdict(list)
    for ln in lines:
        if ln.locus_class != "P":
            continue
        ws = [t.word for t in ln.tokens]
        if len(ws) < 2:
            continue
        h = fmeta.get(ln.folio, {}).get("H", "?")
        if h in {"1", "2", "3", "4", "5"}:
            by_scribe[h].append((ln.folio, bool(ln.is_para_start_line), set(), ws))

    loso_results = {}
    rng = np.random.default_rng(7010)
    print("\n[70A] Leave-One-Scribe-Out (LOSO) Blind Functional Role Transfer (Davis S1..S5):")
    for hold_h in ("1", "2", "3", "4", "5"):
        tr_meta = [rec for h, recs in by_scribe.items() if h != hold_h for rec in recs]
        te_meta = by_scribe[hold_h]
        pf, rmap, _ = _induce_roles_from_lines(tr_meta, None, min_count=8, seed=7000 + int(hold_h))

        te_stem_pos = defaultdict(list)
        fwd, bwd = 0, 0
        for _, is_ps, _, ws in te_meta:
            L = len(ws)
            seq = []
            for idx, w in enumerate(ws):
                st = pf(w, bool(is_ps and idx == 0), idx == L - 1)
                if st in rmap:
                    te_stem_pos[st].append(idx / max(L - 1, 1))
                    seq.append(rmap[st])
            if len(seq) >= 4:
                for a, b in zip(seq[:-1], seq[1:]):
                    if b >= a:
                        fwd += 1
                    else:
                        bwd += 1

        ev_stems = [st for st, pl in te_stem_pos.items() if len(pl) >= 3]
        xr = np.array([rmap[st] for st in ev_stems], dtype=np.float64)
        yp = np.array([float(np.mean(te_stem_pos[st])) for st in ev_stems], dtype=np.float64)
        r_s, p_s = spearmanr(xr, yp)
        perm_r = np.array([spearmanr(rng.permutation(xr), yp)[0] for _ in range(3000)], dtype=np.float64)
        p_perm = float((1 + np.sum(perm_r >= r_s - 1e-12)) / 3001.0)
        fwd_pct = 100.0 * fwd / max(fwd + bwd, 1)

        loso_results[f"Scribe_{hold_h}"] = {
            "n_heldout_lines": len(te_meta),
            "n_evaluated_stems": len(ev_stems),
            "blind_spearman_r": round(float(r_s), 4),
            "analytic_p": float(p_s),
            "perm_p_3000x": round(p_perm, 5),
            "forward_nondecreasing_pct": round(fwd_pct, 2),
        }
        print(
            f"  Hold-Out Scribe {hold_h} ({len(te_meta):4d} lines, {len(ev_stems):3d} stems): "
            f"Spearman r={r_s:+.4f} (p={p_s:.2e}, perm p={p_perm:.5f}) | Fwd={fwd_pct:.1f}%"
        )

    mean_loso_r = float(np.mean([v["blind_spearman_r"] for v in loso_results.values()]))

    # ------------------------------------------------------------------
    # [70B] Zero-5-Slot-Assumption Audit (`K=3..8` + K-Free + Top-50 Excluded)
    # ------------------------------------------------------------------
    p_folios = sorted({ln.folio for ln in lines if ln.locus_class == "P" and fmeta.get(ln.folio, {}).get("Q", "?") != "?"})
    all_q = sorted({fmeta[f]["Q"] for f in p_folios})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    odd_meta = []
    even_meta = []
    for ln in lines:
        if ln.locus_class != "P":
            continue
        q = fmeta.get(ln.folio, {}).get("Q", "?")
        ws = [t.word for t in ln.tokens]
        if len(ws) < 2 or q == "?":
            continue
        rec = (ln.folio, bool(ln.is_para_start_line), set(), ws)
        if q in odd_q:
            odd_meta.append(rec)
        elif q in even_q:
            even_meta.append(rec)

    pf5, rmap5, cont_odd_pos, odd_stem_tot = _induce_k_roles(odd_meta, k=5, min_count=8, seed=6701)

    even_pos_lists = defaultdict(list)
    for _, is_ps, _, ws in even_meta:
        L = len(ws)
        for idx, w in enumerate(ws):
            st = pf5(w, bool(is_ps and idx == 0), idx == L - 1)
            if st in cont_odd_pos:
                even_pos_lists[st].append(idx / max(L - 1, 1))

    eval_all = [st for st, pl in even_pos_lists.items() if len(pl) >= 3]
    # 1. K-free continuous prediction (zero clustering, zero 5-slot assumption!)
    x_cont = np.array([cont_odd_pos[st] for st in eval_all], dtype=np.float64)
    y_even = np.array([float(np.mean(even_pos_lists[st])) for st in eval_all], dtype=np.float64)
    r_kfree_sp, p_kfree_sp = spearmanr(x_cont, y_even)
    r_kfree_pe = float(np.corrcoef(x_cont, y_even)[0, 1])

    # 2. Top-50 frequent stems excluded (`rank > 50` in Odd Quires)
    top50 = {st for st, _ in odd_stem_tot.most_common(50)}
    eval_no_top50 = [st for st in eval_all if st not in top50]
    r_notop50_role, p_notop50_role = spearmanr(
        [rmap5[st] for st in eval_no_top50],
        [float(np.mean(even_pos_lists[st])) for st in eval_no_top50],
    )
    r_notop50_cont, p_notop50_cont = spearmanr(
        [cont_odd_pos[st] for st in eval_no_top50],
        [float(np.mean(even_pos_lists[st])) for st in eval_no_top50],
    )

    # 3. K = 3..8 sweep
    k_sweep = {}
    for k_val in (3, 4, 5, 6, 7, 8):
        _, rmap_k, _, _ = _induce_k_roles(odd_meta, k=k_val, min_count=8, seed=7000 + k_val)
        rk, pk = spearmanr(
            [rmap_k[st] for st in eval_all],
            [float(np.mean(even_pos_lists[st])) for st in eval_all],
        )
        k_sweep[f"K_{k_val}"] = {
            "blind_spearman_r": round(float(rk), 4),
            "analytic_p": float(pk),
        }

    print(
        f"\n[70B] Zero-5-Slot-Assumption & Top-50-Excluded Blind Even-Quire Robustness:\n"
        f"  Unclustered Continuous Odd->Even Pos : Spearman r={r_kfree_sp:+.4f} (p={p_kfree_sp:.2e}), Pearson r={r_kfree_pe:+.4f}\n"
        f"  Top-50 Frequent Stems Deleted (n={len(eval_no_top50)}): Role r={r_notop50_role:+.4f} (p={p_notop50_role:.2e}), Cont r={r_notop50_cont:+.4f}\n"
        f"  Cluster Sweep K=3..8 Spearman r      : " + ", ".join(f"{k}={v['blind_spearman_r']:+.3f}" for k, v in k_sweep.items())
    )

    # ------------------------------------------------------------------
    # [70C] Closed-Class Operator vs. Open-Class Nominal Role Anatomy
    # ------------------------------------------------------------------
    all_p_meta = []
    sec_by_fol = {}
    lang_by_fol = {}
    for ln in lines:
        fol = ln.folio
        sec_by_fol[fol] = fmeta.get(fol, {}).get("I", "?")
        lang_by_fol[fol] = fmeta.get(fol, {}).get("L", "?")
        if ln.locus_class == "P" and len(ln.tokens) >= 2:
            all_p_meta.append((fol, bool(ln.is_para_start_line), set(), [t.word for t in ln.tokens]))

    pf_full, rmap_full, _ = _induce_roles_from_lines(all_p_meta, None, min_count=6, seed=6701)

    role_tok_cnt = Counter()
    role_stems = defaultdict(Counter)
    stem_sec_cnt = defaultdict(Counter)
    stem_langs = defaultdict(set)

    for fol, is_ps, _, ws in all_p_meta:
        L = len(ws)
        sec = sec_by_fol.get(fol, "?")
        lg = lang_by_fol.get(fol, "?")
        for idx, w in enumerate(ws):
            st = pf_full(w, bool(is_ps and idx == 0), idx == L - 1)
            if st in rmap_full:
                rl = rmap_full[st]
                role_tok_cnt[rl] += 1
                role_stems[rl][st] += 1
                if sec in {"H", "P", "B", "S", "C", "Z"}:
                    stem_sec_cnt[st][sec] += 1
                if lg in {"A", "B"}:
                    stem_langs[st].add(lg)

    # Global section distribution across assigned tokens
    glob_sec = Counter()
    for st, sc in stem_sec_cnt.items():
        for s_k, v in sc.items():
            glob_sec[s_k] += v
    tot_gs = float(sum(glob_sec.values()))
    h_sec_glob = -sum((v / tot_gs) * math.log2(v / tot_gs) for v in glob_sec.values())

    def _stem_sec_spec(st: str) -> float:
        sc = stem_sec_cnt[st]
        tot = float(sum(sc.values()))
        if tot < 6:
            return 0.0
        h_cond = -sum((v / tot) * math.log2(v / tot) for v in sc.values())
        return max(0.0, 1.0 - h_cond / max(h_sec_glob, 1e-9))

    role_anatomy = {}
    for c in range(5):
        st_list = list(role_stems[c].keys())
        n_types = len(st_list)
        n_toks = int(role_tok_cnt[c])
        ab_both = sum(1 for st in st_list if {"A", "B"}.issubset(stem_langs[st]))
        specs = [_stem_sec_spec(st) for st in st_list]
        mean_tok_per_stem = n_toks / max(n_types, 1)
        role_anatomy[ROLE_NAMES[c]] = {
            "n_unique_stems": n_types,
            "n_tokens": n_toks,
            "mean_tokens_per_stem": round(mean_tok_per_stem, 2),
            "type_token_ratio": round(n_types / max(n_toks, 1), 4),
            "currier_ab_shared_stem_pct": round(100.0 * ab_both / max(n_types, 1), 2),
            "mean_section_specificity_index": round(float(np.mean(specs)), 4) if specs else 0.0,
        }

    # Test section specificity & Currier A+B retention: Early Operators (`R0+R1`) vs Late/Closing (`R3+R4`)
    op_stems = list(role_stems[0].keys()) + list(role_stems[1].keys())
    nom_stems = list(role_stems[3].keys()) + list(role_stems[4].keys())
    op_specs = [_stem_sec_spec(st) for st in op_stems]
    nom_specs = [_stem_sec_spec(st) for st in nom_stems]
    _, p_spec_mw = mannwhitneyu(nom_specs, op_specs, alternative="two-sided")

    op_ab = sum(1 for st in op_stems if {"A", "B"}.issubset(stem_langs[st]))
    nom_ab = sum(1 for st in nom_stems if {"A", "B"}.issubset(stem_langs[st]))
    or_ab, p_ab = fisher_exact([[op_ab, len(op_stems) - op_ab], [nom_ab, len(nom_stems) - nom_ab]])

    print("\n[70C] Role Anatomy (R0..R4):")
    for rname, rinfo in role_anatomy.items():
        print(
            f"  {rname:22s}: stems={rinfo['n_unique_stems']:3d}, tok/stem={rinfo['mean_tokens_per_stem']:5.1f}, "
            f"TTR={rinfo['type_token_ratio']:.4f}, A&B={rinfo['currier_ab_shared_stem_pct']:5.1f}%, SecSpec={rinfo['mean_section_specificity_index']:.4f}"
        )

    out = {
        "70A_leave_one_scribe_out_role_transfer": {
            "mean_loso_spearman_r": round(mean_loso_r, 4),
            "per_scribe": loso_results,
        },
        "70B_zero_5slot_assumption_and_rare_stem_audit": {
            "unclustered_continuous_odd_to_even": {
                "n_evaluated_stems": len(eval_all),
                "spearman_r": round(float(r_kfree_sp), 4),
                "spearman_p": float(p_kfree_sp),
                "pearson_r": round(r_kfree_pe, 4),
            },
            "top50_frequent_stems_deleted_blind_even": {
                "n_remaining_medium_low_freq_stems": len(eval_no_top50),
                "role_spearman_r": round(float(r_notop50_role), 4),
                "role_spearman_p": float(p_notop50_role),
                "continuous_spearman_r": round(float(r_notop50_cont), 4),
                "continuous_spearman_p": float(p_notop50_cont),
            },
            "cluster_count_sweep_K3_to_K8": k_sweep,
        },
        "70C_role_lexical_anatomy": {
            "roles": role_anatomy,
            "early_R0_R1_vs_late_R3_R4_comparison": {
                "early_mean_section_specificity": round(float(np.mean(op_specs)), 4),
                "late_mean_section_specificity": round(float(np.mean(nom_specs)), 4),
                "mannwhitney_p_two_sided": float(p_spec_mw),
                "early_ab_shared_pct": round(100.0 * op_ab / max(len(op_stems), 1), 2),
                "late_ab_shared_pct": round(100.0 * nom_ab / max(len(nom_stems), 1), 2),
                "fisher_or_ab_shared": round(float(or_ab), 3),
                "fisher_p_two_sided": float(p_ab),
            },
        },
    }
    out_path = ROOT / "results/exp70_scribe_loso_and_role_anatomy.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp70()
