#!/usr/bin/env python3
"""
Exp1075 (Layer-4 Pivot — Dissecting Stars' Post-36-Affix Residual Stem Leaf Variance [0.0128 vs Celsus 0.0161]
& Decomposing the 2.5x Rare-Stem LeafMI Gap [0.0987b vs 0.2428b]):
In Exp1070 (revised v15.223.0), MS 408 Stars showed:
  1) 91.9% of raw 50D stem leaf variance (0.1584) is shared with 36 affix dims, leaving an absolute
     post-36-affix residual Leaf R^2 excess of 0.0128 (p=5.99e-3) — comparable in absolute magnitude
     to matched Latin Celsus (0.0161, 47.1% of raw 0.0342, p=9.99e-4).
  2) Yet Rare (Rank 51+) LeafMI in Stars is 2.5x lower than Celsus (0.0987b vs 0.2428b).
This experiment dissects BOTH phenomena side-by-side on the exact 11-leaf / 277-paragraph matched template:
  Part A (Per-Stem Post-36-Affix Residual Leaf R^2 & Spatial Localization: Stars vs Celsus):
    For every Top-50 stem in Stars and Celsus, computes post-36-affix residual Leaf R^2 (2,000x leaf
    permutation p + BH-FDR m=50), then tests whether significant residual stems are (a) localized spikes
    on 1-2 specific leaves (Top-1-leaf share & HHI) or (b) smooth codicological gradients across the
    11 ordered leaves (Spearman |rho| with leaf index 0..10).
  Part B (Decomposing the 2.5x Rare-Stem LeafMI Gap: Token/Type Matching, Hapax Rate & Single-Leaf Burstiness):
    Subsamples Celsus Rare tokens to exact Stars Rare count (N=2,594) and splits Rare stems into
    Hapax (count=1, zero excess MI) vs Repeatable Rare (count>=2 and count>=3), measuring:
      - Fraction of Rare tokens that are repeatable (count>=2),
      - Single-leaf exclusivity (% of count>=2 rare stems confined to a single leaf),
      - Matched-N Excess LeafMI on repeatable rare stems (count>=2) in Stars vs Celsus.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import leaf_num


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        i = order[r]
        val = min(prev, pvals[i] * m / (r + 1))
        q[i] = val
        prev = val
    return [float(f"{v:.4e}") for v in q]


def compute_excess_leaf_mi(tokens: list[str], leaves: list[int], n_perm: int = 200, seed: int = 1075):
    """Plug-in MI minus mean shuffled-leaf MI (exact bias-corrected excess MI in bits)."""
    n = len(tokens)
    if n < 20:
        return 0.0, 0.0, 0.0
    # Encode tokens & leaves as ints
    t_vocab = {t: i for i, t in enumerate(set(tokens))}
    t_arr = np.array([t_vocab[t] for t in tokens], dtype=np.int32)
    l_vocab = {l: i for i, l in enumerate(sorted(set(leaves)))}
    l_arr = np.array([l_vocab[l] for l in leaves], dtype=np.int32)
    nt = len(t_vocab)
    nl = len(l_vocab)

    p_t = np.bincount(t_arr, minlength=nt) / n
    p_l = np.bincount(l_arr, minlength=nl) / n
    ht = -float(np.sum(p_t[p_t > 0] * np.log2(p_t[p_t > 0])))
    hl = -float(np.sum(p_l[p_l > 0] * np.log2(p_l[p_l > 0])))

    def mi_for(la):
        joint = t_arr * nl + la
        cnts = np.bincount(joint)
        pj = cnts[cnts > 0] / n
        hj = -float(np.sum(pj * np.log2(pj)))
        return ht + hl - hj

    obs = mi_for(l_arr)
    rng = np.random.default_rng(seed)
    nulls = [mi_for(rng.permutation(l_arr)) for _ in range(n_perm)]
    null_m = float(np.mean(nulls))
    return obs, obs - null_m, null_m


def latin_pseudo_affix(w: str):
    """Simple 2-char prefix / 2-char suffix decomposition matching Exp1070 for Latin."""
    p = w[:2] if len(w) >= 4 else ""
    s = w[-2:] if len(w) >= 4 else ""
    st = w[2:-2] if len(w) >= 6 else (w[:-2] if len(w) >= 4 else w)
    return p, st, s


def analyze_corpus_part_a(para_triples, para_leaf_ids, corpus_name, seed=1075):
    """Per-stem post-36-affix residual Leaf R^2 and localization vs gradient."""
    # Identify top-18 prefixes, top-18 suffixes, top-50 stems
    pc, sc, stc = Counter(), Counter(), Counter()
    for trips in para_triples:
        for p, st, s in trips:
            pc[p] += 1
            sc[s] += 1
            stc[st] += 1
    top18_p = [k for k, _ in pc.most_common(18)]
    top18_s = [k for k, _ in sc.most_common(18)]
    top50_st = [k for k, _ in stc.most_common(50)]

    n_p = len(para_triples)
    X_aff = np.zeros((n_p, 36), dtype=float)
    X_st = np.zeros((n_p, 50), dtype=float)
    for i, trips in enumerate(para_triples):
        nt = max(len(trips), 1)
        lp, ls, lst = Counter(), Counter(), Counter()
        for p, st, s in trips:
            lp[p] += 1
            ls[s] += 1
            lst[st] += 1
        for j, k in enumerate(top18_p):
            X_aff[i, j] = lp[k] / nt
        for j, k in enumerate(top18_s):
            X_aff[i, 18 + j] = ls[k] / nt
        for j, k in enumerate(top50_st):
            X_st[i, j] = lst[k] / nt

    # Residualize X_st against 36 affixes
    X_des = np.column_stack([np.ones(n_p), X_aff])
    beta, _, _, _ = np.linalg.lstsq(X_des, X_st, rcond=None)
    R_st = X_st - X_des @ beta

    uniq_leaves = sorted(set(para_leaf_ids))
    l_arr = np.array([uniq_leaves.index(l) for l in para_leaf_ids], dtype=int)
    n_l = len(uniq_leaves)

    # Precompute leaf-index permutation matrix for fast vectorized per-stem permutation
    rng = np.random.default_rng(seed)
    n_perm = 2000
    perm_l = np.array([rng.permutation(l_arr) for _ in range(n_perm)], dtype=int)

    def leaf_r2_vec(Y):
        Yc = Y - Y.mean(axis=0)
        ss_tot = np.sum(Yc ** 2, axis=0) + 1e-12
        ss_bet = np.zeros(Y.shape[1], dtype=float)
        for li in range(n_l):
            m = l_arr == li
            cnt = int(m.sum())
            if cnt > 0:
                ss_bet += cnt * (Yc[m].mean(axis=0) ** 2)
        return ss_bet / ss_tot

    raw_r2 = leaf_r2_vec(X_st)
    res_r2 = leaf_r2_vec(R_st)

    # Null distribution of res_r2 across 2,000 leaf permutations
    Rc = R_st - R_st.mean(axis=0)
    ss_tot_r = np.sum(Rc ** 2, axis=0) + 1e-12
    ge_cnt = np.zeros(50, dtype=int)
    null_sum = np.zeros(50, dtype=float)
    for k in range(n_perm):
        pl = perm_l[k]
        ss_b = np.zeros(50, dtype=float)
        for li in range(n_l):
            m = pl == li
            cnt = int(m.sum())
            if cnt > 0:
                ss_b += cnt * (Rc[m].mean(axis=0) ** 2)
        r2_p = ss_b / ss_tot_r
        null_sum += r2_p
        ge_cnt += (r2_p >= res_r2).astype(int)

    pvals = ((ge_cnt + 1) / (n_perm + 1)).tolist()
    qvals = bh_fdr(pvals)
    null_mean = null_sum / n_perm

    # Localization vs Gradient for each stem (on leaf-mean residuals)
    stem_rows = []
    leaf_idx_seq = np.arange(n_l, dtype=float)
    for j, st in enumerate(top50_st):
        l_means = np.array([R_st[l_arr == li, j].mean() for li in range(n_l)], dtype=float)
        abs_m = np.abs(l_means)
        # Share of squared leaf-mean energy in Top-1 leaf & Top-2 leaves
        sq = l_means ** 2
        sq_tot = float(sq.sum()) + 1e-12
        top1_share = float(np.max(sq) / sq_tot)
        top2_share = float(np.sum(np.sort(sq)[-2:]) / sq_tot)
        hhi = float(np.sum((sq / sq_tot) ** 2))
        peak_leaf_idx = int(np.argmax(abs_m))
        grad_rho, grad_p = spearmanr(leaf_idx_seq, l_means)
        stem_rows.append({
            "stem": st,
            "raw_leaf_r2": round(float(raw_r2[j]), 4),
            "post_36affix_leaf_r2": round(float(res_r2[j]), 4),
            "post_36affix_leaf_r2_excess": round(float(res_r2[j] - null_mean[j]), 4),
            "p_perm": float(f"{pvals[j]:.4e}"),
            "q_bh": qvals[j],
            "top1_leaf_energy_share": round(top1_share, 4),
            "top2_leaf_energy_share": round(top2_share, 4),
            "leaf_energy_hhi": round(hhi, 4),
            "peak_leaf_idx": peak_leaf_idx,
            "peak_leaf_id": uniq_leaves[peak_leaf_idx],
            "linear_gradient_abs_rho": round(abs(float(grad_rho)), 4),
            "linear_gradient_p": float(f"{grad_p:.4e}"),
        })

    sig_rows = [r for r in stem_rows if r["q_bh"] < 0.05]
    top10 = sorted(stem_rows, key=lambda x: -x["post_36affix_leaf_r2_excess"])[:10]
    mean_top1_sig = float(np.mean([r["top1_leaf_energy_share"] for r in sig_rows])) if sig_rows else float(np.mean([r["top1_leaf_energy_share"] for r in top10]))
    mean_grad_sig = float(np.mean([r["linear_gradient_abs_rho"] for r in sig_rows])) if sig_rows else float(np.mean([r["linear_gradient_abs_rho"] for r in top10]))
    mean_top1_all = float(np.mean([r["top1_leaf_energy_share"] for r in stem_rows]))
    mean_grad_all = float(np.mean([r["linear_gradient_abs_rho"] for r in stem_rows]))

    print(
        f"  [Part A {corpus_name:12s}] Post-36Affix BH-FDR<0.05: {len(sig_rows)}/50 stems (raw p<0.05: {sum(1 for r in stem_rows if r['p_perm']<0.05)}/50) | "
        f"Top10/Sig Top1-Leaf-Share={mean_top1_sig:.3f} (all50={mean_top1_all:.3f}) | Grad |rho|={mean_grad_sig:.3f} (all50={mean_grad_all:.3f})"
    )
    for r in top10[:5]:
        print(
            f"      {r['stem']:10s}: rawR2={r['raw_leaf_r2']:.3f} -> postR2={r['post_36affix_leaf_r2']:.3f} (exc={r['post_36affix_leaf_r2_excess']:+.4f}, p={r['p_perm']:.4f}, q={r['q_bh']:.4f}) | "
            f"Top1={r['top1_leaf_energy_share']:.2f} ({r['peak_leaf_id']}), Grad|r|={r['linear_gradient_abs_rho']:.2f}"
        )

    return {
        "n_stems_tested": 50,
        "n_sig_raw_p005": sum(1 for r in stem_rows if r["p_perm"] < 0.05),
        "n_sig_bh_fdr_005": len(sig_rows),
        "mean_post_36affix_leaf_r2_excess_50d": round(float(np.mean([r["post_36affix_leaf_r2_excess"] for r in stem_rows])), 4),
        "sig_or_top10_mean_top1_leaf_share": round(mean_top1_sig, 4),
        "sig_or_top10_mean_grad_abs_rho": round(mean_grad_sig, 4),
        "all50_mean_top1_leaf_share": round(mean_top1_all, 4),
        "all50_mean_grad_abs_rho": round(mean_grad_all, 4),
        "top10_residual_stems": top10,
    }


def analyze_rare_gap_part_b(st_tokens, st_leaves, ce_tokens, ce_leaves, seed=10755):
    """Decompose 2.5x Rare-Stem LeafMI gap into Hapax rate, Token count, and Single-Leaf Burstiness."""
    def rare_stats(toks, lvs, label, s_seed):
        cnt = Counter(toks)
        n_tok = len(toks)
        n_typ = len(cnt)
        hap_toks = sum(1 for t in toks if cnt[t] == 1)
        rep2_mask = [cnt[t] >= 2 for t in toks]
        rep3_mask = [cnt[t] >= 3 for t in toks]
        rep2_toks = [t for t, m in zip(toks, rep2_mask) if m]
        rep2_lvs = [l for l, m in zip(lvs, rep2_mask) if m]
        rep3_toks = [t for t, m in zip(toks, rep3_mask) if m]
        rep3_lvs = [l for l, m in zip(lvs, rep3_mask) if m]

        _, ex_all, _ = compute_excess_leaf_mi(toks, lvs, n_perm=200, seed=s_seed)
        _, ex_rep2, _ = compute_excess_leaf_mi(rep2_toks, rep2_lvs, n_perm=200, seed=s_seed + 1)
        _, ex_rep3, _ = compute_excess_leaf_mi(rep3_toks, rep3_lvs, n_perm=200, seed=s_seed + 2)

        # Single-leaf exclusivity among count>=2 rare types & count==2..5 rare types
        type_leaves = defaultdict(set)
        for t, l in zip(toks, lvs):
            type_leaves[t].add(l)
        rep2_types = [t for t, c in cnt.items() if c >= 2]
        c2_types = [t for t, c in cnt.items() if c == 2]
        c3_5_types = [t for t, c in cnt.items() if 3 <= c <= 5]
        excl_rep2 = sum(1 for t in rep2_types if len(type_leaves[t]) == 1) / max(len(rep2_types), 1)
        excl_c2 = sum(1 for t in c2_types if len(type_leaves[t]) == 1) / max(len(c2_types), 1)
        excl_c3_5 = sum(1 for t in c3_5_types if len(type_leaves[t]) == 1) / max(len(c3_5_types), 1)

        # Null single-leaf exclusivity for count==2 (sum p_l^2)
        l_cnt = Counter(lvs)
        null_c2_excl = sum((c / n_tok) ** 2 for c in l_cnt.values())

        c2_single_cnt = sum(1 for t in c2_types if len(type_leaves[t]) == 1)
        c2_multi_cnt = len(c2_types) - c2_single_cnt
        return {
            "label": label,
            "c2_n_types": len(c2_types),
            "c2_single_leaf_count": c2_single_cnt,
            "c2_multi_leaf_count": c2_multi_cnt,
            "n_tokens": n_tok,
            "n_types": n_typ,
            "hapax_token_share": round(hap_toks / max(n_tok, 1), 4),
            "repeatable_ge2_token_share": round(len(rep2_toks) / max(n_tok, 1), 4),
            "repeatable_ge2_n_tokens": len(rep2_toks),
            "repeatable_ge2_n_types": len(rep2_types),
            "excess_leaf_mi_all_rare_bits": round(ex_all, 4),
            "excess_leaf_mi_rep_ge2_bits": round(ex_rep2, 4),
            "excess_leaf_mi_rep_ge3_bits": round(ex_rep3, 4),
            "single_leaf_excl_ge2_types": round(excl_rep2, 4),
            "single_leaf_excl_c2_types": round(excl_c2, 4),
            "null_c2_single_leaf_excl": round(null_c2_excl, 4),
            "c2_excl_enrichment_over_null": round(excl_c2 / max(null_c2_excl, 1e-9), 3),
            "single_leaf_excl_c3_5_types": round(excl_c3_5, 4),
        }

    st_res = rare_stats(st_tokens, st_leaves, "MS408_Stars_Rare", seed)
    ce_full = rare_stats(ce_tokens, ce_leaves, "Celsus_Rare_Full", seed + 10)

    # Subsample Celsus Rare to exact MS408_Stars Rare token count (N=len(st_tokens)) preserving leaf proportions
    rng = np.random.default_rng(seed + 20)
    idx_sub = rng.choice(len(ce_tokens), size=len(st_tokens), replace=False)
    ce_sub_toks = [ce_tokens[i] for i in idx_sub]
    ce_sub_lvs = [ce_leaves[i] for i in idx_sub]
    ce_matched = rare_stats(ce_sub_toks, ce_sub_lvs, "Celsus_Rare_MatchedN", seed + 30)

    print(
        f"  [Part B Rare Gap] Stars (N={st_res['n_tokens']}): AllMI={st_res['excess_leaf_mi_all_rare_bits']:.4f}b, "
        f"Rep>=2 share={st_res['repeatable_ge2_token_share']*100:.1f}%, Rep>=2 MI={st_res['excess_leaf_mi_rep_ge2_bits']:.4f}b, "
        f"c=2 single-leaf={st_res['single_leaf_excl_c2_types']*100:.1f}% ({st_res['c2_excl_enrichment_over_null']:.2f}x null)"
    )
    print(
        f"  [Part B Rare Gap] Celsus Full (N={ce_full['n_tokens']}): AllMI={ce_full['excess_leaf_mi_all_rare_bits']:.4f}b, "
        f"Rep>=2 share={ce_full['repeatable_ge2_token_share']*100:.1f}%, Rep>=2 MI={ce_full['excess_leaf_mi_rep_ge2_bits']:.4f}b, "
        f"c=2 single-leaf={ce_full['single_leaf_excl_c2_types']*100:.1f}% ({ce_full['c2_excl_enrichment_over_null']:.2f}x null)"
    )
    print(
        f"  [Part B Rare Gap] Celsus Matched-N (N={ce_matched['n_tokens']}): AllMI={ce_matched['excess_leaf_mi_all_rare_bits']:.4f}b, "
        f"Rep>=2 share={ce_matched['repeatable_ge2_token_share']*100:.1f}%, Rep>=2 MI={ce_matched['excess_leaf_mi_rep_ge2_bits']:.4f}b, "
        f"c=2 single-leaf={ce_matched['single_leaf_excl_c2_types']*100:.1f}% ({ce_matched['c2_excl_enrichment_over_null']:.2f}x null)"
    )

    _, p_fisher_c2_matched = fisher_exact(
        [[st_res["c2_single_leaf_count"], st_res["c2_multi_leaf_count"]],
         [ce_matched["c2_single_leaf_count"], ce_matched["c2_multi_leaf_count"]]],
        alternative="less",
    )
    _, p_fisher_c2_full = fisher_exact(
        [[st_res["c2_single_leaf_count"], st_res["c2_multi_leaf_count"]],
         [ce_full["c2_single_leaf_count"], ce_full["c2_multi_leaf_count"]]],
        alternative="less",
    )
    print(
        f"  [Part B Fisher c=2 Single-Leaf Excl] Stars {st_res['c2_single_leaf_count']}/{st_res['c2_n_types']} ({st_res['single_leaf_excl_c2_types']*100:.1f}%) "
        f"vs Celsus Matched-N {ce_matched['c2_single_leaf_count']}/{ce_matched['c2_n_types']} ({ce_matched['single_leaf_excl_c2_types']*100:.1f}%): p={p_fisher_c2_matched:.4e} | "
        f"vs Full Celsus {ce_full['c2_single_leaf_count']}/{ce_full['c2_n_types']}: p={p_fisher_c2_full:.4e}"
    )
    return {
        "MS408_Stars_Rare": st_res,
        "Celsus_Rare_Full": ce_full,
        "Celsus_Rare_MatchedN": ce_matched,
        "fisher_p_stars_lt_celsus_matchedN_c2_excl": float(f"{p_fisher_c2_matched:.4e}"),
        "fisher_p_stars_lt_celsus_full_c2_excl": float(f"{p_fisher_c2_full:.4e}"),
    }


def run_exp1075() -> dict:
    print("=== Exp1075 (Layer-4 Pivot): Stars Post-36-Affix Residual Stem Localization vs Celsus & Rare LeafMI Gap ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([pr for pr in r1_set if pr], key=len, reverse=True)
    r3_s = sorted([sf for sf in r3_set if sf], key=len, reverse=True)

    # Build exact 11-leaf / 277-paragraph Stars template (same as Exp1070)
    leaf_paras = defaultdict(list)
    cur_p = []
    cur_f = None
    for rec in lines:
        if rec.locus_class != "P":
            continue
        f = rec.folio
        if fmeta[f].get("Q") != "T" and not (fmeta[f].get("I") == "S" and leaf_num(f) >= 103):
            continue
        is_start = rec.is_para_start_line or (f != cur_f)
        if is_start and cur_p and cur_f is not None:
            leaf_paras[leaf_num(cur_f)].append(cur_p)
            cur_p = []
        cur_f = f
        cur_p.extend([t.word for t in rec.tokens if re.match(r"^[a-z]+$", t.word)])
    if cur_p and cur_f is not None:
        leaf_paras[leaf_num(cur_f)].append(cur_p)

    # Filter leaves with >= 10 paragraphs (matching Exp1070's 11-leaf / 277-para template)
    valid_leaves = sorted([l for l, ps in leaf_paras.items() if len(ps) >= 10])
    # Also filter paragraphs with >= 10 tokens (same as Exp1070)
    st_para_triples, st_para_leaves = [], []
    para_lengths = []
    for l in valid_leaves:
        for ws in leaf_paras[l]:
            if len(ws) >= 10:
                st_para_triples.append([strip_with_rings(w, r1_s, r3_s) for w in ws])
                st_para_leaves.append(f"f{l}")
                para_lengths.append(len(ws))

    # Load Celsus and slice to exact matched paragraph-length template
    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower().split() if w.isalpha()]
    ce_para_triples, ce_para_leaves = [], []
    pos = 0
    for l_id, plen in zip(st_para_leaves, para_lengths):
        chunk = celsus_ws[pos : pos + plen]
        pos += plen
        ce_para_triples.append([latin_pseudo_affix(w) for w in chunk])
        ce_para_leaves.append(l_id)

    print(f"  Template: {len(valid_leaves)} leaves, {len(st_para_triples)} paragraphs, {sum(para_lengths)} tokens")

    part_a_stars = analyze_corpus_part_a(st_para_triples, st_para_leaves, "MS408_Stars", seed=10751)
    part_a_celsus = analyze_corpus_part_a(ce_para_triples, ce_para_leaves, "Latin_Celsus", seed=10752)

    # Direct MW test comparing Top1-leaf energy share & gradient |rho| across 50 stems (Stars vs Celsus)
    # Build Rare (Rank 51+) stem token lists for Part B
    def get_rare_stream(p_triples, p_leaves):
        stc = Counter(st for trips in p_triples for _, st, _ in trips)
        top50 = {k for k, _ in stc.most_common(50)}
        rtoks, rlvs = [], []
        for trips, lid in zip(p_triples, p_leaves):
            for _, st, _ in trips:
                if st not in top50:
                    rtoks.append(st)
                    rlvs.append(lid)
        return rtoks, rlvs

    st_rtoks, st_rlvs = get_rare_stream(st_para_triples, st_para_leaves)
    ce_rtoks, ce_rlvs = get_rare_stream(ce_para_triples, ce_para_leaves)
    part_b = analyze_rare_gap_part_b(st_rtoks, st_rlvs, ce_rtoks, ce_rlvs, seed=10755)

    out = {
        "experiment": "Exp1075",
        "title": "Stars Post-36-Affix Residual Stem Localization vs Celsus & 2.5x Rare-Stem LeafMI Gap Decomposition",
        "template": {
            "n_leaves": len(valid_leaves),
            "leaves": [f"f{l}" for l in valid_leaves],
            "n_paragraphs": len(st_para_triples),
            "n_tokens": sum(para_lengths),
        },
        "part_a_per_stem_residual_localization": {
            "MS408_Stars": part_a_stars,
            "Latin_Celsus": part_a_celsus,
        },
        "part_b_rare_stem_leaf_mi_gap": part_b,
    }
    out_path = ROOT / "results/exp1075_stars_post_36affix_residual_stems_localization_vs_celsus_and_rare_mi.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1075()
