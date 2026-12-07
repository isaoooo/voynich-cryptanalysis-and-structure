#!/usr/bin/env python3
"""
Exp1038 (Layer-4 Pivot — 3-Way Latent State Coupling [Left-18 x Top-50 x Right-18] &
Physical Word-Count Clock vs Discrete Paragraph-Entry Clock Decider):
Two decisive tests requested:
  Part A (1 Shared Latent State vs 2-3 Independent AR(1) States):
    Across all 11 full Recto+Verso Stars leaves (within-leaf demeaned paragraphs), test pairwise
    synchronization among ALL 3 dials — (Left-18 <-> Right-18), (Left-18 <-> Top-50), and
    (Right-18 <-> Top-50) — via:
      1. Within-leaf Mantel correlation of pairwise paragraph similarity matrices (2,000x within-leaf
         permutation test — strictly controlling for leaf identity & mode!).
      2. First-difference (step-size ||delta_t||) correlation across consecutive paragraphs: when
         Dial A jumps sharply between para i and i+1, does Dial B also jump?
      3. Within-leaf PC1 cross-correlation at Lag-0 vs Lag-1.

  Part B (Elapsed Word-Count Clock vs Discrete Paragraph-Entry Clock):
    For every Lag-2 paragraph pair (P_i, P_{i+2}) inside the 11 full leaves, test whether
    cos_sim(P_i, P_{i+2}) decays MORE when the intervening paragraph P_{i+1} is LONG (more
    elapsed tokens / lines) vs SHORT:
      - Raw Spearman rho(cos_sim(P_i, P_{i+2}), len(P_{i+1}))
      - Partial Spearman rho controlling for endpoint lengths (len(P_i) + len(P_{i+2}))
      - Median-split Mann-Whitney U (Short intervening P_{i+1} vs Long intervening P_{i+1})
    If similarity drops with len(P_{i+1}), memory decays by elapsed words/hand-distance;
    if invariant to len(P_{i+1}), memory ticks strictly by discrete paragraph/entry count!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Partial Spearman correlation between x and y controlling for z."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    r, p = spearmanr(ex, ey)
    return float(r), float(p)


def run_exp1038() -> dict:
    print("=== Exp1038 (Layer-4 Pivot): 3-Way Latent AR(1) Coupling & Word-Count vs Entry-Count Clock ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50 = [st for st, _ in stem_cnt.most_common(50)]
    t50_idx = {st: i for i, st in enumerate(top50)}

    by_fol = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["toks"]) >= 8:
                by_fol[cur["folio"]].append(cur)
            cur = {"folio": r.folio, "toks": [], "n_lines": 0}
        cur["n_lines"] += 1
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            cur["toks"].append((p if p in p_idx else "", st, s if s in s_idx else ""))
    if cur is not None and len(cur["toks"]) >= 8:
        by_fol[cur["folio"]].append(cur)

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in by_fol if int(re.search(r"(\d+)", f).group(1)) >= 103})
    leaves = []
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr in by_fol and fv in by_fol:
            plist = by_fol[fr] + by_fol[fv]
            Vp, V50, Vs = np.zeros((len(plist), 18)), np.zeros((len(plist), 50)), np.zeros((len(plist), 18))
            tok_lens, line_lens = [], []
            for i, pr in enumerate(plist):
                n = len(pr["toks"])
                tok_lens.append(n)
                line_lens.append(pr["n_lines"])
                for p, st, s in pr["toks"]:
                    Vp[i, p_idx[p]] += 1.0 / n
                    if st in t50_idx:
                        V50[i, t50_idx[st]] += 1.0 / n
                    Vs[i, s_idx[s]] += 1.0 / n
            dm_p = Vp - Vp.mean(axis=0, keepdims=True)
            dm_50 = V50 - V50.mean(axis=0, keepdims=True)
            dm_s = Vs - Vs.mean(axis=0, keepdims=True)
            dm_86 = np.hstack([dm_p, dm_50, dm_s])
            leaves.append({
                "leaf": f"f{ln}",
                "L18": dm_p,
                "T50": dm_50,
                "R18": dm_s,
                "C86": dm_86,
                "tok_lens": np.array(tok_lens, dtype=float),
                "line_lens": np.array(line_lens, dtype=float),
            })

    # Part A: 3-Way Latent State Coupling (Within-Leaf Mantel & Step-Size Synchronization)
    def sim_mat(M: np.ndarray) -> np.ndarray:
        nm = np.linalg.norm(M, axis=1, keepdims=True)
        Mn = M / np.where(nm > 1e-12, nm, 1.0)
        return Mn @ Mn.T

    rng = np.random.default_rng(42)
    n_perm = 2000
    pairs_3 = [("L18", "R18"), ("L18", "T50"), ("R18", "T50")]
    coupling_res = {}

    for a, b in pairs_3:
        # 1. Pooled within-leaf Mantel (correlating upper-triangle entries of S_a and S_b across all 11 leaves)
        Sa_list = [sim_mat(lf[a]) for lf in leaves]
        Sb_list = [sim_mat(lf[b]) for lf in leaves]

        def mantel_stat(orders):
            va, vb = [], []
            for Sa, Sb, o in zip(Sa_list, Sb_list, orders):
                Sb_o = Sb[np.ix_(o, o)]
                iu = np.triu_indices(len(Sa), k=1)
                va.append(Sa[iu])
                vb.append(Sb_o[iu])
            xa, xb = np.concatenate(va), np.concatenate(vb)
            return float(np.corrcoef(xa, xb)[0, 1])

        obs_r = mantel_stat([np.arange(len(Sa)) for Sa in Sa_list])
        null_rs = np.array([mantel_stat([rng.permutation(len(Sa)) for Sa in Sa_list]) for _ in range(n_perm)])
        z_m = float((obs_r - null_rs.mean()) / max(1e-12, null_rs.std()))
        p_m = float((np.sum(null_rs >= obs_r) + 1) / (n_perm + 1))

        # 2. Lag-1 adjacent-pair similarity correlation (do adjacent pairs that stay close on Dial A ALSO stay close on Dial B?)
        adj_a, adj_b = [], []
        for Sa, Sb in zip(Sa_list, Sb_list):
            for i in range(len(Sa) - 1):
                adj_a.append(Sa[i, i + 1])
                adj_b.append(Sb[i, i + 1])
        r_adj, p_adj = spearmanr(adj_a, adj_b)

        # 3. Within-leaf PC1 correlation (absolute |r| averaged across leaves) vs permutation
        def pc1_vec(M):
            _, _, Vt = np.linalg.svd(M, full_matrices=False)
            return M @ Vt[0]

        pc1_a = [pc1_vec(lf[a]) for lf in leaves]
        pc1_b = [pc1_vec(lf[b]) for lf in leaves]
        obs_pc1 = float(np.mean([abs(float(np.corrcoef(x, y)[0, 1])) for x, y in zip(pc1_a, pc1_b)]))
        null_pc1 = np.array([
            float(np.mean([abs(float(np.corrcoef(x, rng.permutation(y))[0, 1])) for x, y in zip(pc1_a, pc1_b)]))
            for _ in range(n_perm)
        ])
        z_pc1 = float((obs_pc1 - null_pc1.mean()) / max(1e-12, null_pc1.std()))
        p_pc1 = float((np.sum(null_pc1 >= obs_pc1) + 1) / (n_perm + 1))

        coupling_res[f"{a}_vs_{b}"] = {
            "within_leaf_mantel_r": round(obs_r, 4),
            "mantel_perm_z": round(z_m, 2),
            "mantel_perm_p": float(f"{p_m:.4e}"),
            "adj_step_spearman_r": round(float(r_adj), 4),
            "adj_step_p": float(f"{p_adj:.4e}"),
            "mean_abs_leaf_pc1_r": round(obs_pc1, 4),
            "pc1_null_mean": round(float(null_pc1.mean()), 4),
            "pc1_perm_z": round(z_pc1, 2),
            "pc1_perm_p": float(f"{p_pc1:.4e}"),
        }
        print(
            f"  [3-Way {a:3s}<->{b:3s}] Mantel r={obs_r:+.4f} (z={z_m:+.2f}, p={p_m:.2e}) | "
            f"AdjStep r={r_adj:+.4f} (p={p_adj:.2e}) | LeafPC1 |r|={obs_pc1:.3f} vs {null_pc1.mean():.3f} (z={z_pc1:+.2f}, p={p_pc1:.2e})"
        )

    # Part B: Elapsed Word-Count Clock vs Discrete Paragraph-Entry Clock (Lag-2 decay vs len(P_{i+1}))
    clock_res = {}
    for dname in ("L18", "T50", "R18", "C86"):
        sims_l2, mid_toks, mid_lines, end_toks = [], [], [], []
        for lf in leaves:
            M = lf[dname]
            tl, ll = lf["tok_lens"], lf["line_lens"]
            for i in range(len(M) - 2):
                sims_l2.append(cos_sim(M[i], M[i + 2]))
                mid_toks.append(tl[i + 1])
                mid_lines.append(ll[i + 1])
                end_toks.append(tl[i] + tl[i + 2])
        s_arr = np.array(sims_l2)
        mt_arr = np.array(mid_toks)
        ml_arr = np.array(mid_lines)
        et_arr = np.array(end_toks)

        r_raw_tok, p_raw_tok = spearmanr(s_arr, mt_arr)
        r_part_tok, p_part_tok = partial_spearman(s_arr, mt_arr, et_arr)
        r_part_line, p_part_line = partial_spearman(s_arr, ml_arr, et_arr)

        med_tok = float(np.median(mt_arr))
        short_s = s_arr[mt_arr <= med_tok]
        long_s = s_arr[mt_arr > med_tok]
        _, p_mw = mannwhitneyu(short_s, long_s, alternative="two-sided")

        clock_res[dname] = {
            "n_lag2_pairs": len(s_arr),
            "median_intervening_tokens": round(med_tok, 1),
            "short_mid_mean_cos": round(float(short_s.mean()), 4),
            "long_mid_mean_cos": round(float(long_s.mean()), 4),
            "short_vs_long_mw_p": float(f"{p_mw:.4e}"),
            "raw_spearman_rho_tokens": round(float(r_raw_tok), 4),
            "raw_spearman_p": float(f"{p_raw_tok:.4e}"),
            "partial_rho_tokens_ctrl_endlen": round(r_part_tok, 4),
            "partial_p_tokens": float(f"{p_part_tok:.4e}"),
            "partial_rho_lines_ctrl_endlen": round(r_part_line, 4),
            "partial_p_lines": float(f"{p_part_line:.4e}"),
        }
        print(
            f"  [Clock {dname:3s}] ShortMid={short_s.mean():+.4f} vs LongMid={long_s.mean():+.4f} (MW p={p_mw:.3f}) | "
            f"Partial rho(tok)={r_part_tok:+.4f} (p={p_part_tok:.3f}) | rho(line)={r_part_line:+.4f} (p={p_part_line:.3f})"
        )

    out = {
        "experiment": "Exp1038",
        "title": "3-Way Latent AR(1) Coupling (Left-18 x Top-50 x Right-18) & Word-Count vs Paragraph-Entry Clock Decider",
        "n_full_leaves": len(leaves),
        "three_way_latent_coupling": coupling_res,
        "word_count_vs_entry_clock": clock_res,
    }
    out_path = ROOT / "results/exp1038_3way_latent_ar1_coupling_and_word_vs_entry_clock_decider.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1038()
