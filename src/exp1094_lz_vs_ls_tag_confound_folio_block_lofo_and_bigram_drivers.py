#!/usr/bin/env python3
"""
Exp1094 (Layer-4 Direct Dissection — @Lz vs @Ls Tag-Type Confound [@ vs &], Folio-Block Permutation
& Leave-One-Folio-Out CV AUROC, Discriminating Consonant Bigrams, and Zodiac Ring/Month Gradient):
In Exp1091, @Lz (n=333) vs @Ls (n=80) survived Length x Currier_logOR_AB stratification down to
NoAE_Stripped_Stem (z=+5.33, p=0.0002), both 100% Scribe 4. However, two structural confounds
remained untested:
  1. Tag-type confound: @Lz is 90% continuous ring labels (&Lz=299, @Lz=34), whereas @Ls is 75%
     isolated star labels (@Ls=60, &Ls=13). We test ISOLATED-ONLY (@Lz n=34 vs @Ls n=60),
     CONTINUOUS-ONLY (&Lz n=299 vs &Ls n=13), and WITHIN-ZODIAC (@Lz n=34 vs &Lz n=299).
  2. Folio-cluster confound: @Lz and @Ls sit on disjoint folio sets (Zodiac vs Astro). We run
     BOTH folio-level block permutation (5,000x permuting folio labels) AND Leave-One-Folio-Out
     (LOFO) CV AUROC (Base: logOR_AB + len vs Full: + NoAE_Stripped_Stem char bigrams).
  3. Driver dissection: Exact discriminating consonant bigrams (Fisher + BH-FDR), plus inner vs
     outer ring & 12-month Zodiac gradient along the frozen @Lz-vs-@Ls consonant axis.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        idx = order[r]
        val = min(prev, pvals[idx] * m / (r + 1))
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def perm_jsd_tokens(
    items: list[tuple[int, str, str]],  # (y in {0,1}, stratum, token_str)
    bg_vocab: list[str],
    rng: np.random.Generator,
    n_perm: int = 5000,
) -> dict:
    B = len(bg_vocab)
    b_idx = {b: i for i, b in enumerate(bg_vocab)}
    rows = np.zeros((len(items), B), dtype=float)
    y_arr = np.zeros(len(items), dtype=int)
    strata = defaultdict(list)
    for i, (y, st, w) in enumerate(items):
        y_arr[i] = y
        strata[st].append(i)
        s = f"^{w}$"
        for k in range(len(s) - 1):
            bg = s[k:k + 2]
            if bg in b_idx:
                rows[i, b_idx[bg]] += 1.0

    def jsd2(ya: np.ndarray) -> float:
        if np.sum(ya == 0) == 0 or np.sum(ya == 1) == 0:
            return 0.0
        v0 = rows[ya == 0].sum(axis=0) + 1e-6; v0 /= v0.sum()
        v1 = rows[ya == 1].sum(axis=0) + 1e-6; v1 /= v1.sum()
        return float(jensenshannon(v0, v1) ** 2)

    obs = jsd2(y_arr)
    s_idxs = [np.array(v, dtype=int) for v in strata.values() if len(v) > 1 and len(set(y_arr[v])) > 1]
    nulls = []
    for _ in range(n_perm):
        yp = y_arr.copy()
        for idxs in s_idxs:
            yp[idxs] = rng.permutation(yp[idxs])
        nulls.append(jsd2(yp))
    na = np.array(nulls)
    z = float((obs - na.mean()) / (na.std() + 1e-12))
    p = float((np.sum(na >= obs - 1e-15) + 1) / (n_perm + 1))
    return {
        "n0": int(np.sum(y_arr == 0)),
        "n1": int(np.sum(y_arr == 1)),
        "obs_jsd_bits": round(obs / np.log(2), 5),
        "null_jsd_bits": round(float(na.mean()) / np.log(2), 5),
        "z_score": round(z, 2),
        "p_perm": float(f"{p:.4e}"),
    }


def folio_block_perm_jsd(
    folio_rows: list[tuple[str, int, np.ndarray]],  # (folio, y in {0,1}, summed_bg_row)
    rng: np.random.Generator,
    n_perm: int = 5000,
) -> dict:
    """Permutes folio-level group labels across folios (preserving folio clustering strictly!)."""
    y_f = np.array([y for _, y, _ in folio_rows], dtype=int)
    R = np.array([r for _, _, r in folio_rows], dtype=float)

    def jsd2(ya: np.ndarray) -> float:
        v0 = R[ya == 0].sum(axis=0) + 1e-6; v0 /= v0.sum()
        v1 = R[ya == 1].sum(axis=0) + 1e-6; v1 /= v1.sum()
        return float(jensenshannon(v0, v1) ** 2)

    obs = jsd2(y_f)
    nulls = [jsd2(rng.permutation(y_f)) for _ in range(n_perm)]
    na = np.array(nulls)
    z = float((obs - na.mean()) / (na.std() + 1e-12))
    p = float((np.sum(na >= obs - 1e-15) + 1) / (n_perm + 1))
    return {
        "n_folios_0": int(np.sum(y_f == 0)),
        "n_folios_1": int(np.sum(y_f == 1)),
        "obs_jsd_bits": round(obs / np.log(2), 5),
        "null_jsd_bits": round(float(na.mean()) / np.log(2), 5),
        "z_score": round(z, 2),
        "p_perm": float(f"{p:.4e}"),
    }


def lofo_ridge_auroc(X: np.ndarray, y: np.ndarray, folios: list[str], alpha: float = 5.0) -> float:
    """Strict Leave-One-Folio-Out (LOFO) CV AUROC."""
    scores = np.zeros(len(y), dtype=float)
    f_arr = np.array(folios)
    for f in sorted(set(folios)):
        te = (f_arr == f)
        tr = ~te
        Xtr, ytr = X[tr], y[tr].astype(float)
        xm = Xtr.mean(axis=0, keepdims=True)
        xs = Xtr.std(axis=0, keepdims=True) + 1e-8
        Xtr_s = (Xtr - xm) / xs
        Xte_s = (X[te] - xm) / xs
        w = np.linalg.solve(Xtr_s.T @ Xtr_s + alpha * np.eye(Xtr_s.shape[1]), Xtr_s.T @ (ytr - ytr.mean()))
        scores[te] = Xte_s @ w
    u, _ = mannwhitneyu(scores[y == 1], scores[y == 0], alternative="two-sided")
    return float(u / (np.sum(y == 1) * np.sum(y == 0)))


def run_exp1094() -> dict:
    print("=== Exp1094 (Layer-4 Direct Dissection): @Lz vs @Ls Tag-Type Confound (@ vs &), Folio-Block Perm, LOFO AUROC & Bigram Drivers ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def peel_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st if st else w

    def no_ae(w: str) -> str:
        s = re.sub(r"[ae]", "", w)
        return s if s else "<V>"

    def peel_no_ae_stem(w: str) -> str:
        return no_ae(peel_stem(w))

    def len_bin(w: str) -> str:
        L = len(w)
        return "L<=4" if L <= 4 else ("L5-6" if L <= 6 else "L7+")

    cur_lang = {f: (m.get("L", "?") if isinstance(m, dict) else getattr(m, "language", "?")) for f, m in fmeta.items()}
    prose_A_ws = [t.word for r in lines if r.locus_class == "P" and cur_lang.get(r.folio) == "A" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    prose_B_ws = [t.word for r in lines if r.locus_class == "P" and cur_lang.get(r.folio) == "B" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]

    raw_txt = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore")
    recs = []  # (cat, tag_prefix, folio, word)
    for ln in raw_txt.splitlines():
        m = re.match(r"^<(f\d+[rv]\d*)\.\d+,([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if loc.endswith("Lz"):
            cat = "@Lz"
        elif loc.endswith("Ls"):
            cat = "@Ls"
        else:
            continue
        tag_pref = loc[0]  # '@', '&', '+', '=', '*'
        clean = re.sub(r"<[^>]*>|\{[^}]*\}|[!,?*%]", " ", body)
        clean = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", clean)
        ws = [w for w in re.split(r"[.\s]+", clean.strip()) if re.match(r"^[a-z]+$", w)]
        for w in ws:
            recs.append((cat, tag_pref, fol, w))

    rng = np.random.default_rng(1094)
    reprs = [
        ("Raw_Word", lambda w: w),
        ("Affix_Stripped_Stem", peel_stem),
        ("NoAE_Stripped_Stem", peel_no_ae_stem),
    ]

    part1_tag_confound = {}
    part2_folio_block_and_lofo = {}

    for rname, fn in reprs:
        cA = Counter(fn(w) for w in prose_A_ws)
        cB = Counter(fn(w) for w in prose_B_ws)
        nA, nB = len(prose_A_ws), len(prose_B_ws)

        def log_or_ab(tok: str) -> tuple[float, bool]:
            a, b = cA[tok], cB[tok]
            return float(np.log2(((a + 0.5) / (nA + 1.0)) / ((b + 0.5) / (nB + 1.0)))), (a + b) >= 1

        tok_data = []
        for cat, tp, fol, w in recs:
            t = fn(w)
            lor, inp = log_or_ab(t)
            tok_data.append((1 if cat == "@Ls" else 0, tp, fol, w, t, lor, inp))

        seen_lors = np.array([x[5] for x in tok_data if x[6]])
        q25, q50, q75 = np.percentile(seen_lors, [25, 50, 75])

        def lor_bin(lor: float, inp: bool) -> str:
            if not inp: return "UNSEEN"
            if lor <= q25: return "Q1"
            if lor <= q50: return "Q2"
            if lor <= q75: return "Q3"
            return "Q4"

        bg_c = Counter()
        for x in tok_data:
            s = f"^{x[4]}$"
            for i in range(len(s) - 1):
                bg_c[s[i:i + 2]] += 1
        bg_vocab = [b for b, _ in bg_c.most_common(60)]
        b_idx = {b: i for i, b in enumerate(bg_vocab)}

        # --- PART 1: Tag-Type Confound (@ vs &) ---
        # (a) Isolated-only: @Lz (n=34) vs @Ls (n=60)
        iso = [(x[0], f"{len_bin(x[3])}_{lor_bin(x[5], x[6])}", x[4]) for x in tok_data if x[1] == "@"]
        iso_len = [(x[0], len_bin(x[3]), x[4]) for x in tok_data if x[1] == "@"]
        res_iso_ab = perm_jsd_tokens(iso, bg_vocab, rng, n_perm=5000)
        res_iso_len = perm_jsd_tokens(iso_len, bg_vocab, rng, n_perm=5000)

        # (b) Continuous-only: &Lz (n=299) vs &Ls (n=13)
        cont = [(x[0], f"{len_bin(x[3])}_{lor_bin(x[5], x[6])}", x[4]) for x in tok_data if x[1] == "&"]
        cont_len = [(x[0], len_bin(x[3]), x[4]) for x in tok_data if x[1] == "&"]
        res_cont_ab = perm_jsd_tokens(cont, bg_vocab, rng, n_perm=5000)
        res_cont_len = perm_jsd_tokens(cont_len, bg_vocab, rng, n_perm=5000)

        # (c) Within-Zodiac sanity check: @Lz (n=34) vs &Lz (n=299)
        wz = [(1 if x[1] == "@" else 0, len_bin(x[3]), x[4]) for x in tok_data if x[0] == 0 and x[1] in ("@", "&")]
        res_wz = perm_jsd_tokens(wz, bg_vocab, rng, n_perm=5000)

        part1_tag_confound[rname] = {
            "isolated_atLz_vs_atLs_ctrl_len": res_iso_len,
            "isolated_atLz_vs_atLs_ctrl_len_and_curAB": res_iso_ab,
            "continuous_ampLz_vs_ampLs_ctrl_len": res_cont_len,
            "continuous_ampLz_vs_ampLs_ctrl_len_and_curAB": res_cont_ab,
            "within_zodiac_atLz_vs_ampLz_ctrl_len": res_wz,
        }

        # --- PART 2: Folio-Block Permutation & Leave-One-Folio-Out (LOFO) AUROC ---
        # Aggregate bigram counts per (folio, cat)
        f_agg = defaultdict(lambda: np.zeros(len(bg_vocab), dtype=float))
        for x in tok_data:
            s = f"^{x[4]}$"
            for i in range(len(s) - 1):
                bg = s[i:i + 2]
                if bg in b_idx:
                    f_agg[(x[2], x[0])][b_idx[bg]] += 1.0
        f_rows = [(fol, y, vec) for (fol, y), vec in sorted(f_agg.items())]
        res_fblock = folio_block_perm_jsd(f_rows, rng, n_perm=5000)

        # Also folio-block perm strictly on isolated-only (@Lz vs @Ls)
        f_agg_iso = defaultdict(lambda: np.zeros(len(bg_vocab), dtype=float))
        for x in tok_data:
            if x[1] != "@": continue
            s = f"^{x[4]}$"
            for i in range(len(s) - 1):
                bg = s[i:i + 2]
                if bg in b_idx:
                    f_agg_iso[(x[2], x[0])][b_idx[bg]] += 1.0
        f_rows_iso = [(fol, y, vec) for (fol, y), vec in sorted(f_agg_iso.items())]
        res_fblock_iso = folio_block_perm_jsd(f_rows_iso, rng, n_perm=5000)

        # Strict LOFO CV AUROC
        X_base = np.array([[x[5], float(x[6]), float(len(x[3]))] for x in tok_data], dtype=float)
        X_bg = np.zeros((len(tok_data), min(40, len(bg_vocab))), dtype=float)
        for i, x in enumerate(tok_data):
            s = f"^{x[4]}$"
            for k in range(len(s) - 1):
                bg = s[k:k + 2]
                if bg in b_idx and b_idx[bg] < 40:
                    X_bg[i, b_idx[bg]] += 1.0
        y_vec = np.array([x[0] for x in tok_data], dtype=int)
        f_list = [x[2] for x in tok_data]
        lofo_base = lofo_ridge_auroc(X_base, y_vec, f_list, alpha=1.0)
        lofo_full = lofo_ridge_auroc(np.hstack([X_base, X_bg]), y_vec, f_list, alpha=5.0)

        part2_folio_block_and_lofo[rname] = {
            "folio_block_perm_all": res_fblock,
            "folio_block_perm_isolated_only": res_fblock_iso,
            "lofo_cv_auroc_base_curAB_len": round(lofo_base, 4),
            "lofo_cv_auroc_full_plus_bigrams": round(lofo_full, 4),
            "lofo_delta_auroc": round(lofo_full - lofo_base, 4),
        }

        print(
            f"  [{rname:19s}] Iso(@Lz vs @Ls, CurAB): z={res_iso_ab['z_score']:+.2f} (p={res_iso_ab['p_perm']:.4f}) | "
            f"Cont(&Lz vs &Ls, CurAB): z={res_cont_ab['z_score']:+.2f} (p={res_cont_ab['p_perm']:.4f}) | "
            f"WithinZod(@ vs &): z={res_wz['z_score']:+.2f} (p={res_wz['p_perm']:.4f}) || "
            f"FolioBlock(All): z={res_fblock['z_score']:+.2f} (p={res_fblock['p_perm']:.4f}) | "
            f"FolioBlock(Iso): z={res_fblock_iso['z_score']:+.2f} (p={res_fblock_iso['p_perm']:.4f}) | "
            f"LOFO AUROC {lofo_base:.3f} -> {lofo_full:.3f} (d={lofo_full-lofo_base:+.3f})"
        )

    # --- PART 3: Exact Discriminating NoAE_Stripped_Stem Character Bigrams + 12-Month Zodiac Gradient ---
    lz_bg, ls_bg = Counter(), Counter()
    for cat, tp, fol, w in recs:
        t = peel_no_ae_stem(w)
        s = f"^{t}$"
        bgs = [s[i:i + 2] for i in range(len(s) - 1)]
        if cat == "@Lz": lz_bg.update(bgs)
        else: ls_bg.update(bgs)
    n_lz_b, n_ls_b = sum(lz_bg.values()), sum(ls_bg.values())
    cand_bgs = [b for b in set(lz_bg) | set(ls_bg) if lz_bg[b] + ls_bg[b] >= 8]
    bg_rows = []
    for b in cand_bgs:
        a, c = ls_bg[b], lz_bg[b]
        _, pv = fisher_exact([[a, n_ls_b - a], [c, n_lz_b - c]], alternative="two-sided")
        bg_rows.append({
            "bigram": b, "ls_n": a, "ls_pct": round(100.0 * a / n_ls_b, 2),
            "lz_n": c, "lz_pct": round(100.0 * c / n_lz_b, 2),
            "ratio_ls_over_lz": round((a / n_ls_b) / max(c / n_lz_b, 1e-6), 2),
            "p_fisher": float(f"{pv:.4e}"),
        })
    bqs = bh_fdr([r["p_fisher"] for r in bg_rows])
    for r, q in zip(bg_rows, bqs):
        r["q_bh"] = round(q, 4)
    bg_rows_sorted = sorted(bg_rows, key=lambda x: x["p_fisher"])
    n_bg_bh = sum(1 for r in bg_rows if r["q_bh"] < 0.05)
    print(f"  [Part3 NoAE_Stripped_Stem Bigrams] BH-FDR<0.05 = {n_bg_bh}/{len(bg_rows)}")
    for r in bg_rows_sorted[:8]:
        print(f"    bg='{r['bigram']}': @Ls {r['ls_n']}/{n_ls_b} ({r['ls_pct']}%) vs @Lz {r['lz_n']}/{n_lz_b} ({r['lz_pct']}%) | {r['ratio_ls_over_lz']}x | p={r['p_fisher']:.2e}, q={r['q_bh']:.4f}")

    # 12-month Zodiac gradient along the top bigram log-odds score
    zod_order = ["f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"]
    zod_decl = [-8.0, 4.0, 4.0, 16.0, 16.0, 23.0, 21.0, 14.0, 2.0, -10.0, -19.0, -23.0]
    bg_w = {r["bigram"]: np.log2((r["ls_pct"] + 0.1) / (r["lz_pct"] + 0.1)) for r in bg_rows}
    month_scores = []
    for fol in zod_order:
        ws_f = [peel_no_ae_stem(w) for c, _, f, w in recs if c == "@Lz" and f == fol]
        sc_list = []
        for t in ws_f:
            s = f"^{t}$"
            vals = [bg_w.get(s[i:i + 2], 0.0) for i in range(len(s) - 1)]
            sc_list.append(float(np.mean(vals)) if vals else 0.0)
        month_scores.append(float(np.mean(sc_list)) if sc_list else 0.0)
    rho_ord, p_ord = spearmanr(range(12), month_scores)
    rho_dec, p_dec = spearmanr(zod_decl, month_scores)
    print(f"  [Zodiac 12-Month Gradient on @Ls-vs-@Lz Axis]: vs order rho={rho_ord:+.3f} (p={p_ord:.3f}) | vs solar decl rho={rho_dec:+.3f} (p={p_dec:.3f})")

    out = {
        "experiment": "Exp1094",
        "title": "Dissecting @Lz vs @Ls: Tag-Type Confound (@ vs &), Folio-Block Permutation, LOFO AUROC & Consonant Bigram Drivers",
        "part1_tag_type_confound": part1_tag_confound,
        "part2_folio_block_and_lofo": part2_folio_block_and_lofo,
        "part3_consonant_bigram_drivers": {
            "n_bigrams_tested": len(bg_rows),
            "n_bh_fdr_005": n_bg_bh,
            "top_12_bigrams": bg_rows_sorted[:12],
            "zodiac_12month_gradient": {
                "rho_vs_month_order": round(float(rho_ord), 4),
                "p_vs_month_order": round(float(p_ord), 4),
                "rho_vs_solar_decl": round(float(rho_dec), 4),
                "p_vs_solar_decl": round(float(p_dec), 4),
            },
        },
    }
    out_path = ROOT / "results/exp1094_lz_vs_ls_tag_confound_folio_block_lofo_and_bigram_drivers.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1094()
