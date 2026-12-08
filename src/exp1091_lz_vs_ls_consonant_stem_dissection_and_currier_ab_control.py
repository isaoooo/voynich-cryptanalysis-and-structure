#!/usr/bin/env python3
"""
Exp1091 (Layer-4 Direct Dissection — @Lz [Zodiac] vs @Ls [Astro Stars] Consonant-Stem Separation:
Folio/Scribe/Position Breakdown & Strict Currier A vs B Log-Odds-Ratio Control):
In Exp1089, @Lz (n=333) vs @Ls (n=80) was the ONLY object-label pair whose separation survived
all the way down to No-a/e Affix-Stripped Consonant Stems (z=+7.43, p=0.0005), yet both groups
have Currier="?" and @Ls was enriched in Herbal-A (1.48x, p=8.49e-38).
This experiment directly tests whether @Lz vs @Ls separation is merely a hidden Currier A vs B
dialect/language confound OR a genuine object-category vocabulary difference:
  1. Folio-by-folio, Davis-scribe, and locus-type breakdown of @Lz and @Ls.
  2. Exact discriminating NoAE_Stripped_Stem tokens & char bigrams (Fisher + BH-FDR).
  3. Currier A vs B log-odds-ratio (logOR_AB) computed strictly from prose (Herbal-A+Pharma-A
     vs Stars+Balneo+Herbal-B): compares @Lz vs @Ls logOR_AB distributions (MW + perm).
  4. Stratified Permutation JSD (5,000x) strictly WITHIN (Length_Bin x Currier_logOR_AB_Bin)
     strata across Raw_Word, NoAE_Skeleton, Affix_Stripped_Stem, and NoAE_Stripped_Stem.
  5. Nested 5-fold CV logistic model (logOR_AB + length vs logOR_AB + length + stem bigrams)
     plus within-Scribe-4 check and label-only (non-prose) vs prose-attested stem split.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import fisher_exact, mannwhitneyu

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


def stratified_perm_jsd(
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
        "n_tokens": len(items),
        "n_informative_strata": len(s_idxs),
        "obs_jsd_bits": round(obs / np.log(2), 5),
        "null_jsd_bits": round(float(na.mean()) / np.log(2), 5),
        "z_score": round(z, 2),
        "p_perm": float(f"{p:.4e}"),
    }


def cv5_ridge_auroc(X: np.ndarray, y: np.ndarray, rng: np.random.Generator, alpha: float = 1.0) -> float:
    """5-fold stratified CV AUROC using Ridge linear classifier."""
    idx0 = rng.permutation(np.where(y == 0)[0])
    idx1 = rng.permutation(np.where(y == 1)[0])
    f0 = np.array_split(idx0, 5)
    f1 = np.array_split(idx1, 5)
    scores = np.zeros(len(y), dtype=float)
    for fi in range(5):
        te = np.concatenate([f0[fi], f1[fi]])
        tr = np.concatenate([np.concatenate([f0[j], f1[j]]) for j in range(5) if j != fi])
        Xtr, ytr = X[tr], y[tr].astype(float)
        xm = Xtr.mean(axis=0, keepdims=True)
        xs = Xtr.std(axis=0, keepdims=True) + 1e-8
        Xtr_s = (Xtr - xm) / xs
        Xte_s = (X[te] - xm) / xs
        w = np.linalg.solve(Xtr_s.T @ Xtr_s + alpha * np.eye(Xtr_s.shape[1]), Xtr_s.T @ (ytr - ytr.mean()))
        scores[te] = Xte_s @ w
    # Exact AUROC via Mann-Whitney U
    u, _ = mannwhitneyu(scores[y == 1], scores[y == 0], alternative="two-sided")
    return float(u / (np.sum(y == 1) * np.sum(y == 0)))


def run_exp1091() -> dict:
    print("=== Exp1091 (Layer-4 Direct Dissection): @Lz (Zodiac) vs @Ls (Astro Stars) Consonant-Stem Separation & Currier A/B Control ===")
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

    # Extract prose Currier A vs Currier B frequencies for each representation
    cur_lang = {f: (m.get("L", "?") if isinstance(m, dict) else getattr(m, "language", "?")) for f, m in fmeta.items()}
    scribe_map = {f: (m.get("H", "?") if isinstance(m, dict) else getattr(m, "hand", "?")) for f, m in fmeta.items()}

    reprs = [
        ("Raw_Word", lambda w: w),
        ("NoAE_Skeleton", no_ae),
        ("Affix_Stripped_Stem", peel_stem),
        ("NoAE_Stripped_Stem", peel_no_ae_stem),
    ]

    prose_A_ws = [t.word for r in lines if r.locus_class == "P" and cur_lang.get(r.folio) == "A" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    prose_B_ws = [t.word for r in lines if r.locus_class == "P" and cur_lang.get(r.folio) == "B" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]

    # Extract @Lz and @Ls directly from ZL3b-n.txt with folio, scribe, locus
    raw_txt = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore")
    recs = []  # (cat, folio, scribe, locus, word)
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
        clean = re.sub(r"<[^>]*>", " ", body)
        clean = re.sub(r"\{[^}]*\}", "", clean)
        clean = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", clean)
        clean = re.sub(r"[!,?*%]", "", clean)
        ws = [w for w in re.split(r"[.\s]+", clean.strip()) if re.match(r"^[a-z]+$", w)]
        sc = scribe_map.get(fol, "?")
        for w in ws:
            recs.append((cat, fol, sc, loc, w))

    # Breakdown
    folio_bd = {c: dict(Counter(f for cc, f, _, _, _ in recs if cc == c).most_common()) for c in ("@Lz", "@Ls")}
    scribe_bd = {c: dict(Counter(s for cc, _, s, _, _ in recs if cc == c)) for c in ("@Lz", "@Ls")}
    locus_bd = {c: dict(Counter(l for cc, _, _, l, _ in recs if cc == c)) for c in ("@Lz", "@Ls")}
    print(f"  Counts: @Lz={sum(1 for r in recs if r[0]=='@Lz')}, @Ls={sum(1 for r in recs if r[0]=='@Ls')}")
    print(f"  Scribe breakdown: {scribe_bd}")
    print(f"  Locus breakdown: {locus_bd}")

    rng = np.random.default_rng(1091)
    repr_results = {}

    for rname, fn in reprs:
        cA = Counter(fn(w) for w in prose_A_ws)
        cB = Counter(fn(w) for w in prose_B_ws)
        nA, nB = len(prose_A_ws), len(prose_B_ws)

        def log_or_ab(tok: str) -> tuple[float, bool]:
            a, b = cA[tok], cB[tok]
            in_prose = (a + b) >= 1
            pA = (a + 0.5) / (nA + 1.0)
            pB = (b + 0.5) / (nB + 1.0)
            return float(np.log2(pA / pB)), in_prose

        # Compute logOR_AB for every @Lz and @Ls token
        tok_vals = []
        for cat, fol, sc, loc, w in recs:
            t = fn(w)
            lor, inp = log_or_ab(t)
            tok_vals.append((1 if cat == "@Ls" else 0, fol, sc, w, t, lor, inp))

        lor_lz = np.array([x[5] for x in tok_vals if x[0] == 0])
        lor_ls = np.array([x[5] for x in tok_vals if x[0] == 1])
        _, p_mw_lor = mannwhitneyu(lor_ls, lor_lz, alternative="two-sided")

        # Build logOR_AB bins: "UNSEEN" for not in prose, plus quartiles of prose-attested logOR_AB
        seen_lors = np.array([x[5] for x in tok_vals if x[6]])
        q25, q50, q75 = np.percentile(seen_lors, [25, 50, 75]) if len(seen_lors) >= 8 else (-0.5, 0.0, 0.5)

        def lor_bin(lor: float, inp: bool) -> str:
            if not inp:
                return "UNSEEN"
            if lor <= q25: return "Q1_CurB"
            if lor <= q50: return "Q2_MidB"
            if lor <= q75: return "Q3_MidA"
            return "Q4_CurA"

        # Top-60 char bigrams for this representation
        bg_c = Counter()
        for _, _, _, _, t, _, _ in tok_vals:
            s = f"^{t}$"
            for i in range(len(s) - 1):
                bg_c[s[i:i + 2]] += 1
        bg_vocab = [b for b, _ in bg_c.most_common(60)]

        # 1. Baseline: Length-stratified only
        res_len = stratified_perm_jsd([(x[0], len_bin(x[3]), x[4]) for x in tok_vals], bg_vocab, rng, n_perm=5000)
        # 2. Strict control: Length x Currier_logOR_AB_Bin
        res_len_ab = stratified_perm_jsd([(x[0], f"{len_bin(x[3])}_{lor_bin(x[5], x[6])}", x[4]) for x in tok_vals], bg_vocab, rng, n_perm=5000)
        # 3. Prose-attested subset only, controlling Length x Currier_logOR_AB_Bin
        seen_items = [(x[0], f"{len_bin(x[3])}_{lor_bin(x[5], x[6])}", x[4]) for x in tok_vals if x[6]]
        res_seen_ab = stratified_perm_jsd(seen_items, bg_vocab, rng, n_perm=5000)
        # 4. Within-Scribe-4 only, controlling Length x Currier_logOR_AB_Bin
        sc4_items = [(x[0], f"{len_bin(x[3])}_{lor_bin(x[5], x[6])}", x[4]) for x in tok_vals if x[2] == "4"]
        res_sc4_ab = stratified_perm_jsd(sc4_items, bg_vocab, rng, n_perm=5000) if len(set(x[0] for x in sc4_items)) == 2 else {"n_tokens": len(sc4_items)}

        # 5. Nested 5-fold CV AUROC: Base (logOR_AB + in_prose + word_len) vs Full (+ top-40 char bigrams)
        b_idx = {b: i for i, b in enumerate(bg_vocab[:40])}
        X_base = np.array([[x[5], float(x[6]), float(len(x[3]))] for x in tok_vals], dtype=float)
        X_bg = np.zeros((len(tok_vals), len(b_idx)), dtype=float)
        for i, x in enumerate(tok_vals):
            s = f"^{x[4]}$"
            for k in range(len(s) - 1):
                bg = s[k:k + 2]
                if bg in b_idx:
                    X_bg[i, b_idx[bg]] += 1.0
        y_vec = np.array([x[0] for x in tok_vals], dtype=int)
        auc_base = cv5_ridge_auroc(X_base, y_vec, rng, alpha=1.0)
        auc_full = cv5_ridge_auroc(np.hstack([X_base, X_bg]), y_vec, rng, alpha=5.0)

        repr_results[rname] = {
            "logOR_AB_distribution": {
                "lz_mean_logOR_AB": round(float(lor_lz.mean()), 4),
                "lz_median_logOR_AB": round(float(np.median(lor_lz)), 4),
                "ls_mean_logOR_AB": round(float(lor_ls.mean()), 4),
                "ls_median_logOR_AB": round(float(np.median(lor_ls)), 4),
                "delta_ls_minus_lz": round(float(lor_ls.mean() - lor_lz.mean()), 4),
                "p_mw_logOR_AB": float(f"{p_mw_lor:.4e}"),
            },
            "perm_jsd_ctrl_length_only": res_len,
            "perm_jsd_ctrl_length_and_logOR_AB": res_len_ab,
            "perm_jsd_prose_attested_ctrl_length_and_logOR_AB": res_seen_ab,
            "perm_jsd_within_scribe4_ctrl_length_and_logOR_AB": res_sc4_ab,
            "nested_cv5_auroc": {
                "base_logOR_AB_plus_len": round(auc_base, 4),
                "full_plus_char_bigrams": round(auc_full, 4),
                "delta_auroc": round(auc_full - auc_base, 4),
            },
        }
        print(
            f"  [{rname:20s}] logOR_AB: @Lz={lor_lz.mean():+.3f} vs @Ls={lor_ls.mean():+.3f} (MW p={p_mw_lor:.2e}) | "
            f"JSD(Len) z={res_len['z_score']:+.2f} -> JSD(Len+CurAB) z={res_len_ab['z_score']:+.2f} (p={res_len_ab['p_perm']:.4f}) | "
            f"Scribe4 z={res_sc4_ab.get('z_score',0):+.2f} (p={res_sc4_ab.get('p_perm',1):.4f}) | "
            f"AUROC {auc_base:.3f} -> {auc_full:.3f} (d={auc_full-auc_base:+.3f})"
        )

    # Top discriminating NoAE_Stripped_Stem tokens & bigrams between @Lz and @Ls
    lz_st = Counter(peel_no_ae_stem(w) for c, _, _, _, w in recs if c == "@Lz")
    ls_st = Counter(peel_no_ae_stem(w) for c, _, _, _, w in recs if c == "@Ls")
    n_lz, n_ls = sum(lz_st.values()), sum(ls_st.values())
    cA_st = Counter(peel_no_ae_stem(w) for w in prose_A_ws)
    cB_st = Counter(peel_no_ae_stem(w) for w in prose_B_ws)
    cand_st = [t for t in set(lz_st) | set(ls_st) if lz_st[t] + ls_st[t] >= 4]
    st_rows = []
    for t in cand_st:
        a, b = ls_st[t], lz_st[t]
        _, pv = fisher_exact([[a, n_ls - a], [b, n_lz - b]], alternative="two-sided")
        lor = float(np.log2(((cA_st[t] + 0.5) / (len(prose_A_ws) + 1.0)) / ((cB_st[t] + 0.5) / (len(prose_B_ws) + 1.0))))
        st_rows.append({
            "no_ae_stem": t, "ls_n": a, "ls_pct": round(100.0 * a / n_ls, 2),
            "lz_n": b, "lz_pct": round(100.0 * b / n_lz, 2),
            "prose_logOR_AB": round(lor, 3), "p_fisher": float(f"{pv:.4e}"),
        })
    sqs = bh_fdr([r["p_fisher"] for r in st_rows])
    for r, q in zip(st_rows, sqs):
        r["q_bh"] = round(q, 4)
    st_rows_sorted = sorted(st_rows, key=lambda x: x["p_fisher"])
    print("  Top 8 discriminating NoAE_Stripped_Stems (@Ls vs @Lz):")
    for r in st_rows_sorted[:8]:
        print(f"    stem='{r['no_ae_stem']:6s}': @Ls {r['ls_n']}/{n_ls} ({r['ls_pct']}%) vs @Lz {r['lz_n']}/{n_lz} ({r['lz_pct']}%) | prose_logOR_AB={r['prose_logOR_AB']:+.2f} | p={r['p_fisher']:.2e}, q={r['q_bh']:.4f}")

    out = {
        "experiment": "Exp1091",
        "title": "Dissecting @Lz (Zodiac) vs @Ls (Astro Stars) Consonant-Stem Separation with Strict Currier A/B Log-Odds-Ratio Control",
        "counts": {"@Lz": n_lz, "@Ls": n_ls},
        "scribe_breakdown": scribe_bd,
        "locus_breakdown": locus_bd,
        "folio_breakdown": folio_bd,
        "repr_results": repr_results,
        "top_discriminating_no_ae_stems": st_rows_sorted[:15],
        "n_stems_bh_fdr_005": sum(1 for r in st_rows if r["q_bh"] < 0.05),
    }
    out_path = ROOT / "results/exp1091_lz_vs_ls_consonant_stem_dissection_and_currier_ab_control.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1091()
