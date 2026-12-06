#!/usr/bin/env python3
"""
Exp649 (勝負手・W3): Complete Morphological Anatomy of `Lc` Pharmaceutical Jars/Containers (`n = 36`)
vs `Lf` Plant-Part Labels (`n = 205`) on the Exact Same Pharma Folios & Full-Manuscript Prose
====================================================================================================
Exp645 proved that `Lc` Pharma Jars are the most morphologically distinctive physical anchor in MS 408:
0% `-ol`, 0% `-ar`, 0% `-or`, 0% `-edy`, 0% `-ey`, concentrating in `-y_bare` (36.1%) + `OTHER_cons` (30.6%).

Here we dissect what structural marker specifically encodes "Container/Vessel (`Lc`)" vs "Botanical Ingredient (`Lf`)"
strictly on the EXACT SAME Pharmaceutical folios (100% same-section, same-dialect Currier-A control):
  1. Complete Feature Scan (Prefix, Gallows, Medial Vowel, Suffix, Length, Sub-suffix `OTHER_cons` breakdown)
     with exact Fisher / Mann-Whitney tests + BH-FDR.
  2. Compound-Extension Test: Do `Lc` Jar labels systematically contain `Lf` Plant stems as substrings
     (`[Lf_stem + ext]` or `[pref + Lf_stem]`), or are they an independent lexical class? (2,000x length-matched perm).
  3. Full-Manuscript Prose Reverse-Lookup: Where do `Lc`'s exact words and 4-char core stems appear across
     all 7 prose sections (Herbal-A, Pharma-A, Herbal-B, Balneo, Q20, Astro, Cosmo), compared to `Lf`?
  4. Strict Leave-One-Folio-Out (LOFO) Interpretable 4-Feature Morphological Classifier (`Lc` vs `Lf`)
     on unseen Pharma folios (AUROC + 2,000x label-permutation p-value).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

LIQ4 = ("al", "ol", "ar", "or")


def classify_suf10(w: str) -> str:
    if w.endswith("edy") or w.endswith("eedy"):
        return "edy"
    if w.endswith("ey") or w.endswith("eey"):
        return "ey"
    if w.endswith("dy"):
        return "dy_other"
    if w.endswith("al"):
        return "al"
    if w.endswith("ol"):
        return "ol"
    if w.endswith("ar"):
        return "ar"
    if w.endswith("or"):
        return "or"
    if w.endswith("in") or w.endswith("n"):
        return "in_n"
    if w.endswith("y"):
        return "y_bare"
    return "OTHER_cons"


def get_prefix_cls(w: str) -> str:
    for p in ("qo", "ch", "sh", "ot", "ok", "op", "of", "ol", "or", "o", "d", "s", "y"):
        if w.startswith(p) and len(w) > len(p):
            if p in ("ot", "ok", "op", "of", "ol", "or", "o"):
                return "P:o"
            if p in ("ch", "sh"):
                return "P:ch_sh"
            return f"P:{p}"
    return "P:OTHER"


def get_gallows(w: str) -> str:
    for g in ("p", "f", "k", "t"):
        if g in w:
            return f"G:{g}"
    return "G:NONE"


def auroc_from_scores(y_true: list[int], y_score: list[float]) -> float:
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def run_exp649() -> dict:
    print("=" * 72)
    print("EXP 649 (勝負手): Lc PHARMA JARS CONTAINER ANATOMY vs Lf PLANTS & PROSE")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lc_items = []  # (folio, word)
    lf_items = []
    pharma_prose = []
    sec_prose = defaultdict(list)
    other_labels = defaultdict(list)

    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        lt = ln.locus_type.lstrip("@+*&~=")
        ws = [t.word for t in ln.tokens]

        if ln.locus_class == "P":
            sec_key = f"{sec}_{dial}" if sec == "H" else sec
            sec_prose[sec_key].extend(ws)
            if sec == "P":
                pharma_prose.extend(ws)
        elif lt.startswith("Lc"):
            for w in ws:
                lc_items.append((fol, w))
        elif lt.startswith("Lf"):
            for w in ws:
                lf_items.append((fol, w))
        elif lt.startswith(("Lz", "Ln", "Lt", "Ls")):
            other_labels[lt[:2]].extend(ws)

    lc_ws = [w for _, w in lc_items]
    lf_ws = [w for _, w in lf_items]
    n_lc, n_lf = len(lc_ws), len(lf_ws)

    # 1. Exhaustive binary feature scan: Lc vs Lf on the EXACT SAME Pharma section
    def extract_feats(w: str) -> dict[str, bool]:
        s10 = classify_suf10(w)
        return {
            "len_ge_7": len(w) >= 7,
            "len_ge_8": len(w) >= 8,
            "starts_o": w.startswith("o"),
            "starts_p_or_f": w.startswith(("p", "f")),
            "starts_ch_sh": w.startswith(("ch", "sh")),
            "starts_d_s_y": w.startswith(("d", "s", "y")),
            "has_G_k": "k" in w,
            "has_G_t": "t" in w,
            "has_G_p_or_f": ("p" in w or "f" in w),
            "has_any_gallows": any(g in w for g in "ktpf"),
            "has_ch_or_sh": ("ch" in w or "sh" in w),
            "suf_any_liquid": s10 in LIQ4,
            "suf_ol_ar_or": s10 in ("ol", "ar", "or"),
            "suf_y_bare": s10 == "y_bare",
            "suf_OTHER_cons": s10 == "OTHER_cons",
            "ends_s_or_d": w.endswith(("s", "d")),
            "ends_o_or_e": w.endswith(("o", "e")),
            "ends_hy_ky_ty": w.endswith(("hy", "ky", "ty", "py", "fy")),
            "has_oo_or_ee": ("oo" in w or "ee" in w),
        }

    feat_names = list(extract_feats("qokeedy").keys())
    feat_rows = []
    raw_ps = []
    for fn in feat_names:
        a = sum(1 for w in lc_ws if extract_feats(w)[fn])
        b = n_lc - a
        c = sum(1 for w in lf_ws if extract_feats(w)[fn])
        d = n_lf - c
        or_v, p_v = fisher_exact([[a, b], [c, d]])
        raw_ps.append(p_v)
        feat_rows.append({
            "feature": fn,
            "Lc_cnt": a, "Lc_pct": round(100.0 * a / n_lc, 2),
            "Lf_cnt": c, "Lf_pct": round(100.0 * c / n_lf, 2),
            "diff_pp": round(100.0 * (a / n_lc - c / n_lf), 2),
            "fisher_or": round(float(or_v), 3) if np.isfinite(or_v) else 999.0,
            "fisher_p": float(f"{p_v:.4g}"),
        })
    qs = bh_fdr(raw_ps)
    for row, qv in zip(feat_rows, qs):
        row["bh_q"] = float(f"{qv:.4g}")
    feat_rows.sort(key=lambda r: r["fisher_p"])

    # Exact length comparison
    lc_lens = [len(w) for w in lc_ws]
    lf_lens = [len(w) for w in lf_ws]
    _, p_len = mannwhitneyu(lc_lens, lf_lens, alternative="two-sided")

    # Exact breakdown of OTHER_cons & -y_bare endings in Lc vs Lf
    lc_other_end = Counter(w[-1] for w in lc_ws if classify_suf10(w) == "OTHER_cons")
    lf_other_end = Counter(w[-1] for w in lf_ws if classify_suf10(w) == "OTHER_cons")
    lc_ybare_end2 = Counter(w[-2:] for w in lc_ws if classify_suf10(w) == "y_bare" and len(w) >= 2)
    lf_ybare_end2 = Counter(w[-2:] for w in lf_ws if classify_suf10(w) == "y_bare" and len(w) >= 2)

    # 2. Compound-Extension Test: Do Lc words contain Lf words/stems as exact substrings?
    # Build set of Lf stems (len >= 3) and test substring containment vs length-matched Herbal-A words
    lf_sub_set = {w for w in lf_ws if len(w) >= 3} | {w[:-1] for w in lf_ws if len(w) >= 4}
    def has_lf_sub(w: str) -> bool:
        for sub in lf_sub_set:
            if len(sub) >= 3 and len(sub) < len(w) and sub in w:
                return True
        return False

    obs_lc_contains_lf = sum(1 for w in lc_ws if has_lf_sub(w)) / n_lc
    # Length-matched negative control from Herbal-A prose unique types
    ha_types_by_len = defaultdict(list)
    for w in set(sec_prose["H_A"]):
        ha_types_by_len[len(w)].append(w)
    rng = np.random.default_rng(64901)
    null_rates = []
    for _ in range(1000):
        hits = 0
        for L in lc_lens:
            pool = ha_types_by_len.get(L) or ha_types_by_len.get(L - 1) or ha_types_by_len.get(L + 1)
            w_draw = pool[int(rng.integers(0, len(pool)))]
            if has_lf_sub(w_draw):
                hits += 1
        null_rates.append(hits / n_lc)
    p_comp = (1 + sum(v >= obs_lc_contains_lf - 1e-12 for v in null_rates)) / 1001.0

    # Also test prefix-match (starts with an Lf stem >= 3 chars) vs suffix-match
    obs_lc_pref_lf = sum(1 for w in lc_ws if any(len(s) >= 3 and len(s) < len(w) and w.startswith(s) for s in lf_sub_set)) / n_lc
    obs_lc_suf_lf = sum(1 for w in lc_ws if any(len(s) >= 3 and len(s) < len(w) and w.endswith(s) for s in lf_sub_set)) / n_lc

    # 3. Full-Manuscript Prose Reverse-Lookup: Exact word & 4-char core stem hits
    lc_set = set(lc_ws)
    lf_set = set(lf_ws)
    lc_core4 = {w[:4] for w in lc_ws if len(w) >= 4}
    lf_core4 = {w[:4] for w in lf_ws if len(w) >= 4}

    prose_lookup = {}
    for skey in ("H_A", "P", "H_B", "B", "S", "A", "C"):
        pws = sec_prose[skey]
        if not pws:
            continue
        p_set = set(pws)
        lc_exact_types = len(lc_set & p_set)
        lf_exact_types = len(lf_set & p_set)
        lc_tok_rate = 100.0 * sum(1 for w in pws if w in lc_set) / len(pws)
        lf_tok_rate = 100.0 * sum(1 for w in pws if w in lf_set) / len(pws)
        lc_c4_rate = 100.0 * sum(1 for w in pws if len(w) >= 4 and w[:4] in lc_core4) / len(pws)
        lf_c4_rate = 100.0 * sum(1 for w in pws if len(w) >= 4 and w[:4] in lf_core4) / len(pws)
        prose_lookup[skey] = {
            "n_prose_tokens": len(pws),
            "Lc_exact_types_found": lc_exact_types,
            "Lc_exact_type_pct": round(100.0 * lc_exact_types / len(lc_set), 2),
            "Lf_exact_types_found": lf_exact_types,
            "Lf_exact_type_pct": round(100.0 * lf_exact_types / len(lf_set), 2),
            "Lc_exact_tok_pct": round(lc_tok_rate, 3),
            "Lf_exact_tok_pct": round(lf_tok_rate, 3),
            "Lc_core4_tok_pct": round(lc_c4_rate, 2),
            "Lf_core4_tok_pct": round(lf_c4_rate, 2),
        }

    # Exact Lc words that DO appear in prose anywhere
    all_prose_cnt = Counter(w for pws in sec_prose.values() for w in pws)
    lc_in_prose = sorted([(w, all_prose_cnt[w]) for w in lc_set if all_prose_cnt[w] > 0], key=lambda x: -x[1])
    lf_in_prose_pct = 100.0 * sum(1 for w in lf_set if all_prose_cnt[w] > 0) / len(lf_set)
    lc_in_prose_pct = 100.0 * len(lc_in_prose) / len(lc_set)
    or_prose_ban, p_prose_ban = fisher_exact([
        [len(lc_in_prose), len(lc_set) - len(lc_in_prose)],
        [sum(1 for w in lf_set if all_prose_cnt[w] > 0), sum(1 for w in lf_set if all_prose_cnt[w] == 0)],
    ])

    # 4. Strict Leave-One-Folio-Out (LOFO) 4-Feature Morphological Classifier (Lc vs Lf)
    # Features: [word_len, suf_ol_ar_or (-), has_G_k (+), starts_o (+)] -> trained strictly via Naive Bayes / log-odds on train folios
    all_items = [(f, w, 1) for f, w in lc_items] + [(f, w, 0) for f, w in lf_items]
    pharma_fols = sorted({f for f, _, _ in all_items})
    lofo_y, lofo_score = [], []

    def _clf_vec(w: str) -> list[float]:
        s10 = classify_suf10(w)
        return [
            float(len(w) >= 7),
            float(s10 in ("ol", "ar", "or")),
            float("k" in w),
            float(w.startswith("o")),
            float(s10 in ("y_bare", "OTHER_cons")),
            float("p" in w or "f" in w),
        ]

    for hold_f in pharma_fols:
        tr = [(w, y) for f, w, y in all_items if f != hold_f]
        te = [(w, y) for f, w, y in all_items if f == hold_f]
        if not te:
            continue
        # Laplace-smoothed log-odds per binary feature on training folios ONLY
        tr_pos = [_clf_vec(w) for w, y in tr if y == 1]
        tr_neg = [_clf_vec(w) for w, y in tr if y == 0]
        n_p, n_n = len(tr_pos), len(tr_neg)
        weights = []
        for j in range(6):
            p1 = (sum(v[j] for v in tr_pos) + 1.0) / (n_p + 2.0)
            p0 = (sum(v[j] for v in tr_neg) + 1.0) / (n_n + 2.0)
            weights.append(float(np.log((p1 / (1.0 - p1)) / (p0 / (1.0 - p0)))))
        for w, y in te:
            v = _clf_vec(w)
            sc = sum(wj * vj for wj, vj in zip(weights, v))
            lofo_y.append(y)
            lofo_score.append(sc)

    lofo_auroc = auroc_from_scores(lofo_y, lofo_score)
    # 2000x label permutation p-value
    y_arr = np.array(lofo_y)
    ge_auc = 0
    for _ in range(2000):
        yp = rng.permutation(y_arr).tolist()
        if auroc_from_scores(yp, lofo_score) >= lofo_auroc - 1e-12:
            ge_auc += 1
    lofo_perm_p = (1 + ge_auc) / 2001.0

    n_fdr_feats = sum(1 for r in feat_rows if r["bh_q"] < 0.05)

    print(f"  Lc (n={n_lc}, mean_len={np.mean(lc_lens):.2f}) vs Lf (n={n_lf}, mean_len={np.mean(lf_lens):.2f}), MW len p={p_len:.4g}")
    print(f"  Feature scan: {n_fdr_feats}/{len(feat_rows)} survive BH-FDR < 0.05:")
    for r in feat_rows[:8]:
        print(f"    {r['feature']:18s}: Lc={r['Lc_pct']:5.1f}% vs Lf={r['Lf_pct']:5.1f}% (OR={r['fisher_or']:6.3f}, p={r['fisher_p']:.4g}, q={r['bh_q']:.4g})")
    print(f"  Lc OTHER_cons final chars: {dict(lc_other_end)} | Lc -y_bare 2-char endings: {dict(lc_ybare_end2)}")
    print(f"  Compound-extension (Lc contains Lf>=3 sub): obs={100*obs_lc_contains_lf:.1f}% vs null={100*np.mean(null_rates):.1f}% (perm p={p_comp:.4f}) | pref={100*obs_lc_pref_lf:.1f}%, suf={100*obs_lc_suf_lf:.1f}%")
    print(f"  Global prose attestation: Lc={lc_in_prose_pct:.1f}% ({len(lc_in_prose)}/{len(lc_set)}) vs Lf={lf_in_prose_pct:.1f}% (OR={or_prose_ban:.3f}, p={p_prose_ban:.4g})")
    print(f"  Strict LOFO 6-Feature Container vs Plant AUROC = {lofo_auroc:.4f} (2000x perm p = {lofo_perm_p:.4f})")

    out = {
        "experiment": "Exp649 (勝負手): Complete Morphological Anatomy of Lc Pharma Jars vs Lf Plants & Full-MS Prose",
        "counts": {
            "n_Lc_tokens": n_lc,
            "n_Lc_types": len(lc_set),
            "n_Lf_tokens": n_lf,
            "n_Lf_types": len(lf_set),
            "Lc_mean_len": round(float(np.mean(lc_lens)), 3),
            "Lf_mean_len": round(float(np.mean(lf_lens)), 3),
            "len_mw_p": float(f"{p_len:.4g}"),
        },
        "feature_scan_Lc_vs_Lf": {
            "n_features_tested": len(feat_rows),
            "n_surviving_bh_fdr_005": n_fdr_feats,
            "features": feat_rows,
        },
        "sub_suffix_anatomy": {
            "Lc_OTHER_cons_final_char": dict(lc_other_end),
            "Lf_OTHER_cons_final_char": dict(lf_other_end),
            "Lc_ybare_last2": dict(lc_ybare_end2),
            "Lf_ybare_last2": dict(lf_ybare_end2),
        },
        "compound_extension_test": {
            "obs_Lc_contains_Lf_sub_pct": round(100.0 * obs_lc_contains_lf, 2),
            "null_len_matched_HerbalA_pct": round(100.0 * float(np.mean(null_rates)), 2),
            "perm1000_p": round(float(p_comp), 4),
            "Lc_starts_with_Lf_sub_pct": round(100.0 * obs_lc_pref_lf, 2),
            "Lc_ends_with_Lf_sub_pct": round(100.0 * obs_lc_suf_lf, 2),
        },
        "full_manuscript_prose_reverse_lookup": {
            "Lc_attested_in_any_prose_pct": round(lc_in_prose_pct, 2),
            "Lf_attested_in_any_prose_pct": round(lf_in_prose_pct, 2),
            "Lc_vs_Lf_prose_attestation_or": round(float(or_prose_ban), 3),
            "Lc_vs_Lf_prose_attestation_p": float(f"{p_prose_ban:.4g}"),
            "Lc_words_in_prose": [{"word": w, "prose_count": int(c)} for w, c in lc_in_prose],
            "by_section": prose_lookup,
        },
        "lofo_container_vs_plant_classifier": {
            "n_pharma_folios": len(pharma_fols),
            "n_eval_tokens": len(lofo_y),
            "lofo_auroc": round(float(lofo_auroc), 4),
            "perm2000_p": round(float(lofo_perm_p), 4),
        },
        "all_36_Lc_words": sorted(lc_ws),
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp649_lc_pharma_jars_container_grammar_and_lf_prose_contrast.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp649()
