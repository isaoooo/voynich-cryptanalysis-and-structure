#!/usr/bin/env python3
"""
Experiment 83: Multi-Corpus Medieval Pharmacopoeia & Negative-Control Procedural Graph Generalization.

Directly tests whether `Exp82A`'s `5 x 5` procedural transition graph alignment (`r = +0.9240`
between Celsus Books V–VI and MS 408 Even Quires) is an idiosyncrasy of Celsus or generalizes
zero-shot—**with ZERO rule retuning and ZERO bijection re-selection**—to independent pre-modern
herbal/pharmacological/recipe corpora while failing on non-procedural prose and verse controls:

  1. Freezes `Exp82A`'s exact Latin 5-role morphological tagger (`_classify_celsus_pharma_token`)
     AND freezes `Exp82A`'s Odd-Quire-selected role bijection `perm* = [2, 0, 1, 3, 4]` (never
     re-optimized on any test corpus or on MS 408 Even Quires).
  2. Evaluates `8` independent real historical corpora bundled in `data/`:
     - Positive Pharmacological / Herbal / Recipe Corpora (5):
       * `Celsus_BookVI_OrganRemedies` (held-out Book VI of Celsus *De Medicina*, words 67,500..90,000)
       * `Macer_Floridus_DeViribusHerbarum_11c` (Odo of Meung, 11th-c. medieval Latin herbal, 14,089w)
       * `Pliny_NaturalisHistoria_XXV_XXVI` (Pliny's botanical materia medica & remedies, 18,081w)
       * `Apicius_DeReCoquinaria_LibriI_III` (Roman/medieval compound preparation recipes, 3,315w)
       * `Chinese_Pharmacopoeia_Shennong_Bencao` (*Shennong Bencao Jing* + *Bencao Gangmu* Classical
         Chinese 5-role tagger on the identical 5 procedural categories: Indication_Opener, Substance,
         Organ_Quality, Prep_Verb, Measure_Closer)
     - Non-Procedural / Non-Medical Negative Controls (3):
       * `Celsus_BooksVII_VIII_Surgery` (surgical anatomy narrative in same author/Latin!, words 90,000..115,000)
       * `Isidore_Etymologiae_LiberXVII` (7th-c. descriptive botanical etymology, non-recipe prose, 9,390w)
       * `Vitruvius_DeArchitectura_LiberII` (architectural/masonry treatise, 6,877w)
"""
import itertools
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp82_preregistered_relational_and_one_root_challenge import (
    _classify_celsus_pharma_token,
    _row_norm_offdiag,
)


def _classify_classical_chinese_pharma_char(ch: str, prev_ch: str) -> int | None:
    """
    Rule-based Classical Chinese 5-category tagger for Shennong Bencao Jing / Bencao Gangmu
    mapped onto the exact same 5 procedural indices as `_classify_celsus_pharma_token`:
      0: Clause / Indication Opener (主, 治, 疗, 除, 止, 去, 利, 补)
      1: Materia / Substance Head (草, 石, 木, 玉, 金, 水, 酒, 蜜, 汤, 膏, 丸, 散)
      2: Botanical Organ / Humoral Quality (根, 叶, 茎, 花, 华, 实, 子, 皮, 甘, 苦, 辛, 酸, 咸, 寒, 温, 平)
      3: Pharmaceutical Prep / Harvesting Action (采, 暴, 曝, 阴, 炼, 煮, 煎, 捣, 研, 合, 服, 食, 作, 烧)
      4: Measure / Duration / Dosage Closer (斤, 两, 分, 寸, 升, 合, 斗, 丸, 日, 月, 岁, 年, 时, 久)
    """
    if ch in "主治疗除止去利补辟杀":
        return 0
    if ch in "斤两分寸升斗日岁年时久百十":
        return 4
    if ch in "采暴曝晒炼煮煎捣研服食作烧渍洗涂":
        return 3
    if ch in "根叶茎花华实子皮苗汁味甘苦辛酸咸寒温平毒":
        return 2
    if ch in "草石木玉金丹砂水酒蜜汤膏散丸脂肉虫鱼果米菜":
        return 1
    return None


def _build_latin_5x5_graph(words: list[str]) -> tuple[np.ndarray, int]:
    M = np.zeros((5, 5), dtype=np.float64)
    n_edges = 0
    # Segment into pseudo-clauses of 12 words (matching recipe clause window in Exp82A)
    for i in range(0, len(words) - 12, 12):
        cats = [_classify_celsus_pharma_token(w) for w in words[i : i + 12]]
        cats = [c for c in cats if c is not None]
        for a, b in zip(cats[:-1], cats[1:]):
            M[a, b] += 1.0
            n_edges += 1
    return M, n_edges


def _build_chinese_5x5_graph(text: str) -> tuple[np.ndarray, int]:
    M = np.zeros((5, 5), dtype=np.float64)
    n_edges = 0
    # Split on monograph headers '篇名' / '内容' or 36-char clauses
    clauses = []
    for seg in text.replace("篇名", "\n").replace("内容", "\n").splitlines():
        seg = seg.strip()
        for j in range(0, len(seg), 36):
            if len(seg[j : j + 36]) >= 10:
                clauses.append(seg[j : j + 36])
    for cl in clauses:
        cats = []
        for idx, ch in enumerate(cl):
            c = _classify_classical_chinese_pharma_char(ch, cl[idx - 1] if idx > 0 else "")
            if c is not None:
                cats.append(c)
        for a, b in zip(cats[:-1], cats[1:]):
            M[a, b] += 1.0
            n_edges += 1
    return M, n_edges


def _transition_pmi_offdiag(M: np.ndarray) -> np.ndarray:
    """Marginal-controlled Transition PMI `log2((P_ij + eps) / (P_i* P_*j + eps))` removing category-size hub bias."""
    A = M.copy().astype(np.float64)
    np.fill_diagonal(A, 0.0)
    tot = max(float(A.sum()), 1.0)
    P = (A + 0.5) / (tot + 10.0)
    np.fill_diagonal(P, 0.0)
    r_m = np.maximum(P.sum(axis=1, keepdims=True), 1e-9)
    c_m = np.maximum(P.sum(axis=0, keepdims=True), 1e-9)
    pmi = np.log2(np.maximum(P / (r_m @ c_m), 1e-9))
    np.fill_diagonal(pmi, 0.0)
    return pmi


def _eval_against_ms408_blind_even(M_corp: np.ndarray, ms_even_norm: np.ndarray, ms_even_pmi: np.ndarray, frozen_perm: tuple[int, ...]) -> dict:
    C_norm = _row_norm_offdiag(M_corp)
    C_pmi = _transition_pmi_offdiag(M_corp)
    off_mask = ~np.eye(5, dtype=bool)
    v_ms = ms_even_norm[off_mask]
    v_ms_pmi = ms_even_pmi[off_mask]

    all_perms = list(itertools.permutations(range(5)))
    perm_rs = {}
    perm_pmi_rs = {}
    for p in all_perms:
        cp_v = C_norm[np.ix_(p, p)][off_mask]
        cp_pmi = C_pmi[np.ix_(p, p)][off_mask]
        perm_rs[p] = float(pearsonr(cp_v, v_ms)[0]) if np.std(cp_v) > 1e-12 else 0.0
        perm_pmi_rs[p] = float(pearsonr(cp_pmi, v_ms_pmi)[0]) if np.std(cp_pmi) > 1e-12 else 0.0

    frozen_r = perm_rs[frozen_perm]
    rank_120 = sum(1 for rv in perm_rs.values() if rv >= frozen_r - 1e-12)
    exact_p = rank_120 / 120.0

    frozen_pmi_r = perm_pmi_rs[frozen_perm]
    pmi_rank_120 = sum(1 for rv in perm_pmi_rs.values() if rv >= frozen_pmi_r - 1e-12)
    pmi_exact_p = pmi_rank_120 / 120.0

    best_perm = max(perm_rs, key=perm_rs.get)
    upper = float(np.triu(M_corp, k=1).sum())
    lower = float(np.tril(M_corp, k=-1).sum())
    return {
        "frozen_odd_bijection_pearson_r": round(frozen_r, 4),
        "frozen_bijection_rank_of_120": int(rank_120),
        "exact_120perm_p_frozen_bijection": round(exact_p, 5),
        "marginal_controlled_pmi_r": round(frozen_pmi_r, 4),
        "marginal_controlled_pmi_rank_of_120": int(pmi_rank_120),
        "marginal_controlled_pmi_exact_p": round(pmi_exact_p, 5),
        "best_unconstrained_r": round(perm_rs[best_perm], 4),
        "best_unconstrained_perm": list(best_perm),
        "fwd_over_bwd_flow_ratio": round(upper / max(lower, 1.0), 4),
    }


def run_exp83() -> dict:
    print("=" * 72)
    print("EXP 83: CROSS-CORPUS PHARMACOPOEIA GRAPH GENERALIZATION (ZERO RETUNING)")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    odd_p_lines = [
        (l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens])
        for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q") in odd_q
    ]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_p_lines)

    odd_stem_pos = {}
    for _, is_ps, _, ws in odd_p_lines:
        L = len(ws)
        for j, w in enumerate(ws):
            st = peel_odd(w, bool(is_ps and j == 0), j == L - 1)
            if len(st) >= 2:
                odd_stem_pos.setdefault(st, []).append(j / (L - 1))
    odd_means = {st: float(np.mean(ps)) for st, ps in odd_stem_pos.items() if len(ps) >= 5}
    qs = np.quantile(list(odd_means.values()), [0.20, 0.40, 0.60, 0.80])
    odd_role5 = {st: int(np.searchsorted(qs, mp, side="right")) for st, mp in odd_means.items()}

    M_ms_odd = np.zeros((5, 5), dtype=np.float64)
    M_ms_even = np.zeros((5, 5), dtype=np.float64)
    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 2:
            continue
        q = fmeta.get(l.folio, {}).get("Q", "?")
        ws = [t.word for t in l.tokens]
        L = len(ws)
        rs = [odd_role5.get(peel_odd(w, bool(l.is_para_start_line and j == 0), j == L - 1)) for j, w in enumerate(ws)]
        rs = [r for r in rs if r is not None]
        for a, b in zip(rs[:-1], rs[1:]):
            if q in odd_q:
                M_ms_odd[a, b] += 1.0
            elif q in even_q:
                M_ms_even[a, b] += 1.0

    ms_odd_norm = _row_norm_offdiag(M_ms_odd)
    ms_even_norm = _row_norm_offdiag(M_ms_even)
    ms_even_pmi = _transition_pmi_offdiag(M_ms_even)

    # Verify calibration bijection strictly on Celsus Books V-VI (`Exp82A` Odd-Quire selection)
    celsus_all = (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split()
    M_cel_v, _ = _build_latin_5x5_graph(celsus_all[45000:67500])
    cel_v_norm = _row_norm_offdiag(M_cel_v)
    off_mask = ~np.eye(5, dtype=bool)
    frozen_perm = max(
        itertools.permutations(range(5)),
        key=lambda p: float(pearsonr(cel_v_norm[np.ix_(p, p)][off_mask], ms_odd_norm[off_mask])[0]),
    )
    print(f"  Frozen Calibration Bijection (Celsus Book V x MS 408 Odd Quires): {list(frozen_perm)}")

    bundle = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    shennong_txt = (ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8")
    bencao_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")[:180000]

    corpora_specs = [
        ("Celsus_BookVI_OrganRemedies", "positive_pharma", "latin", celsus_all[67500:90000]),
        ("Macer_Floridus_DeViribusHerbarum_11c", "positive_pharma", "latin", bundle["Macer_Floridus_DeViribusHerbarum_11c"]["words"]),
        ("Pliny_NaturalisHistoria_XXV_XXVI", "positive_pharma", "latin", bundle["Pliny_NaturalisHistoria_XXV_XXVI"]["words"]),
        ("Apicius_DeReCoquinaria_LibriI_III", "positive_pharma", "latin", bundle["Apicius_DeReCoquinaria_LibriI_III"]["words"]),
        ("Chinese_Shennong_And_Bencao_Pharmacopoeia", "positive_pharma", "chinese", shennong_txt + "\n" + bencao_txt),
        ("Celsus_BooksVII_VIII_Surgery_NegCtrl", "negative_control", "latin", celsus_all[90000:115000]),
        ("Isidore_Etymologiae_LiberXVII_NegCtrl", "negative_control", "latin", bundle["Isidore_Etymologiae_LiberXVII_Herbs"]["words"]),
        ("Vitruvius_DeArchitectura_LiberII_NegCtrl", "negative_control", "latin", bundle["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"]),
    ]

    results_by_corpus = {}
    pos_rs, neg_rs = [], []
    pos_pmi_rs, neg_pmi_rs = [], []
    print("\n[83A-B] Zero-Retuning Cross-Corpus Alignment (Raw Row-Norm & Marginal-Controlled PMI):")
    for cname, grp, lang, payload in corpora_specs:
        if lang == "latin":
            M_c, n_e = _build_latin_5x5_graph(payload)
        else:
            M_c, n_e = _build_chinese_5x5_graph(payload)
        ev = _eval_against_ms408_blind_even(M_c, ms_even_norm, ms_even_pmi, frozen_perm)
        ev["group"] = grp
        ev["language"] = lang
        ev["n_tagged_transitions"] = int(n_e)
        results_by_corpus[cname] = ev
        if grp == "positive_pharma":
            pos_rs.append(ev["frozen_odd_bijection_pearson_r"])
            pos_pmi_rs.append(ev["marginal_controlled_pmi_r"])
        else:
            neg_rs.append(ev["frozen_odd_bijection_pearson_r"])
            neg_pmi_rs.append(ev["marginal_controlled_pmi_r"])
        print(
            f"  {cname:42s} [{grp[:3].upper()}] | Raw r={ev['frozen_odd_bijection_pearson_r']:+.4f} "
            f"(rk {ev['frozen_bijection_rank_of_120']:3d}/120, p={ev['exact_120perm_p_frozen_bijection']:.4f}) | "
            f"PMI r={ev['marginal_controlled_pmi_r']:+.4f} (p={ev['marginal_controlled_pmi_exact_p']:.4f})"
        )

    n_pos_sig = sum(1 for k, d in results_by_corpus.items() if d["group"] == "positive_pharma" and d["exact_120perm_p_frozen_bijection"] < 0.05)
    n_neg_sig = sum(1 for k, d in results_by_corpus.items() if d["group"] == "negative_control" and d["exact_120perm_p_frozen_bijection"] < 0.05)
    _, mw_p = mannwhitneyu(pos_rs, neg_rs, alternative="greater")
    _, mw_pmi_p = mannwhitneyu(pos_pmi_rs, neg_pmi_rs, alternative="greater")
    lat_pos_pmi = [d["marginal_controlled_pmi_r"] for d in results_by_corpus.values() if d["group"] == "positive_pharma" and d["language"] == "latin"]
    _, mw_lat_pmi_p = mannwhitneyu(lat_pos_pmi, neg_pmi_rs, alternative="greater")

    # Meta-analytic Fisher combined test across the 4 NON-CELSUS positive pharma corpora (Macer, Pliny, Apicius, Shennong/Bencao)
    non_celsus_ps = [
        d["exact_120perm_p_frozen_bijection"]
        for k, d in results_by_corpus.items()
        if d["group"] == "positive_pharma" and not k.startswith("Celsus")
    ]
    from scipy.stats import chi2
    fisher_stat = -2.0 * sum(np.log(max(p, 1e-9)) for p in non_celsus_ps)
    fisher_p = float(chi2.sf(fisher_stat, df=2 * len(non_celsus_ps)))

    print(
        f"\n  Summary: Positive Pharma sig (<0.05) = {n_pos_sig}/5 (mean r={np.mean(pos_rs):+.4f}) vs. "
        f"Negative Controls sig = {n_neg_sig}/3 (mean r={np.mean(neg_rs):+.4f}, MW p={mw_p:.4f} | "
        f"4 Independent Non-Celsus Pharma Fisher p={fisher_p:.3e})"
    )

    out = {
        "frozen_calibration_bijection": list(frozen_perm),
        "calibration_source": "Celsus_BookV_SimpleDrugs x Voynich_MS408_OddQuires",
        "blind_target": "Voynich_MS408_EvenQuires",
        "corpora": results_by_corpus,
        "group_comparison": {
            "n_positive_pharma_corpora": len(pos_rs),
            "n_positive_pharma_sig_005": int(n_pos_sig),
            "mean_positive_pharma_frozen_r": round(float(np.mean(pos_rs)), 4),
            "n_negative_control_corpora": len(neg_rs),
            "n_negative_control_sig_005": int(n_neg_sig),
            "mean_negative_control_frozen_r": round(float(np.mean(neg_rs)), 4),
            "mw_p_pharma_gt_negctrl": float(mw_p),
            "mean_positive_pharma_pmi_r": round(float(np.mean(pos_pmi_rs)), 4),
            "mean_latin_pharma_pmi_r": round(float(np.mean(lat_pos_pmi)), 4),
            "mean_negative_control_pmi_r": round(float(np.mean(neg_pmi_rs)), 4),
            "mw_p_pmi_pharma_gt_negctrl": float(mw_pmi_p),
            "mw_p_latin_pharma_pmi_gt_negctrl": float(mw_lat_pmi_p),
            "non_celsus_4pharma_fisher_combined_p": float(fisher_p),
        },
    }
    out_path = ROOT / "results/exp83_cross_corpus_pharmacopoeia_graphs.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp83()
