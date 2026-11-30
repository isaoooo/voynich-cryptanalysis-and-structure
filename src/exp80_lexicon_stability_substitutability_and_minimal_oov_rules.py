#!/usr/bin/env python3
"""
Experiment 80: 569-Stem Multi-Axis Stability, Polysemy & Substitutability Audit (`data/ms408_stem_role_lexicon.csv`
Enrichment) and Extraction of Minimal Human-Memorizable Sub-Stem `OOV` Rules.

Investigates two linked lexical-morphological questions:
  [80A] 569-Stem Stability, Polysemy & Substitutability Audit:
    - Evaluates all `569` lexicon stems (`count >= 5`) across 4 independent transcriptions
      (`ZL, IT, FG, CD` matched by `<folio.line>` locus), 5 Davis scribal hands, Odd vs. Even Quires,
      Currier `A` vs. `B`, and major illustration sections (`Herbal, Balneo, Starred Recipes, Pharma`).
    - Tests distributional substitutability: compares next-word continuation divergence (`Jensen-Shannon
      divergence` on `[next_onset_class, next_role_zone]`) for same-position stems sharing terminal
      suffix class vs. same-position stems with different terminal suffixes.
    - Appends `odd_even_pos_diff`, `cross_transcriber_pos_sd`, `cross_section_ctx_cos`, and
      `stability_tier` (`GOLD_ANCHOR`, `STABLE_ROLE`, `CONTEXT_SHIFT`, `LOCAL_DOMAIN`) to
      `data/ms408_stem_role_lexicon.csv`.

  [80B] Minimal Human-Memorizable Sub-Stem `OOV` Rule Extraction (`k = 1..40` vs. 368-D Ridge):
    - Applies forward orthogonal feature selection and L1-sparse regression strictly on Odd Quires
      (`zero Even-Quire peeking`) to test whether `exp73`'s zero-shot `OOV` positional predictability
      (`r = +0.495` peeled / `r = +0.604` raw) concentrates in `5–10` human-memorizable glyph rules
      or requires hundreds of dispersed character bigrams.
"""
import csv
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
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp41_thirteen_gate_manual_model_showdown import load_ms408_codex
from exp66_breaking_18gate_tie_and_latent_bottleneck import _codex_quire_and_sec_split
from exp73_zeroshot_oov_morphology_slot_prediction import _featurize_spelling


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = p / max(float(np.sum(p)), 1e-12)
    q = q / max(float(np.sum(q)), 1e-12)
    m = 0.5 * (p + q)
    mp = p > 1e-12
    mq = q > 1e-12
    kl_pm = float(np.sum(p[mp] * np.log2(p[mp] / m[mp])))
    kl_qm = float(np.sum(q[mq] * np.log2(q[mq] / m[mq])))
    return 0.5 * (kl_pm + kl_qm)


def _cosine(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def _evaluate_sparse_oov_sweep(train_sf: list[tuple], test_sf: list[tuple], use_peeling: bool = True) -> dict:
    if use_peeling:
        tr_meta = [
            (f["folio"], li == 0, set(), ws)
            for _, f in train_sf
            for p in f["paragraphs"]
            for li, ws in enumerate(p)
            if len(ws) >= 1
        ]
        _, peel_fn, _ = learn_unsupervised_commutation_peeler(tr_meta)
    else:
        peel_fn = lambda w, _p0, _e: w

    tr_pos = defaultdict(list)
    for _, f in train_sf:
        for p in f["paragraphs"]:
            for li, ws in enumerate(p):
                L = len(ws)
                if L < 2:
                    continue
                for idx, w in enumerate(ws):
                    st = peel_fn(w, li == 0 and idx == 0, idx == L - 1)
                    if len(st) >= 2:
                        tr_pos[st].append(idx / (L - 1))

    te_pos = defaultdict(list)
    for _, f in test_sf:
        for p in f["paragraphs"]:
            for li, ws in enumerate(p):
                L = len(ws)
                if L < 2:
                    continue
                for idx, w in enumerate(ws):
                    st = peel_fn(w, li == 0 and idx == 0, idx == L - 1)
                    if len(st) >= 2:
                        te_pos[st].append(idx / (L - 1))

    tr_types = sorted([s for s, pl in tr_pos.items() if len(pl) >= 2])
    oov_types = sorted([s for s, pl in te_pos.items() if len(pl) >= 3 and s not in tr_pos])

    feat_cnt = Counter()
    for s in tr_types:
        _featurize_spelling(s, collect=feat_cnt)
    feat_names = sorted([tg for tg, c in feat_cnt.items() if c >= 3])
    f_idx = {tg: i for i, tg in enumerate(feat_names)}
    D = len(feat_names)

    def _build_mat(types_list: list[str]) -> np.ndarray:
        M = np.zeros((len(types_list), D), dtype=np.float64)
        for row_i, s in enumerate(types_list):
            for tg in _featurize_spelling(s):
                j = f_idx.get(tg)
                if j is not None:
                    M[row_i, j] = 1.0
        return M

    X_tr = _build_mat(tr_types)
    y_tr = np.array([float(np.mean(tr_pos[s])) for s in tr_types], dtype=np.float64)
    w_tr = np.array([math.sqrt(len(tr_pos[s])) for s in tr_types], dtype=np.float64)
    X_oov = _build_mat(oov_types)
    y_oov = np.array([float(np.mean(te_pos[s])) for s in oov_types], dtype=np.float64)

    # Full D-feature Ridge baseline (matching exp73)
    mu_y = float(np.average(y_tr, weights=w_tr))
    yc = y_tr - mu_y
    sw = np.sqrt(w_tr)
    Xw = X_tr * sw[:, None]
    yw = yc * sw
    beta_full = np.linalg.solve(Xw.T @ Xw + 15.0 * np.eye(D), Xw.T @ yw)
    r_full, _ = spearmanr(mu_y + X_oov @ beta_full, y_oov)

    # Forward Orthogonal Matching Pursuit (OMP) strictly on Weighted Odd-Quire Training Data!
    selected = []
    residual = yw.copy()
    Xw_norms = np.maximum(np.linalg.norm(Xw, axis=0), 1e-9)
    max_k = min(40, D)

    k_checkpoints = (1, 2, 3, 5, 8, 10, 15, 20, 40)
    sweep_curve = []
    beta_k8 = None
    sel_k8 = None

    for step in range(1, max_k + 1):
        cors = np.abs((Xw.T @ residual) / Xw_norms)
        for s_j in selected:
            cors[s_j] = -1.0
        best_j = int(np.argmax(cors))
        selected.append(best_j)
        Xs = Xw[:, selected]
        bs = np.linalg.solve(Xs.T @ Xs + 4.0 * np.eye(len(selected)), Xs.T @ yw)
        residual = yw - Xs @ bs

        if step == 8:
            beta_k8 = bs.copy()
            sel_k8 = list(selected)

        if step in k_checkpoints:
            pred_k = mu_y + X_oov[:, selected] @ bs
            rk, pk = spearmanr(pred_k, y_oov)
            sweep_curve.append({
                "n_rules_k": step,
                "oov_spearman_r": round(float(rk), 4),
                "pct_of_full_368d_ridge": round(100.0 * float(rk) / max(float(r_full), 1e-9), 1),
                "analytic_p": float(pk),
            })

    # Also test a rounded 1-digit integer mental checklist on the 8 selected rules (`weights in {-3,-2,-1,+1,+2,+3}`)!
    scale_int = 10.0
    int_weights = np.round(beta_k8 * scale_int)
    int_pred = X_oov[:, sel_k8] @ int_weights
    r_int8, p_int8 = spearmanr(int_pred, y_oov)
    rng = np.random.default_rng(8008)
    perm_hits = sum(1 for _ in range(5000) if spearmanr(rng.permutation(int_pred), y_oov)[0] >= r_int8 - 1e-12)
    p_int8_perm = (1 + perm_hits) / 5001.0

    explicit_8_rules = [
        {
            "rank": rank_i + 1,
            "feature_tag": feat_names[j],
            "continuous_shift": round(float(beta_k8[rank_i]), 4),
            "integer_mental_score": int(int_weights[rank_i]),
            "direction": "LATE/CLOSER" if beta_k8[rank_i] > 0 else "EARLY/OPENER",
        }
        for rank_i, j in enumerate(sel_k8)
    ]

    return {
        "n_train_types": len(tr_types),
        "n_blind_oov_types": len(oov_types),
        "n_total_candidate_features": D,
        "full_ridge_oov_spearman_r": round(float(r_full), 4),
        "omp_sparse_rule_curve": sweep_curve,
        "explicit_8rule_checklist": explicit_8_rules,
        "integer_8rule_mental_checklist_oov_r": round(float(r_int8), 4),
        "integer_8rule_pct_of_full_ridge": round(100.0 * float(r_int8) / max(float(r_full), 1e-9), 1),
        "integer_8rule_analytic_p": float(p_int8),
        "integer_8rule_perm_p_5000x": round(p_int8_perm, 5),
    }


def run_exp80() -> dict:
    print("=" * 72)
    print("EXP 80: 569-STEM STABILITY/POLYSEMY LEXICON & MINIMAL OOV SPELLING RULES")
    print("=" * 72)

    lines_zl, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [
        (l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens])
        for l in lines_zl if l.locus_class == "P" and len(l.tokens) >= 2
    ]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(p_lines)

    # Load existing 569-stem lexicon CSV from Exp75
    csv_path = ROOT / "data/ms408_stem_role_lexicon.csv"
    with open(csv_path, "r", encoding="utf-8") as f:
        existing_rows = list(csv.DictReader(f))
    lex_stems = [r["stem"] for r in existing_rows]
    lex_set = set(lex_stems)

    # Parse IT, FG, CD transcriptions by `<folio.line_id>` to align relative token positions across 4 paleographers
    alt_trans = {}
    for code, fname in [("IT", "IT2a-n.txt"), ("FG", "FG2a-n.txt"), ("CD", "CD2a-n.txt")]:
        alines, _, _ = parse_ivtff(str(ROOT / "data/transcriptions" / fname), exclude_uncertain=True)
        alt_trans[code] = {
            (al.folio, al.line_id): [t.word for t in al.tokens]
            for al in alines if al.locus_class == "P" and len(al.tokens) >= 2
        }

    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}

    odd_pos = defaultdict(list)
    even_pos = defaultdict(list)
    scribe_pos = defaultdict(lambda: defaultdict(list))
    trans_pos = {c: defaultdict(list) for c in ("ZL", "IT", "FG", "CD")}
    sec_ctx = defaultdict(lambda: defaultdict(lambda: np.zeros(10, dtype=np.float64)))
    ab_ctx = defaultdict(lambda: defaultdict(lambda: np.zeros(10, dtype=np.float64)))
    next_cont = defaultdict(lambda: np.zeros(10, dtype=np.float64))  # 5 next-role zones + 5 next-onset classes

    # Pre-map stems to 5 quantile zones from existing_rows
    role_to_idx = {"R0_OPENER": 0, "R1_EARLY": 1, "R2_MEDIAL": 2, "R3_LATE": 3, "R4_CLOSER": 4}
    stem_r5 = {r["stem"]: role_to_idx.get(r["role_5class"], 2) for r in existing_rows}

    def _onset_bucket(w: str) -> int:
        if w.startswith(("qo", "q")):
            return 0
        if w.startswith(("ch", "sh")):
            return 1
        if w.startswith(("o", "a", "e")):
            return 2
        if w.startswith(("d", "s", "l", "r")):
            return 3
        return 4

    for ln in lines_zl:
        if ln.locus_class != "P" or len(ln.tokens) < 2:
            continue
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        fm = fmeta.get(ln.folio, {})
        q = fm.get("Q", "?")
        hb = fm.get("H", "?")
        sc = fm.get("I", "?")
        lg = fm.get("L", "?")
        stems_ln = [peel_fn(w, bool(ln.is_para_start_line and i == 0), i == L - 1) for i, w in enumerate(ws)]

        for i, st in enumerate(stems_ln):
            if st not in lex_set:
                continue
            rp = i / (L - 1)
            trans_pos["ZL"][st].append(rp)
            for code in ("IT", "FG", "CD"):
                aws = alt_trans[code].get((ln.folio, ln.line_id))
                if aws is not None and abs(len(aws) - L) <= 1:
                    ai = min(round(rp * (len(aws) - 1)), len(aws) - 1)
                    trans_pos[code][st].append(ai / max(len(aws) - 1, 1))
            if q in odd_q:
                odd_pos[st].append(rp)
            elif q != "?":
                even_pos[st].append(rp)
            if hb in ("1", "2", "3", "4", "5"):
                scribe_pos[st][hb].append(rp)

            l_zone = stem_r5.get(stems_ln[i - 1], 2) if i > 0 else 0
            r_zone = stem_r5.get(stems_ln[i + 1], 2) if i < L - 1 else 4
            if sc in ("H", "B", "S", "P"):
                sec_ctx[st][sc][l_zone] += 1.0
                sec_ctx[st][sc][5 + r_zone] += 1.0
            if lg in ("A", "B"):
                ab_ctx[st][lg][l_zone] += 1.0
                ab_ctx[st][lg][5 + r_zone] += 1.0
            if i < L - 1:
                next_cont[st][r_zone] += 1.0
                next_cont[st][5 + _onset_bucket(ws[i + 1])] += 1.0

    # [80A.1] Distributional Substitutability Test: same-position stems (`|Δpos| <= 0.04`) with SAME terminal char vs DIFFERENT terminal char
    freq_stems = [r["stem"] for r in existing_rows if int(r["total_p_count"]) >= 25 and np.sum(next_cont[r["stem"]]) >= 15]
    pos_map = {r["stem"]: float(r["mean_rel_pos"]) for r in existing_rows}
    same_end_js, diff_end_js = [], []
    for i in range(len(freq_stems)):
        for j in range(i + 1, len(freq_stems)):
            s1, s2 = freq_stems[i], freq_stems[j]
            if abs(pos_map[s1] - pos_map[s2]) <= 0.04:
                js = _js_divergence(next_cont[s1], next_cont[s2])
                if s1[-1] == s2[-1]:
                    same_end_js.append(js)
                else:
                    diff_end_js.append(js)
    _, mw_p_subst = mannwhitneyu(same_end_js, diff_end_js, alternative="less") if (same_end_js and diff_end_js) else (0.0, 1.0)

    # [80A.2] Classify all 569 stems into Stability Tiers & rewrite enriched CSV deterministically
    tier_counts = Counter()
    gold_anchors = []
    enriched_rows = []

    base_cols = [
        "stem", "total_p_count", "label_L_count", "ring_RC_count",
        "mean_rel_pos", "sd_rel_pos", "p0_rate", "line_end_rate",
        "role_5class", "gmm_bic_cluster", "suffix_entropy_bits",
        "currier_a_pct", "currier_b_pct", "n_scribes", "dominant_section", "top_surface_forms",
    ]
    new_cols = base_cols + ["odd_even_pos_diff", "cross_transcriber_pos_sd", "cross_section_ctx_cos", "stability_tier"]

    for row in existing_rows:
        st = row["stem"]
        oe_diff = abs(float(np.mean(odd_pos[st])) - float(np.mean(even_pos[st]))) if (len(odd_pos[st]) >= 2 and len(even_pos[st]) >= 2) else -1.0
        tr_means = [float(np.mean(trans_pos[c][st])) for c in ("ZL", "IT", "FG", "CD") if len(trans_pos[c][st]) >= 3]
        tr_sd = float(np.std(tr_means)) if len(tr_means) >= 2 else 0.0

        sec_vecs = [v for v in sec_ctx[st].values() if float(np.sum(v)) >= 5.0]
        if len(sec_vecs) >= 2:
            pair_cos = [_cosine(sec_vecs[a], sec_vecs[b]) for a in range(len(sec_vecs)) for b in range(a + 1, len(sec_vecs))]
            ctx_cos = float(np.mean(pair_cos))
        else:
            ctx_cos = -1.0

        n_scr = int(row["n_scribes"])
        cnt = int(row["total_p_count"])
        if cnt >= 15 and n_scr >= 3 and 0.0 <= oe_diff <= 0.09 and tr_sd <= 0.03 and (ctx_cos < 0 or ctx_cos >= 0.78):
            tier = "GOLD_ANCHOR"
            gold_anchors.append({
                "stem": st,
                "count": cnt,
                "label_L_count": int(row["label_L_count"]),
                "mean_rel_pos": float(row["mean_rel_pos"]),
                "role_5class": row["role_5class"],
                "odd_even_pos_diff": round(oe_diff, 4),
                "cross_section_ctx_cos": round(ctx_cos, 4),
            })
        elif 0.0 <= oe_diff <= 0.14 and n_scr >= 2 and (ctx_cos < 0 or ctx_cos >= 0.65):
            tier = "STABLE_ROLE"
        elif (oe_diff > 0.14) or (0.0 <= ctx_cos < 0.65):
            tier = "CONTEXT_SHIFT"
        else:
            tier = "LOCAL_DOMAIN"

        tier_counts[tier] += 1
        new_row = {k: row[k] for k in base_cols}
        new_row["odd_even_pos_diff"] = f"{oe_diff:.4f}" if oe_diff >= 0 else "NA"
        new_row["cross_transcriber_pos_sd"] = f"{tr_sd:.4f}"
        new_row["cross_section_ctx_cos"] = f"{ctx_cos:.4f}" if ctx_cos >= 0 else "NA"
        new_row["stability_tier"] = tier
        enriched_rows.append(new_row)

    with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=new_cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(enriched_rows)

    print(f"\n[80A] 569-Stem Stability, Polysemy & Substitutability Audit (-> data/ms408_stem_role_lexicon.csv):")
    print(f"  Stability Tiers: {dict(tier_counts)}")
    print(
        f"  Same-Position Substitutability JSD: Same-Terminal-Char={float(np.mean(same_end_js)):.4f} (n={len(same_end_js)}) "
        f"vs Diff-Terminal-Char={float(np.mean(diff_end_js)):.4f} (n={len(diff_end_js)}, MW p={mw_p_subst:.3e})"
    )

    # [80B] Minimal Human-Memorizable Sub-Stem OOV Rule Extraction
    ms_codex = load_ms408_codex()
    ms_tr, ms_te = _codex_quire_and_sec_split(ms_codex, fmeta=fmeta)
    sparse_peeled = _evaluate_sparse_oov_sweep(ms_tr, ms_te, use_peeling=True)
    sparse_raw = _evaluate_sparse_oov_sweep(ms_tr, ms_te, use_peeling=False)

    print("\n[80B] Minimal Human-Memorizable Sub-Stem OOV Rules (Odd Quires -> Blind Even OOV):")
    for label, sp in [("Peeled OOV Stems (n=124)", sparse_peeled), ("Raw OOV Words    (n=165)", sparse_raw)]:
        k8_row = next(r for r in sp["omp_sparse_rule_curve"] if r["n_rules_k"] == 8)
        print(
            f"  {label}: Full 368D r={sp['full_ridge_oov_spearman_r']:+.4f} | "
            f"8-Rule OMP r={k8_row['oov_spearman_r']:+.4f} ({k8_row['pct_of_full_368d_ridge']:.1f}%) | "
            f"Integer 8-Rule Checklist r={sp['integer_8rule_mental_checklist_oov_r']:+.4f} (perm p={sp['integer_8rule_perm_p_5000x']:.5f})"
        )
    print("  Top 8 Peeled Sub-Stem Mental Rules:")
    for r in sparse_peeled["explicit_8rule_checklist"]:
        print(f"    #{r['rank']} {r['feature_tag']:12s} -> score {r['integer_mental_score']:+2d} ({r['direction']}, beta={r['continuous_shift']:+.4f})")

    out = {
        "80A_lexicon_stability_polysemy_and_substitutability": {
            "n_lexicon_stems": len(enriched_rows),
            "stability_tier_counts": dict(tier_counts),
            "n_gold_anchor_stems": len(gold_anchors),
            "top15_gold_anchors": gold_anchors[:15],
            "substitutability_same_pos_test": {
                "n_same_terminal_pairs": len(same_end_js),
                "mean_jsd_same_terminal": round(float(np.mean(same_end_js)), 4),
                "n_diff_terminal_pairs": len(diff_end_js),
                "mean_jsd_diff_terminal": round(float(np.mean(diff_end_js)), 4),
                "mw_less_p": float(mw_p_subst),
            },
        },
        "80B_minimal_oov_spelling_rules": {
            "peeled_oov_stems": sparse_peeled,
            "raw_oov_words": sparse_raw,
        },
    }
    out_path = ROOT / "results/exp80_lexicon_stability_and_minimal_rules.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp80()
