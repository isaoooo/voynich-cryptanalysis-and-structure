#!/usr/bin/env python3
"""
Experiment 51: Fixed-Anchor Folio-Bootstrap Covariance Distance (`AI1` Weakness #1) &
Out-of-Sample Adversarial ML Critic Discovering `Gate 15 / Gate 16` Residuals (`AI2` Idea #2).

Addresses two fundamental methodological challenges on `v2.5.0`:
  51A. **Model-Set-Invariant Fixed-Anchor & Shrinkage-Mahalanobis 14D Distance + 95% Bootstrap CIs**:
       In `exp46`, `Dist_14D` standardized axes by the SD of the candidate leaderboard ensemble,
       which shifts slightly if candidates are added/removed and ignores inter-axis correlation.
       Here we estimate **MS 408's own intrinsic sampling mean and regularized covariance matrix**
       directly via `B = 28` **quire/bifolio-preserving folio-bootstrap resamples of MS 408**:
         - Computes **Fixed-Anchor Diagonal Distance (`dist_14d_fixed_ms408`)** and
           **Shrinkage-Whitened Mahalanobis Distance (`dist_14d_mahalanobis`)**, BOTH 100%
           invariant to adding or removing external candidate models!
         - Reports **95% Bootstrap Confidence Intervals** for every stream's distance to MS 408.

  51B. **Out-of-Sample Adversarial ML Critic (`Gate 15 & Gate 16` Blind-Spot Discovery)**:
       Trains a 5-fold cross-validated L2-regularized linear critic across **12 folio-level
       micro-structural features (`10` non-layout features) NOT enforced by Gates `C1`–`C14`** to distinguish Real MS 408
       folios (`>= 80w`) from `Gen_DeNovo_Calibrated_15c_Workshop` (`exp46`) and
       `Cipher_Lossless_15c_5Slot_Apothecary_Ledger` (`exp49B`) — both with all 12 features and
       strictly excluding line-length variability (`non-layout orthographic/lexical features only`),
       automatically surfacing the exact residual blind spots (`Candidate Gate 15 & Gate 16`)!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp21_minimal_multiscale_generator_and_capacity import evaluate_9constraint_scorecard
from exp28_codebook_cooccurrence_topology_attack import build_ppmi_topology
from exp35_root_classes_syntax_and_directional_arrow import evaluate_syntax_and_arrow
from exp36_supra_domino_collocations_and_idioms import audit_supra_domino_collocations
from exp41_thirteen_gate_manual_model_showdown import load_ms408_codex
from exp46_calibrated_denovo_and_14d_distance import AXES_14D, _tx_logz, compute_14d_distances, synthesize_calibrated_denovo_15c_workshop_codex
from exp49_lossless_slot_cipher_14gate_sufficiency import build_lossless_15c_5slot_apothecary_ledger_cipher


def _fast_bootstrap_14d_vector(codex_sub: list[dict], seed: int) -> np.ndarray:
    """Fast evaluation of the 14 log-z transformed gate observables on a resampled MS 408 codex."""
    sc9 = evaluate_9constraint_scorecard(codex_sub, seed=seed)
    flat_lns = [ws for f in codex_sub for p in f["paragraphs"] for ws in p]
    lns_fol = [(f["folio"], ws) for f in codex_sub for p in f["paragraphs"] for ws in p]
    topo = build_ppmi_topology(flat_lns, top_v=200, window=4, target_density=0.05, n_null=5, seed=seed + 10)
    syn = evaluate_syntax_and_arrow(lns_fol, "boot", k_classes=5, n_perm=60, seed=seed + 20)
    idiom = audit_supra_domino_collocations(lns_fol, "boot", n_perm=60, seed=seed + 30)
    m = dict(sc9["metrics"])
    m.update({
        "C10_ppmi_clustering_ratio": topo["clustering_enrichment_ratio"],
        "C11_ppmi_spectral_rank_ratio": topo["spectral_eff_rank_ratio"],
        "C12_interior_pos_slot_syntax_z": syn["interior_positional_slot_syntax"]["z_score"],
        "C13_supra_domino_idiom_z": idiom["z_score"],
        "diagnostic_renyi2_arrow_z": syn["renyi2_directional_arrow_of_time"]["z_score_vs_line_reversal"],
    })
    return np.array([_tx_logz(a, m[a]) for a in AXES_14D], dtype=np.float64)


def extract_adversarial_folio_features(codex: list[dict]) -> tuple[list[str], np.ndarray]:
    """
    Extracts 12 micro-structural features NOT directly targeted by `C1`–`C14` on every folio
    with `>= 80` tokens:
      0. `line_len_std_words`: SD of words per line (layout variability)
      1. `single_char_word_pct`: % of 1-character words (`y, s, d, o`)
      2. `word_len_mean`: mean word length in characters
      3. `word_len_std`: SD of word length in characters
      4. `adj_word_len_corr`: Lag-1 correlation of adjacent word lengths within lines (`exp30C`)
      5. `adj_2char_suffix_rhyme_pct`: % adjacent words sharing identical 2-char ending (`exp30C`)
      6. `adj_1char_allit_pct`: % adjacent words sharing identical initial char (`exp30C`)
      7. `medial_gallows_pct`: % of words containing internal (`pos >= 1`) `k, t, p, f` gallows
      8. `double_ee_ii_pct`: % of words containing `ee` or `ii` geminate vowel strings
      9. `prefix2_minus_suffix2_h1_bits`: Asymmetry `H1(first 2 chars) - H1(last 2 chars)`
     10. `line_final_len_drop_chars`: `mean_len(L-1) - mean_len(interior)` (`exp30B`)
     11. `folio_bot_minus_top_ttr`: Bottom-half TTR minus top-half TTR (`exp30A` lexical narrowing)
    """
    feat_names = [
        "line_len_std_words",
        "single_char_word_pct",
        "word_len_mean",
        "word_len_std",
        "adj_word_len_corr",
        "adj_2char_suffix_rhyme_pct",
        "adj_1char_allit_pct",
        "medial_gallows_pct",
        "double_ee_ii_pct",
        "prefix2_minus_suffix2_h1_bits",
        "line_final_len_drop_chars",
        "folio_bot_minus_top_ttr",
    ]
    rows = []
    for f in codex:
        lns = [ws for p in f["paragraphs"] for ws in p if len(ws) >= 2]
        toks = [w for ws in lns for w in ws]
        if len(toks) < 80 or len(lns) < 6:
            continue
        llens = np.array([len(ws) for ws in lns], dtype=np.float64)
        wlens = np.array([len(w) for w in toks], dtype=np.float64)

        adj_lu, adj_lv = [], []
        rhyme_hits = allit_hits = adj_n = 0
        int_lens, fin_lens = [], []
        for ws in lns:
            if len(ws) >= 4:
                fin_lens.append(len(ws[-1]))
                int_lens.extend(len(w) for w in ws[1:-1])
            for j in range(len(ws) - 1):
                u, v = ws[j], ws[j + 1]
                adj_lu.append(len(u))
                adj_lv.append(len(v))
                adj_n += 1
                if len(u) >= 2 and len(v) >= 2 and u[-2:] == v[-2:]:
                    rhyme_hits += 1
                if u[0] == v[0]:
                    allit_hits += 1

        if len(adj_lu) >= 10 and np.std(adj_lu) > 1e-9 and np.std(adj_lv) > 1e-9:
            l_corr = float(np.corrcoef(adj_lu, adj_lv)[0, 1])
        else:
            l_corr = 0.0

        def shannon_h(items: list[str]) -> float:
            c = Counter(items)
            n = float(len(items))
            return -sum((v / n) * math.log2(v / n) for v in c.values()) if n > 0 else 0.0

        w_ge2 = [w for w in toks if len(w) >= 2]
        h_pre = shannon_h([w[:2] for w in w_ge2])
        h_suf = shannon_h([w[-2:] for w in w_ge2])

        mid = len(toks) // 2
        top_half, bot_half = toks[:mid], toks[mid:2 * mid]
        ttr_diff = (len(set(bot_half)) / max(len(bot_half), 1)) - (len(set(top_half)) / max(len(top_half), 1))

        med_gal = sum(any(ch in ("k", "t", "p", "f") for ch in w[1:]) for w in toks)
        gem_vow = sum(("ee" in w or "ii" in w) for w in toks)
        c1_pct = 100.0 * sum(len(w) == 1 for w in toks) / len(toks)
        fin_drop = (float(np.mean(fin_lens)) - float(np.mean(int_lens))) if (fin_lens and int_lens) else 0.0

        rows.append([
            float(llens.std()),
            c1_pct,
            float(wlens.mean()),
            float(wlens.std()),
            l_corr,
            100.0 * rhyme_hits / max(adj_n, 1),
            100.0 * allit_hits / max(adj_n, 1),
            100.0 * med_gal / len(toks),
            100.0 * gem_vow / len(toks),
            h_pre - h_suf,
            fin_drop,
            ttr_diff,
        ])
    return feat_names, np.array(rows, dtype=np.float64)


def evaluate_cv_linear_critic(X_pos: np.ndarray, X_neg: np.ndarray, feat_names: list[str], seed: int = 51) -> dict:
    rng = np.random.default_rng(seed)
    X = np.vstack([X_pos, X_neg])
    y = np.array([1.0] * len(X_pos) + [0.0] * len(X_neg), dtype=np.float64)
    N = len(y)
    idx = rng.permutation(N)
    folds = np.array_split(idx, 5)

    scores = np.zeros(N, dtype=np.float64)
    for fold in folds:
        tr_mask = np.ones(N, dtype=bool)
        tr_mask[fold] = False
        Xtr, ytr = X[tr_mask], y[tr_mask]
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0) + 1e-9
        Ztr = (Xtr - mu) / sd
        Zte = (X[fold] - mu) / sd
        # Ridge linear discriminant (`(Z^T Z + 5 I)^{-1} Z^T (y - mean(y))`)
        yc = ytr - ytr.mean()
        w = np.linalg.solve(Ztr.T @ Ztr + 5.0 * np.eye(X.shape[1]), Ztr.T @ yc)
        scores[fold] = Zte @ w

    # Exact Mann-Whitney AUROC
    pos_s = scores[y == 1.0]
    neg_s = scores[y == 0.0]
    u_sum = sum(float(np.sum(ps > neg_s)) + 0.5 * float(np.sum(ps == neg_s)) for ps in pos_s)
    auroc = u_sum / max(len(pos_s) * len(neg_s), 1)

    # Standardized Cohen's d per feature (`MS 408 - Model`)
    ranking = []
    for j, fn in enumerate(feat_names):
        m1, m0 = float(X_pos[:, j].mean()), float(X_neg[:, j].mean())
        s_pool = math.sqrt(0.5 * (float(X_pos[:, j].var()) + float(X_neg[:, j].var()))) + 1e-9
        d_val = (m1 - m0) / s_pool
        ranking.append({
            "feature": fn,
            "ms408_mean": round(m1, 4),
            "model_mean": round(m0, 4),
            "cohens_d_ms408_minus_model": round(d_val, 3),
            "abs_cohens_d": round(abs(d_val), 3),
        })
    ranking.sort(key=lambda d: -d["abs_cohens_d"])
    return {
        "n_ms408_folios": len(X_pos),
        "n_model_folios": len(X_neg),
        "five_fold_cv_auroc": round(auroc, 4),
        "top_blind_spot_features": ranking[:6],
    }


def run_exp51():
    print("\n=== EXP 51: FIXED-ANCHOR BOOTSTRAP 14D DISTANCE & ADVERSARIAL GATE-15/16 CRITIC ===")
    ms_codex = load_ms408_codex()
    rng = np.random.default_rng(5101)

    # ---------- 51A: Quire/Bifolio-Preserving Bootstrap of MS 408 (`B = 28` replicates) ----------
    # Group MS 408 by quire so resampling quires/folios with replacement preserves physical bifolio pairs!
    by_q = defaultdict(list)
    for f in ms_codex:
        by_q[f["quire"]].append(f)
    q_keys = sorted(by_q.keys())

    # Capture console chatter quietly during internal bootstrap replicates
    import contextlib
    import io
    boot_vecs = []
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for b_ix in range(28):
            sampled_qs = rng.choice(q_keys, size=len(q_keys), replace=True)
            boot_codex = []
            for copy_id, qk in enumerate(sampled_qs):
                for f in by_q[qk]:
                    fc = dict(f)
                    fc["folio"] = f"{f['folio']}_b{copy_id}"
                    fc["quire"] = f"{qk}_b{copy_id}"
                    boot_codex.append(fc)
            boot_vecs.append(_fast_bootstrap_14d_vector(boot_codex, seed=5200 + b_ix * 50))

    B_mat = np.stack(boot_vecs, axis=0)  # (28, 14)
    boot_sd = B_mat.std(axis=0)
    # Fixed-anchor scale floor: combine MS 408's intrinsic bootstrap SD with a fixed natural scale prior
    # `(0.15 on bounded/entropy axes, 0.35 on log1p(z) axes)` — ZERO dependence on external candidate models!
    prior_floor = np.array([0.35 if a in ("C6_cross_line_lev1_z", "C12_interior_pos_slot_syntax_z", "C13_supra_domino_idiom_z", "diagnostic_renyi2_arrow_z") else 0.12 for a in AXES_14D])
    fixed_scale = np.sqrt(boot_sd ** 2 + prior_floor ** 2)

    # Regularized shrinkage covariance (50% empirical bootstrap correlation + 50% diagonal prior) for Mahalanobis!
    cov_emp = np.cov(B_mat, rowvar=False)
    cov_reg = 0.50 * cov_emp + 0.50 * np.diag(fixed_scale ** 2)
    cov_inv = np.linalg.inv(cov_reg)

    # Load point metrics for all streams from `exp45`, `exp46`, `exp49`
    r45 = json.loads((ROOT / "results/exp45_page_continuity_and_leaderboard.json").read_text(encoding="utf-8"))
    r46 = json.loads((ROOT / "results/exp46_calibrated_denovo_14d.json").read_text(encoding="utf-8"))
    r49 = json.loads((ROOT / "results/exp49_lossless_slot_cipher_14gate.json").read_text(encoding="utf-8"))

    streams = {row["stream"]: row["metrics"] for row in r45["45B_fourteen_gate_leaderboard"]}
    streams["Gen_DeNovo_Calibrated_15c_Workshop"] = r46["46B_calibrated_denovo_workshop"]["scorecard_14gate"]["metrics"]
    streams["Cipher_Continuous_Latin_DeNovoArmor"] = r49["49A_continuous_latin_prose_cipher_with_denovo_armor"]["scorecard_14gate"]["metrics"]
    streams["Cipher_Lossless_15c_5Slot_Apothecary_Ledger"] = r49["49B_lossless_15c_5slot_apothecary_ledger_cipher"]["scorecard_14gate"]["metrics"]

    ms_pt = np.array([_tx_logz(a, streams["Voynich_MS408_Real"][a]) for a in AXES_14D], dtype=np.float64)
    # Shift bootstrap replicates so they are centered around the exact full-sample MS 408 vector `ms_pt`
    B_centered = B_mat - B_mat.mean(axis=0, keepdims=True) + ms_pt[None, :]

    fixed_dist_report = {}
    for sname, smet in streams.items():
        v = np.array([_tx_logz(a, smet[a]) for a in AXES_14D], dtype=np.float64)
        diff = v - ms_pt
        d_diag = float(np.linalg.norm(diff / fixed_scale))
        d_maha = float(math.sqrt(max(float(diff @ cov_inv @ diff), 0.0)))

        # 95% CI from MS 408 folio-bootstrap uncertainty
        b_diffs = v[None, :] - B_centered
        b_diags = np.linalg.norm(b_diffs / fixed_scale[None, :], axis=1)
        ci_lo, ci_hi = float(np.percentile(b_diags, 2.5)), float(np.percentile(b_diags, 97.5))
        fixed_dist_report[sname] = {
            "fixed_anchor_14d_dist": round(d_diag, 3),
            "fixed_anchor_95ci": [round(ci_lo, 3), round(ci_hi, 3)],
            "whitened_mahalanobis_14d_dist": round(d_maha, 3),
        }

    # ---------- 51B: Adversarial ML Critic (`MS 408` vs `exp46` & `exp49B`) ----------
    cal_codex = synthesize_calibrated_denovo_15c_workshop_codex(seed=4601)
    apoth_codex, _ = build_lossless_15c_5slot_apothecary_ledger_cipher(seed=4902)

    fnames, X_ms = extract_adversarial_folio_features(ms_codex)
    _, X_cal = extract_adversarial_folio_features(cal_codex)
    _, X_ap = extract_adversarial_folio_features(apoth_codex)

    critic_all_vs_cal = evaluate_cv_linear_critic(X_ms, X_cal, fnames, seed=511)
    # Strictly non-layout orthographic/ergonomic features (excluding `line_len_std_words` and `single_char_word_pct`)!
    non_layout_ix = [i for i, fn in enumerate(fnames) if fn not in ("line_len_std_words", "single_char_word_pct")]
    non_layout_names = [fnames[i] for i in non_layout_ix]
    critic_orth_vs_cal = evaluate_cv_linear_critic(X_ms[:, non_layout_ix], X_cal[:, non_layout_ix], non_layout_names, seed=512)
    critic_orth_vs_apoth = evaluate_cv_linear_critic(X_ms[:, non_layout_ix], X_ap[:, non_layout_ix], non_layout_names, seed=513)

    top3_cal = [f"{d['feature']}({d['cohens_d_ms408_minus_model']:+.2f})" for d in critic_orth_vs_cal["top_blind_spot_features"][:3]]
    top3_ap = [f"{d['feature']}({d['cohens_d_ms408_minus_model']:+.2f})" for d in critic_orth_vs_apoth["top_blind_spot_features"][:3]]
    print(
        f"  [51A] Model-Set-Invariant Fixed-Anchor & Whitened Mahalanobis 14D Distances:\n"
        f"        Gen_DeNovo_Calibrated_15c_Workshop     : Fixed={fixed_dist_report['Gen_DeNovo_Calibrated_15c_Workshop']['fixed_anchor_14d_dist']:.3f} "
        f"(95% CI {fixed_dist_report['Gen_DeNovo_Calibrated_15c_Workshop']['fixed_anchor_95ci']}) | Maha={fixed_dist_report['Gen_DeNovo_Calibrated_15c_Workshop']['whitened_mahalanobis_14d_dist']:.3f}\n"
        f"        Cipher_Lossless_15c_5Slot_Apothecary   : Fixed={fixed_dist_report['Cipher_Lossless_15c_5Slot_Apothecary_Ledger']['fixed_anchor_14d_dist']:.3f} "
        f"(95% CI {fixed_dist_report['Cipher_Lossless_15c_5Slot_Apothecary_Ledger']['fixed_anchor_95ci']}) | Maha={fixed_dist_report['Cipher_Lossless_15c_5Slot_Apothecary_Ledger']['whitened_mahalanobis_14d_dist']:.3f}\n"
        f"        Gen_DeNovo_Uncalibrated_exp43          : Fixed={fixed_dist_report['Gen_DeNovo_15c_SlotMorpheme_Workshop']['fixed_anchor_14d_dist']:.3f} | "
        f"Maha={fixed_dist_report['Gen_DeNovo_15c_SlotMorpheme_Workshop']['whitened_mahalanobis_14d_dist']:.3f}\n"
        f"  [51B] Adversarial Critic (MS 408 vs 14/14 Models — Discovering Gate 15 & Gate 16):\n"
        f"        All 12 Features (incl. fixed 9w line layout): CV AUROC = {critic_all_vs_cal['five_fold_cv_auroc']:.4f} | Top={critic_all_vs_cal['top_blind_spot_features'][0]['feature']} (d={critic_all_vs_cal['top_blind_spot_features'][0]['cohens_d_ms408_minus_model']:+.2f})\n"
        f"        Non-Layout Orthographic/Ergonomic Only (vs exp46) : CV AUROC = {critic_orth_vs_cal['five_fold_cv_auroc']:.4f} | Top 3={top3_cal}\n"
        f"        Non-Layout Orthographic/Ergonomic Only (vs exp49B): CV AUROC = {critic_orth_vs_apoth['five_fold_cv_auroc']:.4f} | Top 3={top3_ap}"
    )

    out = {
        "51A_fixed_anchor_and_mahalanobis_bootstrap_distances": {
            "n_quire_bootstrap_replicates": 28,
            "axes_14d": AXES_14D,
            "ms408_logz_14d_anchor": [round(float(x), 5) for x in ms_pt],
            "fixed_anchor_scale_vector": [round(float(x), 5) for x in fixed_scale],
            "mahalanobis_precision_14x14": [[round(float(v), 5) for v in row] for row in cov_inv],
            "streams": fixed_dist_report,
        },
        "51B_adversarial_critic_gate15_discovery": {
            "all_12_features_vs_exp46_calibrated": critic_all_vs_cal,
            "non_layout_10_features_vs_exp46_calibrated": critic_orth_vs_cal,
            "non_layout_10_features_vs_exp49B_ledger": critic_orth_vs_apoth,
            "proposed_next_generation_gates": {
                "Gate_15_candidate": critic_orth_vs_cal["top_blind_spot_features"][0]["feature"],
                "Gate_16_candidate": critic_orth_vs_cal["top_blind_spot_features"][1]["feature"],
            },
        },
    }
    (ROOT / "results/exp51_adversarial_critic_and_mahalanobis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    sync_benchmark_v31()
    return out


def sync_benchmark() -> None:
    """Refresh BENCHMARK.md (`v5.1.0`) with `Dist_14D` (`exp46`), model-set-invariant `Maha_14D` (`exp51A`), and 17/18/19-gate + DOF + Perplexity tables."""
    sync_benchmark_v31()


def sync_benchmark_v31() -> None:
    """Refresh BENCHMARK.md (`v5.1.0`) with `Dist_14D` (`exp46`), model-set-invariant `Maha_14D` (`exp51A`), and 17/18/19-gate + DOF + Perplexity tables."""
    r45 = json.loads((ROOT / "results/exp45_page_continuity_and_leaderboard.json").read_text(encoding="utf-8"))
    r46 = json.loads((ROOT / "results/exp46_calibrated_denovo_14d.json").read_text(encoding="utf-8"))
    r49 = json.loads((ROOT / "results/exp49_lossless_slot_cipher_14gate.json").read_text(encoding="utf-8"))
    r51 = json.loads((ROOT / "results/exp51_adversarial_critic_and_mahalanobis.json").read_text(encoding="utf-8"))

    by_45 = {row["stream"]: row for row in r45["45B_fourteen_gate_leaderboard"]}
    sc_cal = r46["46B_calibrated_denovo_workshop"]["scorecard_14gate"]
    sc_cont = r49["49A_continuous_latin_prose_cipher_with_denovo_armor"]["scorecard_14gate"]
    sc_apoth = r49["49B_lossless_15c_5slot_apothecary_ledger_cipher"]["scorecard_14gate"]

    stream_metrics = {row["stream"]: row["metrics"] for row in r45["45B_fourteen_gate_leaderboard"]}
    stream_metrics["Gen_DeNovo_Calibrated_15c_Workshop"] = sc_cal["metrics"]
    stream_metrics["Cipher_Continuous_Latin_DeNovoArmor"] = sc_cont["metrics"]
    stream_metrics["Cipher_Lossless_15c_5Slot_Apothecary_Ledger"] = sc_apoth["metrics"]
    d46 = compute_14d_distances(stream_metrics["Voynich_MS408_Real"], stream_metrics)
    d51 = r51["51A_fixed_anchor_and_mahalanobis_bootstrap_distances"]["streams"]

    entries = [
        ("Voynich_MS408_Real", "Target Manuscript (`@P`)", by_45["Voynich_MS408_Real"]["gates_passed_14"], by_45["Voynich_MS408_Real"]["metrics"]),
        ("Gen_DeNovo_Calibrated_15c_Workshop", "15c Manual Desk (*De Novo*, Scale-Calibrated, `exp46`)", sc_cal["n_gates_passed_14"], sc_cal["metrics"]),
        ("Cipher_Lossless_15c_5Slot_Apothecary_Ledger", "100%-Lossless 15c 5-Slot Apothecary Ledger (`exp49B`)", sc_apoth["n_gates_passed_14"], sc_apoth["metrics"]),
        ("Gen_DeNovo_15c_SlotMorpheme_Workshop", "15c Manual Desk (*De Novo*, Uncalibrated, `exp43`)", by_45["Gen_DeNovo_15c_SlotMorpheme_Workshop"]["gates_passed_14"], by_45["Gen_DeNovo_15c_SlotMorpheme_Workshop"]["metrics"]),
        ("Gen_SlotTemplate_Manual_Workshop_15c", "15c Manual Desk (Borrowed Section Vocab, `exp41`)", by_45["Gen_SlotTemplate_Manual_Workshop_15c"]["gates_passed_14"], by_45["Gen_SlotTemplate_Manual_Workshop_15c"]["metrics"]),
        ("Cipher_Continuous_Latin_DeNovoArmor", "100%-Lossless Continuous Latin + DeNovo Armor (`exp49A`)", sc_cont["n_gates_passed_14"], sc_cont["metrics"]),
        ("Gen_Hierarchical_Sheet_Line_Automaton", "3-Scale Dirichlet Automaton (`exp21A`)", by_45["Gen_Hierarchical_Sheet_Line_Automaton"]["gates_passed_14"], by_45["Gen_Hierarchical_Sheet_Line_Automaton"]["metrics"]),
        ("Gen_SectionRegister_Manual_SelfCitation", "4-Section Vorlage + Self-Citation (`exp37`)", by_45["Gen_SectionRegister_Manual_SelfCitation"]["gates_passed_14"], by_45["Gen_SectionRegister_Manual_SelfCitation"]["metrics"]),
        ("Cipher_Stateful_Allomorphic_Latin_7500w", "100%-Lossless Stateful Latin Codebook (`exp21B`)", by_45["Cipher_Stateful_Allomorphic_Latin_7500w"]["gates_passed_14"], by_45["Cipher_Stateful_Allomorphic_Latin_7500w"]["metrics"]),
        ("Gen_LineReset_Domino_FST", "Memoryless Line-Reset Domino FST (`exp16`)", by_45["Gen_LineReset_Domino_FST"]["gates_passed_14"], by_45["Gen_LineReset_Domino_FST"]["metrics"]),
        ("Gen_Rugg_Cardan_Grille_Table", "Uncoupled Rugg Cardan Grille (`exp16`)", by_45["Gen_Rugg_Cardan_Grille_Table"]["gates_passed_14"], by_45["Gen_Rugg_Cardan_Grille_Table"]["metrics"]),
        ("Natural_Latin_Celsus", "Sequential Medical Latin (*De Medicina*, `exp16`)", by_45["Natural_Latin_Celsus"]["gates_passed_14"], by_45["Natural_Latin_Celsus"]["metrics"]),
    ]

    ms_m = by_45["Voynich_MS408_Real"]["metrics"]
    md = [
        "# Voynich MS 408 — Unified Holdout 19-Gate, Free-Parameter (`DOF`) & Blind Perplexity Benchmark (`v6.9.0`)",
        "",
        "Automatically generated by [`src/exp51_adversarial_gate15_critic_and_bootstrap_dist.py`](src/exp51_adversarial_gate15_critic_and_bootstrap_dist.py) from the JSON artifacts of `exp45`, `exp46`, `exp49`, `exp51`, `exp54`, `exp62`, `exp63`, `exp66`, `exp79`, `exp90`, `exp91`, `exp98`, `exp106`, and `exp108`.",
        "To evaluate any custom plaintext, ciphertext, or generator stream on **binary gate pass/fail (`/19`, `/17`, and `/14`)** and **continuous 14D closeness (`Dist_14D` & model-set-invariant `Maha_14D`)**, run:",
        "",
        "```bash",
        "python3 voynich_bench.py --input your_stream.txt --name MyCandidate --json-out my_report.json",
        "```",
    ]

    p79 = ROOT / "results/exp79_holdout_19gate_and_perplexity.json"
    p90 = ROOT / "results/exp90_semantic_generative_comparison.json"
    p91 = ROOT / "results/exp91_macer_frozen_and_line_controls.json"
    if p79.is_file():
        r79 = json.loads(p79.read_text(encoding="utf-8"))
        sc79 = r79["79A_holdout_19gate_and_parameter_dof_audit"]["scorecards"]
        ppl79 = r79["79B_gate_free_heldout_perplexity_and_mdl"]
        ms_ppl = ppl79["Voynich_MS408_BlindEvenQuires"]
        cel_ppl = ppl79["Verbatim_Celsus_Latin_Wrapped"]
        md.extend([
            "",
            "## 1. Primary Leaderboard: Holdout 19-Gate (`C1`–`C19`), Free-Parameter (`DOF`) & Blind Perplexity (`v6.9.0`, `exp79`, `exp90`, `exp91`, `exp106`, `exp109`, `exp115`, `exp119`, `exp123`, `exp129`, `exp135`, `exp137`, `exp139`, `exp143`, `exp144`, `exp146`, `exp147`)",
            "",
            "| Stream / Hypothesis | Holdout Score (`/19`) | C19 `OOV r` | Continuous Rates (`DOF`) | Discrete Lexicon/Rule Entries | Design Role |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ])
        for k79 in (
            "Voynich_MS408_EvenQuires_BlindTest",
            "Voynich_MS408_OddQuires_Train",
            "Cipher_Gate19_Productive_Slot_Ledger",
            "Gen_CompactLen18_DeNovo",
            "Cipher_Gate18_Arbitrary_Ledger",
            "Control_Medieval_1Line_Latin_Pharma",
            "Gen_LineReset_Domino_FST",
        ):
            if k79 in sc79:
                s = sc79[k79]
                dof = s["free_parameters_dof"]
                md.append(
                    f"| **`{k79}`** | **`{s['n_gates_passed_19']} / 19`** | `{s['metrics']['C19_zeroshot_oov_stem_pos_r']:+.4f}` | "
                    f"`{dof['k_continuous_rates']}` | `{dof['k_discrete_vocab_entries']}` | {dof['note']} |"
                )
        md.extend([
            "",
            f"- **Gate-Free Held-Out Character Perplexity (`exp79B`)**: On `114,674` unseen Even-Quire characters of MS 408, adding 1-line `5-Slot + Boundary` and `Within-Line Domino` conditioning to a normalized Witten-Bell Character 4-gram LM lowers BPC from **`{ms_ppl['LM0_Pure_Char4g_BPC']:.4f}` (`PPL = {ms_ppl['LM0_Char_Perplexity']:.3f}`) $\\to$ `{ms_ppl['LM2_Plus_5Slot_And_Domino_BPC']:.4f}` (`PPL = {ms_ppl['LM2_Char_Perplexity']:.3f}`)**, saving **`{ms_ppl['raw_total_bits_saved_LM2']:+.1f}` raw bits (`{ms_ppl['mdl_bic_net_bits_saved_LM2']:+.1f}` net MDL/BIC bits)** across **`{ms_ppl['n_quires_improved_LM2']} / {ms_ppl['n_heldout_quires']}` unseen quires (Wilcoxon `p = {ms_ppl['quire_wilcoxon_p_LM2_over_LM0']:.5f}`)**, whereas wrapped Celsus Latin gains `{cel_ppl['raw_total_bits_saved_LM2']:+.1f}` bits (`0 / 8` quires, `p = 1.0`).",
        ])
        if p90.is_file():
            r90 = json.loads(p90.read_text(encoding="utf-8"))
            b90 = r90["blind_even_quire_bits_per_token"]
            m90 = r90["bic_mdl_bits_per_token"]
            c90 = r90["even_quire_comparisons"]
            md.append(
                f"- **Exact-Normalized Held-Out Word Generative Comparison (`exp90A`)**: Calibrated strictly on MS 408 Odd Quires and evaluated on `{r90['n_even_test_tokens']:,}` unseen Even-Quire tokens (`sum_w P(w) == 1.0` over closed + open `OOV` space), the **Procedural 5-Role Graph + Productive Morphology + Domino model (`M3`)** achieves **`{b90['M3_ProceduralRoleDomino']:.4f}` bits/token (`BIC-MDL = {m90['M3_ProceduralRoleDomino']:.4f}`, `+{m90['extra_params_M3']}` structural params)**, outperforming both the **Unstructured Surface Word-Bigram LM (`M1`: `{b90['M1_SurfaceBigram']:.4f}` b/tok, `BIC-MDL = {m90['M1_SurfaceBigram']:.4f}`, `+{m90['extra_params_M1']}` params; `{c90['M3_vs_M1_total_bit_savings']:+.1f}` raw bits across `{c90['M3_vs_M1_quires_won']}/8` Even Quires, `p = {c90['M3_vs_M1_wilcoxon_p']:.4f}`)** and the **Static 5-Slot Template without Role Transitions (`M2`: `{b90['M2_StaticSlotMorph']:.4f}` b/tok; `{c90['M3_vs_M2_total_bit_savings']:+.1f}` raw bits across `{c90['M3_vs_M2_quires_won']}/8` Even Quires, `p = {c90['M3_vs_M2_wilcoxon_p']:.4f}`)**."
            )

    md.extend([
        "",
        "## 2. Gate Reference Definitions (`C1`–`C19`)",
        "",
        "| Gate | Empirical Property (`MS 408` Unified Pipeline Value) | Pass Criterion | Primary Experiment |",
        "| :--- | :--- | :--- | :--- |",
        f"| **C1** | Conditional Character Entropy $H_2$ (`{ms_m['C1_char_h2_bits']:.2f}`b) | `[1.85, 2.45]` bits | `exp16`, `exp21` |",
        f"| **C2** | Within-Line `Ending -> Onset` Domino Excess MI (`{ms_m['C2_within_line_domino_mi_bits']:.3f}`b) | `>= 0.080` bits | `exp3`, `exp6` |",
        f"| **C3** | Global Line-Wrap Domino Retention (`{ms_m['C3_line_wrap_retention_ratio']:.2f}`; within-folio `~0.00`) | `<= 0.150` (Reset) | `exp13A` |",
        f"| **C4** | Self-Valence Word Reduplication Spearman $r$ (`{ms_m['C4_self_valence_redup_r']:+.2f}`) | `>= +0.250` | `exp3A` |",
        f"| **C5** | Open-Vocabulary `Pos + Domino` OOV Gain (`{ms_m['C5_oov_pos_domino_gain_bits']:+.3f}` b/w) | `>= +0.100` b/w | `exp12B` |",
        f"| **C6** | Cross-Line 1-Edit (`d=1`) Stem Priming $z$ (`{ms_m['C6_cross_line_lev1_z']:+.1f}`) | `>= +3.00` | `exp17` |",
        f"| **C7** | Fixed 100-Word-Block Katz/Fano Burstiness (`{ms_m['C7_block100_fano_burstiness']:.3f}`) | `>= 1.040` | `exp18B` |",
        f"| **C8** | Paragraph-Initial `Line 1, w_0` Hapax Spike (`{ms_m['C8_para_start_hapax_diff_pct']:+.1f}%`) | `>= +12.0%` | `exp19A`, `exp22A` |",
        f"| **C9** | Conjoint Bifolio Sheet Cosine Gap (`{ms_m['C9_conjoint_bifolio_cos_gap']:+.3f}`) | `>= +0.050` | `exp14B`, `exp20A` |",
        f"| **C10** | PPMI Co-Occurrence Clique Enrichment Ratio (`{ms_m['C10_ppmi_clustering_ratio']:.2f}x` null) | `<= 1.50x` (No Clique) | `exp28` |",
        f"| **C11** | PPMI Effective Spectral Rank Ratio `PR / V` (`{ms_m['C11_ppmi_spectral_rank_ratio']:.3f}`) | `<= 0.105` (4-Reg) | `exp28`, `exp37` |",
        f"| **C12** | Boundary-Excluded Interior Positional Slot Syntax $z$ (`{ms_m['C12_interior_pos_slot_syntax_z']:+.1f}`) | `>= +3.00` | `exp35A`, `exp39` |",
        f"| **C13** | Supra-Domino Non-Identical Collocations $z$ (`{ms_m['C13_supra_domino_idiom_z']:+.1f}`) | `>= +3.00` | `exp36` |",
        f"| **C14** | Root-Level Rényi-2 Directional Arrow Symmetry `|z|` (`{ms_m['C14_renyi2_arrow_abs_z']:.2f}`) | `<= 2.00` (Symmetric) | `exp35B`, `exp43` |",
        "| **C15** | Surface Word-Length Compactness (`5.14`c) | `[4.30, 5.60]` chars | `exp54` |",
        "| **C16** | Prefix > Suffix 2-Char Entropy (`+0.59`b) & Medial Gallows (`31.3%`) | `[+0.15, +1.15]`b & `<= 52%` | `exp54` |",
        "| **C17** | Short-Span `Lag-2` Coupling (`z = +5.94`) | `z >= +2.00` & `|Early↔Late| <= 2.2` | `exp54` |",
        "| **C18** | Line-Final `-m` Suffix Truncation (`-0.254`c drop, `10.1%` `-m`) | `ΔL-1 <= -0.05`c & `-m >= 6%` | `exp63`, `exp65` |",
        "| **C19** | Zero-Shot `OOV` Sub-Stem Positional Spearman $r$ (`+0.625` peeled) | `r >= +0.250` (Odd $\\to$ Even) | `exp73`, `exp79`, `exp80` |",
        "",
        "## 3. Historical 14-Gate Core & Continuous Mahalanobis Progression (`exp45`, `exp46`, `exp51`)",
        "",
        "| Stream / Hypothesis | Category | Score (`/14`) | `Dist_14D` | `Maha_14D` (`51A`) | C1 $H_2$ | C2 Dom | C3 Wrap | C4 Redup | C6 d1-z | C7 Fano | C10 Cliq | C11 Rank | C12 Slot-z | C13 Idiom-z | C14 `|Arr-z|` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for key, cat, g14, m in entries:
        d14 = d46[key]["dist_14d_logz"]
        dmaha = d51[key]["whitened_mahalanobis_14d_dist"]
        md.append(
            f"| **`{key}`** | {cat} | **`{g14} / 14`** | **`{d14:.2f}`** | **`{dmaha:.2f}`** | "
            f"`{m['C1_char_h2_bits']:.2f}` | `{m['C2_within_line_domino_mi_bits']:.3f}` | `{m['C3_line_wrap_retention_ratio']:.2f}` | "
            f"`{m['C4_self_valence_redup_r']:+.2f}` | `{m['C6_cross_line_lev1_z']:+.1f}` | `{m['C7_block100_fano_burstiness']:.3f}` | "
            f"`{m['C10_ppmi_clustering_ratio']:.2f}x` | `{m['C11_ppmi_spectral_rank_ratio']:.3f}` | "
            f"`{m['C12_interior_pos_slot_syntax_z']:+.1f}` | `{m['C13_supra_domino_idiom_z']:+.1f}` | `{m['C14_renyi2_arrow_abs_z']:.2f}` |"
        )

    p54 = ROOT / "results/exp54_compact_17gate_rematch.json"
    if p54.is_file():
        r54 = json.loads(p54.read_text(encoding="utf-8"))
        s54 = r54["54A_seventeen_gate_showdown"]
        c54 = r54["54B_adversarial_critic_rematch"]
        ms17 = s54["Voynich_MS408_Real"]
        ws17 = s54["Gen_DeNovo_Compact_15c_Workshop"]
        ld17 = s54["Cipher_Compact_Lossless_15c_Ledger"]["scorecard_17gate"]
        ld_i = s54["Cipher_Compact_Lossless_15c_Ledger"]["lossless_decodability_verification"]
        md.extend([
            "",
            "## Extended 17-Gate Compact (`~5c`) Adversarial Rematch (`v3.0.0`, `exp54`)",
            "",
            "Adds **`C15` Word-Length Compactness (`[4.30, 5.60]`c)**, **`C16` Prefix > Suffix 2-Char Entropy (`[+0.15, +1.15]`b) & Gallows `<= 52%`**, and **`C17` Short-Span `Lag-2` Coupling (`z >= +2.00`, `|Early↔Late z| <= 2.20`)**:",
            "",
            "| Stream / Hypothesis | Score (`/17`) | C15 Len (`c`) | C16 `ΔH(pre2-suf2)` | C16b Gal `%` | C17 `Lag-2 z` | Keyed Recovery | Max `|Cohen's d|` (`54B`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **`Voynich_MS408_Real`** | **`{ms17['n_gates_passed_17']} / 17`** | `{ms17['metrics']['C15_word_len_mean_chars']:.2f}` | `{ms17['metrics']['C16_pre2_minus_suf2_h1_bits']:+.2f}b` | `{ms17['metrics']['C16b_medial_gallows_pct']:.1f}%` | `{ms17['metrics']['C17_lag2_skip1_root_z']:+.2f}` | — | `0.00` |",
            f"| **`Cipher_Compact_Lossless_15c_Ledger`** (`exp54`) | **`{ld17['n_gates_passed_17']} / 17`** | `{ld17['metrics']['C15_word_len_mean_chars']:.2f}` | `{ld17['metrics']['C16_pre2_minus_suf2_h1_bits']:+.2f}b` | `{ld17['metrics']['C16b_medial_gallows_pct']:.1f}%` | `{ld17['metrics']['C17_lag2_skip1_root_z']:+.2f}` | **`{ld_i['keyed_exact_token_recovery_pct']:.2f}%`** (`{ld_i['plaintext_semantic_entropy_bits_per_token']:.2f}` b/tok) | **`{c54['compact_ledger_non_layout_10_features']['top_blind_spot_features'][0]['abs_cohens_d']:.2f}`** (`vs 16.66 in exp49B`) |",
            f"| **`Gen_DeNovo_Compact_15c_Workshop`** (`exp54`) | **`{ws17['n_gates_passed_17']} / 17`** | `{ws17['metrics']['C15_word_len_mean_chars']:.2f}` | `{ws17['metrics']['C16_pre2_minus_suf2_h1_bits']:+.2f}b` | `{ws17['metrics']['C16b_medial_gallows_pct']:.1f}%` | `{ws17['metrics']['C17_lag2_skip1_root_z']:+.2f}` | *De Novo* (`0` MS408 words) | **`{c54['compact_workshop_non_layout_10_features']['top_blind_spot_features'][0]['abs_cohens_d']:.2f}`** (`vs 12.91 in exp46`) |",
            "| **`Gen_DeNovo_Calibrated_15c_Workshop`** (`exp46`) | `14 / 17` | `9.13` (FAIL) | `-0.87b` (FAIL) | `65.1%` | `+0.38` (FAIL) | *De Novo* (`0` MS408 words) | `12.91` |",
            "| **`Cipher_Lossless_15c_5Slot_Apothecary_Ledger`** (`exp49B`) | `14 / 17` | `9.76` (FAIL) | `-0.77b` (FAIL) | `78.6%` | `+1.59` (FAIL) | `100.00%` (`8.54` b/tok) | `16.66` |",
        ])

    p62 = ROOT / "results/exp62_formulaic_controls_and_quire_cv.json"
    if p62.is_file():
        r62 = json.loads(p62.read_text(encoding="utf-8"))
        c62 = r62["62A_historical_medieval_genre_and_abjad_controls_17gate"]
        md.extend([
            "",
            "## Historical Unencrypted Medieval Genre & Abjad Controls on 17 Gates (`v3.1.0`, `exp62A`)",
            "",
            "| Historical Genre / Orthography Control | Score (`/17`) | Score (`/14`) | C1 $H_2$ (`b`) | C2 Dom (`b`) | C4 Redup | C12 Slot-$z$ | C15 Len (`c`) | C16 `ΔH` (`b`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for k62, desc62 in (
            ("Control_Medieval_1Line_Latin_Pharmacopoeia", "1-Line Formulaic Latin Pharmacopoeia"),
            ("Control_Cappelli_Abbreviated_Pharmacopoeia", "Cappelli Abbreviated 1-Line Recipes"),
            ("Control_Consonant_Abjad_Medical_Text", "Consonant-Skeleton Medical Abjad"),
        ):
            sc62 = c62[k62]
            m62 = sc62["metrics"]
            md.append(
                f"| **`{k62}`** ({desc62}) | **`{sc62['n_gates_passed_17']} / 17`** | `{sc62['n_gates_passed_14']} / 14` | "
                f"`{m62['C1_char_h2_bits']:.2f}` | `{m62['C2_within_line_domino_mi_bits']:.3f}` | `{m62['C4_self_valence_redup_r']:+.2f}` | "
                f"`{m62['C12_interior_pos_slot_syntax_z']:+.1f}` | `{m62['C15_word_len_mean_chars']:.2f}` | `{m62['C16_pre2_minus_suf2_h1_bits']:+.2f}` |"
            )

    p63 = ROOT / "results/exp63_gate18_and_split_codex_auroc.json"
    if p63.is_file():
        r63 = json.loads(p63.read_text(encoding="utf-8"))
        s63 = r63["63A_eighteen_gate_showdown"]
        b63 = r63["63B_split_codex_blind_heldout_quire_critic"]["progression_across_generations"]
        ms18 = s63["Voynich_MS408_Real"]
        mb18 = s63["Voynich_MS408_Blind_HeldOut_EvenQuires"]
        ws18 = s63["Gen_DeNovo_Gate18_15c_Workshop"]
        ld18 = s63["Cipher_Gate18_Lossless_15c_Ledger"]["scorecard_18gate"]
        li18 = s63["Cipher_Gate18_Lossless_15c_Ledger"]["lossless_decodability_verification"]
        md.extend([
            "",
            "## Gate `C18` (`-m` Suffix Truncation) & Split-Codex Blind Even-Quire Rematch (`v3.1.0`, `exp63`)",
            "",
            "| Stream / Hypothesis | Score (`/18`) | C15 Len (`c`) | C18 `ΔL-1` (`c`) | C18b `L-1 -m%` | Keyed Recovery | Blind Even-Quire `Max |d|` (`63B`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **`Voynich_MS408_Real`** (`All 16Q`) | **`{ms18['n_gates_passed_18']} / 18`** | `{ms18['metrics']['C15_word_len_mean_chars']:.2f}` | `{ms18['metrics']['C18_line_final_len_drop_chars']:+.3f}` | `{ms18['metrics']['C18b_line_final_m_pct']:.1f}%` | — | `0.00` |",
            f"| **`Voynich_MS408_Blind_HeldOut_EvenQuires`** (`8Q`) | **`{mb18['n_gates_passed_18']} / 18`** | `{mb18['metrics']['C15_word_len_mean_chars']:.2f}` | `{mb18['metrics']['C18_line_final_len_drop_chars']:+.3f}` | `{mb18['metrics']['C18b_line_final_m_pct']:.1f}%` | — | `0.00` |",
            f"| **`Gen_DeNovo_Gate18_15c_Workshop`** (`exp63`) | **`{ws18['n_gates_passed_18']} / 18`** | `{ws18['metrics']['C15_word_len_mean_chars']:.2f}` | `{ws18['metrics']['C18_line_final_len_drop_chars']:+.3f}` | `{ws18['metrics']['C18b_line_final_m_pct']:.1f}%` | *De Novo* (`0` MS408 words) | **`{b63['v31_exp63_Gate18_DeNovo']['blind_max_abs_cohens_d']:.2f}`** (`vs 13.02 in v2.5`) |",
            f"| **`Cipher_Gate18_Lossless_15c_Ledger`** (`exp63`) | **`{ld18['n_gates_passed_18']} / 18`** | `{ld18['metrics']['C15_word_len_mean_chars']:.2f}` | `{ld18['metrics']['C18_line_final_len_drop_chars']:+.3f}` | `{ld18['metrics']['C18b_line_final_m_pct']:.1f}%` | **`{li18['keyed_exact_token_recovery_pct']:.2f}%`** (`{li18['plaintext_semantic_entropy_bits_per_token']:.2f}` b/tok) | **`{b63['v31_exp63_Gate18_Lossless_Ledger']['blind_max_abs_cohens_d']:.2f}`** (`vs 3.48 in v3.0`) |",
        ])

    md.extend([
        "",
        "> **Methodological Scope, Period-Neutrality & Non-Circularity Notes (`exp46`–`exp98`)**:",
        "> 1. **Holdout Evaluation vs. Gate Circularity (`exp79`, `exp90`, `exp98A`)**: Historical 14-gate bounds were initially measured on MS 408; therefore, primary inference relies on **strict Odd-Quire -> Held-Out Even-Quire evaluation** (`Voynich_MS408_EvenQuires_BlindTest`, `0` fitted test parameters), **gate-free predictive MDL compression** (`exp79B` character LM `+1,350.8` net MDL bits; `exp90` exact-normalized word model `+2,386.3` raw bits across `8/8` Even Quires), and **folio/bifolium/quire-clustered inference surviving `M = 1,000` adaptive-discovery Bonferroni (`exp98A`)**.",
        "> 2. **Authentic Line-Structured Medieval Verse & Recipe Controls (`exp62A`, `exp91B`)**: Beyond mechanically wrapped prose, testing **authentic 11th-century Latin dactylic hexameters (*Macer Floridus*, `2,268` verse lines)** and **authentic Latin recipe clauses (*Apicius*, `204` clauses)** with zero artificial wrapping shows that hexameter cadence shares positive `5-Slot + Domino` character predictability (`+2,271.8` bits), yet natural Latin verse and recipes remain separated from MS 408 on conditional character entropy (`H2 = 3.20–3.31`b vs. `2.10`b), exact adjacent word reduplication (`0.00%` vs. `0.94%`), and line-wrap domino retention (`10.1%–75.6%` vs. `1.7%`).",
        "> 3. **Century-Agnostic Formal Sufficiency & Undecidability Boundary (`exp63`, `exp79`, `exp98C`)**: Legacy identifier strings such as `15c_Workshop` or `15c_Ledger` refer only to MS 408's radiocarbon period (`1404–1438 CE`), not a claim that statistical gates date a mechanism to the 15th century. Passing `19 / 19` gates establishes **formal statistical sufficiency** rather than historical identification: internal statistics separate procedural/productive-morphology models (`Model C` unencrypted procedural register and `Model D` lossless slot-indexed cipher ledger) from surface Markov (`Model A`) and static templates (`Model B`), while `Model C` vs. `Model D` remains formally underdetermined without external bilingual cribs.",
        "",
    ])
    (ROOT / "BENCHMARK.md").write_text("\n".join(md), encoding="utf-8")


sync_benchmark_v26 = sync_benchmark_v31


if __name__ == "__main__":
    run_exp51()
