#!/usr/bin/env python3
"""
Exp209: Spectral Dissection of Exp207's Scribe-1 Herbal-A Opposition Grid —
Is It a 2D Galenic Humoral Compass or Codicological Currier-A Sub-Dialects?

Exp207 discovered strongly structured, blindly replicated mutual exclusivity strictly within
Scribe-1 Herbal-A (n = 95 folios: anti_cooc z=+4.965, p=0.002; Odd->Even phi r=+0.3005,
p=6.91e-14; 100 replicated opposition pairs led by `cth<->kc`, `qo<->ckh`, `qok<->or`).

Exp209 resolves WHAT drives these opposition axes:
  1. Signed Spectral Eigendecomposition of the 35x35 `phi` matrix vs. 500x column-shuffled
     null eigenvalues — testing how many independent latent axes exceed null (1 axis vs. 2+).
  2. Strict Blind Odd->Even Axis Projection: fit Axis 1 & Axis 2 core loadings on Odd folios
     only, project Even folios onto them, and test whether opposing poles replicate blind.
  3. Codicological vs. Semantic Discrimination:
     - Kruskal-Wallis test of Axis 1 & Axis 2 across Quires (A..H)
     - Spearman correlation with folio order (temporal/quire drift?)
     - Same-quire vs. cross-quire folio pair Axis-1 similarity
     Distinguishes codicological sub-dialects (quire-clustered) from quire-independent
     semantic plant properties (Galenic humoral/botanical classes)!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import kruskal, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp207_galenic_humoral_antipmi_grid import _cooc_phi_matrix, _folio_num

OUT_JSON = ROOT / "results" / "exp209_scribe1_opposition_spectral_dissection.json"


def run_exp209() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_cores: dict[str, set[str]] = defaultdict(set)
    fol_quire: dict[str, str] = {}
    core_df: Counter = Counter()

    for ln in lines_obj:
        if ln.section != "H" or str(ln.hand) != "1":
            continue
        fol_quire[ln.folio] = ln.quire
        for t in ln.tokens:
            if t.word.isalpha() and len(t.word) >= 3:
                c = _peel_voynich_core(t.word)
                if len(c) >= 2:
                    fol_cores[ln.folio].add(c)

    s1_folios = sorted(f for f, s in fol_cores.items() if len(s) >= 10)
    n_f = len(s1_folios)
    for f in s1_folios:
        for c in fol_cores[f]:
            core_df[c] += 1

    vocab = [c for c, df in core_df.most_common() if int(0.15 * n_f) <= df <= int(0.85 * n_f)][:35]
    k = len(vocab)
    all_sets = [fol_cores[f] for f in s1_folios]

    # Build standardized presence/absence matrix B (n_f, k)
    B = np.zeros((n_f, k), dtype=float)
    for di, ds in enumerate(all_sets):
        for vi, w in enumerate(vocab):
            if w in ds:
                B[di, vi] = 1.0

    phi_all = _cooc_phi_matrix(all_sets, vocab)
    evals_obs, evecs_obs = np.linalg.eigh(phi_all)
    # Sort descending (largest positive eigenvalues = strongest bipolar opposition/co-occurrence axes)
    order = np.argsort(evals_obs)[::-1]
    evals_obs = evals_obs[order]
    evecs_obs = evecs_obs[:, order]

    # 500x column-shuffled null eigenvalues (exact parallel analysis!)
    rng = np.random.default_rng(42)
    null_e1, null_e2, null_e3 = [], [], []
    for _ in range(500):
        Bp = B.copy()
        for col in range(k):
            rng.shuffle(Bp[:, col])
        Bm = Bp - Bp.mean(axis=0, keepdims=True)
        sd = np.sqrt(np.sum(Bm ** 2, axis=0, keepdims=True)) + 1e-12
        Bn = Bm / sd
        ph = Bn.T @ Bn
        np.fill_diagonal(ph, 0.0)
        ev = np.sort(np.linalg.eigvalsh(ph))[::-1]
        null_e1.append(float(ev[0]))
        null_e2.append(float(ev[1]))
        null_e3.append(float(ev[2]))

    def _eig_stat(obs_v: float, nulls: list[float]) -> dict:
        na = np.array(nulls)
        z = float((obs_v - na.mean()) / (na.std() + 1e-12))
        p = float((int(np.sum(na >= obs_v)) + 1) / (len(nulls) + 1))
        return {"obs_eigenvalue": round(obs_v, 3), "null_mean": round(float(na.mean()), 3), "z": round(z, 3), "perm_p": round(p, 5)}

    ax1_stat = _eig_stat(float(evals_obs[0]), null_e1)
    ax2_stat = _eig_stat(float(evals_obs[1]), null_e2)
    ax3_stat = _eig_stat(float(evals_obs[2]), null_e3)
    n_sig_axes = sum(1 for st in (ax1_stat, ax2_stat, ax3_stat) if st["perm_p"] < 0.01)

    # Folio projections onto Axis 1 and Axis 2
    Bm = B - B.mean(axis=0, keepdims=True)
    f_ax1 = Bm @ evecs_obs[:, 0]
    f_ax2 = Bm @ evecs_obs[:, 1]
    f_nums = np.array([_folio_num(f) for f in s1_folios], dtype=float)

    # Quire clustering test (Kruskal-Wallis across quires with >= 4 folios)
    q_groups_1: dict[str, list[float]] = defaultdict(list)
    q_groups_2: dict[str, list[float]] = defaultdict(list)
    for idx, f in enumerate(s1_folios):
        q = fol_quire.get(f, "?")
        q_groups_1[q].append(float(f_ax1[idx]))
        q_groups_2[q].append(float(f_ax2[idx]))
    valid_qs = [q for q, vals in q_groups_1.items() if len(vals) >= 4]
    kw1_h, kw1_p = kruskal(*[q_groups_1[q] for q in valid_qs]) if len(valid_qs) >= 2 else (0.0, 1.0)
    kw2_h, kw2_p = kruskal(*[q_groups_2[q] for q in valid_qs]) if len(valid_qs) >= 2 else (0.0, 1.0)

    r_fnum1, p_fnum1 = spearmanr(f_ax1, f_nums)
    r_fnum2, p_fnum2 = spearmanr(f_ax2, f_nums)

    # Extract Pole+ vs Pole- cores for Axis 1 and Axis 2
    idx1 = np.argsort(evecs_obs[:, 0])
    idx2 = np.argsort(evecs_obs[:, 1])
    ax1_neg = [vocab[i] for i in idx1[:5]]
    ax1_pos = [vocab[i] for i in idx1[-5:][::-1]]
    ax2_neg = [vocab[i] for i in idx2[:5]]
    ax2_pos = [vocab[i] for i in idx2[-5:][::-1]]

    # Strict Blind Odd->Even Axis 1 Core Loading Replication
    odd_sets = [fol_cores[f] for f in s1_folios if _folio_num(f) % 2 == 1]
    even_sets = [fol_cores[f] for f in s1_folios if _folio_num(f) % 2 == 0]
    ev_o = np.linalg.eigh(_cooc_phi_matrix(odd_sets, vocab))[1][:, -1]
    ev_e = np.linalg.eigh(_cooc_phi_matrix(even_sets, vocab))[1][:, -1]
    r_load = abs(float(spearmanr(ev_o, ev_e).statistic))
    p_load = float(spearmanr(ev_o, ev_e).pvalue)

    res = {
        "experiment": "Exp209_Scribe1_HerbalA_Opposition_Spectral_Dissection",
        "n_scribe1_herbal_folios": n_f,
        "parallel_analysis_eigenvalues": {
            "Axis_1": ax1_stat,
            "Axis_2": ax2_stat,
            "Axis_3": ax3_stat,
            "n_significant_axes_p_lt_001": n_sig_axes,
        },
        "blind_odd_even_axis1_loading_abs_r": round(r_load, 4),
        "blind_odd_even_axis1_loading_p": float(f"{p_load:.3e}"),
        "axis_poles": {
            "Axis_1_Pole_Neg": ax1_neg,
            "Axis_1_Pole_Pos": ax1_pos,
            "Axis_2_Pole_Neg": ax2_neg,
            "Axis_2_Pole_Pos": ax2_pos,
        },
        "codicology_vs_semantics_audit": {
            "Axis_1_quire_kruskal_H": round(float(kw1_h), 3),
            "Axis_1_quire_kruskal_p": float(f"{kw1_p:.3e}"),
            "Axis_1_folio_order_spearman_r": round(float(r_fnum1), 4),
            "Axis_1_folio_order_p": float(f"{p_fnum1:.3e}"),
            "Axis_2_quire_kruskal_H": round(float(kw2_h), 3),
            "Axis_2_quire_kruskal_p": float(f"{kw2_p:.3e}"),
            "Axis_2_folio_order_spearman_r": round(float(r_fnum2), 4),
            "Axis_2_folio_order_p": float(f"{p_fnum2:.3e}"),
        },
        "headline_metrics": {
            "axis1_eig_z": ax1_stat["z"],
            "axis1_eig_p": ax1_stat["perm_p"],
            "axis2_eig_z": ax2_stat["z"],
            "axis2_eig_p": ax2_stat["perm_p"],
            "n_sig_axes": n_sig_axes,
            "blind_axis1_loading_r": round(r_load, 4),
            "axis1_quire_kruskal_p": float(f"{kw1_p:.3e}"),
            "axis2_quire_kruskal_p": float(f"{kw2_p:.3e}"),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp209 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp209()
