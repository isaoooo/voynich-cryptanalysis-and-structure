#!/usr/bin/env python3
"""
Experiment 87: Blind Folio Structural & Functional Content Prediction (`LOQO`).

Evaluates how accurately the structural and functional composition of an **unseen MS 408 folio**
can be predicted under strict Leave-One-Quire-Out (`LOQO`) cross-validation across `20` quires
without reading a single token of the target quire:

  Targets evaluated on each held-out folio (`>= 20 @P tokens`):
    - `[T1] Functional 5-Role Proportion Vector (R0..R4)`
    - `[T2] Line-Boundary Opener + Closer Role Distribution (10D: P0_R0..R4 + Pend_R0..R4)`
    - `[T3] Fine K=9 Unsupervised Stem Cluster Mixture Vector (9D)`
    - `[T4] Page-Specific Rare/Medium Content Stem Vector (Top-250 IDF-weighted content stems)`

  Nested Zero-Leakage Predictors (`fit strictly on training quires Q != Q_hold`):
    - `M0_Global_Prior`: unconditioned training-quire mean vector.
    - `M1_Illustration_Section_Prior`: conditioned only on physical illustration class `$I` (`H,Z,B,P,C,S`).
    - `M2_Section_Dialect_Scribe_Prior`: hierarchical `(Section $I, Currier $L, Scribe $H)` prior.
    - `M3_Plus_Visual_Scan_Ridge`: `M2` + Ridge residual from color-free `ink_shape_24d` + grayscale `DINOv2`
      on illustrated folios (`explicitly separating predictable functional register from unpredictable species nouns`).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler


def _jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    p = np.maximum(p, 1e-12)
    q = np.maximum(q, 1e-12)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m))))


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _fit_training_roles_and_k9(train_p_lines: list[tuple[str, bool, list[str]]], peel_fn) -> tuple[dict[str, int], dict[str, int], list[str]]:
    """Fits 5 positional role bins (`R0..R4`) and `K=9` distributional stem clusters strictly on training lines."""
    st_pos = defaultdict(list)
    st_init = Counter()
    st_fin = Counter()
    st_cnt = Counter()
    st_aff = defaultdict(Counter)

    for _, is_ps, ws in train_p_lines:
        L = len(ws)
        if L < 3:
            continue
        for j, w in enumerate(ws):
            st = peel_fn(w, bool(is_ps and j == 0), j == L - 1)
            st_cnt[st] += 1
            st_pos[st].append(j / (L - 1))
            if j == 0:
                st_init[st] += 1
            if j == L - 1:
                st_fin[st] += 1
            aff = w[:1] + "_" + w[-1:] if len(w) >= 2 else w
            st_aff[st][aff] += 1

    vocab = sorted([st for st, c in st_cnt.items() if c >= 5])
    # Quantile 5-role assignment strictly from training mean positions
    means = np.array([float(np.mean(st_pos[st])) for st in vocab])
    qs = np.quantile(means, [0.2, 0.4, 0.6, 0.8])
    role_map = {}
    for st, mp in zip(vocab, means):
        role_map[st] = int(np.searchsorted(qs, mp))

    # K=9 K-means on 5D distributional signature [mean_pos, std_pos, init_rate, fin_rate, affix_entropy]
    F = np.zeros((len(vocab), 5), dtype=np.float64)
    for i, st in enumerate(vocab):
        c = st_cnt[st]
        ps = st_pos[st]
        ac = np.array(list(st_aff[st].values()), dtype=np.float64)
        ap = ac / ac.sum()
        a_ent = float(-np.sum(ap * np.log2(np.maximum(ap, 1e-12))))
        F[i] = [float(np.mean(ps)), float(np.std(ps)), st_init[st] / c, st_fin[st] / c, a_ent]

    Fz = (F - F.mean(axis=0, keepdims=True)) / np.maximum(F.std(axis=0, keepdims=True), 1e-8)
    init_idx = np.linspace(0, len(vocab) - 1, 9, dtype=int)
    centers = Fz[init_idx].copy()
    for _ in range(20):
        d = np.linalg.norm(Fz[:, None, :] - centers[None, :, :], axis=2)
        lbl = np.argmin(d, axis=1)
        for k in range(9):
            pts = Fz[lbl == k]
            if len(pts) > 0:
                centers[k] = pts.mean(axis=0)
    lbl = np.argmin(np.linalg.norm(Fz[:, None, :] - centers[None, :, :], axis=2), axis=1)
    k9_map = {st: int(lbl[i]) for i, st in enumerate(vocab)}

    # Top-250 medium-frequency content stems (15 <= count <= 250 in training)
    content_250 = [st for st, c in st_cnt.most_common() if 15 <= c <= 250][:250]
    return role_map, k9_map, content_250


def _compute_folio_targets(
    flines: list[tuple[bool, list[str]]],
    peel_fn,
    role_map: dict[str, int],
    k9_map: dict[str, int],
    c250_idx: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r5 = np.ones(5, dtype=np.float64) * 1e-6
    b10 = np.ones(10, dtype=np.float64) * 1e-6
    k9 = np.ones(9, dtype=np.float64) * 1e-6
    c250 = np.zeros(max(len(c250_idx), 1), dtype=np.float64)

    for is_ps, ws in flines:
        L = len(ws)
        if L < 3:
            continue
        for j, w in enumerate(ws):
            st = peel_fn(w, bool(is_ps and j == 0), j == L - 1)
            r = role_map.get(st, -1)
            if r >= 0:
                r5[r] += 1.0
                if j == 0:
                    b10[r] += 1.0
                if j == L - 1:
                    b10[5 + r] += 1.0
            k = k9_map.get(st, -1)
            if k >= 0:
                k9[k] += 1.0
            if st in c250_idx:
                c250[c250_idx[st]] += 1.0

    return r5 / r5.sum(), b10 / b10.sum(), k9 / k9.sum(), c250 / max(c250.sum(), 1.0)


def run_exp87() -> dict:
    print("=" * 72)
    print("EXP 87: BLIND FOLIO STRUCTURAL & FUNCTIONAL CONTENT PREDICTION (LOQO)")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    dino_db = json.loads((ROOT / "data/ms408_line_margins_and_dinov2.json").read_text(encoding="utf-8"))

    fol_lines = defaultdict(list)
    fol_tok_cnt = Counter()
    for l in lines:
        if l.locus_class == "P" and len(l.tokens) >= 3:
            ws = [t.word for t in l.tokens]
            fol_lines[l.folio].append((bool(l.is_para_start_line), ws))
            fol_tok_cnt[l.folio] += len(ws)

    valid_folios = sorted([f for f, c in fol_tok_cnt.items() if c >= 20 and fmeta.get(f, {}).get("Q", "?") != "?"])
    quires = sorted({fmeta[f]["Q"] for f in valid_folios})

    # Extract color-free visual vector where available (all 137 illustrated folios in vis_db)
    vis_vecs = {}
    for f in valid_folios:
        if f in vis_db["folios"]:
            vd = vis_db["folios"][f]
            dd = dino_db.get("dinov2_folios", {}).get(f, {})
            r_g = dd.get("root_texterased_gray_dinov2_64d", [0.0] * 12)[:12]
            f_g = dd.get("foliage_texterased_gray_dinov2_64d", [0.0] * 12)[:12]
            vis_vecs[f] = np.concatenate([
                np.array(vd["ink_shape_24d"], dtype=np.float64),
                np.array(r_g, dtype=np.float64),
                np.array(f_g, dtype=np.float64),
            ])

    # Metrics accumulator across held-out folios & quires
    rec = defaultdict(list)
    quire_deltas_r5 = []

    for q_hold in quires:
        tr_fols = [f for f in valid_folios if fmeta[f]["Q"] != q_hold]
        te_fols = [f for f in valid_folios if fmeta[f]["Q"] == q_hold]
        if not te_fols:
            continue

        tr_recs = [(f, is_ps, set(), ws) for f in tr_fols for is_ps, ws in fol_lines[f]]
        _, peel_tr, _ = learn_unsupervised_commutation_peeler(tr_recs)
        tr_p = [(f, is_ps, ws) for f in tr_fols for is_ps, ws in fol_lines[f]]
        role_map, k9_map, c250 = _fit_training_roles_and_k9(tr_p, peel_tr)
        c250_idx = {st: i for i, st in enumerate(c250)}

        # Compute training folio target vectors
        tr_Y = {f: _compute_folio_targets(fol_lines[f], peel_tr, role_map, k9_map, c250_idx) for f in tr_fols}
        te_Y = {f: _compute_folio_targets(fol_lines[f], peel_tr, role_map, k9_map, c250_idx) for f in te_fols}

        # Precompute hierarchical priors on training quires
        def _mean_tuple(flist: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            return tuple(np.mean([tr_Y[x][t] for x in flist], axis=0) for t in range(4))

        m0 = _mean_tuple(tr_fols)
        by_sec = defaultdict(list)
        by_sl = defaultdict(list)
        by_slh = defaultdict(list)
        for f in tr_fols:
            m = fmeta[f]
            by_sec[m.get("I", "?")].append(f)
            by_sl[(m.get("I", "?"), m.get("L", "?"))].append(f)
            by_slh[(m.get("I", "?"), m.get("L", "?"), m.get("H", "?"))].append(f)

        # Fit Ridge visual residual model strictly on illustrated training folios
        tr_vis_fols = [f for f in tr_fols if f in vis_vecs]
        X_vtr = np.array([vis_vecs[f] for f in tr_vis_fols], dtype=np.float64)
        v_mu = X_vtr.mean(axis=0, keepdims=True)
        v_sd = np.maximum(X_vtr.std(axis=0, keepdims=True), 1e-8)
        Z_vtr = (X_vtr - v_mu) / v_sd
        D_v = Z_vtr.shape[1]
        A_ridge = np.linalg.inv(Z_vtr.T @ Z_vtr + 80.0 * np.eye(D_v)) @ Z_vtr.T

        def _pred_m2(fol: str):
            m = fmeta[fol]
            k3 = (m.get("I", "?"), m.get("L", "?"), m.get("H", "?"))
            k2 = (m.get("I", "?"), m.get("L", "?"))
            k1 = m.get("I", "?")
            if len(by_slh[k3]) >= 3:
                return _mean_tuple(by_slh[k3])
            if len(by_sl[k2]) >= 3:
                return _mean_tuple(by_sl[k2])
            if len(by_sec[k1]) >= 3:
                return _mean_tuple(by_sec[k1])
            return m0

        tr_m2 = {f: _pred_m2(f) for f in tr_vis_fols}
        W_vis = [A_ridge @ np.array([tr_Y[f][t] - tr_m2[f][t] for f in tr_vis_fols]) for t in range(4)]

        q_d_r5 = []
        for f in te_fols:
            y_r5, y_b10, y_k9, y_c250 = te_Y[f]
            sec = fmeta[f].get("I", "?")
            p_m1 = _mean_tuple(by_sec[sec]) if len(by_sec[sec]) >= 3 else m0
            p_m2 = _pred_m2(f)

            rec["m0_r5_jsd"].append(_jsd_bits(y_r5, m0[0]))
            rec["m1_r5_jsd"].append(_jsd_bits(y_r5, p_m1[0]))
            rec["m2_r5_jsd"].append(_jsd_bits(y_r5, p_m2[0]))

            rec["m0_b10_jsd"].append(_jsd_bits(y_b10, m0[1]))
            rec["m1_b10_jsd"].append(_jsd_bits(y_b10, p_m1[1]))
            rec["m2_b10_jsd"].append(_jsd_bits(y_b10, p_m2[1]))

            rec["m0_k9_jsd"].append(_jsd_bits(y_k9, m0[2]))
            rec["m1_k9_jsd"].append(_jsd_bits(y_k9, p_m1[2]))
            rec["m2_k9_jsd"].append(_jsd_bits(y_k9, p_m2[2]))

            rec["m0_c250_cos"].append(_cos(y_c250, m0[3]))
            rec["m1_c250_cos"].append(_cos(y_c250, p_m1[3]))
            rec["m2_c250_cos"].append(_cos(y_c250, p_m2[3]))

            q_d_r5.append(_jsd_bits(y_r5, m0[0]) - _jsd_bits(y_r5, p_m2[0]))

            if f in vis_vecs:
                zf = (vis_vecs[f] - v_mu[0]) / v_sd[0]
                p_m3_r5 = np.clip(p_m2[0] + zf @ W_vis[0], 1e-6, None)
                p_m3_c250 = np.clip(p_m2[3] + zf @ W_vis[3], 0.0, None)
                rec["vis_m2_r5_jsd"].append(_jsd_bits(y_r5, p_m2[0]))
                rec["vis_m3_r5_jsd"].append(_jsd_bits(y_r5, p_m3_r5))
                rec["vis_m2_c250_cos"].append(_cos(y_c250, p_m2[3]))
                rec["vis_m3_c250_cos"].append(_cos(y_c250, p_m3_c250))

        quire_deltas_r5.append(float(np.mean(q_d_r5)))

    _, p_r5_m1 = wilcoxon(np.array(rec["m0_r5_jsd"]) - np.array(rec["m1_r5_jsd"]), alternative="greater")
    _, p_r5_m2 = wilcoxon(np.array(rec["m0_r5_jsd"]) - np.array(rec["m2_r5_jsd"]), alternative="greater")
    _, p_b10_m2 = wilcoxon(np.array(rec["m0_b10_jsd"]) - np.array(rec["m2_b10_jsd"]), alternative="greater")
    _, p_k9_m2 = wilcoxon(np.array(rec["m0_k9_jsd"]) - np.array(rec["m2_k9_jsd"]), alternative="greater")
    _, p_c250_m2 = wilcoxon(np.array(rec["m2_c250_cos"]) - np.array(rec["m0_c250_cos"]), alternative="greater")
    _, p_quire_r5 = wilcoxon(quire_deltas_r5, alternative="greater")
    _, p_vis_c250 = wilcoxon(np.array(rec["vis_m3_c250_cos"]) - np.array(rec["vis_m2_c250_cos"]), alternative="greater")

    pct_red_r5 = 100.0 * (1.0 - float(np.mean(rec["m2_r5_jsd"])) / float(np.mean(rec["m0_r5_jsd"])))
    pct_red_b10 = 100.0 * (1.0 - float(np.mean(rec["m2_b10_jsd"])) / float(np.mean(rec["m0_b10_jsd"])))
    pct_red_k9 = 100.0 * (1.0 - float(np.mean(rec["m2_k9_jsd"])) / float(np.mean(rec["m0_k9_jsd"])))

    print(f"\n[87A] Blind LOQO Folio Prediction across {len(rec['m0_r5_jsd'])} Folios in {len(quires)} Quires:")
    print(f"  T1 (5-Role Mix JSD bits)     : Global={np.mean(rec['m0_r5_jsd']):.4f} -> Section={np.mean(rec['m1_r5_jsd']):.4f} -> Sec+Dial+Scr={np.mean(rec['m2_r5_jsd']):.4f} (-{pct_red_r5:.1f}%, p={p_r5_m2:.2e}; Quire-level p={p_quire_r5:.4f})")
    print(f"  T2 (Boundary Opener/Closer)  : Global={np.mean(rec['m0_b10_jsd']):.4f} -> Section={np.mean(rec['m1_b10_jsd']):.4f} -> Sec+Dial+Scr={np.mean(rec['m2_b10_jsd']):.4f} (-{pct_red_b10:.1f}%, p={p_b10_m2:.2e})")
    print(f"  T3 (K=9 Cluster Mix JSD bits): Global={np.mean(rec['m0_k9_jsd']):.4f} -> Section={np.mean(rec['m1_k9_jsd']):.4f} -> Sec+Dial+Scr={np.mean(rec['m2_k9_jsd']):.4f} (-{pct_red_k9:.1f}%, p={p_k9_m2:.2e})")
    print(f"  T4 (Top-250 Content Stem Cos): Global={np.mean(rec['m0_c250_cos']):.4f} -> Sec+Dial+Scr={np.mean(rec['m2_c250_cos']):.4f} (p={p_c250_m2:.2e}) | +Visual Scan Ridge={np.mean(rec['vis_m3_c250_cos']):.4f} vs {np.mean(rec['vis_m2_c250_cos']):.4f} (p={p_vis_c250:.4f})")

    out = {
        "n_folios_evaluated": len(rec["m0_r5_jsd"]),
        "n_quires_evaluated": len(quires),
        "n_illustrated_folios_with_scans": len(rec["vis_m2_r5_jsd"]),
        "T1_functional_5role_mix": {
            "m0_global_jsd_bits": round(float(np.mean(rec["m0_r5_jsd"])), 5),
            "m1_illustration_section_jsd_bits": round(float(np.mean(rec["m1_r5_jsd"])), 5),
            "m2_section_dialect_scribe_jsd_bits": round(float(np.mean(rec["m2_r5_jsd"])), 5),
            "jsd_error_reduction_pct": round(pct_red_r5, 2),
            "wilcoxon_p_m1_vs_m0": float(p_r5_m1),
            "wilcoxon_p_m2_vs_m0": float(p_r5_m2),
            "quire_level_wilcoxon_p_m2_vs_m0": float(p_quire_r5),
            "n_quires_improved": int(sum(1 for d in quire_deltas_r5 if d > 0)),
        },
        "T2_boundary_opener_closer_10d": {
            "m0_global_jsd_bits": round(float(np.mean(rec["m0_b10_jsd"])), 5),
            "m1_illustration_section_jsd_bits": round(float(np.mean(rec["m1_b10_jsd"])), 5),
            "m2_section_dialect_scribe_jsd_bits": round(float(np.mean(rec["m2_b10_jsd"])), 5),
            "jsd_error_reduction_pct": round(pct_red_b10, 2),
            "wilcoxon_p_m2_vs_m0": float(p_b10_m2),
        },
        "T3_k9_cluster_mixture": {
            "m0_global_jsd_bits": round(float(np.mean(rec["m0_k9_jsd"])), 5),
            "m1_illustration_section_jsd_bits": round(float(np.mean(rec["m1_k9_jsd"])), 5),
            "m2_section_dialect_scribe_jsd_bits": round(float(np.mean(rec["m2_k9_jsd"])), 5),
            "jsd_error_reduction_pct": round(pct_red_k9, 2),
            "wilcoxon_p_m2_vs_m0": float(p_k9_m2),
        },
        "T4_rare_medium_content_stems_250d": {
            "m0_global_cosine": round(float(np.mean(rec["m0_c250_cos"])), 4),
            "m1_illustration_section_cosine": round(float(np.mean(rec["m1_c250_cos"])), 4),
            "m2_section_dialect_scribe_cosine": round(float(np.mean(rec["m2_c250_cos"])), 4),
            "wilcoxon_p_m2_vs_m0": float(p_c250_m2),
            "illustrated_m2_cosine": round(float(np.mean(rec["vis_m2_c250_cos"])), 4),
            "illustrated_m3_plus_visual_scan_cosine": round(float(np.mean(rec["vis_m3_c250_cos"])), 4),
            "wilcoxon_p_visual_scan_gain": float(p_vis_c250),
        },
    }
    out_path = ROOT / "results/exp87_blind_folio_content_prediction.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp87()
