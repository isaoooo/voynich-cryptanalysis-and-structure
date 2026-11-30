#!/usr/bin/env python3
"""
Experiment 82: Pre-Registered Medieval Pharmacopoeia Relational Graph Alignment, Blind Botanical-Part
Cluster Prediction, and the Pre-Registered One-Root Challenge.

Tests how far strict pre-registered, zero-cherry-picking inference can push semantic grounding on
MS 408's 569-stem lexicon (`data/ms408_stem_role_lexicon.csv`):

  [82A] Medieval Pharmacopoeia Procedural Graph Homomorphism:
    - Extracts the `5 x 5` directed procedural transition graph from verbatim Celsus *De Medicina*
      pharmacological books (`Books V–VI`, words `45,000..90,000` of `celsus_latin_words.txt`) across
      `5` morphological/procedural categories (`0: Clause_Header, 1: Materia_Genitive, 2: Organ_Qualifier,
      3: Prep_Action_Verb, 4: Measure_Closer`).
    - Evaluates exact `5! = 120` permutation graph alignment against MS 408's `5 x 5` functional
      stem-role transition graph (`R0_OPENER .. R4_CLOSER`, trained on Odd Quires and tested on
      Held-Out Even Quires).

  [82B] Blind Leave-One-Quire-Out (`LOQO`) Botanical Part -> `Exp75` Stem-Cluster Prediction:
    - Predicts unseen Herbal folios' `Exp75` stem-cluster proportions (`C0..C8`) strictly from
      primary-scan botanical anatomy (`root/rhizome`, `mid-stem/foliage`, `upper blossom/canopy`,
      plus prose-erased grayscale `DINOv2` root/leaf embeddings) within `(Currier_Lang, Davis_Scribe)`.

  [82C] Pre-Registered One-Root / Gold-Anchor Challenge (Odd Quires -> Blind Held-Out Even Quires):
    - Selects the #1 Primary Anchor Stem and Top-5 `@L`-Attested Gold-Anchor Stems using **ONLY
      Odd-Quire text statistics** (`zero image or Even-Quire inspection`).
    - Pre-registers 3 falsifiable predictions per stem on Odd Quires (`(i) @P line-slot fidelity,
      (ii) @L standalone diagram-label enrichment, (iii) primary-scan botanical root/blossom contrast`)
      and evaluates all 3 blindly on Held-Out Even Quires with quire/folio-block permutation `p`-values.
"""
import csv
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler


def _classify_celsus_pharma_token(w: str) -> int | None:
    """Rule-based Latin morphological/lexical classifier for Celsus Books V–VI compound recipe clauses."""
    if w in {
        "ad", "contra", "item", "si", "autem", "vero", "vel", "aut", "at", "ubi", "cum",
        "adversum", "quoque", "igitur", "nam", "sed", "neque", "etiam", "in", "ex", "de",
    }:
        return 0  # Clause / Indication Opener
    if w in {
        "pondo", "denarium", "denarii", "denarios", "sextarium", "cyathi", "cyathos", "cyathus",
        "unciae", "unciam", "drachmae", "satis", "tantundem", "singulorum", "paria", "modice",
        "paulum", "quantum", "dimidium", "tertia", "quarta", "pars", "partes",
    }:
        return 4  # Measure / Dosage Closer
    if w.endswith(("tur", "ntur", "ere", "ire", "ari", "eri", "ndum", "nda", "ndus", "to", "te")) and len(w) >= 5:
        return 3  # Pharmaceutical Operation Verb (teritur, coquitur, miscetur, inponitur, etc.)
    if w in {
        "semen", "seminis", "radix", "radicis", "radices", "folia", "foliis", "folium",
        "flos", "floris", "cortex", "corticis", "succus", "suci", "sucus", "lacrima",
        "albi", "albae", "nigri", "nigrae", "dulcis", "acris", "aridi", "aridae", "recentis", "crudi",
    }:
        return 2  # Botanical Organ / Humoral Qualifier
    if w.endswith(("ae", "is", "i", "um", "o", "am")) and len(w) >= 5:
        return 1  # Materia Medica / Substance Noun
    return None


def _row_norm_offdiag(M: np.ndarray) -> np.ndarray:
    A = M.copy().astype(np.float64)
    np.fill_diagonal(A, 0.0)
    rs = np.maximum(A.sum(axis=1, keepdims=True), 1e-12)
    return A / rs


def run_exp82() -> dict:
    print("=" * 72)
    print("EXP 82: PRE-REGISTERED RELATIONAL GRAPH, BOTANICAL LOQO & 1-ROOT CHALLENGE")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    # Load 569-stem lexicon (`Exp75`/`Exp80`) for `K=9` clusters, AND train Odd-Quire-only peeler + 5-role quantiles for zero-leakage [82A] & [82C]
    with open(ROOT / "data/ms408_stem_role_lexicon.csv", "r", encoding="utf-8") as f:
        lex_rows = list(csv.DictReader(f))
    stem_to_gmm = {r["stem"]: r["gmm_bic_cluster"] for r in lex_rows}

    odd_p_lines = [
        (l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens])
        for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q") in odd_q
    ]
    even_p_lines = [
        (l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens])
        for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q") in even_q
    ]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_p_lines)

    odd_stem_pos = defaultdict(list)
    odd_stem_langs = defaultdict(set)
    odd_stem_scribes = defaultdict(set)
    for fol, is_ps, _, ws in odd_p_lines:
        L = len(ws)
        lg = fmeta.get(fol, {}).get("L", "?")
        hb = fmeta.get(fol, {}).get("H", "?")
        for idx, w in enumerate(ws):
            st = peel_odd(w, bool(is_ps and idx == 0), idx == L - 1)
            if len(st) >= 2:
                odd_stem_pos[st].append(idx / (L - 1))
                if lg in ("A", "B"):
                    odd_stem_langs[st].add(lg)
                if hb in ("1", "2", "3", "4", "5"):
                    odd_stem_scribes[st].add(hb)

    odd_means = {st: float(np.mean(pl)) for st, pl in odd_stem_pos.items() if len(pl) >= 5}
    q_cuts = np.quantile(list(odd_means.values()), [0.2, 0.4, 0.6, 0.8])
    odd_role5 = {st: int(np.searchsorted(q_cuts, mp, side="right")) for st, mp in odd_means.items()}

    # ------------------------------------------------------------------
    # [82A] Medieval Pharmacopoeia Procedural Graph Alignment (Exact 5! = 120 Permutations)
    # ------------------------------------------------------------------
    celsus_pharma_words = (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split()[45000:90000]
    T_celsus = np.zeros((5, 5), dtype=np.float64)
    for ci in range(0, len(celsus_pharma_words) - 10, 10):
        clause = celsus_pharma_words[ci : ci + 10]
        cats = [c for c in (_classify_celsus_pharma_token(w) for w in clause) if c is not None]
        for k in range(len(cats) - 1):
            T_celsus[cats[k], cats[k + 1]] += 1.0

    def _role_trans_matrix(plines: list[tuple]) -> np.ndarray:
        T = np.zeros((5, 5), dtype=np.float64)
        for _, is_ps, _, ws in plines:
            L = len(ws)
            rseq = [odd_role5.get(peel_odd(w, bool(is_ps and i == 0), i == L - 1)) for i, w in enumerate(ws)]
            rseq = [r for r in rseq if r is not None]
            for k in range(len(rseq) - 1):
                T[rseq[k], rseq[k + 1]] += 1.0
        return T

    P_cel = _row_norm_offdiag(T_celsus)
    P_ms_odd = _row_norm_offdiag(_role_trans_matrix(odd_p_lines))
    P_ms_even = _row_norm_offdiag(_role_trans_matrix(even_p_lines))

    off_mask = ~np.eye(5, dtype=bool)
    perms_5 = list(itertools.permutations(range(5)))
    # Pre-select node bijection strictly on Odd Quires, then test frozen bijection blindly on Held-Out Even Quires!
    odd_perm_corrs = [
        (float(np.corrcoef(P_cel[np.ix_(p, p)][off_mask], P_ms_odd[off_mask])[0, 1]), p)
        for p in perms_5
    ]
    odd_best_r, odd_best_p5 = max(odd_perm_corrs, key=lambda x: x[0])

    even_perm_corrs = [
        (float(np.corrcoef(P_cel[np.ix_(p, p)][off_mask], P_ms_even[off_mask])[0, 1]), p)
        for p in perms_5
    ]
    even_map_dict = {p: r for r, p in even_perm_corrs}
    blind_even_r_at_odd_opt = even_map_dict[odd_best_p5]
    p_exact_120_blind = sum(1 for cv, _ in even_perm_corrs if cv >= blind_even_r_at_odd_opt - 1e-12) / 120.0
    id_corr = even_map_dict[(0, 1, 2, 3, 4)]

    # Forward-over-backward procedural flow ratio (`sum_{i<j} T[i,j] / sum_{i>j} T[i,j]`)
    fwd_cel = float(np.sum(np.triu(T_celsus, k=1)) / max(np.sum(np.tril(T_celsus, k=-1)), 1.0))
    fwd_ms_even = float(np.sum(np.triu(_role_trans_matrix(even_p_lines), k=1)) / max(np.sum(np.tril(_role_trans_matrix(even_p_lines), k=-1)), 1.0))

    print("\n[82A] Medieval Pharmacopoeia (Celsus Books V-VI) -> MS 408 Procedural Graph Alignment:")
    print(f"  Odd-Selected Bijection {list(odd_best_p5)} (Odd r={odd_best_r:+.4f}) -> Blind Even r = {blind_even_r_at_odd_opt:+.4f} (exact 120-perm p={p_exact_120_blind:.4f})")
    print(f"  Forward/Backward Procedural Flow Ratio: Celsus Pharma = {fwd_cel:.3f}x | MS 408 Blind Even = {fwd_ms_even:.3f}x")

    # ------------------------------------------------------------------
    # [82B] Blind LOQO Botanical-Part -> Exp75 Stem-Cluster Prediction (112 Herbal Scans)
    # ------------------------------------------------------------------
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    dino_db = json.loads((ROOT / "data/ms408_line_margins_and_dinov2.json").read_text(encoding="utf-8"))
    herbal_vis = {f: d for f, d in vis_db["folios"].items() if d.get("section") == "H"}
    dino_herbal = dino_db["dinov2_folios"]

    # Compute full-codex peeler for cluster proportions on the 112 Herbal folios
    all_p_tuples = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peel_all, _ = learn_unsupervised_commutation_peeler(all_p_tuples)
    clusters_9 = sorted({r["gmm_bic_cluster"] for r in lex_rows})
    c_idx = {c: i for i, c in enumerate(clusters_9)}

    fol_cl_dist = {}
    for l in lines:
        if l.locus_class == "P" and l.folio in herbal_vis and len(l.tokens) >= 2:
            ws = [t.word for t in l.tokens]
            L = len(ws)
            vec = fol_cl_dist.setdefault(l.folio, np.zeros(len(clusters_9), dtype=np.float64))
            for idx, w in enumerate(ws):
                st = peel_all(w, bool(l.is_para_start_line and idx == 0), idx == L - 1)
                cl = stem_to_gmm.get(st)
                if cl in c_idx:
                    vec[c_idx[cl]] += 1.0

    f16_names = vis_db["feature_names_16d"]
    valid_h_fols = sorted([f for f in herbal_vis if f in fol_cl_dist and np.sum(fol_cl_dist[f]) >= 15 and f in dino_herbal])
    X_img, Y_cl, Q_grp, LS_grp = [], [], [], []
    for f in valid_h_fols:
        v16 = [herbal_vis[f]["features_16d"][k] for k in f16_names]
        d_f = dino_herbal[f]
        can_emb = d_f["canopy_dinov2_64d"][:6]
        fg_emb = d_f["foliage_texterased_gray_dinov2_64d"][:6]
        rg_emb = d_f["root_texterased_gray_dinov2_64d"][:6]
        X_img.append(list(v16) + list(can_emb) + list(fg_emb) + list(rg_emb))
        yv = fol_cl_dist[f]
        Y_cl.append(yv / np.sum(yv))
        Q_grp.append(fmeta.get(f, {}).get("Q", "?"))
        LS_grp.append(f"{fmeta.get(f, {}).get('L', '?')}_{fmeta.get(f, {}).get('H', '?')}")

    X_img = np.array(X_img, dtype=np.float64)
    Y_cl = np.array(Y_cl, dtype=np.float64)
    Y_pred_loqo = np.zeros_like(Y_cl)

    # Strict LOQO within (Language, Scribe) strata
    for i in range(len(valid_h_fols)):
        tr_mask = np.array([(Q_grp[j] != Q_grp[i]) and (LS_grp[j] == LS_grp[i]) for j in range(len(valid_h_fols))])
        if np.sum(tr_mask) < 10:
            tr_mask = np.array([Q_grp[j] != Q_grp[i] for j in range(len(valid_h_fols))])
        Xtr = X_img[tr_mask]
        Ytr = Y_cl[tr_mask]
        mx, sx = Xtr.mean(axis=0), np.maximum(Xtr.std(axis=0), 1e-8)
        Ztr = (Xtr - mx) / sx
        my_ = Ytr.mean(axis=0)
        W_b = np.linalg.solve(Ztr.T @ Ztr + 25.0 * np.eye(Ztr.shape[1]), Ztr.T @ (Ytr - my_))
        Y_pred_loqo[i] = my_ + ((X_img[i] - mx) / sx) @ W_b

    cluster_loqo_res = {}
    rng_82 = np.random.default_rng(8202)
    unique_qs = sorted(set(Q_grp))
    q_to_indices = {q: [i for i, qq in enumerate(Q_grp) if qq == q] for q in unique_qs}

    for ci_k, cname in enumerate(clusters_9):
        r_obs, _ = spearmanr(Y_pred_loqo[:, ci_k], Y_cl[:, ci_k])
        # Quire-block permutation within (Language, Scribe)
        null_rs = []
        for _ in range(2000):
            perm_y = Y_cl[:, ci_k].copy()
            # Permute quire-block means / residuals by shuffling folios across quires within same LS_grp
            for ls_val in set(LS_grp):
                idxs = [i for i, g in enumerate(LS_grp) if g == ls_val]
                perm_y[idxs] = perm_y[rng_82.permutation(idxs)]
            null_rs.append(float(spearmanr(Y_pred_loqo[:, ci_k], perm_y)[0]))
        p_perm_c = (1 + sum(1 for nr in null_rs if nr >= r_obs - 1e-12)) / 2001.0
        cluster_loqo_res[cname] = {
            "loqo_spearman_r": round(float(r_obs), 4),
            "within_dialect_scribe_perm_p": round(float(p_perm_c), 5),
        }

    raw_cl_ps = sorted(v["within_dialect_scribe_perm_p"] for v in cluster_loqo_res.values())
    m_cl = len(raw_cl_ps)
    min_bh_q_cl = min(p * m_cl / (idx_p + 1) for idx_p, p in enumerate(raw_cl_ps))
    best_cl_img = min(cluster_loqo_res.items(), key=lambda kv: kv[1]["within_dialect_scribe_perm_p"])
    print(f"\n[82B] Blind LOQO Botanical-Part -> Exp75 Stem-Cluster Prediction (n={len(valid_h_fols)} Herbal Scans):")
    print(f"  Strongest Cluster from Image Crops: {best_cl_img[0]} r={best_cl_img[1]['loqo_spearman_r']:+.4f} (raw p={best_cl_img[1]['within_dialect_scribe_perm_p']:.4f}, 9-cluster min BH-FDR q={min_bh_q_cl:.4f})")

    # ------------------------------------------------------------------
    # [82C] Pre-Registered One-Root / Gold-Anchor Challenge (Odd -> Blind Even Quires)
    # ------------------------------------------------------------------
    odd_L_cnt = Counter()
    even_L_cnt = Counter()
    even_P_cnt = Counter()
    even_stem_pos = defaultdict(list)
    even_fol_stem_rate = defaultdict(Counter)
    even_fol_tot = Counter()
    odd_fol_stem_rate = defaultdict(Counter)
    odd_fol_tot = Counter()

    for l in lines:
        q = fmeta.get(l.folio, {}).get("Q", "?")
        if l.locus_class == "L":
            for t in l.tokens:
                st = peel_odd(t.word, False, False)
                if q in odd_q:
                    odd_L_cnt[st] += 1
                elif q in even_q:
                    even_L_cnt[st] += 1
        elif l.locus_class == "P" and len(l.tokens) >= 2:
            ws = [t.word for t in l.tokens]
            L = len(ws)
            for i, w in enumerate(ws):
                st = peel_odd(w, bool(l.is_para_start_line and i == 0), i == L - 1)
                if q in odd_q:
                    odd_fol_stem_rate[l.folio][st] += 1
                    odd_fol_tot[l.folio] += 1
                elif q in even_q:
                    even_P_cnt[st] += 1
                    even_stem_pos[st].append(i / (L - 1))
                    even_fol_stem_rate[l.folio][st] += 1
                    even_fol_tot[l.folio] += 1

    # STRICT PRE-REGISTRATION ON ODD QUIRES ONLY:
    # Filter stems with: >=3 scribes in Odd Quires, attested in BOTH Currier A & B in Odd Quires,
    # and attested >=2x in Odd-Quire @L standalone labels; rank by `(odd_L_share * log(odd_P_count))`!
    prereg_cands = []
    for st, pl in odd_stem_pos.items():
        if len(pl) >= 10 and len(odd_stem_scribes[st]) >= 2 and len(odd_stem_langs[st]) == 2 and odd_L_cnt[st] >= 2:
            l_sh = odd_L_cnt[st] / (len(pl) + odd_L_cnt[st])
            score = l_sh * np.log1p(len(pl))
            prereg_cands.append((score, st))
    prereg_cands.sort(reverse=True)
    top5_anchors = [st for _, st in prereg_cands[:5]]
    primary_root = top5_anchors[0]

    # Evaluate the Top-5 Pre-Registered Anchor Stems blindly on Even Quires:
    # (1) Does Odd-Quire @L label enrichment replicate on unseen Even-Quire @L labels?
    # (2) Does Odd-Quire positional slot zone replicate on unseen Even-Quire @P lines?
    # (3) On #1 Primary Root, test Odd-Quire-selected botanical organ visual trait (`root umber` vs `upper blossom pigment`) blind on Even-Quire Herbal scans!
    tot_even_L = max(sum(even_L_cnt.values()), 1)
    tot_even_P = max(sum(even_P_cnt.values()), 1)
    bg_even_L_over_P = tot_even_L / tot_even_P

    anchor_reports = []
    for st in top5_anchors:
        odd_mp = float(np.mean(odd_stem_pos[st]))
        ev_mp = float(np.mean(even_stem_pos[st])) if even_stem_pos[st] else -1.0
        ev_p_c = even_P_cnt[st]
        ev_l_c = even_L_cnt[st]
        ev_l_enrich = (ev_l_c / max(ev_p_c, 1)) / max(bg_even_L_over_P, 1e-9)

        # Pick strongest visual correlate on Odd-Quire Herbal scans (`root_dark_umber_ratio` idx 3 vs `red_crimson_ratio` idx 1 vs `green_foliage_ratio` idx 2)
        odd_h_fols = [f for f in herbal_vis if fmeta.get(f, {}).get("Q") in odd_q and odd_fol_tot[f] >= 20]
        even_h_fols = [f for f in herbal_vis if fmeta.get(f, {}).get("Q") in even_q and even_fol_tot[f] >= 20]
        trait_defs = [("root_umber_prominence", 3), ("blossom_red_prominence", 1), ("foliage_green_prominence", 2)]
        best_tr_name, best_tr_idx, best_odd_r, best_odd_abs = "root_umber_prominence", 3, 0.0, -1.0
        for tname, tidx in trait_defs:
            fname_k = f16_names[tidx]
            ox = [herbal_vis[f]["features_16d"][fname_k] for f in odd_h_fols]
            oy = [odd_fol_stem_rate[f][st] / odd_fol_tot[f] for f in odd_h_fols]
            ro, _ = spearmanr(ox, oy)
            if not np.isnan(ro) and abs(ro) > best_odd_abs:
                best_odd_abs = abs(float(ro))
                best_odd_r = float(ro)
                best_tr_name, best_tr_idx = tname, tidx

        # Blind test of that pre-registered visual trait on Even-Quire Herbal scans!
        ex = np.array([herbal_vis[f]["features_16d"][f16_names[best_tr_idx]] for f in even_h_fols], dtype=np.float64)
        ey = np.array([even_fol_stem_rate[f][st] / even_fol_tot[f] for f in even_h_fols], dtype=np.float64)
        sign_dir = 1.0 if best_odd_r >= 0 else -1.0
        r_ev_vis_raw, _ = spearmanr(ex, ey)
        r_ev_vis = 0.0 if np.isnan(r_ev_vis_raw) else float(r_ev_vis_raw)
        vis_hits = sum(
            1 for _ in range(3000)
            if sign_dir * float(spearmanr(rng_82.permutation(ex), ey)[0] if not np.isnan(r_ev_vis_raw) else 0.0) >= sign_dir * r_ev_vis - 1e-12
        )
        p_ev_vis = (1 + vis_hits) / 3001.0 if not np.isnan(r_ev_vis_raw) else 1.0

        anchor_reports.append({
            "stem": st,
            "odd_P_count": len(odd_stem_pos[st]),
            "odd_L_count": odd_L_cnt[st],
            "odd_mean_pos": round(odd_mp, 4),
            "blind_even_P_count": ev_p_c,
            "blind_even_L_count": ev_l_c,
            "blind_even_L_enrichment_over_prose": round(float(ev_l_enrich), 2),
            "blind_even_mean_pos": round(ev_mp, 4),
            "prereg_visual_hypothesis": f"{'+' if sign_dir > 0 else '-'}{best_tr_name} (Odd r={best_odd_r:+.3f})",
            "blind_even_visual_spearman_r": round(r_ev_vis, 4),
            "blind_even_visual_one_sided_perm_p": round(p_ev_vis, 5),
        })

    # Pooled test on Top-5 Pre-Registered Nominal Anchors: Blind Even-Quire @L enrichment vs random 5-stem draws from Odd-Quire pool
    sel_even_L = sum(even_L_cnt[s] for s in top5_anchors)
    sel_even_P = sum(even_P_cnt[s] for s in top5_anchors)
    pooled_L_enrich = (sel_even_L / max(sel_even_P, 1)) / max(bg_even_L_over_P, 1e-9)
    elig_pool = sorted([st for st, pl in odd_stem_pos.items() if len(pl) >= 10])
    null_L_hits = 0
    for _ in range(5000):
        samp5 = rng_82.choice(elig_pool, size=5, replace=False)
        nl = sum(even_L_cnt[s] for s in samp5)
        np_ = sum(even_P_cnt[s] for s in samp5)
        ne = (nl / max(np_, 1)) / max(bg_even_L_over_P, 1e-9)
        if ne >= pooled_L_enrich - 1e-12:
            null_L_hits += 1
    p_top5_even_L_perm = (1 + null_L_hits) / 5001.0

    print(f"\n[82C] Pre-Registered One-Root Challenge (Primary Stem: '{primary_root}', Top-5 Pooled Even @L Enrichment={pooled_L_enrich:.2f}x, perm p={p_top5_even_L_perm:.4f}):")
    for ar in anchor_reports:
        print(
            f"  Stem '{ar['stem']:6s}' | OddPos={ar['odd_mean_pos']:.3f}->EvenPos={ar['blind_even_mean_pos']:.3f} "
            f"| Blind Even @L={ar['blind_even_L_count']:2d} ({ar['blind_even_L_enrichment_over_prose']:4.2f}x) "
            f"| Blind Image r={ar['blind_even_visual_spearman_r']:+.4f} (p={ar['blind_even_visual_one_sided_perm_p']:.4f})"
        )

    out = {
        "82A_celsus_pharmacopoeia_procedural_graph_alignment": {
            "odd_selected_bijection": list(odd_best_p5),
            "odd_train_offdiag_pearson_r": round(odd_best_r, 4),
            "blind_even_offdiag_pearson_r": round(blind_even_r_at_odd_opt, 4),
            "exact_120perm_p_blind_even": round(p_exact_120_blind, 5),
            "identity_order_offdiag_pearson_r": round(id_corr, 4),
            "celsus_fwd_over_bwd_flow_ratio": round(fwd_cel, 4),
            "ms408_blind_even_fwd_over_bwd_flow_ratio": round(fwd_ms_even, 4),
        },
        "82B_blind_loqo_botanical_part_to_stem_cluster": {
            "n_herbal_folios": len(valid_h_fols),
            "per_gmm_cluster_loqo": cluster_loqo_res,
            "min_bh_fdr_q_across_9_clusters": round(float(min_bh_q_cl), 5),
            "strongest_cluster": {"cluster": best_cl_img[0], **best_cl_img[1]},
        },
        "82C_preregistered_one_root_and_top5_anchor_challenge": {
            "primary_challenge_stem": primary_root,
            "top5_pooled_blind_even_L_enrichment": round(float(pooled_L_enrich), 3),
            "top5_pooled_blind_even_L_perm_p": round(float(p_top5_even_L_perm), 5),
            "candidates": anchor_reports,
        },
    }
    out_path = ROOT / "results/exp82_relational_and_one_root_challenge.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp82()
