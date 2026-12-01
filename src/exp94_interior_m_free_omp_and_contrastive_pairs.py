#!/usr/bin/env python3
"""
Experiment 94: Pure Interior (`1 <= pos <= L-2`, `-m/-g` Deleted) `OMP` Sparsity Ablation,
Sub-Stem Grammar vs. Semantic Domain Test, and Contrastive Minimal-Frame Stem Pairs.

Addresses two decisive linguistic & cryptanalytic questions:
  [94A] Pure Line-Interior, `-m/-g`-Free `OMP` Sparsity Ablation (`Exp86A` Stress Test):
    - Tests whether MS 408's sparse sub-stem `OOV` rule predictability (`Exp86A`) is merely an
      artifact of line-final `-m` or line-initial gallows by **deleting 100% of line-initial
      tokens (`j == 0`), 100% of line-final tokens (`j == L-1`), AND 100% of tokens/stems
      ending in `m` or `g`**, leaving strictly interior words (`1 <= j <= L-2` on lines `L >= 5`).
    - Compares `OMP` sparsity (`k = 1, 2, 3, 5, 8, 15, 40`) on:
        1. `Voynich_MS408_PureInterior_NoMG` (`Odd -> Blind Even Quires`)
        2. `Macer_Floridus_11c_Hexameter_Interior` (`Odd -> Blind Even Herb Chapters`)
        3. `Dante_Inferno_Verse_Interior` (`Odd -> Blind Even Quires`)
        4. `Synthetic_Agglutinative_SOV_Interior` (case-marked SOV natural-language control)

  [94B] Does Sub-Stem Morphology Encode Only Grammatical Slot or Also Lexical/Section Domain?
        + Contrastive Minimal-Frame Stem Pairs:
    - Hiding stem identity completely (`Odd -> Blind Even OOV stems`), tests whether sub-stem
      spelling predicts **thematic manuscript section (`Herbal` vs. `Balneo` vs. `Recipes`)**
      after controlling for continuous line position (`separating slot grammar from root meaning`).
    - Identifies high-leverage **Contrastive Stem Pairs**: stems occupying the **exact same slot
      (`|Δpos| <= 0.03`) and identical bilateral context (`cos >= 0.75`)** yet segregated across
      distinct sections/folios (`Section JSD >= 0.40`).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp73_zeroshot_oov_morphology_slot_prediction import _featurize_spelling


def _jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    p = np.maximum(p, 1e-12); p /= p.sum()
    q = np.maximum(q, 1e-12); q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m))))


def _interior_omp_curve(
    train_recs: list[tuple[str, bool, set, list[str]]],
    test_recs: list[tuple[str, bool, set, list[str]]],
    strip_mg: bool = True,
    ks=(1, 2, 3, 5, 8, 15, 40),
) -> dict:
    _, peel_tr, _ = learn_unsupervised_commutation_peeler(train_recs)
    tr_pos, te_pos = defaultdict(list), defaultdict(list)

    for _, ps, _, ws in train_recs:
        L = len(ws)
        if L < 5:
            continue
        for j in range(1, L - 1):
            w = ws[j]
            if strip_mg and w[-1] in ("m", "g"):
                continue
            st = peel_tr(w, False, False)
            if not st or (strip_mg and st[-1] in ("m", "g")):
                continue
            tr_pos[st].append((j - 1) / (L - 3))

    for _, ps, _, ws in test_recs:
        L = len(ws)
        if L < 5:
            continue
        for j in range(1, L - 1):
            w = ws[j]
            if strip_mg and w[-1] in ("m", "g"):
                continue
            st = peel_tr(w, False, False)
            if not st or (strip_mg and st[-1] in ("m", "g")):
                continue
            te_pos[st].append((j - 1) / (L - 3))

    tr_types = sorted([s for s, ps in tr_pos.items() if len(ps) >= 3])
    oov_types = sorted([s for s, ps in te_pos.items() if len(ps) >= 3 and s not in tr_pos])

    feat_cnt = Counter()
    tr_f = {}
    for s in tr_types:
        fs = _featurize_spelling(s)
        tr_f[s] = fs
        for f in fs:
            feat_cnt[f] += 1
    vocab_f = sorted([f for f, c in feat_cnt.items() if c >= 4])
    f_idx = {f: i for i, f in enumerate(vocab_f)}

    if len(tr_types) < 15 or len(oov_types) < 10 or len(vocab_f) < 5:
        return {"n_train_types": len(tr_types), "n_oov_types": len(oov_types), "full_ridge_oov_r": 0.0, "omp_curve": []}

    X_tr = np.zeros((len(tr_types), len(vocab_f)), dtype=np.float64)
    y_tr = np.array([float(np.mean(tr_pos[s])) for s in tr_types], dtype=np.float64)
    for i, s in enumerate(tr_types):
        for f in tr_f[s]:
            if f in f_idx:
                X_tr[i, f_idx[f]] = 1.0

    X_te = np.zeros((len(oov_types), len(vocab_f)), dtype=np.float64)
    y_te = np.array([float(np.mean(te_pos[s])) for s in oov_types], dtype=np.float64)
    for i, s in enumerate(oov_types):
        for f in _featurize_spelling(s):
            if f in f_idx:
                X_te[i, f_idx[f]] = 1.0

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-8)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    yc = y_tr - y_tr.mean()
    D = Z_tr.shape[1]
    w_ridge = np.linalg.solve(Z_tr.T @ Z_tr + 12.0 * np.eye(D), Z_tr.T @ yc)
    pred_full = Z_te @ w_ridge
    r_full = float(spearmanr(pred_full, y_te)[0])

    rng = np.random.default_rng(9401)
    ge = sum(1 for _ in range(5000) if float(spearmanr(pred_full, rng.permutation(y_te))[0]) >= r_full - 1e-12)
    p_full = (1 + ge) / 5001.0

    selected = []
    resid = yc.copy()
    curve = []
    top_rules = []
    for step in range(1, min(max(ks), D) + 1):
        corrs = np.round(np.abs(Z_tr.T @ resid), 12) - np.arange(D, dtype=np.float64) * 1e-15
        for si in selected:
            corrs[si] = -1.0
        bj = int(np.argmax(corrs))
        selected.append(bj)
        Z_sub = Z_tr[:, selected]
        beta, _, _, _ = np.linalg.lstsq(Z_sub, yc, rcond=None)
        resid = yc - Z_sub @ beta
        if step <= 5:
            top_rules.append(vocab_f[bj])
        if step in ks:
            pk = Z_te[:, selected] @ beta
            rk = float(spearmanr(pk, y_te)[0]) if np.std(pk) > 1e-12 else 0.0
            curve.append({
                "k_rules": int(step),
                "oov_spearman_r": round(rk, 4),
                "pct_of_full_ridge": round(100.0 * rk / max(abs(r_full), 1e-6), 1),
            })

    return {
        "n_train_types": len(tr_types),
        "n_oov_types": len(oov_types),
        "full_ridge_oov_r": round(r_full, 4),
        "full_ridge_perm_p_5000x": round(p_full, 5),
        "top5_interior_features": top_rules,
        "omp_curve": curve,
    }


def _build_synthetic_agglutinative_sov_corpus(seed: int = 9405) -> tuple[list, list]:
    """Constructive SOV case-ordered agglutinative control (Subject-nom -> Time-loc -> Source-abl -> Object-acc -> Adverb -> Verb)."""
    rng = np.random.default_rng(seed)
    sylls = ["ka", "tu", "mi", "so", "ra", "le", "nu", "ba", "ti", "po", "ve", "du", "sa", "ko", "ne", "li"]
    roots = [a + b for a in sylls for b in sylls]
    rng.shuffle(roots)
    # Disjoint train vs OOV test lexical roots, inflected with productive case/tense suffixes!
    case_sufs = [("ul", "un"), ("da", "de"), ("tan", "dan"), ("ni", "nu"), ("ik", "ak"), ("mak", "mek"), ("di", "du")]
    tr_recs, te_recs = [], []
    for split_i, (r_pool, target) in enumerate([(roots[:130], tr_recs), (roots[130:256], te_recs)]):
        for li in range(900):
            ws = []
            for slot_j, sfs in enumerate(case_sufs):
                rt = r_pool[int(rng.integers(0, len(r_pool)))]
                sf = sfs[int(rng.integers(0, 2))]
                ws.append(rt + sf)
            target.append((f"agg{li//12}r", li % 4 == 0, set(), ws))
    return tr_recs, te_recs


def run_exp94() -> dict:
    print("=" * 72)
    print("EXP 94: PURE INTERIOR (-m/-g FREE) OMP SPARSITY & CONTRASTIVE PAIRS")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    ms_odd = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 5 and fmeta.get(l.folio, {}).get("Q") in odd_q]
    ms_even = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 5 and fmeta.get(l.folio, {}).get("Q") in even_q]

    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    mac_chaps = med_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"]
    mac_odd = [(f"mc{ci}", li == 0, set(), ws) for ci, ch in enumerate(mac_chaps) if ci % 2 == 0 for li, ws in enumerate(ch["lines"]) if len(ws) >= 5]
    mac_even = [(f"mc{ci}", li == 0, set(), ws) for ci, ch in enumerate(mac_chaps) if ci % 2 == 1 for li, ws in enumerate(ch["lines"]) if len(ws) >= 5]

    dante_odd, dante_even = [], []
    vi = 0
    for rln in (ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text(encoding="utf-8").splitlines():
        ws = re.findall(r"[a-zàèéìòóù]+", rln.lower())
        if len(ws) >= 5:
            qn = ((vi // 18) // 6) + 1
            (dante_odd if qn % 2 == 1 else dante_even).append((f"inf{vi//18}r", vi % 3 == 0, set(), ws))
            vi += 1

    agg_tr, agg_te = _build_synthetic_agglutinative_sov_corpus()

    res_ms = _interior_omp_curve(ms_odd, ms_even, strip_mg=True)
    res_mac = _interior_omp_curve(mac_odd, mac_even, strip_mg=False)
    res_dan = _interior_omp_curve(dante_odd, dante_even, strip_mg=False)
    res_agg = _interior_omp_curve(agg_tr, agg_te, strip_mg=False)

    print("\n[94A] Pure Line-Interior (j=0, j=L-1, and -m/-g 100% Deleted) Zero-Shot OOV OMP Sparsity:")
    for lbl, r in [
        ("Voynich_MS408_PureInterior_NoMG", res_ms),
        ("Macer_11c_Hexameter_Interior", res_mac),
        ("Dante_Inferno_Verse_Interior", res_dan),
        ("Synthetic_Agglutinative_SOV_Interior", res_agg),
    ]:
        cd = {d["k_rules"]: d for d in r["omp_curve"]}
        k1 = cd.get(1, {"oov_spearman_r": 0.0, "pct_of_full_ridge": 0.0})
        k5 = cd.get(5, {"oov_spearman_r": 0.0, "pct_of_full_ridge": 0.0})
        print(
            f"  {lbl:38s} | Full Ridge r={r['full_ridge_oov_r']:+.4f} (n_oov={r['n_oov_types']:3d}) | "
            f"k=1: {k1['oov_spearman_r']:+.3f} ({k1['pct_of_full_ridge']:5.1f}%) | k=5: {k5['oov_spearman_r']:+.3f} ({k5['pct_of_full_ridge']:5.1f}%)"
        )

    # ------------------------------------------------------------------
    # [94B] Sub-Stem Grammar vs. Thematic Section Prediction + Contrastive Stem Pairs
    # ------------------------------------------------------------------
    p_all = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 3]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_all)

    # 1) Blind Odd -> Even OOV Stems: can sub-stem spelling predict Section (`Herbal H` vs `Recipes S` vs `Balneo B`)?
    odd_st_sec = defaultdict(Counter)
    even_st_sec = defaultdict(Counter)
    odd_st_pos = defaultdict(list)
    even_st_pos = defaultdict(list)

    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 3:
            continue
        m = fmeta.get(l.folio, {})
        q, sec = m.get("Q", "?"), m.get("I", "?")
        if sec not in ("H", "B", "S"):
            continue
        ws = [t.word for t in l.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            st = peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1)
            if q in odd_q:
                odd_st_sec[st][sec] += 1
                odd_st_pos[st].append(j / (L - 1))
            elif q in even_q:
                even_st_sec[st][sec] += 1
                even_st_pos[st].append(j / (L - 1))

    tr_s = sorted([s for s, c in odd_st_sec.items() if sum(c.values()) >= 4])
    te_oov_s = sorted([s for s, c in even_st_sec.items() if sum(c.values()) >= 3 and s not in odd_st_sec])

    fcnt = Counter(f for s in tr_s for f in _featurize_spelling(s))
    vf = sorted([f for f, c in fcnt.items() if c >= 4])
    fi_map = {f: i for i, f in enumerate(vf)}

    X_s_tr = np.zeros((len(tr_s), len(vf)), dtype=np.float64)
    Y_herbal_tr = np.array([odd_st_sec[s]["H"] / sum(odd_st_sec[s].values()) for s in tr_s], dtype=np.float64)
    P_tr_vec = np.array([float(np.mean(odd_st_pos[s])) for s in tr_s], dtype=np.float64)
    for i, s in enumerate(tr_s):
        for f in _featurize_spelling(s):
            if f in fi_map:
                X_s_tr[i, fi_map[f]] = 1.0

    X_s_te = np.zeros((len(te_oov_s), len(vf)), dtype=np.float64)
    Y_herbal_te = np.array([even_st_sec[s]["H"] / sum(even_st_sec[s].values()) for s in te_oov_s], dtype=np.float64)
    P_te_vec = np.array([float(np.mean(even_st_pos[s])) for s in te_oov_s], dtype=np.float64)
    for i, s in enumerate(te_oov_s):
        for f in _featurize_spelling(s):
            if f in fi_map:
                X_s_te[i, fi_map[f]] = 1.0

    # Residualize Herbal share on continuous position (`controlling grammatical slot!`)
    slope_p = np.cov(P_tr_vec, Y_herbal_tr)[0, 1] / max(float(np.var(P_tr_vec)), 1e-8)
    y_res_tr = Y_herbal_tr - (Y_herbal_tr.mean() + slope_p * (P_tr_vec - P_tr_vec.mean()))
    y_res_te = Y_herbal_te - (Y_herbal_tr.mean() + slope_p * (P_te_vec - P_tr_vec.mean()))

    w_sec = np.linalg.solve(X_s_tr.T @ X_s_tr + 15.0 * np.eye(len(vf)), X_s_tr.T @ y_res_tr)
    pred_sec_te = X_s_te @ w_sec
    r_oov_sec, p_oov_sec = spearmanr(pred_sec_te, y_res_te)

    # 2) Contrastive Minimal-Frame Stem Pairs (`same slot |dPos| <= 0.03 & high shared bilateral context cos >= 0.72, divergent Section JSD`)
    st_tot = Counter()
    st_pos_all = defaultdict(list)
    st_sec_dist = defaultdict(lambda: np.ones(6, dtype=np.float64) * 0.05)
    sec_order = ["H", "Z", "B", "P", "C", "S"]
    sec_idx = {s: i for i, s in enumerate(sec_order)}

    peeled_lines = []
    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 3:
            continue
        ws = [t.word for t in l.tokens]
        L = len(ws)
        sts = [peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1) for j, w in enumerate(ws)]
        sc = fmeta.get(l.folio, {}).get("I", "?")
        peeled_lines.append((sc, sts))
        for j, st in enumerate(sts):
            st_tot[st] += 1
            st_pos_all[st].append(j / (L - 1))
            if sc in sec_idx:
                st_sec_dist[st][sec_idx[sc]] += 1.0

    top50 = [s for s, _ in sorted(st_tot.items(), key=lambda kv: (-kv[1], kv[0]))[:50]]
    t50_i = {s: i for i, s in enumerate(top50)}
    freq_s = sorted([s for s, c in st_tot.items() if c >= 25])
    fs_i = {s: i for i, s in enumerate(freq_s)}
    ctx_m = np.ones((len(freq_s), 100), dtype=np.float64) * 0.02
    for _, sts in peeled_lines:
        L = len(sts)
        for j, st in enumerate(sts):
            if st not in fs_i:
                continue
            si = fs_i[st]
            if j > 0 and sts[j - 1] in t50_i:
                ctx_m[si, t50_i[sts[j - 1]]] += 1.0
            if j < L - 1 and sts[j + 1] in t50_i:
                ctx_m[si, 50 + t50_i[sts[j + 1]]] += 1.0
    U_ctx = ctx_m / np.maximum(np.linalg.norm(ctx_m, axis=1, keepdims=True), 1e-12)
    m_pos = [float(np.mean(st_pos_all[s])) for s in freq_s]

    contrastive_pairs = []
    for a in range(len(freq_s)):
        for b in range(a + 1, len(freq_s)):
            dp = abs(m_pos[a] - m_pos[b])
            if dp > 0.03:
                continue
            ccos = float(np.dot(U_ctx[a], U_ctx[b]))
            if ccos < 0.72:
                continue
            s_jsd = _jsd_bits(st_sec_dist[freq_s[a]], st_sec_dist[freq_s[b]])
            if s_jsd >= 0.35:
                sa, sb = freq_s[a], freq_s[b]
                dom_a = sec_order[int(np.argmax(st_sec_dist[sa]))]
                dom_b = sec_order[int(np.argmax(st_sec_dist[sb]))]
                contrastive_pairs.append((s_jsd, ccos, sa, sb, round(m_pos[a], 3), dom_a, dom_b))
    contrastive_pairs.sort(key=lambda x: -x[0])

    print(f"\n[94B] OOV Sub-Stem Spelling -> Position-Controlled Section Affinity: r={r_oov_sec:+.4f} (p={p_oov_sec:.4f}, n_oov={len(te_oov_s)})")
    print(f"  Contrastive Minimal-Frame Stem Pairs (|dPos|<=0.03, Context Cos>=0.72, Section JSD>=0.35): {len(contrastive_pairs)} pairs found")
    for s_jsd, ccos, sa, sb, mp, da, db in contrastive_pairs[:5]:
        print(f"    '{sa}' ({da}) vs '{sb}' ({db}) @ pos={mp:.3f} | FrameCos={ccos:.3f}, SectionJSD={s_jsd:.3f}b")

    out = {
        "94A_pure_interior_m_free_omp_sparsity": {
            "Voynich_MS408_PureInterior_NoMG": res_ms,
            "Macer_11c_Hexameter_Interior": res_mac,
            "Dante_Inferno_Verse_Interior": res_dan,
            "Synthetic_Agglutinative_SOV_Interior": res_agg,
        },
        "94B_substem_domain_vs_slot_and_contrastive_pairs": {
            "n_blind_oov_stems": len(te_oov_s),
            "oov_substem_to_section_pos_controlled_r": round(float(r_oov_sec), 4),
            "oov_substem_to_section_p": float(p_oov_sec),
            "n_contrastive_minimal_frame_pairs": len(contrastive_pairs),
            "top_10_contrastive_pairs": [
                {"stem_1": sa, "dom_sec_1": da, "stem_2": sb, "dom_sec_2": db, "slot_pos": mp, "frame_cos": round(ccos, 4), "section_jsd_bits": round(s_jsd, 4)}
                for s_jsd, ccos, sa, sb, mp, da, db in contrastive_pairs[:10]
            ],
        },
    }
    out_path = ROOT / "results/exp94_interior_omp_and_contrastive_pairs.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp94()
