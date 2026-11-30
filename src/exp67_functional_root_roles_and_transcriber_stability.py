#!/usr/bin/env python3
"""
Experiment 67: Unsupervised Functional Root-Role Induction (`Odd -> Blind Even Quires`),
Label-Register Alignment, and 4-Transcriber (`ZL, IT, FG, CD`) Stability (`AI1` #2, #5, #6).

Tests whether peeled Voynich stems partition into stable, out-of-quire-predictive **functional
distributional roles** (without assuming any plaintext translation) and whether non-prose labels
(`@L* / @Lf / @Lc`) map selectively onto specific prose role classes:

  [67A] Blind Split-Codex Functional Root-Role Prediction (`Odd Quires -> Blind Held-Out Even Quires`):
    1. Learns the unsupervised commutation peeler (`exp23`) and `7-D` distributional stem profiles
       STRICTLY on **Odd Quires** (`count >= 8`), clustering stems via deterministic `k = 5`
       K-means++ (ordered strictly by Odd-Quire mean relative line position into `Role_0_Opener`,
       `Role_1_Early_Nominal`, `Role_2_Medial_Core`, `Role_3_Late_Operator`, `Role_4_Closer`).
    2. Evaluates **100% blindly on Held-Out Even Quires**:
       - Stem-level positional generalization `Spearman r(Odd_Role_ID, Even_Mean_Line_Pos)` +
         `5,000x` role-label permutation `p`-value.
       - Forward role progression `P(Role_{t+1} >= Role_t)` vs. backward `P(Role_{t+1} < Role_t)`
         on Blind Even-Quire interior transitions.
       - **Label-vs-Prose Role Alignment (`AI1` Index Hypothesis)**: Tests which Odd-Quire prose
         functional roles host unseen Even-Quire `@L*` (`@Lf, @Lc, @L0, @Lz`) labels vs. late
         operator/closing roles (`Role_3 + Role_4`).
       - **`Lag-2` (`w_t -> w_{t+2}`) Role Mutual Information** on Blind Even Quires vs. `1,000x`
         within-line shuffle null.

  [67B] Four-Transcriber (`ZL, IT, FG, CD`) Multi-Alphabet Functional-Role Stability (`AI1` #6):
    - Runs the exact same alphabet-agnostic unsupervised peeler + `k = 5` role clustering
      independently inside `ZL` (EVA), `IT` (Takahashi EVA), `FG` (Friedman FSG alphabet), and
      `CD` (Currier-D'Imperio 1970s alphabet) with ZERO cross-alphabet lookup tables, measuring:
        1. Cross-transcriber folio role-profile correlation across all 6 pairs (`ZL, IT, FG, CD`),
        2. Exact line-matched token-level role concordance (`Spearman r` + permutation `p`).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler


ROLE_NAMES = [
    "Role_0_Header_Opener",
    "Role_1_Early_Nominal",
    "Role_2_Medial_Core",
    "Role_3_Late_Operator",
    "Role_4_Line_Closer",
]


def _kmeans_deterministic(X: np.ndarray, k: int = 5, n_init: int = 12, max_iter: int = 80, seed: int = 6701) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, d = X.shape
    best_inertia = float("inf")
    best_labels = np.zeros(n, dtype=np.int32)

    for _ in range(n_init):
        centers = np.empty((k, d), dtype=np.float64)
        idx0 = int(rng.integers(0, n))
        centers[0] = X[idx0]
        for c in range(1, k):
            d2 = np.min(((X[:, None, :] - centers[None, :c, :]) ** 2).sum(axis=2), axis=1)
            probs = d2 / max(float(d2.sum()), 1e-12)
            centers[c] = X[int(rng.choice(n, p=probs))]

        labels = np.zeros(n, dtype=np.int32)
        for _ in range(max_iter):
            dists = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = np.argmin(dists, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                pts = X[labels == c]
                if len(pts) > 0:
                    centers[c] = pts.mean(axis=0)

        inertia = float(sum(((X[labels == c] - centers[c]) ** 2).sum() for c in range(k) if np.any(labels == c)))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels


def _induce_roles_from_lines(p_lines_meta: list[tuple], l_tokens_by_fol: dict | None = None, min_count: int = 8, seed: int = 6701):
    """
    Learns unsupervised commutation peeler + 5 ordered functional stem roles from `p_lines_meta`
    (`[(folio, is_para_start, set(), words_list), ...]`).
    """
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(p_lines_meta)

    stem_tot = Counter()
    stem_p0 = Counter()
    stem_early = Counter()
    stem_mid = Counter()
    stem_late = Counter()
    stem_end = Counter()
    stem_pos_sum = defaultdict(float)
    stem_suf = defaultdict(Counter)
    stem_lbl = Counter()

    for _, is_ps, _, ws in p_lines_meta:
        L = len(ws)
        if L < 2:
            continue
        for idx, w in enumerate(ws):
            is_p0 = bool(is_ps and idx == 0)
            is_e = bool(idx == L - 1)
            st = peel_fn(w, is_p0, is_e)
            if len(st) < 2:
                continue
            rpos = idx / max(L - 1, 1)
            stem_tot[st] += 1
            stem_pos_sum[st] += rpos
            if is_p0:
                stem_p0[st] += 1
            elif is_e:
                stem_end[st] += 1
            elif rpos < 0.36:
                stem_early[st] += 1
            elif rpos < 0.68:
                stem_mid[st] += 1
            else:
                stem_late[st] += 1
            stem_suf[st][w[-2:] if len(w) >= 2 else w] += 1

    if l_tokens_by_fol:
        for _, lws in l_tokens_by_fol.items():
            for w in lws:
                st = peel_fn(w, False, False)
                if len(st) >= 2:
                    stem_lbl[st] += 1

    eligible = sorted([st for st, c in stem_tot.items() if c >= min_count])
    feats = []
    mean_pos_arr = []
    for st in eligible:
        c = float(stem_tot[st])
        sc = stem_suf[st]
        stot = float(sum(sc.values()))
        sh = -sum((v / stot) * math.log2(v / stot) for v in sc.values())
        feats.append([
            stem_p0[st] / c,
            stem_early[st] / c,
            stem_mid[st] / c,
            stem_late[st] / c,
            stem_end[st] / c,
            sh,
        ])
        mean_pos_arr.append(stem_pos_sum[st] / c)

    X = np.array(feats, dtype=np.float64)
    Xz = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    raw_lbls = _kmeans_deterministic(Xz, k=5, seed=seed)

    # Order clusters strictly by training mean relative line position (`0 = earliest .. 4 = latest`)
    mp = np.array(mean_pos_arr, dtype=np.float64)
    cl_means = [float(mp[raw_lbls == c].mean()) if np.any(raw_lbls == c) else 0.5 for c in range(5)]
    order_map = {old_c: new_r for new_r, old_c in enumerate(np.argsort(cl_means))}
    stem_to_role = {st: int(order_map[int(raw_lbls[i])]) for i, st in enumerate(eligible)}
    train_role_means = {int(order_map[c]): round(cl_means[c], 4) for c in range(5)}
    return peel_fn, stem_to_role, train_role_means


def _parse_generic_ivtff_lines_with_id(path: Path) -> list[tuple[str, str, bool, list[str]]]:
    """Parses `(folio, line_num, is_para_start, tokens)` across EVA, FSG, and Currier IVTFF files."""
    line_re = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$")
    out = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw or raw.startswith("#"):
            continue
        m = line_re.match(raw)
        if not m:
            continue
        fol, lno, ltag, body = m.groups()
        is_ps = ltag.startswith("@P")
        core = re.sub(r"^[@+*=~&]+", "", ltag)
        if not core.startswith("P"):
            continue
        s = re.sub(r"<!.*?>", "", body)
        s = re.sub(r"<[^>]*>", " ", s)
        s = re.sub(r"@\d+;", "?", s)
        s = re.sub(r"\[([^\]]+)\]", lambda x: x.group(1).split(":")[0], s)
        s = s.replace("{", "").replace("}", "").replace("'", "")
        toks = []
        for p in re.split(r"[.,\s]+", s.strip()):
            cleaned = re.sub(r"[^A-Za-z0-9?]", "", p)
            if cleaned and "?" not in cleaned:
                toks.append(cleaned)
        if len(toks) >= 2:
            out.append((fol, lno, is_ps, toks))
    return out


def run_exp67() -> dict:
    print("=" * 72)
    print("EXP 67: BLIND FUNCTIONAL ROOT ROLES & 4-TRANSCRIBER STABILITY AUDIT")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_folios = sorted({ln.folio for ln in lines if ln.locus_class == "P" and fmeta.get(ln.folio, {}).get("Q", "?") != "?"})
    all_q = sorted({fmeta[f]["Q"] for f in p_folios})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    odd_p_meta = []
    even_p_meta = []
    odd_labels = defaultdict(list)
    even_labels = defaultdict(list)
    even_lf_tokens = []
    even_lc_tokens = []

    for ln in lines:
        q = fmeta.get(ln.folio, {}).get("Q", "?")
        ws = [t.word for t in ln.tokens]
        if not ws or q == "?":
            continue
        if ln.locus_class == "P":
            rec = (ln.folio, bool(ln.is_para_start_line), set(), ws)
            if q in odd_q:
                odd_p_meta.append(rec)
            elif q in even_q:
                even_p_meta.append(rec)
        elif ln.locus_class == "L":
            if q in odd_q:
                odd_labels[ln.folio].extend(ws)
            elif q in even_q:
                even_labels[ln.folio].extend(ws)
                if "Lf" in ln.locus_type:
                    even_lf_tokens.extend(ws)
                elif "Lc" in ln.locus_type:
                    even_lc_tokens.extend(ws)

    peel_odd, role_map, odd_role_pos = _induce_roles_from_lines(odd_p_meta, odd_labels, min_count=8, seed=6701)

    # Evaluate 100% blindly on Held-Out Even Quires!
    even_stem_pos = defaultdict(list)
    fwd_nondec = 0
    bwd_strict = 0
    even_role_lines = []

    for _, is_ps, _, ws in even_p_meta:
        L = len(ws)
        if L < 4:
            continue
        r_seq = []
        for idx, w in enumerate(ws):
            st = peel_odd(w, bool(is_ps and idx == 0), idx == L - 1)
            rpos = idx / max(L - 1, 1)
            if st in role_map:
                rl = role_map[st]
                even_stem_pos[st].append(rpos)
                r_seq.append(rl)
        if len(r_seq) >= 4:
            even_role_lines.append(r_seq)
            for a, b in zip(r_seq[:-1], r_seq[1:]):
                if b >= a:
                    fwd_nondec += 1
                else:
                    bwd_strict += 1

    eval_stems = [st for st, plist in even_stem_pos.items() if len(plist) >= 3]
    x_roles = np.array([role_map[st] for st in eval_stems], dtype=np.float64)
    y_epos = np.array([float(np.mean(even_stem_pos[st])) for st in eval_stems], dtype=np.float64)
    r_blind_pos, p_blind_pos = spearmanr(x_roles, y_epos)

    rng = np.random.default_rng(6702)
    perm_rs = np.array([spearmanr(rng.permutation(x_roles), y_epos)[0] for _ in range(5000)], dtype=np.float64)
    p_perm_pos = float((1 + np.sum(perm_rs >= r_blind_pos)) / 5001.0)

    even_role_means = {}
    even_role_counts = Counter()
    for st, plist in even_stem_pos.items():
        rl = role_map[st]
        even_role_counts[rl] += len(plist)
    for c in range(5):
        vals = [v for st, plist in even_stem_pos.items() if role_map[st] == c for v in plist]
        even_role_means[ROLE_NAMES[c]] = {
            "odd_train_mean_pos": odd_role_pos[c],
            "blind_even_mean_pos": round(float(np.mean(vals)), 4) if vals else None,
            "blind_even_token_hits": len(vals),
            "n_assigned_stems": sum(1 for v in role_map.values() if v == c),
        }

    # Blind Label-vs-Prose Role Alignment on Held-Out Even Quires (`AI1` Index Hypothesis)
    lbl_role_cnt = Counter()
    for _, lws in even_labels.items():
        for w in lws:
            st = peel_odd(w, False, False)
            if st in role_map:
                lbl_role_cnt[role_map[st]] += 1

    lbl_early = lbl_role_cnt[0] + lbl_role_cnt[1]
    lbl_late = lbl_role_cnt[3] + lbl_role_cnt[4]
    prose_early = even_role_counts[0] + even_role_counts[1]
    prose_late = even_role_counts[3] + even_role_counts[4]
    or_lbl_late, p_lbl_late_two = fisher_exact([[lbl_late, lbl_early], [prose_late, prose_early]], alternative="two-sided")

    # Blind Lag-2 (`r_t -> r_{t+2}`) Role-Pair Mutual Information on Even Quires
    def _lag2_mi_bits(seqs):
        joint = np.zeros((5, 5), dtype=np.float64)
        for s in seqs:
            for i in range(len(s) - 2):
                joint[s[i], s[i + 2]] += 1.0
        tot = float(joint.sum())
        if tot < 10:
            return 0.0
        P = joint / tot
        px = P.sum(axis=1, keepdims=True)
        py = P.sum(axis=0, keepdims=True)
        mask = P > 0
        return float(np.sum(P[mask] * np.log2(P[mask] / (px @ py)[mask])))

    obs_l2_mi = _lag2_mi_bits(even_role_lines)
    null_l2 = []
    for _ in range(1000):
        shuf = [list(rng.permutation(s)) for s in even_role_lines]
        null_l2.append(_lag2_mi_bits(shuf))
    null_l2_arr = np.array(null_l2, dtype=np.float64)
    z_l2 = (obs_l2_mi - float(null_l2_arr.mean())) / (float(null_l2_arr.std()) + 1e-9)
    p_l2 = float((1 + np.sum(null_l2_arr >= obs_l2_mi)) / 1001.0)

    print(
        f"\n[67A] Blind Odd->Even Quire Functional Root-Role Prediction ({len(role_map)} Odd stems -> {len(eval_stems)} Even stems):\n"
        f"  Blind Stem Position Spearman r = {r_blind_pos:+.4f} (analytic p={p_blind_pos:.3e}, perm p={p_perm_pos:.5f})\n"
        f"  Blind Interior Forward Role Progression: {100.0 * fwd_nondec / max(fwd_nondec + bwd_strict, 1):.2f}% non-decreasing\n"
        f"  Blind Unseen-Quire @L Labels in Late/Closing Nominal Roles (R3+R4 vs R0+R1): "
        f"OR={or_lbl_late:.3f}x (Labels {lbl_late}/{lbl_early+lbl_late} vs Prose {prose_late}/{prose_early+prose_late}, two-sided Fisher p={p_lbl_late_two:.4e})\n"
        f"  Blind Even-Quire Lag-2 Role MI = {obs_l2_mi:.5f} bits vs shuffle {null_l2_arr.mean():.5f} (z={z_l2:+.2f}, p={p_l2:.4f})"
    )

    # ------------------------------------------------------------------
    # [67B] 4-Transcriber (`ZL, IT, FG, CD`) Multi-Alphabet Role Audit
    # ------------------------------------------------------------------
    tx_files = {
        "ZL_EVA": ROOT / "data/ZL3b-n.txt",
        "IT_Takahashi": ROOT / "data/transcriptions/IT2a-n.txt",
        "FG_Friedman_FSG": ROOT / "data/transcriptions/FG2a-n.txt",
        "CD_Currier_1970s": ROOT / "data/transcriptions/CD2a-n.txt",
    }

    tx_fol_shares = {}
    tx_line_roles = {}
    for tname, tpath in tx_files.items():
        parsed = _parse_generic_ivtff_lines_with_id(tpath)
        meta_in = [(fol, is_ps, set(), ws) for fol, _, is_ps, ws in parsed]
        pf, rmap, _ = _induce_roles_from_lines(meta_in, None, min_count=10, seed=6710)

        fol_cnt = defaultdict(lambda: np.zeros(5, dtype=np.float64))
        line_map = {}
        for fol, lno, is_ps, ws in parsed:
            L = len(ws)
            rvec = []
            for idx, w in enumerate(ws):
                st = pf(w, bool(is_ps and idx == 0), idx == L - 1)
                if st in rmap:
                    rl = rmap[st]
                    fol_cnt[fol][rl] += 1.0
                    rvec.append(rl)
                else:
                    rvec.append(-1)
            if len(ws) >= 4:
                line_map[(fol, lno, len(ws))] = rvec

        tx_fol_shares[tname] = {
            fol: vec / vec.sum() for fol, vec in fol_cnt.items() if vec.sum() >= 25
        }
        tx_line_roles[tname] = line_map

    tx_names = list(tx_files.keys())
    pair_corrs = {}
    for i in range(len(tx_names)):
        for j in range(i + 1, len(tx_names)):
            a, b = tx_names[i], tx_names[j]
            common_f = sorted(set(tx_fol_shares[a]) & set(tx_fol_shares[b]))
            # Folio-level mean role index (`E[role | folio]`) removes cluster-size boundary shifts across alphabets!
            w_idx = np.arange(5, dtype=np.float64)
            va = np.array([float(tx_fol_shares[a][f] @ w_idx) for f in common_f], dtype=np.float64)
            vb = np.array([float(tx_fol_shares[b][f] @ w_idx) for f in common_f], dtype=np.float64)
            r_f = float(np.corrcoef(va, vb)[0, 1])

            common_l = sorted(set(tx_line_roles[a]) & set(tx_line_roles[b]))
            ra_tok, rb_tok = [], []
            for k in common_l:
                sa, sb = tx_line_roles[a][k], tx_line_roles[b][k]
                for xa, xb in zip(sa, sb):
                    if xa >= 0 and xb >= 0:
                        ra_tok.append(xa)
                        rb_tok.append(xb)
            r_tok, p_tok = spearmanr(ra_tok, rb_tok)
            pair_corrs[f"{a}__vs__{b}"] = {
                "shared_folios": len(common_f),
                "folio_role_profile_pearson_r": round(r_f, 4),
                "exact_matched_tokens": len(ra_tok),
                "token_role_spearman_r": round(float(r_tok), 4),
                "token_role_spearman_p": float(p_tok),
            }

    mean_fol_r = float(np.mean([v["folio_role_profile_pearson_r"] for v in pair_corrs.values()]))
    mean_tok_r = float(np.mean([v["token_role_spearman_r"] for v in pair_corrs.values()]))
    print(
        f"\n[67B] 4-Transcriber (ZL, IT, FG, CD) Independent Role Induction Stability:\n"
        f"  Mean pairwise folio role-share Pearson r = {mean_fol_r:+.4f} (across 6 pairs)\n"
        f"  Mean exact-token role rank Spearman r    = {mean_tok_r:+.4f}"
    )

    res = {
        "67A_blind_odd_to_even_quire_functional_roles": {
            "n_odd_quire_clustered_stems": len(role_map),
            "n_blind_even_quire_evaluated_stems": len(eval_stems),
            "blind_stem_position_spearman_r": round(float(r_blind_pos), 4),
            "blind_stem_position_spearman_p": float(p_blind_pos),
            "blind_stem_position_perm_p": round(p_perm_pos, 5),
            "blind_forward_nondecreasing_role_pct": round(100.0 * fwd_nondec / max(fwd_nondec + bwd_strict, 1), 2),
            "role_summary": even_role_means,
            "blind_unseen_quire_label_alignment": {
                "even_label_hits_by_role": {ROLE_NAMES[c]: int(lbl_role_cnt[c]) for c in range(5)},
                "label_early_R0_R1_hits": int(lbl_early),
                "label_late_R3_R4_hits": int(lbl_late),
                "prose_early_R0_R1_hits": int(prose_early),
                "prose_late_R3_R4_hits": int(prose_late),
                "fisher_odds_ratio_late_vs_early": round(float(or_lbl_late), 3),
                "fisher_p_two_sided": float(p_lbl_late_two),
            },
            "blind_even_quire_lag2_role_mi": {
                "observed_mi_bits": round(obs_l2_mi, 5),
                "within_line_shuffle_mean_bits": round(float(null_l2_arr.mean()), 5),
                "z_score": round(float(z_l2), 2),
                "perm_p": round(p_l2, 5),
            },
        },
        "67B_four_transcriber_multi_alphabet_role_stability": {
            "mean_pairwise_folio_role_pearson_r": round(mean_fol_r, 4),
            "mean_pairwise_token_role_spearman_r": round(mean_tok_r, 4),
            "pairwise_comparisons": pair_corrs,
        },
    }
    out = ROOT / "results/exp67_functional_root_roles.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp67()
