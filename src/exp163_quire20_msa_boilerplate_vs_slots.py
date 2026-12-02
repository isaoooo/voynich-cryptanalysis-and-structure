#!/usr/bin/env python3
"""
Experiment 163: Quire 20 Starred-Recipe Multiple Sequence Alignment (MSA) —
Direct Separation of Fixed Boilerplate Frames vs. Variable Open Slots (v7.3.0).

Instead of corpus-wide averages, aligns ~280 individual Quire 20 (`f103r`–`f116r`)
starred-recipe paragraphs using bioinformatics Needleman-Wunsch Center-Star MSA
on zero-external-language morphological + Odd-Quire-blind 5-role representations:
  - Trains role lexicon strictly on Odd Quires (zero Quire 20 leakage).
  - Clusters first-half Quire 20 paragraphs (`f103r`–`f108v`) and assigns blind
    held-out second-half paragraphs (`f111r`–`f116r`) to frozen medoids.
  - Classifies each MSA column into FIXED_FRAME (boilerplate) vs. VARIABLE_SLOT
    (candidate ingredient / operation / quantity fields) via conservation & entropy.
  - Exports machine-readable template ledger -> `data/ms408_quire20_msa_templates.csv`.
"""
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ivtff_parser import parse_ivtff

ROOT = Path(__file__).resolve().parent.parent
ODD_Q = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19}
PREFIXES = ("qok", "qo", "ch", "sh", "ok", "ot", "ol", "or", "da", "o", "d", "y", "s", "l", "p", "f", "t", "k")
SUFFIXES = ("aiin", "eedy", "edy", "dy", "ain", "iin", "ey", "hy", "ky", "ty", "al", "ar", "ol", "or", "am", "an", "in", "y", "l", "r", "n", "m")


def morph_sig(w: str):
    pre = "_"
    for p in PREFIXES:
        if w.startswith(p) and len(w) > len(p) + 1:
            pre = p
            break
    suf = "_"
    for s in SUFFIXES:
        if w.endswith(s) and len(w) > len(s) + 1:
            suf = s
            break
    stem = w
    if pre != "_" and len(stem) > len(pre) + 1:
        stem = stem[len(pre):]
    if suf != "_" and len(stem) > len(suf) + 1:
        stem = stem[:-len(suf)]
    gallows = "G" if any(c in w[:3] for c in ("p", "f", "k", "t")) else "N"
    return pre, stem, suf, f"{pre}|{suf}|{gallows}"


def _quire_num(q_raw: str) -> int:
    s = str(q_raw or "").strip().upper()
    if s.isdigit():
        return int(s)
    if len(s) == 1 and "A" <= s <= "Z":
        return ord(s) - ord("A") + 1
    return 0


def build_odd_quire_blind_roles(lines, meta):
    """Assign 5 positional roles strictly from Odd Quires (Quire 20 is 100% excluded)."""
    stem_pos = defaultdict(list)
    for ln in lines:
        if ln.locus_class != "P" or len(ln.tokens) < 3:
            continue
        q_num = _quire_num(meta.get(ln.folio, {}).get("Q", "0"))
        if q_num not in ODD_Q:
            continue
        n = len(ln.tokens)
        for i, tok in enumerate(ln.tokens):
            _, st, _, _ = morph_sig(tok.word)
            stem_pos[st].append(i / max(n - 1, 1))
    roles = {}
    for st, ps in stem_pos.items():
        if len(ps) < 3:
            continue
        m = float(np.mean(ps))
        if m < 0.25:
            roles[st] = "R0"
        elif m < 0.42:
            roles[st] = "R1"
        elif m < 0.58:
            roles[st] = "R2"
        elif m < 0.75:
            roles[st] = "R3"
        else:
            roles[st] = "R4"
    return roles


def extract_quire20_paragraphs(lines, meta):
    """Group Quire 20 `@P` lines into individual starred-recipe paragraphs."""
    paras = []
    cur = None
    for ln in lines:
        if ln.locus_class != "P":
            continue
        q_num = _quire_num(meta.get(ln.folio, {}).get("Q", "0"))
        if q_num != 20:
            continue
        ws = [t.word for t in ln.tokens if re.fullmatch(r"[a-z]+", t.word)]
        if not ws:
            continue
        is_start = ln.is_para_start_line or (cur is None) or (cur["folio"] != ln.folio)
        if is_start:
            if cur is not None:
                paras.append(cur)
            cur = {"folio": ln.folio, "n_lines": 1, "words": list(ws), "line_starts": [0]}
        else:
            cur["line_starts"].append(len(cur["words"]))
            cur["words"].extend(ws)
            cur["n_lines"] += 1
    if cur is not None:
        paras.append(cur)
    # Keep well-formed recipe paragraphs (8 to 55 words)
    return [p for p in paras if 8 <= len(p["words"]) <= 55]


def nw_align(seq_a, seq_b, gap=-1.2):
    """Needleman-Wunsch alignment over (word, stem, sig, role) tuples."""
    n, m = len(seq_a), len(seq_b)
    dp = np.zeros((n + 1, m + 1), dtype=np.float32)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0=diag, 1=up, 2=left
    for i in range(1, n + 1):
        dp[i, 0] = i * gap
        bt[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = j * gap
        bt[0, j] = 2
    for i in range(1, n + 1):
        wa, sa, siga, ra = seq_a[i - 1]
        for j in range(1, m + 1):
            wb, sb, sigb, rb = seq_b[j - 1]
            if wa == wb:
                sc = 4.0
            elif sa == sb and len(sa) >= 2:
                sc = 3.0
            elif siga == sigb and ra == rb and ra != "RU":
                sc = 2.0
            elif siga == sigb:
                sc = 1.4
            elif ra == rb and ra != "RU":
                sc = 0.8
            else:
                sc = -1.0
            v0 = dp[i - 1, j - 1] + sc
            v1 = dp[i - 1, j] + gap
            v2 = dp[i, j - 1] + gap
            if v0 >= v1 and v0 >= v2:
                dp[i, j] = v0; bt[i, j] = 0
            elif v1 >= v2:
                dp[i, j] = v1; bt[i, j] = 1
            else:
                dp[i, j] = v2; bt[i, j] = 2
    # Backtrack aligned pairs relative to center seq_a
    aligned_b_at_a = [None] * n
    i, j = n, m
    while i > 0 or j > 0:
        b = bt[i, j]
        if i > 0 and j > 0 and b == 0:
            aligned_b_at_a[i - 1] = seq_b[j - 1]
            i -= 1; j -= 1
        elif i > 0 and (j == 0 or b == 1):
            i -= 1
        else:
            j -= 1
    norm_score = float(dp[n, m]) / max(min(n, m), 1)
    return norm_score, aligned_b_at_a


def embed_paragraphs(paras, roles):
    role_idx = {"R0": 0, "R1": 1, "R2": 2, "R3": 3, "R4": 4, "RU": 5}
    top_pre = Counter()
    top_suf = Counter()
    for p in paras:
        for w in p["words"]:
            pr, _, sf, _ = morph_sig(w)
            top_pre[pr] += 1; top_suf[sf] += 1
    pre_list = [k for k, _ in top_pre.most_common(12)]
    suf_list = [k for k, _ in top_suf.most_common(12)]
    pre_i = {k: i for i, k in enumerate(pre_list)}
    suf_i = {k: i for i, k in enumerate(suf_list)}

    vecs = []
    for p in paras:
        v = np.zeros(24 + 12 + 12, dtype=np.float64)
        ws = p["words"]
        L = len(ws)
        for idx, w in enumerate(ws):
            pr, st, sf, _ = morph_sig(w)
            r = roles.get(st, "RU")
            q = min(3, int(4 * idx / max(L, 1)))
            v[q * 6 + role_idx[r]] += 1.0
            if pr in pre_i:
                v[24 + pre_i[pr]] += 1.0
            if sf in suf_i:
                v[36 + suf_i[sf]] += 1.0
        nrm = np.linalg.norm(v)
        vecs.append(v / max(nrm, 1e-9))
    return np.array(vecs)


def kmeans_cosine(X, k=8, seed=163):
    rng = np.random.default_rng(seed)
    best_labels, best_cents, best_inertia = None, None, -1e18
    for _ in range(15):
        ix = rng.choice(len(X), size=k, replace=False)
        C = X[ix].copy()
        for _it in range(25):
            sims = X @ C.T
            labels = np.argmax(sims, axis=1)
            new_C = np.zeros_like(C)
            for c in range(k):
                m = X[labels == c]
                if len(m) > 0:
                    mu = m.mean(axis=0)
                    new_C[c] = mu / max(np.linalg.norm(mu), 1e-9)
                else:
                    new_C[c] = X[int(rng.integers(0, len(X)))]
            C = new_C
        score = float(np.sum(np.max(X @ C.T, axis=1)))
        if score > best_inertia:
            best_inertia = score
            best_labels = labels
            best_cents = C
    return best_labels, best_cents


def run_exp163():
    print("=" * 80)
    print("EXP 163: QUIRE 20 STARRED-RECIPE MSA — BOILERPLATE FRAMES VS VARIABLE SLOTS")
    print("=" * 80)
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    roles = build_odd_quire_blind_roles(lines, meta)
    paras = extract_quire20_paragraphs(lines, meta)

    # Encode each paragraph as tuple list (word, stem, morph_sig, blind_role)
    for p in paras:
        p["seq"] = []
        for w in p["words"]:
            _, st, _, sig = morph_sig(w)
            p["seq"].append((w, st, sig, roles.get(st, "RU")))

    # Folio-level chronological split of Quire 20: Train = f103r..f108v, Blind Test = f111r..f116r
    tr_idx = [i for i, p in enumerate(paras) if int(re.search(r"\d+", p["folio"]).group()) <= 108]
    te_idx = [i for i, p in enumerate(paras) if int(re.search(r"\d+", p["folio"]).group()) >= 111]
    X_all = embed_paragraphs(paras, roles)
    X_tr = X_all[tr_idx]
    X_te = X_all[te_idx]

    K = 8
    tr_labels, cents = kmeans_cosine(X_tr, k=K, seed=163)
    te_labels = np.argmax(X_te @ cents.T, axis=1)

    # For each cluster, pick medoid from Train half (closest to centroid with length near cluster median)
    rng = np.random.default_rng(163)
    cluster_summaries = []
    template_rows = []
    blind_obs_scores = []
    blind_shuf_scores = []
    blind_wrong_cluster_scores = []

    medoids = {}
    for c in range(K):
        members_tr = [tr_idx[i] for i in range(len(tr_idx)) if tr_labels[i] == c]
        if len(members_tr) < 5:
            continue
        med_len = float(np.median([len(paras[i]["words"]) for i in members_tr]))
        best_m = max(
            members_tr,
            key=lambda idx: float(X_all[idx] @ cents[c]) - 0.008 * abs(len(paras[idx]["words"]) - med_len),
        )
        medoids[c] = best_m

    for c, med_i in sorted(medoids.items()):
        members_tr = [tr_idx[i] for i in range(len(tr_idx)) if tr_labels[i] == c]
        members_te = [te_idx[i] for i in range(len(te_idx)) if te_labels[i] == c]
        med_seq = paras[med_i]["seq"]
        n_cols = len(med_seq)

        # Align all train + blind test members to center medoid
        col_items = [[] for _ in range(n_cols)]
        tr_scores = []
        for idx in members_tr:
            sc, al = nw_align(med_seq, paras[idx]["seq"])
            tr_scores.append(sc)
            for col_j, item in enumerate(al):
                if item is not None:
                    col_items[col_j].append(item)

        te_scores = []
        other_cs = [oc for oc in medoids if oc != c]
        for idx in members_te:
            seq = paras[idx]["seq"]
            sc, al = nw_align(med_seq, seq)
            te_scores.append(sc)
            blind_obs_scores.append(sc)
            # Null 1: within-paragraph shuffled word order
            perm_seq = [seq[k] for k in rng.permutation(len(seq))]
            sc_shuf, _ = nw_align(med_seq, perm_seq)
            blind_shuf_scores.append(sc_shuf)
            # Null 2: random wrong-cluster medoid
            wc = other_cs[int(rng.integers(0, len(other_cs)))]
            sc_wc, _ = nw_align(paras[medoids[wc]]["seq"], seq)
            blind_wrong_cluster_scores.append(sc_wc)
            for col_j, item in enumerate(al):
                if item is not None:
                    col_items[col_j].append(item)

        n_total = len(members_tr) + len(members_te)
        fixed_cols, var_cols, semi_cols = 0, 0, 0
        pattern_tokens = []
        for col_j in range(n_cols):
            items = col_items[col_j]
            occ_rate = len(items) / max(n_total, 1)
            if occ_rate < 0.40 or len(items) < 4:
                continue
            words_c = Counter(it[0] for it in items)
            stems_c = Counter(it[1] for it in items)
            sigs_c = Counter(it[2] for it in items)
            roles_c = Counter(it[3] for it in items)
            n_it = len(items)
            top_word, top_w_cnt = words_c.most_common(1)[0]
            top_stem, top_st_cnt = stems_c.most_common(1)[0]
            top_sig, top_sig_cnt = sigs_c.most_common(1)[0]
            top_role, top_r_cnt = roles_c.most_common(1)[0]
            role_cons = top_r_cnt / n_it
            sig_cons = top_sig_cnt / n_it
            word_dom = top_w_cnt / n_it
            uniq_ratio = len(words_c) / n_it
            h_word = -sum((v / n_it) * math.log2(v / n_it) for v in words_c.values())
            h_norm = h_word / max(math.log2(n_it), 1e-6)

            if (role_cons >= 0.58 or sig_cons >= 0.35 or word_dom >= 0.25) and h_norm <= 0.78:
                col_type = "FIXED_FRAME"
                fixed_cols += 1
                pattern_tokens.append(f"[{top_role}:{top_word}]")
            elif uniq_ratio >= 0.70 and h_norm >= 0.85:
                col_type = "VARIABLE_SLOT"
                var_cols += 1
                pattern_tokens.append(f"<VAR:{top_role}>")
            else:
                col_type = "SEMI_FIXED"
                semi_cols += 1
                pattern_tokens.append(f"({top_role}:{top_stem})")

            template_rows.append({
                "cluster_id": f"C{c}",
                "medoid_folio": paras[med_i]["folio"],
                "col_idx": col_j,
                "occupancy_pct": round(100.0 * occ_rate, 1),
                "col_class": col_type,
                "dominant_role": top_role,
                "role_conservation": round(role_cons, 3),
                "dominant_morph_sig": top_sig,
                "morph_conservation": round(sig_cons, 3),
                "top_word": top_word,
                "top_word_pct": round(100.0 * word_dom, 1),
                "unique_word_ratio": round(uniq_ratio, 3),
                "norm_lexical_entropy": round(h_norm, 3),
                "top3_words": "|".join(f"{w}:{cnt}" for w, cnt in words_c.most_common(3)),
            })

        cluster_summaries.append({
            "cluster_id": f"C{c}",
            "medoid_folio": paras[med_i]["folio"],
            "medoid_len_words": n_cols,
            "n_train_paras": len(members_tr),
            "n_blind_test_paras": len(members_te),
            "mean_train_nw_score": round(float(np.mean(tr_scores)), 4),
            "mean_blind_test_nw_score": round(float(np.mean(te_scores)), 4) if te_scores else None,
            "n_fixed_frame_cols": fixed_cols,
            "n_variable_slot_cols": var_cols,
            "n_semi_fixed_cols": semi_cols,
            "template_preview": " ".join(pattern_tokens[:14]),
        })

    # Blind held-out permutation / paired sign-flip tests
    obs_arr = np.array(blind_obs_scores)
    shuf_arr = np.array(blind_shuf_scores)
    wc_arr = np.array(blind_wrong_cluster_scores)
    diff_shuf = obs_arr - shuf_arr
    diff_wc = obs_arr - wc_arr

    def _paired_perm_p(diffs, n_perm=2000):
        obs_m = float(np.mean(diffs))
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
        null_m = np.mean(signs * diffs[None, :], axis=1)
        p = (1 + int(np.sum(null_m >= obs_m - 1e-12))) / (n_perm + 1.0)
        z = (obs_m - float(np.mean(null_m))) / max(float(np.std(null_m)), 1e-9)
        return round(obs_m, 4), round(z, 2), round(p, 5)

    gain_vs_shuf, z_vs_shuf, p_vs_shuf = _paired_perm_p(diff_shuf)
    gain_vs_wc, z_vs_wc, p_vs_wc = _paired_perm_p(diff_wc)

    tot_fixed = sum(cs["n_fixed_frame_cols"] for cs in cluster_summaries)
    tot_var = sum(cs["n_variable_slot_cols"] for cs in cluster_summaries)
    tot_semi = sum(cs["n_semi_fixed_cols"] for cs in cluster_summaries)

    # Secondary contrast: Line-Level MSA on Quire 20 individual lines (length 8..11 words)
    # Tests whether alignment signal is concentrated at the 1-line unit rather than multi-line paragraph verbatim frames!
    q20_lines_tr, q20_lines_te = [], []
    for ln in lines:
        if ln.locus_class != "P":
            continue
        if _quire_num(meta.get(ln.folio, {}).get("Q", "0")) != 20:
            continue
        ws = [t.word for t in ln.tokens if re.fullmatch(r"[a-z]+", t.word)]
        if 8 <= len(ws) <= 11:
            seq = [(w, morph_sig(w)[1], morph_sig(w)[3], roles.get(morph_sig(w)[1], "RU")) for w in ws]
            fnum = int(re.search(r"\d+", ln.folio).group())
            if fnum <= 108:
                q20_lines_tr.append(seq)
            elif fnum >= 111:
                q20_lines_te.append(seq)
    # Pick representative 9-word medoid line from train and align 150 blind test lines vs within-line shuffle
    line_med = next((s for s in q20_lines_tr if len(s) == 9), q20_lines_tr[0])
    ln_obs, ln_shuf = [], []
    for seq in q20_lines_te[:180]:
        sc_o, _ = nw_align(line_med, seq)
        perm_s = [seq[k] for k in rng.permutation(len(seq))]
        sc_s, _ = nw_align(line_med, perm_s)
        ln_obs.append(sc_o); ln_shuf.append(sc_s)
    ln_gain, ln_z, ln_p = _paired_perm_p(np.array(ln_obs) - np.array(ln_shuf))

    # Export machine-readable MSA Template CSV
    csv_path = ROOT / "data/ms408_quire20_msa_templates.csv"
    if template_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(template_rows[0].keys()))
            writer.writeheader()
            writer.writerows(template_rows)

    out = {
        "n_quire20_paragraphs_total": len(paras),
        "n_train_paras_f103_f108": len(tr_idx),
        "n_blind_test_paras_f111_f116": len(te_idx),
        "n_clusters_evaluated": len(cluster_summaries),
        "total_msa_columns_classified": tot_fixed + tot_var + tot_semi,
        "n_fixed_frame_columns": tot_fixed,
        "n_variable_slot_columns": tot_var,
        "n_semi_fixed_columns": tot_semi,
        "fixed_frame_share_pct": round(100.0 * tot_fixed / max(tot_fixed + tot_var + tot_semi, 1), 1),
        "variable_slot_share_pct": round(100.0 * tot_var / max(tot_fixed + tot_var + tot_semi, 1), 1),
        "blind_heldout_validation": {
            "mean_obs_nw_score": round(float(np.mean(obs_arr)), 4),
            "mean_within_para_shuffled_nw_score": round(float(np.mean(shuf_arr)), 4),
            "mean_wrong_cluster_medoid_nw_score": round(float(np.mean(wc_arr)), 4),
            "gain_over_within_para_shuffle": gain_vs_shuf,
            "z_over_within_para_shuffle": z_vs_shuf,
            "perm_p_over_within_para_shuffle": p_vs_shuf,
            "gain_over_wrong_cluster": gain_vs_wc,
            "z_over_wrong_cluster": z_vs_wc,
            "perm_p_over_wrong_cluster": p_vs_wc,
        },
        "line_level_msa_contrast": {
            "n_blind_test_lines_len8_11": len(ln_obs),
            "mean_obs_line_nw_score": round(float(np.mean(ln_obs)), 4),
            "mean_within_line_shuffled_nw_score": round(float(np.mean(ln_shuf)), 4),
            "gain_over_within_line_shuffle": ln_gain,
            "z_over_within_line_shuffle": ln_z,
            "perm_p_over_within_line_shuffle": ln_p,
        },
        "clusters": cluster_summaries,
        "exported_csv": "data/ms408_quire20_msa_templates.csv",
    }
    (ROOT / "results/exp163_quire20_msa_boilerplate_vs_slots.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Quire 20 paras: {len(paras)} (Train {len(tr_idx)}, Blind Test {len(te_idx)})")
    print(f"MSA Columns: {tot_fixed} FIXED_FRAME ({out['fixed_frame_share_pct']}%), {tot_var} VARIABLE_SLOT ({out['variable_slot_share_pct']}%), {tot_semi} SEMI_FIXED")
    print(f"Blind Test vs Within-Para Shuffle: +{gain_vs_shuf:.4f} (z={z_vs_shuf:+.2f}, p={p_vs_shuf:.5f})")
    print(f"Blind Test vs Wrong-Cluster Medoid: +{gain_vs_wc:.4f} (z={z_vs_wc:+.2f}, p={p_vs_wc:.5f})")
    print(f"Line-Level MSA (n={len(ln_obs)}) vs Within-Line Shuffle: +{ln_gain:.4f} (z={ln_z:+.2f}, p={ln_p:.5f})")
    for cs in cluster_summaries[:4]:
        print(f"  {cs['cluster_id']} ({cs['medoid_folio']}, n={cs['n_train_paras']}+{cs['n_blind_test_paras']}): {cs['template_preview']}")
    return out


if __name__ == "__main__":
    run_exp163()
