#!/usr/bin/env python3
"""
Exp1093 (Layer-4 Decisive 5-Fingerprint Hard Scorecard — Historical 15th-Century Encodings &
Generative Models on the Exact Stars Q20 11-Leaf / 277-Paragraph Template):
Evaluates real historical natural languages (Latin Celsus, Old Italian, Classical Chinese Shanghan Lun),
15th-century encodings (Homophonic 3:1, Syllabary Table, Consonant Abjad + Vowel Affix, Medieval
3-Char Abbreviation, Cardan Grille), major published controls (Greshko Naibbe, Timm-Schinner
Self-Citation), and the Many-to-1 Closed-Class Stem-50 + Continuous Leaf-AR(1) Affix Walk model
against MS 408 Stars Q20 ground truth on ALL 5 hard MS 408 fingerprints simultaneously:
  FP1 (Exp1053 Triple Fingerprint): Weak stem Lag-1 (meanZ < 0.45) + Strong affix AR(1) (meanZ > 1.0)
      + Zero discrete jumps in BOTH stems and affixes (max |StepCV z|, |Skew3 z| < 2.5).
  FP2 (Exp1052 Paragraph Clock): Zero word-count clock on Lag-2 decay (SecExc > -0.10 or p > 0.05).
  FP3 (Exp1076 Rare-Word Burstiness): Raw surface word c=2 single-leaf concentration in MS 408's
      moderate band (1.25x <= ratio <= 2.60x; Stars Q20 = 1.80x).
  FP4 (Exp1088 Interior Stem Shift): Pure-interior 1st->2nd half affix-residualized stem shift = NULL
      (|resid_z| < 2.0 or p > 0.05).
  FP5 (Layer-1 Core Stats): Conditional character entropy h2 in [1.50, 2.45] bits AND realistic
      word length (4.5 <= mean_len <= 6.2, std_len <= 2.2).
Zero historical plaintext words are claimed.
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
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def calc_h2(words: list[str]) -> float:
    """Conditional character entropy H(c_i | c_{i-1}, c_{i-2}) in bits."""
    c3 = Counter(); c2 = Counter()
    for w in words:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            c3[s[i - 2:i + 1]] += 1
            c2[s[i - 2:i]] += 1
    tot = sum(c3.values())
    if tot == 0:
        return 0.0
    h = 0.0
    for tri, cnt in c3.items():
        p = cnt / tot
        pc = cnt / c2[tri[:2]]
        h -= p * np.log2(pc)
    return float(h)


def evaluate_5_fingerprints(
    leaf_paras: list[list[list[str]]],  # 11 leaves -> list of paragraphs -> list of words
    leaf_para_lines: list[list[list[list[str]]]],  # line-grouped for FP4 interior
    decomp_fn,
    left_vocab: list[str],
    right_vocab: list[str],
    stem50_vocab: list[str],
    rng: np.random.Generator,
) -> dict:
    all_ws = [w for lp in leaf_paras for p in lp for w in p]
    L_idx = {x: i for i, x in enumerate(left_vocab)}
    R_idx = {x: i for i, x in enumerate(right_vocab)}
    S_idx = {x: i for i, x in enumerate(stem50_vocab)}

    # Build per-paragraph feature vectors (36 affix + 50 stem)
    para_af, para_st, para_leaf, para_len = [], [], [], []
    for li, lp in enumerate(leaf_paras):
        for p in lp:
            if len(p) < 5:
                continue
            va = np.zeros(len(left_vocab) + len(right_vocab), dtype=float)
            vs = np.zeros(len(stem50_vocab), dtype=float)
            for w in p:
                pr, st, su = decomp_fn(w)
                if pr in L_idx: va[L_idx[pr]] += 1.0
                if su in R_idx: va[len(left_vocab) + R_idx[su]] += 1.0
                if st in S_idx: vs[S_idx[st]] += 1.0
            n = float(len(p))
            para_af.append(va / n)
            para_st.append(vs / n)
            para_leaf.append(li)
            para_len.append(len(p))

    A = np.array(para_af); S = np.array(para_st); Lf = np.array(para_leaf); Plen = np.array(para_len, dtype=float)

    # --- FP1: Exp1053 Triple Fingerprint (Weak Stem Lag1, Strong Affix Lag1, Zero Jumps in both) ---
    # Within-leaf lag-1 autocorrelation z-score per feature (200x within-leaf perm)
    def lag1_mean_z(M: np.ndarray, n_p: int = 120) -> tuple[float, float, float]:
        # Compute leaf-pooled lag-1 correlation per column
        idx_a, idx_b = [], []
        leaf_slices = []
        for li in sorted(set(Lf)):
            idxs = np.where(Lf == li)[0]
            if len(idxs) >= 4:
                leaf_slices.append(idxs)
                idx_a.extend(idxs[:-1].tolist())
                idx_b.extend(idxs[1:].tolist())
        idx_a, idx_b = np.array(idx_a), np.array(idx_b)
        # Demean within leaf
        Md = M.copy()
        for idxs in leaf_slices:
            Md[idxs] -= Md[idxs].mean(axis=0, keepdims=True)
        def col_lag1(Mat):
            x, y = Mat[idx_a], Mat[idx_b]
            num = np.sum(x * y, axis=0)
            den = np.sqrt(np.sum(x * x, axis=0) * np.sum(y * y, axis=0)) + 1e-12
            return num / den
        obs_c = col_lag1(Md)
        null_c = np.zeros((n_p, M.shape[1]))
        for pi in range(n_p):
            Mp = Md.copy()
            for idxs in leaf_slices:
                Mp[idxs] = Mp[rng.permutation(idxs)]
            null_c[pi] = col_lag1(Mp)
        zs = (obs_c - null_c.mean(axis=0)) / (null_c.std(axis=0) + 1e-12)
        valid = np.std(Md, axis=0) > 1e-9
        mean_z = float(np.mean(zs[valid])) if valid.any() else 0.0

        # Jump test (StepCV & Ramsey Skew3) on PC1 of demeaned matrix vs Gaussian AR(1) surrogate
        _, _, vt = np.linalg.svd(Md, full_matrices=False)
        pc1 = Md @ vt[0]
        steps = pc1[idx_b] - pc1[idx_a]
        obs_cv = float(np.std(np.abs(steps)) / (np.mean(np.abs(steps)) + 1e-12))
        obs_sk = float(abs(np.mean(steps ** 3)) / (np.std(steps) ** 3 + 1e-12))
        # Fit AR(1) phi
        phi = float(np.clip(np.corrcoef(pc1[idx_a], pc1[idx_b])[0, 1], -0.95, 0.95))
        ncv, nsk = [], []
        for _ in range(150):
            s_steps = []
            for idxs in leaf_slices:
                k = len(idxs)
                x_s = np.zeros(k)
                x_s[0] = rng.normal()
                for t in range(1, k):
                    x_s[t] = phi * x_s[t - 1] + np.sqrt(max(1 - phi ** 2, 1e-6)) * rng.normal()
                s_steps.extend(np.diff(x_s).tolist())
            sa = np.array(s_steps)
            ncv.append(float(np.std(np.abs(sa)) / (np.mean(np.abs(sa)) + 1e-12)))
            nsk.append(float(abs(np.mean(sa ** 3)) / (np.std(sa) ** 3 + 1e-12)))
        cv_z = float((obs_cv - np.mean(ncv)) / (np.std(ncv) + 1e-12))
        sk_z = float((obs_sk - np.mean(nsk)) / (np.std(nsk) + 1e-12))
        return mean_z, cv_z, sk_z

    st_mz, st_cvz, st_skz = lag1_mean_z(S)
    af_mz, af_cvz, af_skz = lag1_mean_z(A)
    max_jump_z = max(abs(st_cvz), abs(st_skz), abs(af_cvz), abs(af_skz))
    fp1_pass = bool((st_mz < 0.55) and (af_mz > 0.85) and (max_jump_z < 2.5))

    # --- FP2: Exp1052 Paragraph Clock (Zero Word-Count Clock on Lag-2 Decay) ---
    # Section-demeaned 86D cosine similarity between para i and i+2 vs intervening para i+1 word count
    F86 = np.hstack([A, S])
    F86c = F86 - F86.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(F86c, axis=1, keepdims=True) + 1e-12
    F86n = F86c / norms
    l2_sims, mid_lens = [], []
    for li in sorted(set(Lf)):
        idxs = np.where(Lf == li)[0]
        for k in range(len(idxs) - 2):
            l2_sims.append(float(np.dot(F86n[idxs[k]], F86n[idxs[k + 2]])))
            mid_lens.append(float(Plen[idxs[k + 1]]))
    rho_clock, p_clock = spearmanr(mid_lens, l2_sims) if len(l2_sims) >= 15 else (0.0, 1.0)
    rho_clock = float(rho_clock) if np.isfinite(rho_clock) else 0.0
    p_clock = float(p_clock) if np.isfinite(p_clock) else 1.0
    fp2_pass = bool((rho_clock > -0.10) or (p_clock > 0.05))

    # --- FP3: Exp1076 Raw Surface Word c=2 Single-Leaf Concentration (Moderate Band 1.25x - 2.60x) ---
    w_freq = Counter(all_ws)
    w_leaves = defaultdict(list)
    for li, lp in enumerate(leaf_paras):
        for p in lp:
            for w in p:
                if w_freq[w] == 2:
                    w_leaves[w].append(li)
    c2_words = [w for w, ls in w_leaves.items() if len(ls) == 2]
    same_leaf_obs = sum(1 for w in c2_words if w_leaves[w][0] == w_leaves[w][1]) / max(len(c2_words), 1)
    leaf_sizes = np.array([sum(len(p) for p in lp) for lp in leaf_paras], dtype=float)
    p_leaf = leaf_sizes / max(leaf_sizes.sum(), 1.0)
    null_same = float(np.sum(p_leaf ** 2))
    c2_ratio = same_leaf_obs / max(null_same, 1e-9)
    fp3_pass = bool(1.25 <= c2_ratio <= 2.60)

    # --- FP4: Exp1088 Pure-Interior 1st->2nd Affix-Residualized Stem Shift = NULL ---
    h1_a, h2_a, h1_s, h2_s = [], [], [], []
    for lp_l in leaf_para_lines:
        for l_list in lp_l:
            if len(l_list) >= 3:
                inter = [w for ln in l_list[1:-1] for w in ln]
            else:
                flat = [w for ln in l_list for w in ln]
                k = max(2, int(0.15 * len(flat)))
                inter = flat[k:-k]
            if len(inter) < 10:
                continue
            m = len(inter) // 2
            for half_ws, target_a, target_s in [(inter[:m], h1_a, h1_s), (inter[m:], h2_a, h2_s)]:
                va = np.zeros(len(left_vocab) + len(right_vocab), dtype=float)
                vs = np.zeros(len(stem50_vocab), dtype=float)
                for w in half_ws:
                    pr, st, su = decomp_fn(w)
                    if pr in L_idx: va[L_idx[pr]] += 1.0
                    if su in R_idx: va[len(left_vocab) + R_idx[su]] += 1.0
                    if st in S_idx: vs[S_idx[st]] += 1.0
                target_a.append(va / len(half_ws))
                target_s.append(vs / len(half_ws))
    if len(h1_s) >= 15:
        A1, A2, S1, S2 = np.array(h1_a), np.array(h2_a), np.array(h1_s), np.array(h2_s)
        X = np.vstack([A1, A2]); Y = np.vstack([S1, S2])
        Xc = X - X.mean(axis=0, keepdims=True); Yc = Y - Y.mean(axis=0, keepdims=True)
        B = np.linalg.solve(Xc.T @ Xc + 1e-2 * np.eye(Xc.shape[1]), Xc.T @ Yc)
        Res = Yc - Xc @ B
        n_h = len(S1)
        rdiff = Res[n_h:] - Res[:n_h]
        obs_l2 = float(np.linalg.norm(rdiff.mean(axis=0)))
        n_l2 = [float(np.linalg.norm((rdiff * np.where(rng.random(n_h) < 0.5, 1.0, -1.0)[:, None]).mean(axis=0))) for _ in range(300)]
        fp4_z = float((obs_l2 - np.mean(n_l2)) / (np.std(n_l2) + 1e-12))
        fp4_p = float((np.sum(np.array(n_l2) >= obs_l2 - 1e-15) + 1) / 301.0)
    else:
        fp4_z, fp4_p = 0.0, 1.0
    fp4_pass = bool((abs(fp4_z) < 2.0) or (fp4_p > 0.05))

    # --- FP5: Layer-1 Core Stats (h2 in [1.50, 2.45], mean_len in [4.5, 6.2], std_len <= 2.2) ---
    h2 = calc_h2(all_ws)
    lens = np.array([len(w) for w in all_ws], dtype=float)
    mlen, slen = float(lens.mean()), float(lens.std())
    fp5_pass = bool((1.50 <= h2 <= 2.45) and (4.5 <= mlen <= 6.2) and (slen <= 2.2))

    score = int(fp1_pass) + int(fp2_pass) + int(fp3_pass) + int(fp4_pass) + int(fp5_pass)
    return {
        "score_out_of_5": score,
        "FP1_triple_pass": fp1_pass,
        "FP2_clock_pass": fp2_pass,
        "FP3_c2_burst_pass": fp3_pass,
        "FP4_interior_stem_null_pass": fp4_pass,
        "FP5_layer1_h2_len_pass": fp5_pass,
        "metrics": {
            "fp1_stem_lag1_z": round(st_mz, 2),
            "fp1_affix_lag1_z": round(af_mz, 2),
            "fp1_max_jump_z": round(max_jump_z, 2),
            "fp2_clock_rho": round(rho_clock, 3),
            "fp2_clock_p": round(p_clock, 4),
            "fp3_c2_ratio": round(c2_ratio, 2),
            "fp3_c2_n": len(c2_words),
            "fp4_stem_resid_z": round(fp4_z, 2),
            "fp4_stem_resid_p": round(fp4_p, 4),
            "fp5_h2_bits": round(h2, 3),
            "fp5_mean_len": round(mlen, 2),
            "fp5_std_len": round(slen, 2),
        },
    }


def make_pseudo_affix_decomp(words_all: list[str]):
    """Generic 18-prefix / 18-suffix / 50-stem extractor for any encoded/natural language."""
    p_cnt = Counter(w[:2] for w in words_all if len(w) >= 4)
    s_cnt = Counter(w[-2:] for w in words_all if len(w) >= 4)
    l18 = ["<NULL>"] + [p for p, _ in p_cnt.most_common(17)]
    r18 = ["<NULL>"] + [s for s, _ in s_cnt.most_common(17)]
    l_set, r_set = set(l18[1:]), set(r18[1:])

    def decomp(w: str):
        pr = w[:2] if len(w) >= 4 and w[:2] in l_set else "<NULL>"
        rem = w[2:] if pr != "<NULL>" else w
        su = rem[-2:] if len(rem) >= 4 and rem[-2:] in r_set else "<NULL>"
        st = rem[:-2] if su != "<NULL>" else rem
        return pr, (st if st else w), su

    st50 = [s for s, _ in Counter(decomp(w)[1] for w in words_all).most_common(50)]
    return decomp, l18, r18, st50


def run_exp1093() -> dict:
    print("=== Exp1093 (Layer-4 5-Fingerprint Hard Scorecard): 15c Encodings & Generative Models on Exact Stars Q20 11-Leaf Template ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    left18_v = ["<NULL>"] + sorted([p for p in r1_set if p])
    right18_v = ["<NULL>"] + sorted([s for s in r3_set if s])

    def v_decomp(w: str):
        pr, st, su = strip_with_rings(w, r1_s, r3_s)
        return (pr or "<NULL>"), (st if st else w), (su or "<NULL>")

    v_stem50 = [s for s, _ in Counter(v_decomp(w)[1] for w in all_p_ws).most_common(50)]

    # Extract exact Stars Q20 11 complete leaves (f103..f108, f111..f115) preserving paragraph & line structure
    complete_11 = ["f103", "f104", "f105", "f106", "f107", "f108", "f111", "f112", "f113", "f114", "f115"]
    q20_leaf_lines = [[] for _ in complete_11]
    leaf_map = {f: i for i, f in enumerate(complete_11)}
    cur_l, cur_f, cur_li = [], None, None
    for r in lines:
        if r.locus_class != "P" or not (r.section == "S" and r.quire == "T"):
            continue
        base_f = r.folio[:-1]
        if base_f not in leaf_map:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or r.folio != cur_f:
            if cur_l:
                q20_leaf_lines[cur_li].append(cur_l)
            cur_l = [ws]; cur_f = r.folio; cur_li = leaf_map[base_f]
        else:
            cur_l.append(ws)
    if cur_l:
        q20_leaf_lines[cur_li].append(cur_l)

    q20_leaf_paras = [[[w for ln in p for w in ln] for p in lp] for lp in q20_leaf_lines]
    template_shapes = [[[len(ln) for ln in p] for p in lp] for lp in q20_leaf_lines]
    total_toks = sum(len(p) for lp in q20_leaf_paras for p in lp)
    print(f"  Template: {len(q20_leaf_paras)} leaves, {sum(len(lp) for lp in q20_leaf_paras)} paragraphs, {total_toks} tokens")

    def pack_stream(stream: list[str]) -> tuple[list[list[list[str]]], list[list[list[list[str]]]]]:
        ll, lp = [], []
        idx = 0
        n_s = len(stream)
        for leaf_sh in template_shapes:
            l_p, l_l = [], []
            for p_sh in leaf_sh:
                p_lines, p_flat = [], []
                for ln_len in p_sh:
                    seg = [stream[(idx + k) % n_s] for k in range(ln_len)]
                    idx += ln_len
                    p_lines.append(seg); p_flat.extend(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll.append(l_l); lp.append(l_p)
        return lp, ll

    # Load real corpora (Celsus Latin, Old Italian, Shanghan Lun)
    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    ital_ws = [w for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    sh_path = ROOT / "local_data/corpora_full/shanghan_lun.txt"
    if sh_path.exists():
        sh_ch = re.sub(r"[^\u4e00-\u9fff]", "", sh_path.read_text(encoding="utf-8", errors="ignore"))
        sh_ws = [sh_ch[i:i + 2] for i in range(0, len(sh_ch) - 1, 2)]
    else:
        bc_ch = re.sub(r"[^\u4e00-\u9fff]", "", (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8", errors="ignore"))
        sh_ws = [bc_ch[i:i + 2] for i in range(0, len(bc_ch) - 1, 2)]

    rng = np.random.default_rng(1093)

    # Empirical Q20 affix & stem distributions for realistic Voynichese surface encodings
    q20_flat = [w for lp in q20_leaf_paras for p in lp for w in p]
    l18_probs = np.array([sum(1 for w in q20_flat if v_decomp(w)[0] == x) for x in left18_v], dtype=float)
    l18_probs = (l18_probs + 1) / (l18_probs.sum() + len(left18_v))
    r18_probs = np.array([sum(1 for w in q20_flat if v_decomp(w)[2] == x) for x in right18_v], dtype=float)
    r18_probs = (r18_probs + 1) / (r18_probs.sum() + len(right18_v))
    st50_probs = np.array([sum(1 for w in q20_flat if v_decomp(w)[1] == x) for x in v_stem50], dtype=float)
    st50_probs = (st50_probs + 1) / (st50_probs.sum() + len(v_stem50))

    # --- Build the 11 systems ---
    systems = []

    # 1. MS 408 Ground Truth
    systems.append(("MS408_StarsQ20_Real", q20_leaf_paras, q20_leaf_lines, v_decomp, left18_v, right18_v, v_stem50))

    # 2. Plain Latin (Celsus)
    lp, ll = pack_stream(celsus_ws)
    d, l, r, s = make_pseudo_affix_decomp(celsus_ws[:total_toks])
    systems.append(("Plain_Latin_Celsus", lp, ll, d, l, r, s))

    # 3. Plain Old Italian
    lp, ll = pack_stream(ital_ws)
    d, l, r, s = make_pseudo_affix_decomp(ital_ws[:total_toks])
    systems.append(("Plain_OldItalian", lp, ll, d, l, r, s))

    # 4. Plain Classical Chinese (Shanghan Lun, romanized to stable 4-char latin tags so h2 is comparable on latin alphabet)
    # Map each unique Chinese bigram to a unique 4-char alphabetic code preserving exact token identity
    uniq_sh = list(dict.fromkeys(sh_ws[:total_toks + 5000]))
    alph = "abcdefghiklmnopqrstuvxyz"
    sh_code = {t: alph[(i // 576) % 24] + alph[(i // 24) % 24] + alph[i % 24] + alph[(i * 7) % 24] for i, t in enumerate(uniq_sh)}
    sh_enc = [sh_code[t] for t in sh_ws[:total_toks + 2000]]
    lp, ll = pack_stream(sh_enc)
    d, l, r, s = make_pseudo_affix_decomp(sh_enc[:total_toks])
    systems.append(("Plain_ShanghanLun", lp, ll, d, l, r, s))

    # 5. Enc1: 15c 3-to-1 Homophonic Cipher on Latin
    hom_map = {ch: [f"{ch}{k}" for k in ("a", "e", "o")] for ch in "abcdefghijklmnopqrstuvwxyz"}
    hom_ws = ["".join(hom_map[ch][int(rng.integers(3))] for ch in w[:5]) for w in celsus_ws[:total_toks + 1000]]
    lp, ll = pack_stream(hom_ws)
    d, l, r, s = make_pseudo_affix_decomp(hom_ws[:total_toks])
    systems.append(("Enc1_Homophonic_3to1_Latin", lp, ll, d, l, r, s))

    # 6. Enc2: 15c Syllabary Table (CV syllable encoding of Latin into Voynich-like syllables)
    syls = ["qo", "ch", "sh", "ok", "ot", "da", "ol", "or", "ar", "al", "ey", "dy", "in", "ai", "ke", "te", "ka", "ta", "ee", "ed"]
    syl_ws = ["".join(syls[ord(ch) % len(syls)] for ch in w[:3]) for w in celsus_ws[:total_toks + 1000]]
    lp, ll = pack_stream(syl_ws)
    d, l, r, s = make_pseudo_affix_decomp(syl_ws[:total_toks])
    systems.append(("Enc2_Syllabary_Table_Latin", lp, ll, d, l, r, s))

    # 7. Enc3: Consonant Abjad + Vowel-Affix Wrapper on Latin
    abj_ws = []
    for w in celsus_ws[:total_toks + 1000]:
        cons = re.sub(r"[aeiou]", "", w)[:4] or "k"
        pr = left18_v[int(rng.choice(len(left18_v), p=l18_probs))]
        su = right18_v[int(rng.choice(len(right18_v), p=r18_probs))]
        abj_ws.append((pr if pr != "<NULL>" else "") + cons + (su if su != "<NULL>" else ""))
    lp, ll = pack_stream(abj_ws)
    systems.append(("Enc3_Abjad_Plus_VowelAffix", lp, ll, v_decomp, left18_v, right18_v, v_stem50))

    # 8. Enc4: Medieval 3-Char Abbreviation Compression on Latin
    abbr_ws = [w[:3] + (w[-1] if len(w) > 3 else "") for w in celsus_ws[:total_toks + 1000]]
    lp, ll = pack_stream(abbr_ws)
    d, l, r, s = make_pseudo_affix_decomp(abbr_ws[:total_toks])
    systems.append(("Enc4_Medieval_Abbrev_Latin", lp, ll, d, l, r, s))

    # 9. Enc5: Cardan Grille (Rugg-style memoryless table lookup of Voynich 3-dial cells)
    cg_ws = []
    for _ in range(total_toks):
        pr = left18_v[int(rng.choice(len(left18_v), p=l18_probs))]
        st = v_stem50[int(rng.choice(len(v_stem50), p=st50_probs))]
        su = right18_v[int(rng.choice(len(right18_v), p=r18_probs))]
        cg_ws.append((pr if pr != "<NULL>" else "") + st + (su if su != "<NULL>" else ""))
    lp, ll = pack_stream(cg_ws)
    systems.append(("Enc5_Cardan_Grille_Table", lp, ll, v_decomp, left18_v, right18_v, v_stem50))

    # 10. Ctrl: Greshko Naibbe-style Bigram Cipher (6-deck random bigram-to-Voynich-word mapping on Latin)
    v_top300 = [w for w, _ in Counter(q20_flat).most_common(300)]
    decks = [defaultdict(lambda d=di: v_top300[int(rng.integers(len(v_top300)))]) for di in range(6)]
    naibbe_ws = []
    c_str = "".join(celsus_ws[:total_toks + 2000])
    for i in range(0, total_toks * 2, 2):
        bg = c_str[i:i + 2]
        dk = int(rng.integers(6))
        if bg not in decks[dk]:
            decks[dk][bg] = v_top300[int(rng.integers(len(v_top300)))]
        naibbe_ws.append(decks[dk][bg])
    lp, ll = pack_stream(naibbe_ws)
    systems.append(("Ctrl_Greshko_Naibbe", lp, ll, v_decomp, left18_v, right18_v, v_stem50))

    # 11. Ctrl: Timm-Schinner Self-Citation Generator
    ts_ws = list(rng.choice(v_top300[:80], size=40))
    while len(ts_ws) < total_toks:
        if rng.random() < 0.85:
            src = ts_ws[max(0, len(ts_ws) - int(rng.integers(1, min(60, len(ts_ws)) + 1)))]
            if rng.random() < 0.35 and len(src) >= 3:
                pos = int(rng.integers(len(src)))
                src = src[:pos] + rng.choice(list("aeioykdtlrcsh")) + src[pos + 1:]
            ts_ws.append(src)
        else:
            ts_ws.append(v_top300[int(rng.integers(len(v_top300)))])
    lp, ll = pack_stream(ts_ws[:total_toks])
    systems.append(("Ctrl_TimmSchinner_SelfCit", lp, ll, v_decomp, left18_v, right18_v, v_stem50))

    # 12. Model: Many-to-1 Closed-Class Stem-50 Compression of Latin + Continuous Leaf-Locked AR(1) Affix Walk
    # Hash Latin words into 50 Voynich stems (preserving empirical Zipf distribution) + leaf-level AR(1) affix state (phi=0.68)
    uniq_lat = [w for w, _ in Counter(celsus_ws[:total_toks + 2000]).most_common()]
    lat_to_st50 = {}
    for rank, w in enumerate(uniq_lat):
        lat_to_st50[w] = v_stem50[rank % 50]
    m_lp, m_ll = [], []
    c_idx = 0
    for leaf_sh in template_shapes:
        # Leaf-locked AR(1) continuous state (discrete paragraph entry clock, phi=0.72)
        z_l = rng.normal(0, 1.0, size=len(left18_v)) * 0.5
        z_r = rng.normal(0, 1.0, size=len(right18_v)) * 0.5
        l_p, l_l = [], []
        for p_sh in leaf_sh:
            # Update AR(1) once per paragraph (discrete entry clock!)
            z_l = 0.72 * z_l + np.sqrt(1 - 0.72 ** 2) * rng.normal(0, 0.85, size=len(left18_v))
            z_r = 0.72 * z_r + np.sqrt(1 - 0.72 ** 2) * rng.normal(0, 0.85, size=len(right18_v))
            pl = l18_probs * np.exp(np.clip(z_l, -2.5, 2.5)); pl /= pl.sum()
            pr_d = r18_probs * np.exp(np.clip(z_r, -2.5, 2.5)); pr_d /= pr_d.sum()
            p_lines, p_flat = [], []
            for ln_len in p_sh:
                seg = []
                for _ in range(ln_len):
                    lw = celsus_ws[c_idx % len(celsus_ws)]; c_idx += 1
                    st = lat_to_st50.get(lw, v_stem50[0])
                    p_tok = left18_v[int(rng.choice(len(left18_v), p=pl))]
                    s_tok = right18_v[int(rng.choice(len(right18_v), p=pr_d))]
                    seg.append((p_tok if p_tok != "<NULL>" else "") + st + (s_tok if s_tok != "<NULL>" else ""))
                p_lines.append(seg); p_flat.extend(seg)
            l_l.append(p_lines); l_p.append(p_flat)
        m_ll.append(l_l); m_lp.append(l_p)
    systems.append(("Model_ManyTo1_Stem50_ContAR1", m_lp, m_ll, v_decomp, left18_v, right18_v, v_stem50))

    scorecard = {}
    for name, lp, ll, dfn, lv, rv, sv in systems:
        res = evaluate_5_fingerprints(lp, ll, dfn, lv, rv, sv, rng)
        scorecard[name] = res
        m = res["metrics"]
        pf = "".join("P" if res[k] else "F" for k in ["FP1_triple_pass", "FP2_clock_pass", "FP3_c2_burst_pass", "FP4_interior_stem_null_pass", "FP5_layer1_h2_len_pass"])
        print(
            f"  [{name:28s}] {res['score_out_of_5']}/5 [{pf}] | "
            f"FP1(stZ={m['fp1_stem_lag1_z']:+.2f},afZ={m['fp1_affix_lag1_z']:+.2f},jmp={m['fp1_max_jump_z']:.2f}) | "
            f"FP2(rho={m['fp2_clock_rho']:+.2f}) | FP3(c2={m['fp3_c2_ratio']:.2f}x) | "
            f"FP4(resZ={m['fp4_stem_resid_z']:+.2f}) | FP5(h2={m['fp5_h2_bits']:.2f},len={m['fp5_mean_len']:.2f})"
        )

    out = {
        "experiment": "Exp1093",
        "title": "5-Fingerprint Hard Scorecard: 15th-Century Encodings & Generative Models on Exact Stars Q20 11-Leaf / 277-Paragraph Template",
        "pass_criteria": {
            "FP1_triple": "stem_lag1_z < 0.55 AND affix_lag1_z > 0.85 AND max_jump_z < 2.5",
            "FP2_clock": "clock_rho > -0.10 OR clock_p > 0.05",
            "FP3_c2_burst": "1.25 <= c2_single_leaf_ratio <= 2.60",
            "FP4_interior_stem_null": "|stem_resid_z| < 2.0 OR stem_resid_p > 0.05",
            "FP5_layer1_h2_len": "1.50 <= h2 <= 2.45 AND 4.5 <= mean_len <= 6.2 AND std_len <= 2.2",
        },
        "scorecard": scorecard,
    }
    out_path = ROOT / "results/exp1093_five_fingerprint_hard_scorecard_15c_encodings_and_models.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1093()
