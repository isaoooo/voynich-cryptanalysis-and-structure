#!/usr/bin/env python3
"""
Experiment 3: Folio-Clustered, Exhaustive Minimal-Pair & Multiple-Testing Controlled
Verification of Word Self-Repetition, Domino Coupling, and Sub-Glyph Stroke Symmetry.

Addresses non-independence (folio/line clustering) and hypothesis-selection bias via:
  1. 500x Within-Folio Shuffled Null for exact adjacent word reduplication (eliminating
     Currier A/B dialect clustering / Simpson's paradox).
  2. Zero-handpicking exhaustive extraction of ALL minimal pairs in ZL3b-n.txt:
       - All 342 attested (X+'r', X+'l') minimal pairs
       - All 288 attested ('ch'+Y, 'sh'+Y) minimal pairs
  3. Folio-Clustered Paired Wilcoxon Signed-Rank Tests + 5,000x Folio-Block Bootstrap
     95% Confidence Intervals (treating each folio as an independent cluster).
  4. Exhaustive 280-hypothesis scan across all C(8,2)=28 coda pairs x 10 initial classes
     with strict Familywise Bonferroni correction (p_Bonf = 280 * p_raw).
"""
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

HELDOUT_FOLIOS = {"f107r", "f111r", "f77v", "f82r", "f19r", "f33r", "f39r", "f50v", "f88r", "f99v"}


def word_ending_class(w):
    for suf in ("eedy", "edy", "aiin", "oiin", "ain", "iin", "in", "dy", "ey", "hy", "ky", "ty", "ly", "ry", "sy", "y", "ol", "al", "or", "ar", "am", "m", "s", "o", "a"):
        if w.endswith(suf):
            if suf in ("hy", "ky", "ty", "ly", "ry", "sy", "ey"): return "-Xy/-ey"
            if suf in ("eedy", "edy"): return "-edy"
            if suf in ("aiin", "oiin", "ain", "iin", "in"): return "-in/-aiin"
            if suf in ("am", "m"): return "-m"
            if suf in ("ol", "al"): return "-l"
            if suf in ("or", "ar"): return "-r"
            return "-" + suf
    return "other"


def word_onset_class(w):
    for p in ("qo", "ch", "sh", "ok", "ot", "op", "of", "ck", "ct", "yk", "yt", "yc", "ys"):
        if w.startswith(p):
            if p in ("yk", "yt", "yc", "ys"): return "y-"
            if p in ("ok", "ot", "op", "of"): return "oK-"
            return p + "-"
    if w[0] in ("o", "d", "y", "s", "a", "l", "r", "k", "t", "p", "f"):
        if w[0] in ("k", "t"): return "K-"
        if w[0] in ("p", "f"): return "P-"
        return w[0] + "-"
    return "other"


def fisher_dict(a, b, c, d):
    odds, p = fisher_exact([[a, b], [c, d]])
    return {
        "rate1_pct": round(100.0 * a / max(a + b, 1), 2),
        "rate2_pct": round(100.0 * c / max(c + d, 1), 2),
        "counts": [int(a), int(b), int(c), int(d)],
        "odds_ratio": round(float(odds), 2) if not math.isinf(odds) else 999.0,
        "p": float(p),
    }


def folio_block_bootstrap_ci(diffs, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(diffs, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def run_exp3():
    print("\n=== EXP 3: FOLIO-CLUSTERED, EXHAUSTIVE MINIMAL-PAIR & BONFERRONI-CONTROLLED TESTS ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P"]
    vocab = Counter(t.word for ln in p_lines for t in ln.tokens)

    # ---------- 3A: Within-Folio Shuffled Null for Exact Word Self-Repetition ----------
    fol_lines = defaultdict(list)
    obs_rep, uni_all = Counter(), Counter()
    ec_cnt, oc_cnt, eo_cnt = Counter(), Counter(), Counter()
    tot_neq = 0
    for ln in p_lines:
        ws = [t.word for t in ln.tokens]
        fol_lines[ln.folio].append(ws)
        for w in ws:
            uni_all[w] += 1
        for i in range(len(ws) - 1):
            u, v = ws[i], ws[i + 1]
            if u == v:
                obs_rep[u] += 1
            else:
                ec, oc = word_ending_class(u), word_onset_class(v)
                ec_cnt[ec] += 1; oc_cnt[oc] += 1; eo_cnt[(ec, oc)] += 1; tot_neq += 1

    rng = np.random.default_rng(42)
    exp_wf = Counter()
    n_perm = 500
    for fol, lns in fol_lines.items():
        flat = [w for ws in lns for w in ws]
        lens = [len(ws) for ws in lns]
        if len(flat) < 5:
            continue
        arr = np.array(flat, dtype=object)
        loc = Counter()
        for _ in range(n_perm):
            rng.shuffle(arr)
            pos = 0
            for L in lens:
                for k in range(pos, pos + L - 1):
                    if arr[k] == arr[k + 1]:
                        loc[arr[k]] += 1
                pos += L
        for w, c in loc.items():
            exp_wf[w] += c / n_perm

    valences, wf_ratios = [], []
    comp_o, comp_e, inc_o, inc_e = 0, 0.0, 0, 0.0
    for w, _ in uni_all.most_common(120):
        if len(w) < 2 or exp_wf[w] < 0.25:
            continue
        ec, oc = word_ending_class(w), word_onset_class(w)
        val = (eo_cnt[(ec, oc)] / ec_cnt[ec]) / (oc_cnt[oc] / tot_neq)
        valences.append(val)
        wf_ratios.append(obs_rep[w] / exp_wf[w])
        if val >= 1.15:
            comp_o += obs_rep[w]; comp_e += exp_wf[w]
        elif val <= 0.75:
            inc_o += obs_rep[w]; inc_e += exp_wf[w]

    r_sp, p_sp = spearmanr(valences, wf_ratios)
    res_3a = {
        "spearman_r_within_folio_controlled": round(float(r_sp), 4),
        "spearman_p": float(p_sp),
        "self_compatible_obs_vs_wf_null": [int(comp_o), round(comp_e, 2), round(comp_o / comp_e, 2)],
        "self_incompatible_obs_vs_wf_null": [int(inc_o), round(inc_e, 2), round(inc_o / inc_e, 2)],
        "notable_words": {
            w: {"freq": uni_all[w], "obs_repeats": obs_rep[w], "within_folio_null": round(exp_wf[w], 2)}
            for w in ("qokeedy", "qokedy", "chol", "shol", "daiin", "aiin", "shey", "qokar")
        },
    }
    print(f"  [3A] Within-Folio Self-Repetition: Spearman r={r_sp:+.3f} (p={p_sp:.2e}) | Compatible={res_3a['self_compatible_obs_vs_wf_null'][2]}x vs Incompatible={res_3a['self_incompatible_obs_vs_wf_null'][2]}x")

    # ---------- 3B: Exhaustive All-342 (X+r, X+l) Minimal Pairs + 280-Hypothesis Bonferroni Scan ----------
    all_stems_rl = sorted({w[:-1] for w in vocab if len(w) >= 2 and w.endswith("r") and (w[:-1] + "l") in vocab})
    r_auto = {s + "r" for s in all_stems_rl}
    l_auto = {s + "l" for s in all_stems_rl}

    res_3b = {"n_exhaustive_minimal_pairs": len(all_stems_rl)}
    for split, is_ho in (("Train", False), ("Blind_Heldout", True)):
        la, lo, ra, ro = 0, 0, 0, 0
        for ln in p_lines:
            if len(ln.tokens) < 3 or (ln.folio in HELDOUT_FOLIOS) != is_ho:
                continue
            for i in range(len(ln.tokens) - 1):
                u, v = ln.tokens[i].word, ln.tokens[i + 1].word
                if u in l_auto:
                    if v.startswith("a"): la += 1
                    else: lo += 1
                elif u in r_auto:
                    if v.startswith("a"): ra += 1
                    else: ro += 1
        res_3b[split] = fisher_dict(ra, ro, la, lo)

    # Folio-clustered paired Wilcoxon across all folios with >=2 occurrences of both r_auto and l_auto
    by_fol_rl = defaultdict(lambda: [0, 0, 0, 0])
    for ln in p_lines:
        for i in range(len(ln.tokens) - 1):
            u, v = ln.tokens[i].word, ln.tokens[i + 1].word
            a = 1 if v.startswith("a") else 0
            if u in r_auto:
                by_fol_rl[ln.folio][0] += a; by_fol_rl[ln.folio][1] += 1
            elif u in l_auto:
                by_fol_rl[ln.folio][2] += a; by_fol_rl[ln.folio][3] += 1
    diffs_rl = [ra / nr - la / nl for (ra, nr, la, nl) in by_fol_rl.values() if nr >= 2 and nl >= 2]
    _, p_wilc_rl = wilcoxon(diffs_rl)
    res_3b["folio_clustered_wilcoxon"] = {
        "n_folios": len(diffs_rl),
        "folios_r_gt_l": int(sum(d > 0 for d in diffs_rl)),
        "folios_r_lt_l": int(sum(d < 0 for d in diffs_rl)),
        "mean_diff_pct": round(100.0 * float(np.mean(diffs_rl)), 2),
        "block_bootstrap_95ci_pct": [round(100.0 * x, 2) for x in folio_block_bootstrap_ci(diffs_rl)],
        "wilcoxon_p": float(p_wilc_rl),
    }

    # Exhaustive 280-hypothesis multiple-testing audit: ALL C(8,2)=28 final-char minimal-pair families x 10 next-word initial chars!
    FINAL_CHARS = ["y", "r", "l", "n", "s", "m", "d", "o"]
    INIT_CHARS = ["q", "o", "a", "c", "s", "d", "y", "l", "k", "t"]
    n_hypotheses = len(list(combinations(FINAL_CHARS, 2))) * len(INIT_CHARS)  # 28 * 10 = 280
    bonf_hits = []
    for c1, c2 in combinations(FINAL_CHARS, 2):
        stems = {w[:-1] for w in vocab if len(w) >= 2 and w.endswith(c1) and (w[:-1] + c2) in vocab}
        if len(stems) < 15:
            continue
        s1, s2 = {s + c1 for s in stems}, {s + c2 for s in stems}
        fol_counts = defaultdict(lambda: [Counter(), 0, Counter(), 0])
        for ln in p_lines:
            for i in range(len(ln.tokens) - 1):
                u, v = ln.tokens[i].word, ln.tokens[i + 1].word
                if u in s1:
                    fol_counts[ln.folio][0][v[0]] += 1; fol_counts[ln.folio][1] += 1
                elif u in s2:
                    fol_counts[ln.folio][2][v[0]] += 1; fol_counts[ln.folio][3] += 1
        valid_f = [fc for fc in fol_counts.values() if fc[1] >= 2 and fc[3] >= 2]
        if len(valid_f) < 25:
            continue
        for ic in INIT_CHARS:
            df = [fc[0][ic] / fc[1] - fc[2][ic] / fc[3] for fc in valid_f]
            if any(x != 0 for x in df):
                _, pw = wilcoxon(df)
                p_bonf = min(1.0, float(pw) * n_hypotheses)
                if p_bonf < 0.01:
                    bonf_hits.append({
                        "contrast": f"(-{c1} vs -{c2}) -> {ic}-",
                        "n_minimal_pairs": len(stems),
                        "n_folios": len(valid_f),
                        "mean_diff_pct": round(100.0 * float(np.mean(df)), 2),
                        "folio_wilcoxon_p": float(pw),
                        "bonferroni_280_p": float(p_bonf),
                    })
    bonf_hits.sort(key=lambda x: x["bonferroni_280_p"])
    res_3b["exhaustive_280_hypothesis_bonferroni_top8"] = bonf_hits[:8]
    print(f"  [3B] Exhaustive {len(all_stems_rl)} (-r,-l) pairs: Blind OR={res_3b['Blind_Heldout']['odds_ratio']}x | Folio-Clustered ({res_3b['folio_clustered_wilcoxon']['folios_r_gt_l']} vs {res_3b['folio_clustered_wilcoxon']['folios_r_lt_l']} fols) Wilcoxon p={p_wilc_rl:.2e} (280-test Bonferroni p={p_wilc_rl*280:.2e})")

    # ---------- 3C & 3D: Exhaustive All-288 (ch+Y, sh+Y) Pairs & Folio-Clustered Stroke/Bench Tests ----------
    all_stems_chsh = sorted({w[2:] for w in vocab if len(w) >= 3 and w.startswith("ch") and ("sh" + w[2:]) in vocab})
    ch_auto = {"ch" + s for s in all_stems_chsh}
    sh_auto = {"sh" + s for s in all_stems_chsh}

    res_3cd = {"n_exhaustive_ch_sh_minimal_pairs": len(all_stems_chsh)}
    for split, is_ho in (("Train", False), ("Blind_Heldout", True)):
        sub_lns = [ln for ln in p_lines if len(ln.tokens) >= 3 and (ln.folio in HELDOUT_FOLIOS) == is_ho]
        kx, tx, chx, shx, b_words, p_words = [], [], [], [], [], []
        for ln in sub_lns:
            nt = len(ln.tokens)
            for idx, tok in enumerate(ln.tokens):
                w = tok.word
                x = idx / (nt - 1)
                if "ckh" in w or "cth" in w:
                    b_words.append(w)
                elif "k" in w or "t" in w:
                    p_words.append(w)
                    if 0 < idx < nt - 1:
                        if "k" in w and "t" not in w: kx.append(x)
                        elif "t" in w and "k" not in w: tx.append(x)
                if 0 < idx < nt - 1:
                    if w in ch_auto: chx.append(x)
                    elif w in sh_auto: shx.append(x)
        _, p_kt = mannwhitneyu(tx, kx)
        _, p_chsh = mannwhitneyu(shx, chx)
        bench_y = fisher_dict(
            sum(w.endswith(("ckhy", "cthy", "ckhey", "cthey")) for w in b_words),
            sum(not w.endswith(("ckhy", "cthy", "ckhey", "cthey")) for w in b_words),
            sum(w.endswith(("ky", "ty", "key", "tey")) for w in p_words),
            sum(not w.endswith(("ky", "ty", "key", "tey")) for w in p_words),
        )
        res_3cd[split] = {
            "k_to_t_dx": round(float(np.mean(tx) - np.mean(kx)), 4), "k_to_t_p": float(p_kt),
            "ch_to_sh_all288_dx": round(float(np.mean(shx) - np.mean(chx)), 4), "ch_to_sh_all288_p": float(p_chsh),
            "bench_immediate_y_closure": bench_y,
        }

    # Folio-clustered paired Wilcoxon + Block Bootstrap for k->t, ch->sh (all 288 pairs), and bench -y closure
    fol_kx, fol_tx, fol_chx, fol_shx, fol_by, fol_py = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for ln in p_lines:
        nt = len(ln.tokens)
        if nt < 3:
            continue
        for idx, tok in enumerate(ln.tokens):
            w = tok.word; x = idx / (nt - 1)
            if "ckh" in w or "cth" in w:
                fol_by[ln.folio].append(1.0 if w.endswith(("ckhy", "cthy", "ckhey", "cthey")) else 0.0)
            elif "k" in w or "t" in w:
                fol_py[ln.folio].append(1.0 if w.endswith(("ky", "ty", "key", "tey")) else 0.0)
                if 0 < idx < nt - 1:
                    if "k" in w and "t" not in w: fol_kx[ln.folio].append(x)
                    elif "t" in w and "k" not in w: fol_tx[ln.folio].append(x)
            if 0 < idx < nt - 1:
                if w in ch_auto: fol_chx[ln.folio].append(x)
                elif w in sh_auto: fol_shx[ln.folio].append(x)

    d_kt = [np.mean(fol_tx[f]) - np.mean(fol_kx[f]) for f in sorted(fol_kx) if len(fol_kx[f]) >= 3 and len(fol_tx[f]) >= 3]
    d_cs = [np.mean(fol_shx[f]) - np.mean(fol_chx[f]) for f in sorted(fol_chx) if len(fol_chx[f]) >= 2 and len(fol_shx[f]) >= 2]
    d_by = [np.mean(fol_by[f]) - np.mean(fol_py[f]) for f in sorted(fol_by) if len(fol_by[f]) >= 2 and len(fol_py[f]) >= 3]

    res_3cd["folio_clustered_tests"] = {
        "k_to_t": {"n_folios": len(d_kt), "mean_dx": round(float(np.mean(d_kt)), 4), "ci95": folio_block_bootstrap_ci(d_kt), "wilcoxon_p": float(wilcoxon(d_kt)[1])},
        "ch_to_sh_all288": {"n_folios": len(d_cs), "mean_dx": round(float(np.mean(d_cs)), 4), "ci95": folio_block_bootstrap_ci(d_cs), "wilcoxon_p": float(wilcoxon(d_cs)[1])},
        "bench_y_closure": {"n_folios": len(d_by), "mean_diff_pct": round(100.0 * float(np.mean(d_by)), 2), "ci95_pct": [round(100.0 * c, 2) for c in folio_block_bootstrap_ci(d_by)], "wilcoxon_p": float(wilcoxon(d_by)[1])},
    }
    fc = res_3cd["folio_clustered_tests"]
    print(f"  [3C] Folio-Clustered Strokes: k->t dx={fc['k_to_t']['mean_dx']:+.4f} (p={fc['k_to_t']['wilcoxon_p']:.2e}, n={fc['k_to_t']['n_folios']} fols) vs ch->sh(all 288 pairs) dx={fc['ch_to_sh_all288']['mean_dx']:+.4f} (p={fc['ch_to_sh_all288']['wilcoxon_p']:.2e}, n={fc['ch_to_sh_all288']['n_folios']} fols)")
    print(f"  [3D] Folio-Clustered Bench -y closure: +{fc['bench_y_closure']['mean_diff_pct']}% (p={fc['bench_y_closure']['wilcoxon_p']:.2e}, n={fc['bench_y_closure']['n_folios']} fols)")

    out = {"3A_within_folio_self_repetition": res_3a, "3B_r_vs_l_and_bonferroni280": res_3b, "3CD_strokes_and_bench": res_3cd}
    (ROOT / "results/exp3_domino_and_strokes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp3()
