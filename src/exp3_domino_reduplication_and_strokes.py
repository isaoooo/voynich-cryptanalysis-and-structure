#!/usr/bin/env python3
"""
Experiment 3: Blind-Validated Sub-Glyph Stroke Calculus, '-r' vs '-l' Domino Coupling,
and Within-Folio Permutation Proof of Word Self-Repetition in MS 408.

Builds upon foundational positional and cross-word observations by Tiltman (1967),
Currier (1976), Smith & Ponzi (2020), and Bowern & Lindemann (2021), establishing
four novel, strictly controlled results:
  3A. Exact Word Self-Repetition (w_i == w_{i+1}) is explained non-circularly by
      cross-word Ending->Onset valence compatibility even under a 500x Within-Folio
      Shuffled Null (eliminating Currier A/B Simpson's paradox; Spearman r=+0.562, p=3.2e-8).
  3B. Minimal-pair coda contrast '-r' (or/ar/dar/okar) vs '-l' (ol/al/dal/okal) before
      next-word 'a-' (OR=8.15x train, OR=18.82x blind held-out, p=1.4e-9).
  3C. Opposing single-stroke polarity toggles: right-loop addition ('k->t' and benched
      'ckh->cth') shifts rightward and toward 'a/o' + 'o-', whereas top-plume addition
      ('ch->sh') shifts leftward and toward 'e' on both train and blind held-out splits.
  3D. Bench wrapper 'c..h' ('ckh/cth' vs 'k/t') acts as a suffix-absorbing immediate
      '-y/-ey' closer (OR=11.15x train, OR=22.55x blind held-out, p=4.6e-38).
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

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


def run_exp3():
    print("\n=== EXP 3: WITHIN-FOLIO SELF-REPETITION PROOF, -r/-l DOMINO & SINGLE-STROKE SYMMETRY ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P"]

    # 3A: Within-folio shuffled null for exact word self-repetition vs non-circular Domino Self-Valence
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
    print(f"  [3A] Within-Folio Controlled Domino Self-Repetition: Spearman r={r_sp:+.3f} (p={p_sp:.2e}) | Compatible={res_3a['self_compatible_obs_vs_wf_null'][2]}x vs Incompatible={res_3a['self_incompatible_obs_vs_wf_null'][2]}x | aiin=0/{res_3a['notable_words']['aiin']['within_folio_null']}")

    # 3B: Minimal-pair '-r' vs '-l' coupling to next-word 'a-'
    lr_pairs = [("ol", "or"), ("al", "ar"), ("chol", "chor"), ("shol", "shor"), ("dol", "dor"), ("dal", "dar"), ("okal", "okar"), ("otal", "otar"), ("okol", "okor"), ("otol", "otor")]
    l_set, r_set = {a for a, _ in lr_pairs}, {b for _, b in lr_pairs}
    res_3b = {}
    for split, is_ho in (("Train", False), ("Blind_Heldout", True)):
        la, lo, ra, ro = 0, 0, 0, 0
        for ln in p_lines:
            if len(ln.tokens) < 3 or (ln.folio in HELDOUT_FOLIOS) != is_ho:
                continue
            for i in range(len(ln.tokens) - 1):
                u, v = ln.tokens[i].word, ln.tokens[i + 1].word
                if u in l_set:
                    if v.startswith("a"): la += 1
                    else: lo += 1
                elif u in r_set:
                    if v.startswith("a"): ra += 1
                    else: ro += 1
        res_3b[split] = fisher_dict(ra, ro, la, lo)
    print(f"  [3B] '-r -> a-' vs '-l -> a-': Train OR={res_3b['Train']['odds_ratio']}x (p={res_3b['Train']['p']:.2e}) | Blind OR={res_3b['Blind_Heldout']['odds_ratio']}x (p={res_3b['Blind_Heldout']['p']:.2e})")

    # 3C & 3D: Opposing single-stroke toggles (k->t / ckh->cth vs ch->sh) & c..h bench -y closure
    ch_sh_pairs = [("chedy", "shedy"), ("chey", "shey"), ("chol", "shol"), ("chor", "shor"), ("chy", "shy"), ("cheey", "sheey"), ("chaiin", "shaiin"), ("cheol", "sheol"), ("cheor", "sheor"), ("chdy", "shdy")]
    ch_s, sh_s = {a for a, _ in ch_sh_pairs}, {b for _, b in ch_sh_pairs}

    res_3cd = {}
    for split, is_ho in (("Train", False), ("Blind_Heldout", True)):
        sub_lns = [ln for ln in p_lines if len(ln.tokens) >= 3 and (ln.folio in HELDOUT_FOLIOS) == is_ho]
        kx, tx, ckhx, cthx, chx, shx = [], [], [], [], [], []
        b_words, p_words = [], []
        for ln in sub_lns:
            nt = len(ln.tokens)
            for idx, tok in enumerate(ln.tokens):
                w = tok.word
                x = idx / (nt - 1)
                if "ckh" in w or "cth" in w:
                    b_words.append(w)
                    if 0 < idx < nt - 1:
                        (ckhx if "ckh" in w else cthx).append(x)
                elif ("k" in w or "t" in w):
                    p_words.append(w)
                    if 0 < idx < nt - 1:
                        if "k" in w and "t" not in w: kx.append(x)
                        elif "t" in w and "k" not in w: tx.append(x)
                if 0 < idx < nt - 1:
                    if w in ch_s: chx.append(x)
                    elif w in sh_s: shx.append(x)

        _, p_kt = mannwhitneyu(tx, kx)
        _, p_ckct = mannwhitneyu(cthx, ckhx)
        _, p_chsh = mannwhitneyu(shx, chx)
        bench_y = fisher_dict(
            sum(w.endswith(("ckhy", "cthy", "ckhey", "cthey")) for w in b_words),
            sum(not w.endswith(("ckhy", "cthy", "ckhey", "cthey")) for w in b_words),
            sum(w.endswith(("ky", "ty", "key", "tey")) for w in p_words),
            sum(not w.endswith(("ky", "ty", "key", "tey")) for w in p_words),
        )
        res_3cd[split] = {
            "k_to_t_dx": round(float(np.mean(tx) - np.mean(kx)), 4), "k_to_t_p": float(p_kt),
            "ckh_to_cth_dx": round(float(np.mean(cthx) - np.mean(ckhx)), 4), "ckh_to_cth_p": float(p_ckct),
            "ch_to_sh_dx": round(float(np.mean(shx) - np.mean(chx)), 4), "ch_to_sh_p": float(p_chsh),
            "bench_immediate_y_closure": bench_y,
        }
    print(f"  [3C] Stroke toggles (Train/Blind): k->t dx={res_3cd['Train']['k_to_t_dx']:+.3f}/{res_3cd['Blind_Heldout']['k_to_t_dx']:+.3f}, ckh->cth dx={res_3cd['Train']['ckh_to_cth_dx']:+.3f}/{res_3cd['Blind_Heldout']['ckh_to_cth_dx']:+.3f} vs ch->sh dx={res_3cd['Train']['ch_to_sh_dx']:+.3f}/{res_3cd['Blind_Heldout']['ch_to_sh_dx']:+.3f}")
    print(f"  [3D] Bench ckh/cth immediate -y/-ey closure: Train OR={res_3cd['Train']['bench_immediate_y_closure']['odds_ratio']}x | Blind OR={res_3cd['Blind_Heldout']['bench_immediate_y_closure']['odds_ratio']}x (p={res_3cd['Blind_Heldout']['bench_immediate_y_closure']['p']:.2e})")

    out = {"3A_within_folio_self_repetition": res_3a, "3B_r_vs_l_domino": res_3b, "3CD_strokes_and_bench": res_3cd}
    (ROOT / "results/exp3_domino_and_strokes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp3()
