#!/usr/bin/env python3
"""
Experiment 81: Quire 20 (`$Q=T`, Starred Recipes, Scribe 3) Inter-Singulion Drift Decomposition —
Thematic Rare-Stem Shift vs. Chronological Scribal Orthographic Micro-Habits.

In `exp77B`, disjoint split-vocabulary cross-validation across the `6! = 720` permutations of
Quire 20's `6` intact 4-page singulions (`f103–f116`, all written by Scribe 3 in Currier B)
revealed a strong inter-singulion ordering landscape (`Spearman r = +0.6328, p = 8.0e-82`),
contrasting sharply with sheet independence in Herbal Scribe-1 (`r = -0.0250`).

This experiment decomposes Quire 20's inter-sheet gradation into two physically distinct sources,
validated out-of-sample by splitting every folio horizontally into **Top-Half Lines** vs.
**Bottom-Half Lines** (`zero shared lines`):
  [81A] View 1 — Pure Rare/Medium Peeled-Stem Lexical Content (`2 <= count_Q20 <= 25`, affixes stripped):
    - Tests whether recipe subject-matter vocabulary shifts smoothly across the 6 singulions.
  [81B] View 2 — Pure Scribe-3 Closed-Class Orthographic & Allomorphic Micro-Habits (`12` rates):
    - Computes 12 non-topical scribal habit indicators (`-eedy/-edy` vowel doubling, `qo-/o-` prefix
      retention, `l-` prefix rate, narrow `,` gap rate, `-m` closing rate, `p/f` vs `t/k` gallows,
      mean word length, `ch/sh` ratio, `-aiin/-ain` ratio, `[x:y]` doubt rate, `d/s` onset ratio,
      exact repeat rate) to test whether Scribe 3's pen/spelling habits drifted chronologically
      from sheet to sheet AND agree between the left (`f103..108`) and conjoint right (`f111..116`)
      halves of the same physical parchment bifolium.
  [81C] Cross-View Synthesis (`Topic Landscape vs. Orthographic Landscape` across `720` Permutations).
"""
import itertools
import json
import math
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


def _parse_q20_raw_comma_and_doubt_rates(path: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Extracts per-folio narrow `,` separator rate and `[x:y]`/`?` reading-doubt rate on Quire 20 `@P` lines."""
    comma_cnt, sep_tot = Counter(), Counter()
    doubt_toks, all_toks = Counter(), Counter()
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ml = re.match(r"^<(f1(?:0[3-8]|1[1-6])[rv])\.([^,>]+),([^>]+)>\s*(.*)$", ln)
        if not ml:
            continue
        fol, _, ltag, body = ml.groups()
        if not re.sub(r"^[@+*=~&]+", "", ltag).startswith("P"):
            continue
        s = re.sub(r"<!.*?>|<[^>]*>", " ", body)
        clean_sep = re.sub(r"\s+", ".", s.strip(". ,"))
        segs = re.split(r"([.,])", clean_sep)
        rws = [w for w in segs[::2] if w]
        seps = segs[1::2]
        for sp in seps:
            sep_tot[fol] += 1
            if sp == ",":
                comma_cnt[fol] += 1
        for rw in rws:
            all_toks[fol] += 1
            if ("[" in rw) or ("?" in rw) or ("@" in rw):
                doubt_toks[fol] += 1
    c_rate = {f: comma_cnt[f] / max(sep_tot[f], 1) for f in all_toks}
    d_rate = {f: doubt_toks[f] / max(all_toks[f], 1) for f in all_toks}
    return c_rate, d_rate


def _compute_orthographic_habit_vec(lines_sub: list[tuple[bool, list[str]]], comma_r: float = 0.0, doubt_r: float = 0.0) -> np.ndarray:
    """Computes 12 closed-class orthographic/allomorphic habit rates independent of rare content stems."""
    toks = [w for _, ws in lines_sub for w in ws]
    n_tok = max(len(toks), 1)
    n_lines = max(len(lines_sub), 1)

    eedy = sum(1 for w in toks if w.endswith("eedy"))
    edy_eey = sum(1 for w in toks if w.endswith(("eedy", "edy", "eey")))
    qo = sum(1 for w in toks if w.startswith("qo"))
    qo_o = sum(1 for w in toks if w.startswith(("qo", "ok", "ot", "ol", "or")))
    l_pre = sum(1 for w in toks if len(w) >= 4 and w.startswith(("lch", "lsh", "lk", "lo", "ld")))
    end_m = sum(1 for _, ws in lines_sub if ws[-1].endswith(("m", "g")))
    p0_pf = sum(1 for is_ps, ws in lines_sub if is_ps and ws[0][0] in ("p", "f"))
    p0_gal = sum(1 for is_ps, ws in lines_sub if is_ps and ws[0][0] in ("p", "f", "t", "k"))
    mean_len = float(np.mean([len(w) for w in toks])) if toks else 5.0
    ch_c = sum(1 for w in toks if "ch" in w)
    sh_c = sum(1 for w in toks if "sh" in w)
    aiin_c = sum(1 for w in toks if w.endswith("aiin"))
    ain_tot = sum(1 for w in toks if w.endswith(("aiin", "ain")))
    d_init = sum(1 for w in toks if w.startswith("d"))
    ds_init = sum(1 for w in toks if w.startswith(("d", "s")))
    redup = sum(1 for _, ws in lines_sub for i in range(len(ws) - 1) if ws[i] == ws[i + 1])

    return np.array([
        eedy / max(edy_eey, 1),
        qo / max(qo_o, 1),
        l_pre / n_tok,
        comma_r,
        end_m / n_lines,
        p0_pf / max(p0_gal, 1),
        mean_len,
        ch_c / max(ch_c + sh_c, 1),
        aiin_c / max(ain_tot, 1),
        doubt_r,
        d_init / max(ds_init, 1),
        redup / max(n_tok - n_lines, 1),
    ], dtype=np.float64)


def _perm_scores_720(sim_6x6: np.ndarray) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    perms = list(itertools.permutations(range(6)))
    scores = np.array([sum(sim_6x6[p[i], p[i + 1]] for i in range(5)) / 5.0 for p in perms], dtype=np.float64)
    return scores, perms


def _norm_rows(M: np.ndarray) -> np.ndarray:
    Z = (M - M.mean(axis=0, keepdims=True)) / np.maximum(M.std(axis=0, keepdims=True), 1e-8)
    norms = np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    return Z / norms


def run_exp81() -> dict:
    print("=" * 72)
    print("EXP 81: QUIRE 20 SINGULION DRIFT DECOMPOSITION (TOPIC VS SCRIBE-3 HABITS)")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_all = [
        (l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens])
        for l in lines if l.locus_class == "P" and len(l.tokens) >= 2
    ]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(p_all)
    comma_rates, doubt_rates = _parse_q20_raw_comma_and_doubt_rates(ROOT / "data/ZL3b-n.txt")

    # 6 physical singulions in Quire 20 ($Q=T), ordered B=1..6
    singulions = [
        ("T.1_f103_f116", ["f103r", "f103v", "f116r", "f116v"]),
        ("T.2_f104_f115", ["f104r", "f104v", "f115r", "f115v"]),
        ("T.3_f105_f114", ["f105r", "f105v", "f114r", "f114v"]),
        ("T.4_f106_f113", ["f106r", "f106v", "f113r", "f113v"]),
        ("T.5_f107_f112", ["f107r", "f107v", "f112r", "f112v"]),
        ("T.6_f108_f111", ["f108r", "f108v", "f111r", "f111v"]),
    ]

    fol_lines = defaultdict(list)
    q20_stem_cnt = Counter()
    for l in lines:
        if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q") == "T":
            ws = [t.word for t in l.tokens]
            fol_lines[l.folio].append((bool(l.is_para_start_line), ws))
            for idx, w in enumerate(ws):
                st = peel_fn(w, bool(l.is_para_start_line and idx == 0), idx == len(ws) - 1)
                if len(st) >= 2:
                    q20_stem_cnt[st] += 1

    # Rare/medium topical stems (`2 <= count_Q20 <= 25`, excluding high-frequency closed-class operators!)
    rare_vocab = sorted([st for st, c in q20_stem_cnt.items() if 2 <= c <= 25])
    rv_idx = {st: i for i, st in enumerate(rare_vocab)}

    def _rare_tfidf_sim(doc_lines_list: list[list[tuple[bool, list[str]]]]) -> np.ndarray:
        M_tf = np.zeros((len(doc_lines_list), len(rare_vocab)), dtype=np.float64)
        df = np.zeros(len(rare_vocab), dtype=np.float64)
        for di, dlines in enumerate(doc_lines_list):
            cnt = Counter()
            for is_ps, ws in dlines:
                L = len(ws)
                for idx, w in enumerate(ws):
                    st = peel_fn(w, bool(is_ps and idx == 0), idx == L - 1)
                    j = rv_idx.get(st)
                    if j is not None:
                        cnt[j] += 1
            for j, v in cnt.items():
                M_tf[di, j] = 1.0 + math.log(v)
                df[j] += 1.0
        idf = np.log((len(doc_lines_list) + 1.0) / (df + 1.0)) + 1.0
        W = M_tf * idf[None, :]
        W_c = W - W.mean(axis=0, keepdims=True)
        norms = np.maximum(np.linalg.norm(W_c, axis=1, keepdims=True), 1e-12)
        Wn = W_c / norms
        return Wn @ Wn.T

    # Split every folio into Top-Half lines vs Bottom-Half lines (`zero shared lines`)
    sing_top_lines, sing_bot_lines, sing_all_lines = [], [], []
    sing_left_leaf_lines, sing_right_leaf_lines = [], []
    ortho_top, ortho_bot, ortho_all = [], [], []
    ortho_left, ortho_right = [], []

    for sname, fls in singulions:
        top_l, bot_l, all_l = [], [], []
        c_vals, d_vals = [], []
        for f in fls:
            flns = fol_lines[f]
            if not flns:
                continue
            mid = len(flns) // 2
            top_l.extend(flns[:mid])
            bot_l.extend(flns[mid:])
            all_l.extend(flns)
            c_vals.append(comma_rates.get(f, 0.0))
            d_vals.append(doubt_rates.get(f, 0.0))
        sing_top_lines.append(top_l)
        sing_bot_lines.append(bot_l)
        sing_all_lines.append(all_l)

        mc, md = float(np.mean(c_vals)), float(np.mean(d_vals))
        # Compute Top-Half vs Bottom-Half orthographic habits (excluding folio-global comma/doubt in split-half so zero leakage!)
        ortho_top.append(_compute_orthographic_habit_vec(top_l, 0.0, 0.0))
        ortho_bot.append(_compute_orthographic_habit_vec(bot_l, 0.0, 0.0))
        ortho_all.append(_compute_orthographic_habit_vec(all_l, mc, md))

        # Left physical leaf (f103..108) vs Conjoint Right physical leaf (f111..116)
        l_fls, r_fls = fls[:2], fls[2:]
        ll = [x for f in l_fls for x in fol_lines[f]]
        rl = [x for f in r_fls for x in fol_lines[f]]
        sing_left_leaf_lines.append(ll)
        sing_right_leaf_lines.append(rl)
        ortho_left.append(_compute_orthographic_habit_vec(ll, float(np.mean([comma_rates.get(f, 0.0) for f in l_fls])), float(np.mean([doubt_rates.get(f, 0.0) for f in l_fls]))))
        ortho_right.append(_compute_orthographic_habit_vec(rl, float(np.mean([comma_rates.get(f, 0.0) for f in r_fls])), float(np.mean([doubt_rates.get(f, 0.0) for f in r_fls]))))

    # [81A] View 1: Rare-Stem Topic 720-Perm Split-Half Validation
    sim_topic_top = _rare_tfidf_sim(sing_top_lines)
    sim_topic_bot = _rare_tfidf_sim(sing_bot_lines)
    sim_topic_all = _rare_tfidf_sim(sing_all_lines)
    sc_top_topic, perms = _perm_scores_720(sim_topic_top)
    sc_bot_topic, _ = _perm_scores_720(sim_topic_bot)
    sc_all_topic, _ = _perm_scores_720(sim_topic_all)
    r_topic_splithalf, p_topic_splithalf = spearmanr(sc_top_topic, sc_bot_topic)
    best_top_t = int(np.argmax(sc_top_topic))
    best_bot_t = int(np.argmax(sc_bot_topic))
    oos_topic_delta = 0.5 * ((sc_bot_topic[best_top_t] - sc_bot_topic[0]) + (sc_top_topic[best_bot_t] - sc_top_topic[0]))

    # [81B] View 2: Scribe-3 Orthographic Habits 720-Perm Split-Half Validation
    # Drop the 2 zeroed folio-level slots (indices 3, 9) for pure line-split Top vs Bottom
    active_cols = [0, 1, 2, 4, 5, 6, 7, 8, 10, 11]
    O_top = _norm_rows(np.array(ortho_top)[:, active_cols])
    O_bot = _norm_rows(np.array(ortho_bot)[:, active_cols])
    O_all = _norm_rows(np.array(ortho_all))
    sim_ortho_top = O_top @ O_top.T
    sim_ortho_bot = O_bot @ O_bot.T
    sim_ortho_all = O_all @ O_all.T
    sc_top_ortho, _ = _perm_scores_720(sim_ortho_top)
    sc_bot_ortho, _ = _perm_scores_720(sim_ortho_bot)
    sc_all_ortho, _ = _perm_scores_720(sim_ortho_all)
    r_ortho_splithalf, p_ortho_splithalf = spearmanr(sc_top_ortho, sc_bot_ortho)
    best_top_o = int(np.argmax(sc_top_ortho))
    best_bot_o = int(np.argmax(sc_bot_ortho))
    oos_ortho_delta = 0.5 * ((sc_bot_ortho[best_top_o] - sc_bot_ortho[0]) + (sc_top_ortho[best_bot_o] - sc_top_ortho[0]))

    # Conjoint Left-Leaf vs Right-Leaf Orthographic Concordance across the 6 Singulions
    habit_names = [
        "eedy_vowel_doubling_share", "qo_prefix_share", "l_prefix_rate", "narrow_comma_rate",
        "line_end_m_rate", "para_pf_gallows_share", "mean_word_len", "ch_over_ch_sh_share",
        "aiin_double_i_share", "paleo_doubt_rate", "d_over_ds_onset_share", "adjacent_redup_rate",
    ]
    O_left_raw = np.array(ortho_left)
    O_right_raw = np.array(ortho_right)
    O_all_raw = np.array(ortho_all)

    habit_profiles = []
    for hi, hname in enumerate(habit_names):
        r_conjoint, _ = spearmanr(O_left_raw[:, hi], O_right_raw[:, hi])
        r_b_order, _ = spearmanr(np.arange(1, 7), O_all_raw[:, hi])
        habit_profiles.append({
            "habit": hname,
            "values_T1_to_T6": [round(float(v), 4) for v in O_all_raw[:, hi]],
            "left_vs_conjoint_right_leaf_spearman_r": round(float(r_conjoint), 4) if not np.isnan(r_conjoint) else 0.0,
            "quire_nesting_B1_to_B6_spearman_r": round(float(r_b_order), 4) if not np.isnan(r_b_order) else 0.0,
        })

    # [81C] Cross-View Alignment: Does Scribe-3 Orthographic Habit Drift Track Rare-Stem Recipe Topic Drift?
    r_cross_views, p_cross_views = spearmanr(sc_all_topic, sc_all_ortho)
    best_joint_idx = int(np.argmax(0.5 * sc_all_topic + 0.5 * sc_all_ortho))
    best_joint_order = [singulions[i][0] for i in perms[best_joint_idx]]

    print(f"\n[81A] View 1 — Rare/Medium Peeled-Stem Topic Drift ({len(rare_vocab)} stems, count 2..25):")
    print(f"  Top-Half <-> Bottom-Half 720-Perm Landscape r = {r_topic_splithalf:+.4f} (p={p_topic_splithalf:.3e}) | OOS Delta = {oos_topic_delta:+.4f}")
    print(f"\n[81B] View 2 — Scribe-3 Closed-Class Orthographic Micro-Habit Drift (12 features, zero rare stems):")
    print(f"  Top-Half <-> Bottom-Half 720-Perm Landscape r = {r_ortho_splithalf:+.4f} (p={p_ortho_splithalf:.3e}) | OOS Delta = {oos_ortho_delta:+.4f}")
    print(f"\n[81C] Cross-View Alignment (Rare-Stem Topic vs. Scribe-3 Orthography across 720 Permutations):")
    print(f"  Topic <-> Orthography 720-Perm Spearman r = {r_cross_views:+.4f} (p={p_cross_views:.3e})")
    print(f"  Joint Best Singulion Trajectory: {' -> '.join(best_joint_order)}")

    out = {
        "81A_rare_stem_topic_drift": {
            "n_rare_medium_stems_2_to_25": len(rare_vocab),
            "top_vs_bottom_half_720perm_spearman_r": round(float(r_topic_splithalf), 4),
            "top_vs_bottom_half_p": float(p_topic_splithalf),
            "out_of_sample_delta_over_current": round(float(oos_topic_delta), 4),
            "best_topic_singulion_order": [singulions[i][0] for i in perms[int(np.argmax(sc_all_topic))]],
        },
        "81B_scribe3_orthographic_habit_drift": {
            "n_closed_class_features": 12,
            "top_vs_bottom_half_720perm_spearman_r": round(float(r_ortho_splithalf), 4),
            "top_vs_bottom_half_p": float(p_ortho_splithalf),
            "out_of_sample_delta_over_current": round(float(oos_ortho_delta), 4),
            "best_orthographic_singulion_order": [singulions[i][0] for i in perms[int(np.argmax(sc_all_ortho))]],
            "per_habit_singulion_profiles": habit_profiles,
        },
        "81C_topic_vs_orthography_cross_view_alignment": {
            "landscape_720perm_spearman_r": round(float(r_cross_views), 4),
            "landscape_720perm_p": float(p_cross_views),
            "best_joint_singulion_trajectory": best_joint_order,
        },
    }
    out_path = ROOT / "results/exp81_quire20_drift_decomposition.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp81()
