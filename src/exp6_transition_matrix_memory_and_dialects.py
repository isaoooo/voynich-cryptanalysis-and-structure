#!/usr/bin/env python3
"""
Experiment 6: Within-Folio Line-Position-Stratified Ending->Onset Transition Matrix,
Multi-Step Memory Decay (Lag 1 vs. Lag 2 vs. Lag 3 with 2,000 Permutations),
Line-Zone Invariance, and Currier A vs. Currier B Dialect Universality.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class


END_CLASSES = ["-edy", "-Xy/-ey", "-y", "-dy", "-r", "-l", "-in/-aiin", "-s", "-o", "-m"]
ONS_CLASSES = ["qo-", "oK-", "o-", "ch-", "sh-", "a-", "d-", "l-", "y-", "s-"]


def mi_from_2d_counts(counts_2d: np.ndarray) -> float:
    n = float(counts_2d.sum())
    if n <= 0:
        return 0.0
    p_xy = counts_2d / n
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    denom = p_x * p_y
    nz = counts_2d > 0
    return float(np.sum(p_xy[nz] * np.log2(p_xy[nz] / denom[nz])))


def run_exp6():
    print("\n=== EXP 6: TRANSITION MATRIX, MULTI-STEP MEMORY (2,000 SHUFFLES) & CURRIER A/B UNIVERSALITY ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 4]

    e_all = END_CLASSES + ["other"]
    o_all = ONS_CLASSES + ["other"]
    e2i = {c: i for i, c in enumerate(e_all)}
    o2i = {c: i for i, c in enumerate(o_all)}
    Ke, Ko = len(e_all), len(o_all)

    # Map unique words to integer IDs once for fast 2,000x vectorized permutation
    uniq_words = sorted({t.word for ln in p_lines for t in ln.tokens})
    w2tid = {w: i for i, w in enumerate(uniq_words)}
    tok_e = np.array([e2i.get(word_ending_class(w), Ke - 1) for w in uniq_words], dtype=np.int32)
    tok_o = np.array([o2i.get(word_onset_class(w), Ko - 1) for w in uniq_words], dtype=np.int32)

    fol_lines = defaultdict(list)
    for ln in p_lines:
        fol_lines[ln.folio].append([w2tid[t.word] for t in ln.tokens])

    # Assign contiguous global slot indices across manuscript so lag pairs are simple index gathers
    total_slots = sum(len(ws) for lns in fol_lines.values() for ws in lns)
    obs_slot_tid = np.empty(total_slots, dtype=np.int32)
    lag_src = {1: [], 2: [], 3: []}
    lag_dst = {1: [], 2: [], 3: []}
    fol_specs = []

    cursor = 0
    for fol in sorted(fol_lines):
        lns = fol_lines[fol]
        init_pos, med_pos, fin_pos = [], [], []
        init_vals, med_vals, fin_vals = [], [], []
        for ws in lns:
            L = len(ws)
            obs_slot_tid[cursor:cursor + L] = ws
            init_pos.append(cursor); init_vals.append(ws[0])
            fin_pos.append(cursor + L - 1); fin_vals.append(ws[-1])
            for m_i in range(1, L - 1):
                med_pos.append(cursor + m_i)
                med_vals.append(ws[m_i])
            for lag in (1, 2, 3):
                for i in range(L - lag):
                    lag_src[lag].append(cursor + i)
                    lag_dst[lag].append(cursor + i + lag)
            cursor += L
        fol_specs.append((
            np.array(init_pos, dtype=np.int32), np.array(init_vals, dtype=np.int32),
            np.array(med_pos, dtype=np.int32), np.array(med_vals, dtype=np.int32),
            np.array(fin_pos, dtype=np.int32), np.array(fin_vals, dtype=np.int32),
        ))

    lag_src = {k: np.array(v, dtype=np.int32) for k, v in lag_src.items()}
    lag_dst = {k: np.array(v, dtype=np.int32) for k, v in lag_dst.items()}

    obs_counts = {}
    obs_mi = {}
    for lag in (1, 2, 3):
        ea = tok_e[obs_slot_tid[lag_src[lag]]]
        oa = tok_o[obs_slot_tid[lag_dst[lag]]]
        c2d = np.bincount(ea * Ko + oa, minlength=Ke * Ko).reshape(Ke, Ko)
        obs_counts[lag] = c2d
        obs_mi[lag] = mi_from_2d_counts(c2d)

    # 2,000 iterations of Line-Position-Stratified Within-Folio Shuffle
    n_shuf = 2000
    rng = np.random.default_rng(42)
    sim_slot_tid = np.empty(total_slots, dtype=np.int32)
    exp_eo_2d = np.zeros((Ke, Ko), dtype=np.float64)
    null_mi = {1: np.empty(n_shuf, dtype=np.float64), 2: np.empty(n_shuf, dtype=np.float64), 3: np.empty(n_shuf, dtype=np.float64)}

    for rep in range(n_shuf):
        for ip, iv, mp, mv, fp, fv in fol_specs:
            rng.shuffle(iv)
            rng.shuffle(mv)
            rng.shuffle(fv)
            sim_slot_tid[ip] = iv
            sim_slot_tid[mp] = mv
            sim_slot_tid[fp] = fv
        for lag in (1, 2, 3):
            ea = tok_e[sim_slot_tid[lag_src[lag]]]
            oa = tok_o[sim_slot_tid[lag_dst[lag]]]
            c2d = np.bincount(ea * Ko + oa, minlength=Ke * Ko).reshape(Ke, Ko)
            if lag == 1:
                exp_eo_2d += c2d / n_shuf
            null_mi[lag][rep] = mi_from_2d_counts(c2d)

    matrix_table = {}
    for ec in END_CLASSES:
        ei = e2i[ec]
        row = {}
        for oc in ONS_CLASSES:
            oi = o2i[oc]
            ob = int(obs_counts[1][ei, oi])
            ex = float(exp_eo_2d[ei, oi])
            ratio = round(ob / max(ex, 0.5), 2)
            z = round((ob - ex) / math.sqrt(max(ex, 1.0)), 2)
            row[oc] = {"obs": ob, "within_folio_exp": round(ex, 1), "ratio": ratio, "z": z}
        matrix_table[ec] = row

    memory_decay = {}
    for lag in (1, 2, 3):
        arr = null_mi[lag]
        nm = float(arr.mean())
        ns = float(arr.std()) + 1e-12
        excess = obs_mi[lag] - nm
        emp_p = float((1 + int(np.sum(arr >= obs_mi[lag] - 1e-12))) / (n_shuf + 1))
        memory_decay[f"lag_{lag}"] = {
            "n_permutations": n_shuf,
            "obs_mi_bits": round(obs_mi[lag], 5),
            "within_folio_null_mi_bits": round(nm, 5),
            "excess_mi_bits": round(excess, 5),
            "z_score": round(excess / ns, 2),
            "empirical_perm_p": round(emp_p, 6),
        }
    print(
        f"  [6A] Multi-step Ending->Onset Excess MI ({n_shuf}x stratified within-folio shuffles): "
        f"Lag1={memory_decay['lag_1']['excess_mi_bits']:.4f} bits (z={memory_decay['lag_1']['z_score']:+.1f}, p={memory_decay['lag_1']['empirical_perm_p']:.4f}) -> "
        f"Lag2={memory_decay['lag_2']['excess_mi_bits']:.4f} bits (z={memory_decay['lag_2']['z_score']:+.1f}, p={memory_decay['lag_2']['empirical_perm_p']:.4f}) -> "
        f"Lag3={memory_decay['lag_3']['excess_mi_bits']:.4f} bits (z={memory_decay['lag_3']['z_score']:+.1f}, p={memory_decay['lag_3']['empirical_perm_p']:.4f})"
    )

    # ---------- 6B: Currier A vs. Currier B Universality & Line-Zone Invariance of -r vs -l ----------
    vocab = Counter(t.word for ln in p_lines for t in ln.tokens)
    stems_rl = {w[:-1] for w in vocab if len(w) >= 2 and w.endswith("r") and (w[:-1] + "l") in vocab}
    r_set, l_set = {s + "r" for s in stems_rl}, {s + "l" for s in stems_rl}

    dialect_res = {}
    for lang in ("A", "B"):
        by_f = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
        for ln in p_lines:
            if ln.language != lang:
                continue
            ws = [t.word for t in ln.tokens]
            for i in range(len(ws) - 1):
                u, v = ws[i], ws[i + 1]
                ia, id_ = (1 if v.startswith("a") else 0), (1 if v.startswith("d") else 0)
                if u in r_set:
                    by_f[ln.folio][0] += ia; by_f[ln.folio][1] += id_; by_f[ln.folio][2] += 1
                elif u in l_set:
                    by_f[ln.folio][3] += ia; by_f[ln.folio][4] += id_; by_f[ln.folio][5] += 1
        vf = [v for v in by_f.values() if v[2] >= 2 and v[5] >= 2]
        da = [v[0] / v[2] - v[3] / v[5] for v in vf]
        dd = [v[1] / v[2] - v[4] / v[5] for v in vf]
        dialect_res[f"Currier_{lang}"] = {
            "n_folios": len(vf),
            "r_vs_l_to_a_diff_pct": round(100.0 * float(np.mean(da)), 2),
            "r_vs_l_to_a_wilcoxon_p": float(wilcoxon(da)[1]),
            "r_vs_l_to_d_diff_pct": round(100.0 * float(np.mean(dd)), 2),
            "r_vs_l_to_d_wilcoxon_p": float(wilcoxon(dd)[1]),
        }
        print(f"  [6B] Currier {lang} (n={len(vf)} fols): (-r vs -l)->a = {dialect_res[f'Currier_{lang}']['r_vs_l_to_a_diff_pct']:+.2f}% (p={dialect_res[f'Currier_{lang}']['r_vs_l_to_a_wilcoxon_p']:.2e}) | ->d = {dialect_res[f'Currier_{lang}']['r_vs_l_to_d_diff_pct']:+.2f}% (p={dialect_res[f'Currier_{lang}']['r_vs_l_to_d_wilcoxon_p']:.2e})")

    zone_res = {}
    for zname, lo, hi in (("Line_Early_0_33", 0.0, 0.334), ("Line_Mid_33_67", 0.334, 0.667), ("Line_Late_67_100", 0.667, 1.01)):
        ra, nr, la, nl = 0, 0, 0, 0
        for ln in p_lines:
            ws = [t.word for t in ln.tokens]
            nt = len(ws)
            for i in range(nt - 1):
                x = i / (nt - 1)
                if not (lo <= x < hi):
                    continue
                u, v = ws[i], ws[i + 1]
                ia = 1 if v.startswith("a") else 0
                if u in r_set: ra += ia; nr += 1
                elif u in l_set: la += ia; nl += 1
        zone_res[zname] = {
            "r_to_a_pct": round(100.0 * ra / max(nr, 1), 2),
            "l_to_a_pct": round(100.0 * la / max(nl, 1), 2),
            "n_r": nr, "n_l": nl,
        }
    print(f"  [6C] Line-Zone Invariance (-r->a vs -l->a): Early={zone_res['Line_Early_0_33']['r_to_a_pct']}%/{zone_res['Line_Early_0_33']['l_to_a_pct']}%, Mid={zone_res['Line_Mid_33_67']['r_to_a_pct']}%/{zone_res['Line_Mid_33_67']['l_to_a_pct']}%, Late={zone_res['Line_Late_67_100']['r_to_a_pct']}%/{zone_res['Line_Late_67_100']['l_to_a_pct']}%")

    out = {"6A_transition_matrix": matrix_table, "6A_multi_step_memory_decay": memory_decay, "6B_currier_A_vs_B": dialect_res, "6C_line_zone_invariance": zone_res}
    (ROOT / "results/exp6_transition_memory_dialects.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp6()
