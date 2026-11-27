#!/usr/bin/env python3
"""
Experiment 6: Full Within-Folio-Controlled Ending->Onset Transition Matrix,
Multi-Step Memory Decay (Lag 1 vs. Lag 2 vs. Lag 3), Line-Zone Invariance,
and Currier A vs. Currier B Dialect Universality (Proposal 1).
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


def compute_mi_bits(pairs):
    n = len(pairs)
    if n == 0:
        return 0.0
    ca, cb, cab = Counter(), Counter(), Counter(pairs)
    for a, b in pairs:
        ca[a] += 1; cb[b] += 1
    mi = 0.0
    for (a, b), c in cab.items():
        mi += (c / n) * math.log2((c * n) / (ca[a] * cb[b]))
    return mi


def run_exp6():
    print("\n=== EXP 6: TRANSITION MATRIX, MULTI-STEP MEMORY (LAGS 1-3) & CURRIER A/B UNIVERSALITY ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 4]

    # ---------- 6A: Full 10x10 Ending -> Onset Transition Matrix vs. 300x Within-Folio Shuffled Null ----------
    fol_lines = defaultdict(list)
    obs_eo = Counter()
    for ln in p_lines:
        ws = [t.word for t in ln.tokens]
        fol_lines[ln.folio].append(ws)
        for i in range(len(ws) - 1):
            obs_eo[(word_ending_class(ws[i]), word_onset_class(ws[i + 1]))] += 1

    rng = np.random.default_rng(42)
    exp_eo = Counter()
    n_shuf = 300
    # Stratify shuffle WITHIN each folio by line role (Line-Initial idx==0, Line-Interior, Line-Final idx==L-1)
    # so line-boundary marginals (e.g. line-final '-m', line-start 'd-/y-/s-') are 100% preserved in the null!
    obs_lags = {1: [], 2: [], 3: []}
    for ln in p_lines:
        ws = [t.word for t in ln.tokens]
        for lag in (1, 2, 3):
            for i in range(len(ws) - lag):
                obs_lags[lag].append((word_ending_class(ws[i]), word_onset_class(ws[i + lag])))
    obs_mi = {lag: compute_mi_bits(obs_lags[lag]) for lag in (1, 2, 3)}

    fol_pools = {}
    for fol, lns in fol_lines.items():
        inits = np.array([ws[0] for ws in lns], dtype=object)
        meds = np.array([w for ws in lns for w in ws[1:-1]], dtype=object)
        fins = np.array([ws[-1] for ws in lns], dtype=object)
        lens = [len(ws) for ws in lns]
        fol_pools[fol] = (inits, meds, fins, lens)

    null_mi_accum = {1: [], 2: [], 3: []}
    for rep in range(n_shuf):
        lag_pairs_rep = {1: [], 2: [], 3: []} if rep < 40 else None
        for fol, (inits, meds, fins, lens) in fol_pools.items():
            rng.shuffle(inits)
            rng.shuffle(meds)
            rng.shuffle(fins)
            m_pos = 0
            for li, L in enumerate(lens):
                m_cnt = L - 2
                seg = [inits[li], *meds[m_pos:m_pos + m_cnt], fins[li]]
                m_pos += m_cnt
                for i in range(L - 1):
                    exp_eo[(word_ending_class(seg[i]), word_onset_class(seg[i + 1]))] += 1.0 / n_shuf
                if lag_pairs_rep is not None:
                    for lag in (1, 2, 3):
                        for i in range(L - lag):
                            lag_pairs_rep[lag].append((word_ending_class(seg[i]), word_onset_class(seg[i + lag])))
        if lag_pairs_rep is not None:
            for lag in (1, 2, 3):
                null_mi_accum[lag].append(compute_mi_bits(lag_pairs_rep[lag]))

    matrix_table = {}
    for ec in END_CLASSES:
        row = {}
        for oc in ONS_CLASSES:
            ob = obs_eo[(ec, oc)]
            ex = exp_eo[(ec, oc)]
            ratio = round(ob / max(ex, 0.5), 2)
            z = round((ob - ex) / math.sqrt(max(ex, 1.0)), 2)
            row[oc] = {"obs": ob, "within_folio_exp": round(ex, 1), "ratio": ratio, "z": z}
        matrix_table[ec] = row

    memory_decay = {}
    for lag in (1, 2, 3):
        nm = float(np.mean(null_mi_accum[lag]))
        ns = float(np.std(null_mi_accum[lag])) + 1e-9
        excess = obs_mi[lag] - nm
        memory_decay[f"lag_{lag}"] = {
            "obs_mi_bits": round(obs_mi[lag], 5),
            "within_folio_null_mi_bits": round(nm, 5),
            "excess_mi_bits": round(excess, 5),
            "z_score": round(excess / ns, 2),
        }
    print(
        f"  [6A] Multi-step Ending->Onset Excess MI (above within-folio null): "
        f"Lag1={memory_decay['lag_1']['excess_mi_bits']:.4f} bits (z={memory_decay['lag_1']['z_score']:+.1f}) -> "
        f"Lag2={memory_decay['lag_2']['excess_mi_bits']:.4f} bits (z={memory_decay['lag_2']['z_score']:+.1f}) -> "
        f"Lag3={memory_decay['lag_3']['excess_mi_bits']:.4f} bits (z={memory_decay['lag_3']['z_score']:+.1f})"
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

    # Line-zone invariance: Early (x < 0.33), Middle (0.33 <= x < 0.67), Late (x >= 0.67)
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
