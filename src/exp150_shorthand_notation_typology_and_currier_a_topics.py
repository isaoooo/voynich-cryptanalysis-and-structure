#!/usr/bin/env python3
"""
Experiment 150: Shorthand / Musical Notation / Taxonomic Code / Slot-Cipher Typology Map
& Currier-A Slot-Orthogonalized Pure Topic Axis Verification.

150A (Colab GPU): Places 4 structured recording/notation/cipher systems (ABC Musical Notation,
      Tironian Shorthand Latin, Wilkins Taxonomic Code, Slot-Ciphered Macer Latin) onto
      Exp147's exact 9-real-language map to identify which recording mechanism lands closest
      to MS 408's singular coordinate (EffRank=14.21, Fill=0.289, MI=2.59b, PosFree=0.507).
150B (Local CPU): Applies Exp146's exact Odd-only, Gram-Schmidt slot-orthogonalized pure
      topic axis pipeline to Currier A (Herbal-A & Pharma) to test whether Currier A also
      harbors blind Odd->Even slot-free topic structure.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from ivtff_parser import parse_ivtff


def run_exp150() -> dict:
    print("=" * 72)
    print("EXP 150: SHORTHAND/NOTATION TYPOLOGY & CURRIER-A PURE TOPIC AXES")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v700_phase7_farm.json").read_text(encoding="utf-8"))
    r147 = json.loads((ROOT / "results/exp147_authentic_natural_language_typology_and_agglutination.json").read_text(encoding="utf-8"))
    ms = r147["147A_authentic_9corpus_typology_and_grammar"]["MS408_Voynich"]
    ms_g = ms["agglutination_6metrics"]
    g150 = gpu["GPU_150_shorthand_notation_typology"]

    # Compute 4D standardized distance to MS 408 across (BPC, EffRank, Fill, MI)
    all_pts = {"MS408_Voynich": (ms["bpc"], ms["effective_rank"], ms_g["paradigm_fill_ratio"], ms_g["mi_stem_suffix_bits"])}
    for k, v in r147["147A_authentic_9corpus_typology_and_grammar"].items():
        if k != "MS408_Voynich":
            g = v["agglutination_6metrics"]
            all_pts[k] = (v["bpc"], v["effective_rank"], g["paradigm_fill_ratio"], g["mi_stem_suffix_bits"])
    for k, v in g150.items():
        g = v["grammar"]
        all_pts[k] = (v["bpc"], v["effective_rank"], g["paradigm_fill_ratio"], g["mi_stem_suffix_bits"])

    arr = np.array(list(all_pts.values()), dtype=np.float64)
    sd = arr.std(axis=0) + 1e-8
    ms_v = np.array(all_pts["MS408_Voynich"], dtype=np.float64)
    dists = []
    for k, val in all_pts.items():
        d = float(np.linalg.norm((np.array(val) - ms_v) / sd))
        if k != "MS408_Voynich":
            dists.append((round(d, 4), k))
        if k in g150 or k in ("MS408_Voynich", "Esperanto_Constructed_Real", "Turkish_Agglutinative_Real"):
            print(f"  [150A {k:28s}] BPC={val[0]:.3f} EffRk={val[1]:5.2f} Fill={val[2]:.3f} MI={val[3]:.2f}b | 4D Dist={d:.3f}")
    dists.sort()
    print(f"  [150A Closest Overall System to MS 408] #{1} {dists[0][1]} (d={dists[0][0]:.3f}) | #{2} {dists[1][1]} (d={dists[1][0]:.3f})")

    # [150B] Currier-A Odd-only Gram-Schmidt Slot-Orthogonalized Pure Topic Axes
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    odd_a = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens])
             for l in lines if l.locus_class == "P" and len(l.tokens) >= 2
             and fmeta.get(l.folio, {}).get("Q", "") in odd_q and fmeta.get(l.folio, {}).get("L") == "A"]
    even_a = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens])
              for l in lines if l.locus_class == "P" and len(l.tokens) >= 2
              and fmeta.get(l.folio, {}).get("Q", "") in even_q and fmeta.get(l.folio, {}).get("L") == "A"]
    _, peeler, _ = learn_unsupervised_commutation_peeler(odd_a)

    def _stats(seq):
        c, pos, co = Counter(), defaultdict(list), defaultdict(Counter)
        for _, ps, _, ws in seq:
            L = len(ws)
            sts = [peeler(w, bool(ps and j == 0), j == L - 1) for j, w in enumerate(ws)]
            c.update(sts)
            for j, s in enumerate(sts):
                pos[s].append(j / max(L - 1, 1))
                for k in range(max(0, j - 2), min(L, j + 3)):
                    if k != j: co[s][sts[k]] += 1
        return c, pos, co

    c_o, pos_o, co_o = _stats(odd_a)
    c_e, pos_e, co_e = _stats(even_a)
    vocab = sorted([s for s, cnt in c_o.items() if cnt >= 8])
    n = len(vocab); si = {s: i for i, s in enumerate(vocab)}
    pos_vec_o = np.array([float(np.mean(pos_o[s])) for s in vocab])
    X_o = np.column_stack([np.ones(n), pos_vec_o, pos_vec_o ** 2])
    Q_o, _ = np.linalg.qr(X_o)
    def _proj(v):
        vo = v - Q_o @ (Q_o.T @ v)
        return vo / (np.linalg.norm(vo) + 1e-12)

    def _sim(co):
        M = np.zeros((n, n), dtype=np.float64)
        for s, i in si.items():
            for nw, v in co[s].items():
                if nw in si: M[i, si[nw]] = v
        M = np.log1p(M)
        B = np.linalg.lstsq(X_o, M, rcond=None)[0]
        M = M - X_o @ B
        M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
        return M @ M.T

    S_o, S_e = _sim(co_o), _sim(co_e)
    ev_o, ec_o = np.linalg.eigh(S_o); ec_o = ec_o[:, np.argsort(ev_o)[::-1]]
    ev_e, ec_e = np.linalg.eigh(S_e); ec_e = ec_e[:, np.argsort(ev_e)[::-1]]
    obs_e = np.array([c_e[s] >= 1 for s in vocab])

    cur_a_axes = {}
    for k in range(2):
        v_o = _proj(ec_o[:, k].copy())
        obs_en = float(v_o @ S_e @ v_o)
        rng = np.random.default_rng(15050 + k)
        null_e = [float(_proj(rng.normal(size=n)) @ S_e @ _proj(rng.normal(size=n))) for _ in range(1000)]
        # Proper quadratic form u^T S_e u with same u!
        null_e = []
        for _ in range(1000):
            u = _proj(rng.normal(size=n))
            null_e.append(float(u @ S_e @ u))
        z_en = (obs_en - float(np.mean(null_e))) / (float(np.std(null_e)) + 1e-8)
        p_en = float((sum(1 for ne in null_e if ne >= obs_en) + 1) / 1001.0)
        r_1to1 = abs(float(spearmanr(v_o[obs_e], _proj(ec_e[:, k])[obs_e])[0]))
        cur_a_axes[f"currierA_pure_axis_{k + 1}"] = {
            "slot_r": round(float(spearmanr(v_o, pos_vec_o)[0]), 4),
            "even_energy_z": round(z_en, 2),
            "even_energy_perm_p": round(p_en, 4),
            "even_1to1_abs_r": round(r_1to1, 4),
        }
        print(f"  [150B Currier-A Pure Axis {k + 1}] slot_r={cur_a_axes[f'currierA_pure_axis_{k+1}']['slot_r']:+.4f} | Even Energy z={z_en:+.2f} (p={p_en:.4f}) | 1:1 |r|={r_1to1:.4f}")

    out = {
        "gpu_device": gpu["gpu_device"],
        "150A_notation_shorthand_typology": g150,
        "150A_ranked_4d_distances_to_ms408": [{"system": k, "dist_4d": d} for d, k in dists],
        "closest_system_overall": dists[0][1],
        "150B_currier_a_pure_topic_axes": cur_a_axes,
    }
    (ROOT / "results/exp150_shorthand_notation_typology_and_currier_a_topics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp150_shorthand_notation_typology_and_currier_a_topics.json")
    return out


if __name__ == "__main__":
    run_exp150()
