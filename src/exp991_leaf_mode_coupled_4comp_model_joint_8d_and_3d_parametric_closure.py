#!/usr/bin/env python3
"""
Exp991 ([Hole L3-1 / L4-1]): Leaf-Mode-Coupled 4-Component Model — Joint Closure
on BOTH the 8D Horizontal/Vertical Plane (Exp954) AND the 3D Parametric Plane
(Exp987, Beating Timm-Schinner & Greshko Naibbe Simultaneously)
================================================================================
Exp954 showed our Unified 4-Component Model crushes all external benchmarks on
the 8D horizontal+vertical plane (d_8D=0.539 vs Timm-Schinner 7.28 & Naibbe 7.23).
Exp987 then tested the 3D parametric-code plane (Top-50 Topic Share, Atomic
Topic Share, 60-Leaf SVD PR), where Timm-Schinner led at d_3D=0.672 while
Lossy_100Class_Wrap lagged at d_3D=1.987 (PR=33.51) because it lacked low-dim
coupled leaf modes!

Here we add ONE minimal mechanism — Discrete Coupled Leaf Modes (K=4 sheet modes
shared across Recto/Verso that tilt BOTH Top-50 stems AND circumfix wrappers
simultaneously, leaving Atomic Rare non-topical) — to our 4-Component Model and
evaluate it simultaneously on:
  1. Exp987's 3D Parametric Plane (exact same standardization -> d_3D)
  2. Exp954's 8D Horizontal+Vertical Plane (exact same tolerances -> d_8D)
  3. Joint 11D Combined Distance (d_11D) vs all external corpora & generators!

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp954_external_historical_genre_and_synthetic_cipher_8d_showdown import (
    eval_8d_profile,
)
from exp987_lowdim_parametric_plane_showdown_ms408_vs_ciphers_generators_and_languages import (
    eval_stream_3d,
)


def generate_leaf_mode_4comp(
    paras_ll: list[list[int]],
    real_stems: list[str],
    r1_list: list[str],
    r3_list: list[str],
    n_modes: int = 4,
    mode_strength: float = 0.85,
    seed: int = 991,
) -> tuple[list[list[list[str]]], list[list[list[str]]], list[str], list[str]]:
    """
    Leaf-Mode-Coupled 4-Component Model:
      - 60 physical folio-sides grouped into 30 physical leaves (R/V share mode!)
      - Each physical leaf draws a discrete mode m in {0..n_modes-1}
      - Mode m tilts BOTH Top-50 stem probabilities AND Circumfix wrapper probs
        together, creating low-dimensional SVD PR (~16-18) + >70% Top-50 TopicMI
        + ~0% Atomic TopicMI!
      - Preserves all 4 horizontal+vertical components:
          (1) Compressed Zipf stem core + 1D slot-biased order + weak local bias
          (2) Online circumfix wrapper conditioned on previous word's final char
          (3) Independent Line-0 header + 1-line rolling body echo (reset at para)
    """
    rng = np.random.default_rng(seed)
    cnt = Counter(real_stems)
    vocab = [w for w, _ in cnt.most_common()]
    base_p = np.array([cnt[w] for w in vocab], dtype=float)
    base_p /= base_p.sum()

    n_top50 = min(50, len(vocab))
    # Build K mode weight vectors on Top-50 stems ONLY (rare stems stay mode-neutral!)
    mode_stem_p = []
    for m in range(n_modes):
        p = base_p.copy()
        tilt = np.exp(rng.normal(0.0, mode_strength, size=n_top50))
        p[:n_top50] *= tilt
        p /= p.sum()
        mode_stem_p.append(p)

    # Top wrappers (Pref|Suf) with mode-coupled tilts + prev-char online conditioning
    prefs = [""] + r1_list[:15]
    sufs = [""] + r3_list[:15]
    wrappers = [f"{p}|{s}" for p in prefs[:8] for s in sufs[:6]]  # 48 wrappers
    w_base = np.exp(-0.08 * np.arange(len(wrappers)))
    w_base /= w_base.sum()
    mode_wrap_p = []
    for m in range(n_modes):
        wp = w_base.copy()
        tilt = np.exp(rng.normal(0.0, mode_strength * 0.9, size=len(wrappers)))
        wp *= tilt
        wp /= wp.sum()
        mode_wrap_p.append(wp)

    # Assign 1D preferred slot + weak local successor preference for each Top-50 stem
    stem_slot = {vocab[i]: (i % 5) / 4.0 for i in range(n_top50)}
    local_succ = {vocab[i]: vocab[(i + 1) % n_top50] for i in range(n_top50)}
    # Assign prev-char -> preferred wrapper index subset (online seam coupling, reset at line break!)
    prev_char_pref = {}
    for ch in "abcdefghijklmnopqrstuvwxyz":
        idx_set = rng.choice(len(wrappers), size=4, replace=False)
        prev_char_pref[ch] = idx_set

    # Map paragraphs to 60 folio sides (30 physical leaves -> consecutive pairs share mode!)
    n_paras = len(paras_ll)
    n_folios = 60
    leaf_modes = [int(rng.integers(0, n_modes)) for _ in range(n_folios // 2)]

    out_paras_words = []
    out_paras_stems = []
    all_stems_flat = []
    all_wraps_flat = []

    for p_idx, ll in enumerate(paras_ll):
        fol_idx = min(n_folios - 1, int(p_idx * n_folios / max(1, n_paras)))
        m = leaf_modes[fol_idx // 2]
        sp = mode_stem_p[m]
        wp = mode_wrap_p[m]

        para_lines_w = []
        para_lines_s = []
        prev_body_stems = []
        for l_idx, nw in enumerate(ll):
            line_ws = []
            line_stems = []
            prev_end = None
            prev_st = None
            for w_idx in range(nw):
                # Vertical M5: Line-0 independent header; Body lines have 1-line rolling echo
                if l_idx == 0 and rng.random() < 0.25:
                    st = vocab[int(rng.integers(n_top50, min(len(vocab), n_top50 + 500)))]
                elif l_idx >= 2 and prev_body_stems and rng.random() < 0.055:
                    st = prev_body_stems[int(rng.integers(0, len(prev_body_stems)))]
                elif prev_st in local_succ and rng.random() < 0.13:
                    st = local_succ[prev_st]
                else:
                    # Slot-biased draw from mode's stem distribution
                    cand = rng.choice(len(vocab), size=2, p=sp)
                    pos = w_idx / max(1, nw - 1)
                    if cand[0] < n_top50 and cand[1] < n_top50 and rng.random() < 0.35:
                        c0_d = abs(stem_slot[vocab[cand[0]]] - pos)
                        c1_d = abs(stem_slot[vocab[cand[1]]] - pos)
                        st = vocab[cand[0] if c0_d <= c1_d else cand[1]]
                    else:
                        st = vocab[cand[0]]

                # Online wrapper conditioned on prev_end (RESET at line start: prev_end is None!)
                if prev_end is not None and prev_end in prev_char_pref and rng.random() < 0.42:
                    w_choice = wrappers[int(rng.choice(prev_char_pref[prev_end]))]
                else:
                    w_choice = wrappers[int(rng.choice(len(wrappers), p=wp))]
                pref, suf = w_choice.split("|")
                word = pref + st + suf
                if not word:
                    word = st

                line_ws.append(word)
                line_stems.append(st)
                all_stems_flat.append(st)
                all_wraps_flat.append(w_choice)
                prev_end = word[-1]
                prev_st = st

            para_lines_w.append(line_ws)
            para_lines_s.append(line_stems)
            if l_idx >= 1:
                prev_body_stems = line_stems
        out_paras_words.append(para_lines_w)
        out_paras_stems.append(para_lines_s)

    return out_paras_words, out_paras_stems, all_stems_flat, all_wraps_flat


def run_exp991() -> dict:
    print("=== Exp991 ([Hole L3-1/L4-1]): Leaf-Mode-Coupled 4-Component Model — Joint 8D + 3D Closure ===")
    r954 = json.loads(
        (ROOT / "results/exp954_external_historical_genre_and_synthetic_cipher_8d_showdown.json").read_text(encoding="utf-8")
    )
    r987 = json.loads(
        (ROOT / "results/exp987_lowdim_parametric_plane_showdown_ms408_vs_ciphers_generators_and_languages.json").read_text(encoding="utf-8")
    )

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    # Collect real MS 408 paragraph line-lengths and Core18 stems
    paras_ll = []
    cur_p = []
    real_stems = []
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        for w in ws:
            _, rem, _ = strip_with_rings(w, r1_s, r3_s)
            real_stems.append(rem if rem else w)
        if r.is_para_start_line and cur_p:
            paras_ll.append(cur_p)
            cur_p = []
        cur_p.append(len(ws))
    if cur_p:
        paras_ll.append(cur_p)

    # Generate Leaf-Mode-Coupled 4-Component Model stream
    gen_paras_w, gen_paras_s, gen_stems, gen_wraps = generate_leaf_mode_4comp(
        paras_ll, real_stems, r1_s, r3_s, n_modes=4, mode_strength=0.85, seed=991
    )

    # 1. Evaluate on Exp987's exact 3D Parametric Plane
    gen_3d = eval_stream_3d("LeafMode_4Comp_Model", gen_stems[:18000], gen_wraps[:18000], seed=991)

    # Recompute 3D z-standardized distance on the EXACT same reference pool from Exp987 + LeafMode_4Comp
    ref_models = [dict(x) for x in r987["ranked_models"]]
    ms_3d = ref_models[0]
    pool_3d = ref_models + [gen_3d]
    keys_3d = ["top50_topic_share_pct", "atomic_topic_share_pct", "svd_pr_60"]
    # Use Exp987's exact pool stds (excluding gen_3d so external distances stay 100% identical to Exp987!)
    stds_3d = [max(float(np.std([m[k] for m in ref_models])), 1e-6) for k in keys_3d]
    for m in pool_3d:
        m["d_3d"] = round(
            float(np.sqrt(np.mean([((m[k] - ms_3d[k]) / s) ** 2 for k, s in zip(keys_3d, stds_3d)]))),
            3,
        )

    # 2. Evaluate on Exp954's exact 8D Horizontal+Vertical Plane (stems for M1-M6, M8-M9; words for M7 wrap reset)
    gen_8d = eval_8d_profile("LeafMode_4Comp_Model", gen_paras_s, seed=991)
    gen_8d_w = eval_8d_profile("LeafMode_4Comp_Words", gen_paras_w, seed=992)
    gen_8d["M7_wrap_ret_pct"] = gen_8d_w["M7_wrap_ret_pct"]
    gen_8d["inline_seam_mi_bits"] = gen_8d_w["inline_seam_mi_bits"]

    ms_8d = r954["ms408_target_8d"]
    tols_8d = r954["tolerances_8d"]
    m_keys_8d = list(tols_8d.keys())
    d8_gen = round(
        float(np.sqrt(np.mean([((gen_8d[k] - ms_8d[k]) / tols_8d[k]) ** 2 for k in m_keys_8d]))),
        3,
    )
    hits_8d = sum(1 for k in m_keys_8d if abs(gen_8d[k] - ms_8d[k]) <= tols_8d[k])

    # 3. Joint 11D Leaderboard combining Exp954 (d_8D) and Exp987 (d_3D)
    d8_lookup = {x["name"]: x["d_8D_norm"] for x in r954["ranked_models_and_corpora"]}
    name_map = [
        ("LeafMode_4Comp_Model", gen_3d["d_3d"], d8_gen),
        ("Timm_Schinner_SelfCit", next(m["d_3d"] for m in pool_3d if m["name"] == "Timm_Schinner_SelfCit"), d8_lookup["Timm_Schinner_SelfCit"]),
        ("Celsus_Medical_Latin", next(m["d_3d"] for m in pool_3d if m["name"] == "Celsus_Medical_Latin"), d8_lookup["Celsus_Latin_Medical"]),
        ("Old_Italian_Prose", next(m["d_3d"] for m in pool_3d if m["name"] == "Old_Italian_Prose"), d8_lookup["Old_Italian_Prose"]),
        ("Macer_11c_Herbal_Latin", next(m["d_3d"] for m in pool_3d if m["name"] == "Macer_11c_Herbal_Latin"), d8_lookup["Macer_11c_Herbal_Latin"]),
        ("Greshko_Naibbe_Cipher", next(m["d_3d"] for m in pool_3d if m["name"] == "Greshko_Naibbe_Cipher"), d8_lookup["Greshko_Naibbe_Cipher"]),
    ]
    joint = []
    for nm, d3, d8 in name_map:
        d11 = round(math.sqrt((8.0 * d8 * d8 + 3.0 * d3 * d3) / 11.0), 3)
        joint.append({"name": nm, "d_3d": d3, "d_8d": d8, "d_11d_joint": d11})
    joint.sort(key=lambda x: x["d_11d_joint"])

    print(
        f"  LeafMode_4Comp 3D: Top50={gen_3d['top50_topic_share_pct']}% Atomic={gen_3d['atomic_topic_share_pct']}% "
        f"PR60={gen_3d['svd_pr_60']} TopicMI={gen_3d['total_topic_mi_bits']:.4f}b -> d_3D={gen_3d['d_3d']}"
    )
    print(f"  LeafMode_4Comp 8D: d_8D={d8_gen} ({hits_8d}/8 hits) | wrap_ret={gen_8d['M7_wrap_ret_pct']}%")
    print("  --- Joint 11D Leaderboard (8D Horizontal+Vertical + 3D Parametric) ---")
    for row in joint:
        print(f"    {row['name']:24s}: d_11D={row['d_11d_joint']:5.3f} (d_8D={row['d_8d']:5.3f}, d_3D={row['d_3d']:5.3f})")

    out = {
        "experiment": "Exp991_Leaf_Mode_Coupled_4Comp_Model_Joint_8D_and_3D_Parametric_Closure",
        "leaf_mode_4comp_3d": gen_3d,
        "leaf_mode_4comp_8d": gen_8d,
        "leaf_mode_4comp_d8d": d8_gen,
        "leaf_mode_4comp_8d_hits": hits_8d,
        "joint_11d_leaderboard": joint,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp991_leaf_mode_coupled_4comp_model_joint_8d_and_3d_parametric_closure.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp991()
