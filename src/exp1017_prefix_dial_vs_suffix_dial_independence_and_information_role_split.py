#!/usr/bin/env python3
"""
Exp1017 (Layer-4 Pivot — Prefix Dial vs Suffix Dial Independence & Role Split):
Decomposing MS 408's 2.02-Bit Free Wrapper Channel into Left (18 Prefixes) vs Right (18 Suffixes).

Research Question:
  Inside MS 408's 2.02-bit/word free wrapper channel (Exp1013), are the Left Ring (18 Prefixes)
  and Right Ring (18 Suffixes):
    (A) Two INDEPENDENT sub-dials (I(Pref ; Suf | Stem) ~ 0), OR
    (B) One tightly coupled circumfix unit (high NMI(Pref ; Suf | Stem))?
  And how do Prefix vs Suffix divide labor across 4 distinct functional channels?
    1. Conditional Entropy H(Pref | Stem) vs H(Suf | Stem) and I_excess(Pref ; Suf | Stem)
    2. Stars 25-Leaf Topic MI: I_excess(Pref ; Leaf | Stem) vs I_excess(Suf ; Leaf | Stem)
    3. Stars Mode 1 vs Mode 2 JSD: Prefix JSD vs Suffix JSD
    4. Line-Position Slot MI: I_excess(Pref ; Slot) vs I_excess(Suf ; Slot)
    5. Left-Neighbor Seam MI: I_excess(Pref ; PrevEnd) vs I_excess(Suf ; PrevEnd)
  Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def shannon_h(c: Counter) -> float:
    tot = sum(c.values())
    if tot <= 0:
        return 0.0
    return float(-sum((v / tot) * math.log2(v / tot) for v in c.values() if v > 0))


def jsd_counter(c1: Counter, c2: Counter) -> float:
    keys = set(c1) | set(c2)
    t1, t2 = max(1, sum(c1.values())), max(1, sum(c2.values()))
    p = np.array([c1[k] / t1 for k in keys], dtype=float)
    q = np.array([c2[k] / t2 for k in keys], dtype=float)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-15))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def perm_excess_mi(xs: list[str], ys: list[str], n_perm: int = 100, seed: int = 1017) -> dict:
    n = len(xs)
    def calc(a, b):
        return max(0.0, shannon_h(Counter(a)) + shannon_h(Counter(b)) - shannon_h(Counter(zip(a, b))))
    obs = calc(xs, ys)
    rng = np.random.default_rng(seed)
    y_arr = list(ys)
    nulls = []
    for _ in range(n_perm):
        rng.shuffle(y_arr)
        nulls.append(calc(xs, y_arr))
    nm = float(np.mean(nulls))
    ns = max(float(np.std(nulls)), 1e-6)
    exc = max(0.0, obs - nm)
    return {
        "obs_bits": round(obs, 4),
        "null_bits": round(nm, 4),
        "excess_bits": round(exc, 4),
        "z": round((obs - nm) / ns, 2),
        "p": round((1 + sum(1 for v in nulls if v >= obs)) / (n_perm + 1.0), 4),
    }


def cond_excess_mi_by_group(groups: dict[str, list[tuple[str, str]]], n_perm: int = 100, seed: int = 1017) -> dict:
    valid = {k: vs for k, vs in groups.items() if len(vs) >= 5}
    n_tok = sum(len(vs) for vs in valid.values())
    def calc(gd):
        hx, hy, mi = 0.0, 0.0, 0.0
        for vs in gd.values():
            n = len(vs)
            a = [x for x, _ in vs]
            b = [y for _, y in vs]
            ha, hb, hab = shannon_h(Counter(a)), shannon_h(Counter(b)), shannon_h(Counter(vs))
            hx += n * ha
            hy += n * hb
            mi += n * max(0.0, ha + hb - hab)
        return hx / n_tok, hy / n_tok, mi / n_tok

    hx, hy, obs = calc(valid)
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_perm):
        shuf = {}
        for k, vs in valid.items():
            a = [x for x, _ in vs]
            b = [y for _, y in vs]
            rng.shuffle(b)
            shuf[k] = list(zip(a, b))
        _, _, m = calc(shuf)
        nulls.append(m)
    nm = float(np.mean(nulls))
    ns = max(float(np.std(nulls)), 1e-6)
    exc = max(0.0, obs - nm)
    nmi = exc / max(min(hx, hy), 1e-9)
    return {
        "n_groups": len(valid),
        "n_tokens": n_tok,
        "h_x_cond_bits": round(hx, 4),
        "h_y_cond_bits": round(hy, 4),
        "obs_mi_bits": round(obs, 4),
        "null_mi_bits": round(nm, 4),
        "excess_mi_bits": round(exc, 4),
        "nmi_cond": round(nmi, 4),
        "z": round((obs - nm) / ns, 2),
        "p": round((1 + sum(1 for v in nulls if v >= obs)) / (n_perm + 1.0), 4),
    }


def run_exp1017() -> dict:
    print("=== Exp1017 (Layer-4 Pivot): Prefix Dial vs Suffix Dial Independence & Role Split ===")
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    m1_fols = set(r988["k2_clusters"]["cluster_1_folios"])
    m2_fols = set(r988["k2_clusters"]["cluster_2_folios"])

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    # Collect Currier B prose tokens
    by_stem_ps = defaultdict(list)
    by_frame_ps = defaultdict(list)
    stars_by_stem_pref_leaf = defaultdict(list)
    stars_by_stem_suf_leaf = defaultdict(list)

    m1_pref, m2_pref = Counter(), Counter()
    m1_suf, m2_suf = Counter(), Counter()
    all_prefs, all_sufs, all_slots, all_prevs = [], [], [], []

    for r in lines:
        if r.locus_class != "P" or r.language != "B":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if len(ws) < 3:
            continue
        stems, prefs, sufs = [], [], []
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            stems.append(rem if rem else w)
            prefs.append(p)
            sufs.append(s)
        n_w = len(ws)
        for i in range(n_w):
            st, pr, sf = stems[i], prefs[i], sufs[i]
            by_stem_ps[st].append((pr, sf))
            if 0 < i < n_w - 1:
                by_frame_ps[(stems[i - 1], st, stems[i + 1])].append((pr, sf))
            if i == 0:
                slot = "W0"
            elif i == n_w - 1:
                slot = "Wlast"
            else:
                rel = i / max(1, n_w - 1)
                slot = "Early" if rel < 0.35 else ("Mid" if rel < 0.65 else "Late")
            all_prefs.append(pr)
            all_sufs.append(sf)
            all_slots.append(slot)
            all_prevs.append(ws[i - 1][-1] if i > 0 else "BOS")

            if r.section == "S":
                stars_by_stem_pref_leaf[st].append((pr, r.folio))
                stars_by_stem_suf_leaf[st].append((sf, r.folio))
                if r.folio in m1_fols:
                    m1_pref[pr] += 1
                    m1_suf[sf] += 1
                elif r.folio in m2_fols:
                    m2_pref[pr] += 1
                    m2_suf[sf] += 1

    # 1. Independence: I_excess(Pref ; Suf | Stem) and I_excess(Pref ; Suf | 3-Stem Frame)
    ps_given_stem = cond_excess_mi_by_group(by_stem_ps, n_perm=100, seed=10171)
    ps_given_frame = cond_excess_mi_by_group(by_frame_ps, n_perm=100, seed=10172)

    # 2. Stars 25-Leaf Topic MI given Stem: Prefix vs Suffix
    pref_leaf_given_stem = cond_excess_mi_by_group(stars_by_stem_pref_leaf, n_perm=100, seed=10173)
    suf_leaf_given_stem = cond_excess_mi_by_group(stars_by_stem_suf_leaf, n_perm=100, seed=10174)

    # 3. Stars Mode 1 vs Mode 2 JSD
    jsd_pref_mode = jsd_counter(m1_pref, m2_pref)
    jsd_suf_mode = jsd_counter(m1_suf, m2_suf)

    # 4. Line-Position Slot MI & Prev-Word Seam MI
    pref_slot = perm_excess_mi(all_prefs, all_slots, n_perm=100, seed=10175)
    suf_slot = perm_excess_mi(all_sufs, all_slots, n_perm=100, seed=10176)
    pref_seam = perm_excess_mi(all_prefs, all_prevs, n_perm=100, seed=10177)
    suf_seam = perm_excess_mi(all_sufs, all_prevs, n_perm=100, seed=10178)

    print(f"  1. Independence I(Pref; Suf | Stem) : H(P|S)={ps_given_stem['h_x_cond_bits']:.3f}b, H(Suf|S)={ps_given_stem['h_y_cond_bits']:.3f}b | ExcMI={ps_given_stem['excess_mi_bits']:.4f}b (NMI={ps_given_stem['nmi_cond']:.3f}, z={ps_given_stem['z']:+.1f})")
    print(f"     Independence I(Pref; Suf | Frame): H(P|F)={ps_given_frame['h_x_cond_bits']:.3f}b, H(Suf|F)={ps_given_frame['h_y_cond_bits']:.3f}b | ExcMI={ps_given_frame['excess_mi_bits']:.4f}b (NMI={ps_given_frame['nmi_cond']:.3f}, z={ps_given_frame['z']:+.1f})")
    print(f"  2. Stars Leaf Topic MI | Stem       : Pref={pref_leaf_given_stem['excess_mi_bits']:.4f}b (z={pref_leaf_given_stem['z']:+.1f}) vs Suf={suf_leaf_given_stem['excess_mi_bits']:.4f}b (z={suf_leaf_given_stem['z']:+.1f})")
    print(f"  3. Stars Mode 1 vs Mode 2 JSD       : Pref={jsd_pref_mode:.4f}b vs Suf={jsd_suf_mode:.4f}b (Suf/Pref={jsd_suf_mode/max(jsd_pref_mode,1e-9):.2f}x)")
    print(f"  4. Line-Slot MI                     : Pref={pref_slot['excess_bits']:.4f}b vs Suf={suf_slot['excess_bits']:.4f}b (Suf/Pref={suf_slot['excess_bits']/max(pref_slot['excess_bits'],1e-9):.2f}x)")
    print(f"  5. Prev-Word Seam MI                : Pref={pref_seam['excess_bits']:.4f}b vs Suf={suf_seam['excess_bits']:.4f}b (Pref/Suf={pref_seam['excess_bits']/max(suf_seam['excess_bits'],1e-9):.2f}x)")

    out = {
        "experiment": "Exp1017_Prefix_Dial_vs_Suffix_Dial_Independence_and_Information_Role_Split",
        "pref_suf_given_stem": ps_given_stem,
        "pref_suf_given_3stem_frame": ps_given_frame,
        "stars_leaf_mi_given_stem": {
            "prefix": pref_leaf_given_stem,
            "suffix": suf_leaf_given_stem,
            "suf_over_pref_ratio": round(suf_leaf_given_stem["excess_mi_bits"] / max(pref_leaf_given_stem["excess_mi_bits"], 1e-9), 3),
        },
        "stars_mode_jsd": {
            "prefix_bits": round(jsd_pref_mode, 4),
            "suffix_bits": round(jsd_suf_mode, 4),
            "suf_over_pref_ratio": round(jsd_suf_mode / max(jsd_pref_mode, 1e-9), 3),
        },
        "line_slot_mi": {
            "prefix": pref_slot,
            "suffix": suf_slot,
            "suf_over_pref_ratio": round(suf_slot["excess_bits"] / max(pref_slot["excess_bits"], 1e-9), 3),
        },
        "prev_word_seam_mi": {
            "prefix": pref_seam,
            "suffix": suf_seam,
            "pref_over_suf_ratio": round(pref_seam["excess_bits"] / max(suf_seam["excess_bits"], 1e-9), 3),
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1017_prefix_dial_vs_suffix_dial_independence_and_information_role_split.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1017()
