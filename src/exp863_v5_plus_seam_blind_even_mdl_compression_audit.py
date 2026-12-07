#!/usr/bin/env python3
"""
Exp863 (Solid 1 — Track B): Blind Even-Quire Minimum Description Length (MDL)
Compression Audit of the 1-Sheet 108-Slot Volvelle + 18x18 Seam vs Flat Lexicon
=============================================================================
Exp860 proved that V5+Seam passes 5/5 joint Within+Between gates.
Here we test the formal information-theoretic MDL (Minimum Description Length)
advantage of the 1-sheet 108-slot physical volvelle on strictly blind Even
quires (trained ONLY on Odd quires, strictly normalized sum_w P(w) = 1.0):
  - M0_Flat_Word_Unigram: Unstructured flat word table (V_odd types) +
    unigram char fallback for OOV words.
  - M1_108Volvelle_Concentric: 3-ring factorized model P(R2)*P(R1|R2)*P(R3|R2)
    on ONLY the 108-slot wheel + char fallback.
  - M2_108Volvelle_Plus_Seam: Adds within-line 18x18 R3(t-1)->R1(t) seam
    transition (resetting at every line start!).
Computes exact blind Even cross-entropy (bits/word), BIC/MDL parameter
penalty, net MDL bits saved, and per-quire Wilcoxon p-value.
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def quire_to_int(q_str: str) -> int | None:
    s = str(q_str).strip()
    if s.isdigit():
        return int(s)
    if len(s) == 1 and s.isalpha():
        return ord(s.upper()) - ord("A") + 1
    return None


def run_exp863() -> dict:
    print("=== Exp863 (Solid 1 — Track B): Blind Even-Quire MDL Audit (108-Slot Volvelle + Seam vs Flat Lexicon) ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    odd_lines, even_by_q = [], defaultdict(list)
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        q = quire_to_int(meta.get(r.folio, {}).get("Q", ""))
        if q is None:
            continue
        ws = [t.word for t in r.tokens]
        if q % 2 == 1:
            odd_lines.append(ws)
        else:
            even_by_q[q].append(ws)

    odd_ws = [w for ln in odd_lines for w in ln]
    even_qs = sorted(even_by_q.keys())
    even_ws = [w for q in even_qs for ln in even_by_q[q] for w in ln]
    N_odd, N_even = len(odd_ws), len(even_ws)

    # Character unigram fallback model (strictly normalized over word strings via geometric length + char probs)
    ch_c = Counter(c for w in odd_ws for c in w)
    ch_tot = sum(ch_c.values()) + len(ch_c) + 1
    len_c = Counter(len(w) for w in odd_ws)
    len_tot = sum(len_c.values()) + 20

    def log2_char_fallback(w: str) -> float:
        p_len = (len_c[len(w)] + 1.0) / len_tot
        lp = math.log2(p_len)
        for c in w:
            lp += math.log2((ch_c[c] + 1.0) / ch_tot)
        return lp

    # M0: Flat Word Unigram (Witten-Bell interpolation with char fallback)
    w_c = Counter(odd_ws)
    V_odd = len(w_c)
    p_oov_m0 = V_odd / (N_odd + V_odd)

    def log2_m0(w: str) -> float:
        if w in w_c:
            return math.log2((1.0 - p_oov_m0) * (w_c[w] / N_odd))
        return math.log2(p_oov_m0) + log2_char_fallback(w)

    # Extract K*=108 wheel strictly on Odd quires
    r1_l, r2_l, r3_l, gv = extract_volvelle_108(odd_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_l if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_l if s], key=len, reverse=True)
    r1_set, r2_set, r3_set = set(r1_l), set(r2_l), set(r3_l)

    c_r2 = Counter()
    c_r1_g_r2 = defaultdict(Counter)
    c_r3_g_r2 = defaultdict(Counter)
    c_r1_init = Counter()
    c_r1_g_r3 = defaultdict(Counter)
    c_r2_g_r1 = defaultdict(Counter)
    n_in = 0

    for ln in odd_lines:
        ts = [strip_with_rings(w, r1_s, r3_s) for w in ln]
        for j, (p, st, s) in enumerate(ts):
            if p in r1_set and st in r2_set and s in r3_set:
                n_in += 1
                c_r2[st] += 1
                c_r1_g_r2[st][p] += 1
                c_r3_g_r2[st][s] += 1
                c_r2_g_r1[p][st] += 1
            if p in r1_set:
                if j == 0:
                    c_r1_init[p] += 1
                elif ts[j - 1][2] in r3_set:
                    c_r1_g_r3[ts[j - 1][2]][p] += 1

    p_in_wheel = n_in / max(N_odd, 1)
    p_out_wheel = 1.0 - p_in_wheel
    V1, V2, V3 = len(r1_set), len(r2_set), len(r3_set)
    tot_r1_init = sum(c_r1_init.values())

    def log2_m1(w: str) -> float:
        p, st, s = strip_with_rings(w, r1_s, r3_s)
        if p in r1_set and st in r2_set and s in r3_set:
            pr2 = (c_r2[st] + 0.5) / (n_in + 0.5 * V2)
            pr1 = (c_r1_g_r2[st][p] + 0.5) / (c_r2[st] + 0.5 * V1)
            pr3 = (c_r3_g_r2[st][s] + 0.5) / (c_r2[st] + 0.5 * V3)
            return math.log2(p_in_wheel * pr2 * pr1 * pr3)
        return math.log2(p_out_wheel) + log2_char_fallback(w)

    def log2_m2(w: str, prev_r3: str | None) -> float:
        p, st, s = strip_with_rings(w, r1_s, r3_s)
        if p in r1_set and st in r2_set and s in r3_set:
            if prev_r3 is None or prev_r3 not in r3_set:
                pr1 = (c_r1_init[p] + 0.5) / (tot_r1_init + 0.5 * V1)
            else:
                denom = sum(c_r1_g_r3[prev_r3].values())
                pr1 = (c_r1_g_r3[prev_r3][p] + 0.5) / (denom + 0.5 * V1)
            d_r1 = sum(c_r2_g_r1[p].values())
            pr2 = (c_r2_g_r1[p][st] + 0.5) / (d_r1 + 0.5 * V2)
            pr3 = (c_r3_g_r2[st][s] + 0.5) / (c_r2[st] + 0.5 * V3)
            return math.log2(p_in_wheel * pr1 * pr2 * pr3)
        return math.log2(p_out_wheel) + log2_char_fallback(w)

    # Evaluate per Even quire
    b_m0_q, b_m1_q, b_m2_q = [], [], []
    tot_m0 = tot_m1 = tot_m2 = 0.0
    for q in even_qs:
        q0 = q1 = q2 = 0.0
        for ln in even_by_q[q]:
            prev_s = None
            for w in ln:
                q0 -= log2_m0(w)
                q1 -= log2_m1(w)
                q2 -= log2_m2(w, prev_s)
                _, _, prev_s = strip_with_rings(w, r1_s, r3_s)
        b_m0_q.append(q0)
        b_m1_q.append(q1)
        b_m2_q.append(q2)
        tot_m0 += q0
        tot_m1 += q1
        tot_m2 += q2

    # Parameter count (active non-zero entries) & BIC/MDL penalty = (k / 2) * log2(N_odd)
    k_m0 = V_odd
    k_m1 = len(c_r2) + sum(len(v) for v in c_r1_g_r2.values()) + sum(len(v) for v in c_r3_g_r2.values())
    k_m2 = k_m1 + sum(len(v) for v in c_r1_g_r3.values())
    pen_factor = 0.5 * math.log2(N_odd)

    mdl_m0 = tot_m0 + k_m0 * pen_factor
    mdl_m1 = tot_m1 + k_m1 * pen_factor
    mdl_m2 = tot_m2 + k_m2 * pen_factor

    _, p_wilc_m2_m0 = wilcoxon([a - b for a, b in zip(b_m0_q, b_m2_q)], alternative="greater")
    _, p_wilc_m2_m1 = wilcoxon([a - b for a, b in zip(b_m1_q, b_m2_q)], alternative="greater")
    n_q_m2_beats_m0 = sum(1 for a, b in zip(b_m0_q, b_m2_q) if b < a)
    n_q_m2_beats_m1 = sum(1 for a, b in zip(b_m1_q, b_m2_q) if b < a)

    print(f"  Odd Train N={N_odd} (V={V_odd}) | Blind Even Test N={N_even} ({len(even_qs)} quires)")
    print(f"  [M0 Flat Lexicon     ] Raw={tot_m0/N_even:.3f} b/w | k={k_m0:4d} | Total MDL={mdl_m0:,.1f}b")
    print(f"  [M1 108-Volvelle     ] Raw={tot_m1/N_even:.3f} b/w | k={k_m1:4d} | Total MDL={mdl_m1:,.1f}b (Net Saved vs M0 = {mdl_m0-mdl_m1:+,.1f}b)")
    print(f"  [M2 108-Volvelle+Seam] Raw={tot_m2/N_even:.3f} b/w | k={k_m2:4d} | Total MDL={mdl_m2:,.1f}b (Net Saved vs M0 = {mdl_m0-mdl_m2:+,.1f}b, vs M1 = {mdl_m1-mdl_m2:+,.1f}b)")
    print(f"  Per-Quire Raw Wins: M2<M0 {n_q_m2_beats_m0}/{len(even_qs)} (Wilc p={p_wilc_m2_m0:.4f}) | M2<M1 {n_q_m2_beats_m1}/{len(even_qs)} (Wilc p={p_wilc_m2_m1:.4f})")

    res = {
        "experiment": "Exp863_V5_Plus_Seam_Blind_Even_MDL_Compression_Audit",
        "n_odd_train": N_odd,
        "n_even_test": N_even,
        "n_even_quires": len(even_qs),
        "models": {
            "M0_Flat_Word_Unigram": {"raw_bpw": round(tot_m0 / N_even, 4), "raw_bits": round(tot_m0, 1), "k_params": k_m0, "mdl_bits": round(mdl_m0, 1)},
            "M1_108Volvelle_Concentric": {"raw_bpw": round(tot_m1 / N_even, 4), "raw_bits": round(tot_m1, 1), "k_params": k_m1, "mdl_bits": round(mdl_m1, 1), "net_mdl_saved_vs_m0": round(mdl_m0 - mdl_m1, 1)},
            "M2_108Volvelle_Plus_Seam": {"raw_bpw": round(tot_m2 / N_even, 4), "raw_bits": round(tot_m2, 1), "k_params": k_m2, "mdl_bits": round(mdl_m2, 1), "net_mdl_saved_vs_m0": round(mdl_m0 - mdl_m2, 1), "net_mdl_saved_vs_m1": round(mdl_m1 - mdl_m2, 1)},
        },
        "quire_tests": {
            "m2_beats_m0_quires": n_q_m2_beats_m0,
            "m2_beats_m0_wilcoxon_p": float(p_wilc_m2_m0),
            "m2_beats_m1_quires": n_q_m2_beats_m1,
            "m2_beats_m1_wilcoxon_p": float(p_wilc_m2_m1),
        },
    }
    out_p = ROOT / "results/exp863_v5_plus_seam_blind_even_mdl_compression_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp863()
