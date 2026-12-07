#!/usr/bin/env python3
"""
Exp1013 (Layer-4 Pivot Phase 3):
Causal Factor Decomposition of Wrapper Switching Inside 100% Identical 3-Stem Frames.

Research Question:
  Exp1012 revealed that even when the surrounding 3-stem frame (s_{i-1}, s_i, s_{i+1}) is 100%
  identical in Stars, the middle word's wrapper switches 86.3% of the time (1,132 / 1,311 pairs).
  What drives this massive wrapper switching when the lexical stems are held 100% constant?

  We measure the exact conditional mutual information (bias-corrected against 100x within-frame
  shuffles) of 4 structural/contextual factors on the middle wrapper W_i inside all recurrent
  identical 3-stem frames (count >= 3) across Currier B (and Stars alone):
    F1. Previous word's surface ending (prev_end: L->R seam rule)
    F2. Line position bin (slot_bin: Early / Mid / Late)
    F3. Leaf/Sheet discrete mode (Stars Mode 1 vs Mode 2; Currier B Section)
    F4. Paragraph vertical zone (para_zone: Top / Mid / Bot)
  And we quantify the EXACT residual entropy H(W_i | Frame, F1..F4) — i.e., how many bits of
  wrapper choice remain completely free/unexplained even after controlling all 4 factors,
  benchmarked directly against Celsus Latin!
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


def shannon_h(counts: Counter) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    return float(-sum((v / tot) * math.log2(v / tot) for v in counts.values() if v > 0))


def within_frame_mi(records: list[dict], factor_key: str, n_perm: int = 100, seed: int = 1013) -> dict:
    """Compute weighted average I(Wrap ; Factor | Frame) and permutation-corrected excess MI."""
    by_frame = defaultdict(list)
    for rec in records:
        by_frame[rec["frame"]].append((rec["wrap"], rec[factor_key]))
    # Keep frames with >= 3 occurrences
    valid = {f: vs for f, vs in by_frame.items() if len(vs) >= 3}
    n_tok = sum(len(vs) for vs in valid.values())
    if n_tok == 0:
        return {"n_tokens": 0, "h_base": 0.0, "obs_mi": 0.0, "null_mi": 0.0, "excess_mi": 0.0, "pct_of_h": 0.0, "z": 0.0, "p": 1.0}

    def calc_mi(frame_dict):
        h_w_total = 0.0
        mi_total = 0.0
        for vs in frame_dict.values():
            n = len(vs)
            cw = Counter(w for w, _ in vs)
            cf = Counter(f for _, f in vs)
            cwf = Counter(vs)
            hw = shannon_h(cw)
            hf = shannon_h(cf)
            hwf = shannon_h(cwf)
            h_w_total += n * hw
            mi_total += n * max(0.0, hw + hf - hwf)
        return h_w_total / n_tok, mi_total / n_tok

    h_base, obs_mi = calc_mi(valid)
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_perm):
        shuf = {}
        for f, vs in valid.items():
            ws = [w for w, _ in vs]
            fs = [fv for _, fv in vs]
            rng.shuffle(fs)
            shuf[f] = list(zip(ws, fs))
        _, m_null = calc_mi(shuf)
        nulls.append(m_null)
    null_mean = float(np.mean(nulls))
    null_sd = max(float(np.std(nulls)), 1e-6)
    exc = max(0.0, obs_mi - null_mean)
    z = (obs_mi - null_mean) / null_sd
    p = (1 + sum(1 for v in nulls if v >= obs_mi)) / (n_perm + 1.0)
    return {
        "n_frames": len(valid),
        "n_tokens": n_tok,
        "h_base_bits": round(h_base, 4),
        "obs_mi_bits": round(obs_mi, 4),
        "null_mi_bits": round(null_mean, 4),
        "excess_mi_bits": round(exc, 4),
        "pct_of_h_base": round(100.0 * exc / max(h_base, 1e-9), 1),
        "z": round(z, 2),
        "p": round(p, 4),
    }


def run_exp1013() -> dict:
    print("=== Exp1013 (Layer-4 Pivot Phase 3): Causal Factor Decomposition of Wrapper Switching ===")
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    m1_fols = set(r988["k2_clusters"]["cluster_1_folios"])
    m2_fols = set(r988["k2_clusters"]["cluster_2_folios"])

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    # Track paragraph line index per folio
    curb_records = []
    stars_records = []
    para_line_idx = 0
    for r in lines:
        if r.locus_class != "P" or r.language != "B":
            continue
        if r.is_para_start_line:
            para_line_idx = 0
        else:
            para_line_idx += 1
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if len(ws) < 3:
            continue
        stems, wraps, sufs = [], [], []
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            stems.append(rem if rem else w)
            wraps.append(f"{p}|{s}")
            sufs.append(s if s else w[-1])
        p_zone = "L0" if para_line_idx == 0 else ("Early" if para_line_idx <= 2 else "Late")
        mode = "M1" if r.folio in m1_fols else ("M2" if r.folio in m2_fols else r.section)
        n_w = len(ws)
        for i in range(1, n_w - 1):
            rel = i / max(1, n_w - 1)
            s_bin = "Early" if rel < 0.35 else ("Mid" if rel < 0.65 else "Late")
            prev_e = sufs[i - 1]
            # Coarse prev_end (top endings: y, dy, edy, n, r, l, other)
            pe_c = ws[i - 1][-1]
            rec = {
                "frame": (stems[i - 1], stems[i], stems[i + 1]),
                "wrap": wraps[i],
                "F1_prev_end": pe_c,
                "F2_slot_bin": s_bin,
                "F3_mode_or_sec": mode,
                "F4_para_zone": p_zone,
                "F_joint_123": f"{pe_c}|{s_bin}|{mode}",
            }
            curb_records.append(rec)
            if r.section == "S":
                stars_records.append(rec)

    # Same-pair wrapper switch rate in Currier B
    by_f = defaultdict(list)
    for rec in curb_records:
        by_f[rec["frame"]].append(rec["wrap"])
    n_p, n_diff = 0, 0
    for ws in by_f.values():
        if 2 <= len(ws) <= 40:
            for a in range(len(ws)):
                for b in range(a + 1, len(ws)):
                    n_p += 1
                    if ws[a] != ws[b]:
                        n_diff += 1
    curb_switch_pct = 100.0 * n_diff / max(1, n_p)

    factors = ["F1_prev_end", "F2_slot_bin", "F3_mode_or_sec", "F4_para_zone", "F_joint_123"]
    curb_res = {fk: within_frame_mi(curb_records, fk, n_perm=100, seed=1013 + idx) for idx, fk in enumerate(factors)}
    stars_res = {fk: within_frame_mi(stars_records, fk, n_perm=100, seed=2013 + idx) for idx, fk in enumerate(factors)}

    h0 = curb_res["F1_prev_end"]["h_base_bits"]
    exc_joint = curb_res["F_joint_123"]["excess_mi_bits"]
    resid_bits = max(0.0, h0 - exc_joint)
    resid_pct = 100.0 * resid_bits / max(h0, 1e-9)

    # Celsus Latin baseline on identical 3-stem frames
    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:25000]
    cel_recs = []
    for li in range(0, len(celsus) - 9, 9):
        lw = celsus[li : li + 9]
        st = [w[1:-2] if len(w) >= 4 else w for w in lw]
        wr = [f"{w[:1]}|{w[-2:]}" if len(w) >= 4 else "|" for w in lw]
        for i in range(1, 8):
            cel_recs.append({
                "frame": (st[i - 1], st[i], st[i + 1]),
                "wrap": wr[i],
                "F1_prev_end": lw[i - 1][-1],
            })
    cel_by_f = defaultdict(list)
    for rec in cel_recs:
        cel_by_f[rec["frame"]].append(rec["wrap"])
    cn_p, cn_diff = 0, 0
    for ws in cel_by_f.values():
        if 2 <= len(ws) <= 40:
            for a in range(len(ws)):
                for b in range(a + 1, len(ws)):
                    cn_p += 1
                    if ws[a] != ws[b]:
                        cn_diff += 1
    cel_switch_pct = 100.0 * cn_diff / max(1, cn_p)
    cel_h = within_frame_mi(cel_recs, "F1_prev_end", n_perm=50, seed=3013)

    print(f"  Currier B Identical 3-Stem Frames (count>=3): n_frames={curb_res['F1_prev_end']['n_frames']}, n_tok={curb_res['F1_prev_end']['n_tokens']}, Switch={curb_switch_pct:.1f}%, H_base={h0:.3f}b")
    for fk in factors:
        d = curb_res[fk]
        print(f"    {fk:16s}: ExcessMI={d['excess_mi_bits']:.4f}b ({d['pct_of_h_base']:4.1f}% of H_base) | z={d['z']:+6.2f} | p={d['p']:.4f}")
    print(f"  Unexplained Free Wrapper Entropy after F1+F2+F3: {resid_bits:.3f}b ({resid_pct:.1f}% of H_base)")
    print(f"  Celsus Latin Identical 3-Stem Frames: n_frames={cel_h['n_frames']}, Switch={cel_switch_pct:.1f}%, H_base={cel_h['h_base_bits']:.3f}b, F1_prev_end ExcessMI={cel_h['excess_mi_bits']:.4f}b (p={cel_h['p']:.4f})")

    out = {
        "experiment": "Exp1013_Identical_3Stem_Wrapper_Switch_Causal_Factor_Decomposition",
        "currier_b_switch_pct": round(curb_switch_pct, 1),
        "currier_b_h_base_bits": round(h0, 4),
        "currier_b_residual_free_bits": round(resid_bits, 4),
        "currier_b_residual_free_pct": round(resid_pct, 1),
        "currier_b_factors": curb_res,
        "stars_factors": stars_res,
        "celsus_latin_baseline": {
            "switch_pct": round(cel_switch_pct, 1),
            "h_base_bits": cel_h["h_base_bits"],
            "n_frames": cel_h["n_frames"],
            "f1_prev_end": cel_h,
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1013_identical_3stem_wrapper_switch_86pct_causal_factor_decomposition.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1013()
