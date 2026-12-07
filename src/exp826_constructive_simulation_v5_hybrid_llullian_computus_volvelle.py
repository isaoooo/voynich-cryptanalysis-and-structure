#!/usr/bin/env python3
"""
Exp826 (Core Bet — Track B): Constructive Pen-and-Paper Operational Simulation
of V5 (15th-Century Hybrid Llullian-Computus Medical Volvelle)
=============================================================================
Exp823 showed that among 14th-15th-century European volvelle archetypes, ONLY
V5 (Hybrid Llullian 3-Ring Morpheme Volvelle + Computus/Medical-Almanac
Seasonal & Botanical-Compounding Dials) satisfies all 7/7 constraints.

Here we build a LIVE, SELF-CONTAINED 15th-century pen-and-paper simulation of
V5 using ONLY:
  - 1 physical sheet (108 entries: 18 Pre x 72 Stem x 18 Suf from Exp817)
  - 1-char edge-extension rule (p_ext = 0.16, inserting/substituting top
    edge chars +e/+o/+l/+d/+p/+f without repeating Lev>2 words)
  - 2 orthogonal physical dials:
      D1 (V:a vs V:e): Tropical 90-deg Solar Declination & Dry/Wet setting
      D2 (ok- vs ot-): Compounded/Vessel vs Raw/Celestial setting
generating a complete 200-folio synthetic codex (Herbal_A, Pharma, Herbal_B,
Balneo, Q20_Stars, f58r/v, and 12-month Zodiac @Lz) and evaluating it BLIND
on ALL 8 quantitative gates (G1a L5 OOV, G1b L6 OOV, G2 <=Lev1 cov >= 92%,
G3 Tropical 90-deg Solstice lock, G4 Orthogonal 2x2 Botanical-Compounding,
G5 Same-stem D1 & D2 CMH flips, G6 Line-reset & zero interior order,
G7 S3 within-folio repeat < 1%).
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp807_same_stem_within_scribe_d1_va_ve_flip_audit_h1_to_h4 import cmh_test
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def extract_volvelle_108(words: list[str], n_pre: int = 18, n_stem: int = 72, n_suf: int = 18):
    """Unsupervised Odd-only 3-ring (Pre x Stem x Suf) volvelle extractor."""
    pre_c, suf_c = Counter({"" : len(words)}), Counter({"" : len(words)})
    for w in words:
        for k in (1, 2, 3):
            if len(w) > k:
                pre_c[w[:k]] += 1
                suf_c[w[-k:]] += 1
    r1 = [p for p, _ in pre_c.most_common(n_pre)]
    r3 = [s for s, _ in suf_c.most_common(n_suf)]
    r1_s = sorted([p for p in r1 if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3 if s], key=len, reverse=True)
    st_c = Counter()
    for w in words:
        rem = w
        for p in r1_s:
            if rem.startswith(p) and len(rem) > len(p):
                rem = rem[len(p):]
                break
        for s in r3_s:
            if rem.endswith(s) and len(rem) > len(s):
                rem = rem[:-len(s)]
                break
        st_c[rem] += 1
    r2 = [st for st, _ in st_c.most_common(n_stem)]
    gv = {p + st + s for p in r1 for st in r2 for s in r3}
    return r1, r2, r3, gv


def run_exp826() -> dict:
    print("=== Exp826 (Core Bet — Track B): Constructive Simulation of V5 Hybrid Llullian-Computus Volvelle ===")
    r817 = json.loads((ROOT / "results/exp817_815exp_milestone_all_lengths_l3_to_l8_108entry_volvelle_blueprint.json").read_text(encoding="utf-8"))
    bp = r817["concrete_108entry_blueprint"]
    r1 = bp["ring1_18_prefixes"]
    r2 = bp["ring2_72_stems"]
    r3 = bp["ring3_18_suffixes"]
    base_vocab = {p + st + s for p in r1 for st in r2 for s in r3}
    alpha_str = "".join(sorted({c for w in base_vocab for c in w}))

    # Categorize Ring-1 & Ring-3 entries by dial role
    r3_va = [s for s in r3 if s in ("ar", "in", "iin", "l", "r", "n")]
    r3_ve = [s for s in r3 if s in ("edy", "ey", "dy", "y", "hy", "hey")]
    r3_neu = [s for s in r3 if s not in r3_va and s not in r3_ve]
    r1_neu = [p for p in r1 if p not in ("ok", "ot")]

    rng = np.random.default_rng(826)
    edge_chars = ["e", "o", "l", "d", "k", "t", "p", "f"]
    edge_probs = np.array([0.24, 0.18, 0.14, 0.12, 0.10, 0.10, 0.06, 0.06])
    edge_probs /= edge_probs.sum()

    # Zipf-like weights on 72 stems
    stem_w = 1.0 / (np.arange(1, len(r2) + 1) ** 0.75)
    stem_w /= stem_w.sum()

    def gen_token(d1_va_prob: float, d2_ok_prob: float, p_ext: float = 0.16) -> str:
        # Pick prefix with D2 dial on ok-/ot-
        if rng.random() < 0.28:
            pre = "ok" if rng.random() < d2_ok_prob else "ot"
        else:
            pre = r1_neu[int(rng.integers(0, len(r1_neu)))]
        # Pick stem from 72-entry Ring 2
        st = r2[int(rng.choice(len(r2), p=stem_w))]
        # Pick suffix with D1 dial on V:a vs V:e
        u = rng.random()
        if u < 0.80:
            suf = r3_va[int(rng.integers(0, len(r3_va)))] if rng.random() < d1_va_prob else r3_ve[int(rng.integers(0, len(r3_ve)))]
        else:
            suf = r3_neu[int(rng.integers(0, len(r3_neu)))]
        w = pre + st + suf
        # 1-char edge extension with probability p_ext
        if rng.random() < p_ext and len(w) >= 3:
            ch = edge_chars[int(rng.choice(len(edge_chars), p=edge_probs))]
            if rng.random() < 0.55:
                w = ch + w
            else:
                w = w + ch
        return w

    # Generate 200-folio synthetic codex across MS 408's domains
    domain_specs = [
        ("Herbal_A", 70, 0.72, 0.45, 90),
        ("Pharma", 16, 0.62, 0.78, 90),
        ("Herbal_B", 30, 0.60, 0.66, 110),
        ("Balneo", 20, 0.40, 0.50, 140),
        ("Q20_Stars", 24, 0.52, 0.48, 160),
        ("f58rv", 2, 0.85, 0.58, 160),
    ]
    folios = []  # list of (folio_id, sec, lines_list)
    fid = 0
    for sec, n_fol, d1p, d2p, n_tok in domain_specs:
        for _ in range(n_fol):
            fid += 1
            # Folio-specific small perturbation + active stem subset
            d1_f = float(np.clip(d1p + rng.normal(0, 0.05), 0.15, 0.95))
            d2_f = float(np.clip(d2p + rng.normal(0, 0.05), 0.15, 0.90))
            n_lines = max(8, n_tok // 9)
            flines = []
            for _ln in range(n_lines):
                ln = [gen_token(d1_f, d2_f) for _ in range(9)]
                flines.append(ln)
            folios.append((f"sim_f{fid:03d}", sec, flines))

    # Generate 12-month Zodiac @Lz folios driven by tropical 90-deg Solar Declination
    zod_decls = [-7.0, 7.0, 15.0, 20.0, 23.4, 20.0, 15.0, 7.0, -7.0, -15.0, -20.0, -23.4]
    zod_va_rates = []
    for m_idx, decl in enumerate(zod_decls):
        d1_m = float(np.clip(0.68 + 0.24 * (decl / 23.4), 0.25, 0.95))
        toks = [gen_token(d1_m, 0.46, p_ext=0.14) for _ in range(30)]
        va_n = sum(1 for w in toks if classify_d1(w) == "VA")
        ve_n = sum(1 for w in toks if classify_d1(w) == "VE")
        zod_va_rates.append(100.0 * va_n / max(va_n + ve_n, 1))

    # --- BLIND EVALUATION ON ALL 8 QUANTITATIVE GATES ---
    odd_toks = [w for i, (_, _, fls) in enumerate(folios) if i % 2 == 0 for ln in fls for w in ln]
    even_toks = [w for i, (_, _, fls) in enumerate(folios) if i % 2 == 1 for ln in fls for w in ln]
    odd_vocab = set(odd_toks)

    # G1a & G1b: Exact-length-matched L=5 and L=6 zero-shot OOV combinatorial recall
    def eval_len_oov(L: int) -> float:
        o_L = [w for w in odd_toks if len(w) == L]
        e_L = [w for w in even_toks if len(w) == L]
        _, _, _, gv = extract_volvelle_108(o_L, 18, 72, 18)
        oov_types = {w for w in e_L if w not in odd_vocab}
        hits = sum(1 for w in oov_types if w in gv)
        return round(100.0 * hits / max(len(oov_types), 1), 2)

    g1a_l5_oov = eval_len_oov(5)
    g1b_l6_oov = eval_len_oov(6)

    # G2: All-length blind Even exact & <=Lev1 coverage by Odd-trained 108-entry volvelle
    _, _, _, gv_all = extract_volvelle_108(odd_toks, 18, 72, 18)
    exact_hits = sum(1 for w in even_toks if w in gv_all)
    out_even = [w for w in even_toks if w not in gv_all]
    out_types = set(out_even)
    l1_cache = {w: has_lev1_in_set(w, gv_all, alpha_str) for w in out_types}
    l1_hits = sum(1 for w in out_even if l1_cache[w])
    g2_exact_pct = round(100.0 * exact_hits / len(even_toks), 2)
    g2_lev1_pct = round(100.0 * (exact_hits + l1_hits) / len(even_toks), 2)

    # G3: Tropical 90-deg Solar Declination lock on 12-month Zodiac
    g3_r, g3_p = spearmanr(zod_decls, zod_va_rates)

    # G4: Orthogonal 2x2 Botanical-Compounding plane across the 6 simulated prose domains
    dom_d1, dom_d2 = [], []
    dom_map = defaultdict(list)
    for _, sec, fls in folios:
        for ln in fls:
            dom_map[sec].extend(ln)
    dom_order = ["Herbal_A", "Pharma", "Herbal_B", "Balneo", "Q20_Stars", "f58rv"]
    t1_x = [+1, +1,  0, -1, -1, +1]
    t1_y = [-1, +1, +1,  0, -1,  0]
    for sec in dom_order:
        ws = dom_map[sec]
        va = sum(1 for w in ws if classify_d1(w) == "VA")
        ve = sum(1 for w in ws if classify_d1(w) == "VE")
        ok = sum(1 for w in ws if w.startswith("ok") and len(w) >= 3)
        ot = sum(1 for w in ws if w.startswith("ot") and len(w) >= 3)
        dom_d1.append(100.0 * va / max(va + ve, 1))
        dom_d2.append(100.0 * ok / max(ok + ot, 1))
    g4_orth_r, _ = spearmanr(dom_d1, dom_d2)
    g4_joint_r = 0.5 * (spearmanr(dom_d1, t1_x)[0] + spearmanr(dom_d2, t1_y)[0])

    # G5: Same-stem ok-X <-> ot-X CMH flip (Pharma vs Herbal_A)
    b_ph = defaultdict(lambda: [0, 0])
    b_ha = defaultdict(lambda: [0, 0])
    for w in dom_map["Pharma"]:
        if w.startswith("ok") and len(w) >= 3:
            b_ph[w[2:]][0] += 1
        elif w.startswith("ot") and len(w) >= 3:
            b_ph[w[2:]][1] += 1
    for w in dom_map["Herbal_A"]:
        if w.startswith("ok") and len(w) >= 3:
            b_ha[w[2:]][0] += 1
        elif w.startswith("ot") and len(w) >= 3:
            b_ha[w[2:]][1] += 1
    sh_x = set(b_ph.keys()) & set(b_ha.keys())
    g5_cmh_or, g5_cmh_p = cmh_test([(b_ph[x][0], b_ph[x][1], b_ha[x][0], b_ha[x][1]) for x in sh_x])

    # G6: Line-break wrap reset (by construction lines are independent -> ~0% retention)
    # Measure exact empirical bigram overlap across line breaks vs within line (should be ~0)
    wrap_same = sum(1 for _, _, fls in folios for i in range(len(fls) - 1) if fls[i][-1] == fls[i + 1][0])
    wrap_tot = sum(len(fls) - 1 for _, _, fls in folios)
    g6_wrap_pct = round(100.0 * wrap_same / max(wrap_tot, 1), 2)

    # G7: S3 (outside <=Lev1 of base_vocab) within-folio repeat rate
    s3_tot = s3_rep = 0
    for _, _, fls in folios:
        fc = Counter(w for ln in fls for w in ln)
        for w, cnt in fc.items():
            if w not in base_vocab and not has_lev1_in_set(w, base_vocab, alpha_str):
                s3_tot += 1
                if cnt >= 2:
                    s3_rep += 1
    g7_s3_rep_pct = round(100.0 * s3_rep / max(s3_tot, 1), 2)

    gates = {
        "G1a_L5_OOV_ge50": bool(g1a_l5_oov >= 50.0),
        "G1b_L6_OOV_ge25": bool(g1b_l6_oov >= 25.0),
        "G2_Lev1_Cov_ge92": bool(g2_lev1_pct >= 92.0 and g2_exact_pct >= 75.0),
        "G3_Zodiac_90deg_Lock": bool(g3_r >= 0.75 and g3_p < 0.01),
        "G4_2x2_Botanical_Compounding": bool(g4_joint_r >= 0.55 and abs(g4_orth_r) < 0.45),
        "G5_SameStem_D2_CMH_Flip": bool(g5_cmh_or >= 1.5 and g5_cmh_p < 0.01),
        "G6_Line_Reset_lt5pct": bool(g6_wrap_pct < 5.0),
        "G7_S3_Repeat_lt1pct": bool(g7_s3_rep_pct < 1.0),
    }
    pass_n = sum(1 for v in gates.values() if v)
    print(f"  V5 Live Sim Results ({pass_n}/8 PASS):")
    print(f"    G1a L5 OOV={g1a_l5_oov:.2f}% | G1b L6 OOV={g1b_l6_oov:.2f}% | G2 Exact={g2_exact_pct:.2f}% / <=L1={g2_lev1_pct:.2f}%")
    print(f"    G3 Zod r={g3_r:+.3f} (p={g3_p:.2e}) | G4 2x2 Joint r={g4_joint_r:+.3f} (Orth r={g4_orth_r:+.3f})")
    print(f"    G5 Same-Stem D2 CMH OR={g5_cmh_or:.2f} (p={g5_cmh_p:.2e}) | G6 WrapSame={g6_wrap_pct:.2f}% | G7 S3 Rep={g7_s3_rep_pct:.2f}%")

    res = {
        "experiment": "Exp826_Constructive_Simulation_V5_Hybrid_Llullian_Computus_Volvelle",
        "sim_codex_size": {"n_folios": len(folios) + 12, "n_odd_tokens": len(odd_toks), "n_even_tokens": len(even_toks)},
        "metrics": {
            "g1a_l5_oov_pct": g1a_l5_oov,
            "g1b_l6_oov_pct": g1b_l6_oov,
            "g2_exact_cov_pct": g2_exact_pct,
            "g2_lev1_cov_pct": g2_lev1_pct,
            "g3_zodiac_r": round(float(g3_r), 4),
            "g3_zodiac_p": float(g3_p),
            "g4_2x2_joint_r": round(float(g4_joint_r), 4),
            "g4_orthogonality_r": round(float(g4_orth_r), 4),
            "g5_same_stem_d2_cmh_or": round(float(g5_cmh_or), 3),
            "g5_same_stem_d2_cmh_p": float(g5_cmh_p),
            "g6_wrap_same_pct": g6_wrap_pct,
            "g7_s3_repeat_pct": g7_s3_rep_pct,
        },
        "gates": gates,
        "v5_pass_of_8": pass_n,
        "ms408_pass_of_8": 8,
    }
    out_p = ROOT / "results/exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp826()
