#!/usr/bin/env python3
"""
Exp883 ([Hole L3-1]): Head-to-Head Elimination of 4 Competing Historical/
Physical Mechanisms on 3 Discriminative Metrics Where They DISAGREE
=============================================================================
Rather than testing metrics where multiple models fit equally well, we test
4 competing mechanisms on 3 DISCRIMINATIVE metrics where their predictions
contradict each other:
  - M1_Table_18x72x18_Seam (Combinatorial 3-part table + R3->R1 seam + 1-line reset)
  - M2_SelfCitation_CopyMutate (Timm-Schinner style: copy/1-char mutate from prev lines)
  - M3_CardanGrille_Sliding (Rugg-style 2D syllable table read through a sliding grille)
  - M4_1Line_Latin_Medical (Real Celsus Latin medical prose in 1-line records)

3 Discriminative Metrics (evaluated identically on MS 408 & M1..M4):
  - D1: Cross-Line Adjacent-Line First-Occurrence Lev==1 Copy Excess (pp & z):
        When a word appears for the FIRST TIME on a folio in Line i, how much
        more often does a Lev==1 neighbor exist in Line i-1 vs a random line
        on the same folio? (M2 spikes; M1/M3/M4 ~0)
  - D2: Paragraph-Boundary Lexical Continuity Drop Ratio (CrossPara / InPara):
        Ratio of Jaccard overlap across a paragraph break on the same folio
        vs consecutive lines within the same paragraph. (M4/Real drops sharply;
        M1/M2/M3 bleed across or stay flat!)
  - D3: Within-Folio Heaps' Law Innovation Exponent beta (log V / log N):
        How fast new word types accumulate inside a single folio.
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    strip_with_rings,
)
from exp881_pharma_sameblock_and_samefolio_label_to_prose_1to1_test import lev1


def eval_3_discriminative_metrics(folios_paras: list[list[list[list[str]]]], rng: np.random.Generator) -> dict:
    """
    folios_paras: list of folios -> list of paragraphs -> list of lines -> list of words.
    """
    # D1: First-occurrence Lev==1 neighbor in IMMEDIATELY PRECEDING line vs random line on same folio
    obs_hits, obs_tot = 0, 0
    ctrl_hits, ctrl_tot = 0, 0

    # D2: Within-paragraph consecutive line Jaccard vs Cross-paragraph boundary Jaccard (same folio)
    in_para_j, cross_para_j = [], []

    # D3: Within-folio Heaps exponent beta (fit log V(t) vs log t at 4 checkpoints per folio >= 100 tok)
    heaps_betas = []

    for paras in folios_paras:
        flat_lines = [ln for p in paras for ln in p if ln]
        if len(flat_lines) < 5:
            continue

        # D1
        seen_on_folio = set()
        for li, ln in enumerate(flat_lines):
            if li > 0:
                prev_set = set(flat_lines[li - 1])
                # Pick a random non-adjacent line on same folio for matched control
                cands = [k for k in range(len(flat_lines)) if abs(k - li) >= 2]
                rand_set = set(flat_lines[cands[int(rng.integers(0, len(cands)))]]) if cands else prev_set
                for w in ln:
                    if w not in seen_on_folio:
                        obs_tot += 1
                        if any(lev1(w, pw) and w != pw for pw in prev_set):
                            obs_hits += 1
                        ctrl_tot += 1
                        if any(lev1(w, rw) and w != rw for rw in rand_set):
                            ctrl_hits += 1
            seen_on_folio.update(ln)

        # D2
        for pi, p in enumerate(paras):
            for li in range(len(p) - 1):
                s1, s2 = set(p[li]), set(p[li + 1])
                if s1 and s2:
                    in_para_j.append(len(s1 & s2) / len(s1 | s2))
            if pi + 1 < len(paras) and p and paras[pi + 1]:
                s1, s2 = set(p[-1]), set(paras[pi + 1][0])
                if s1 and s2:
                    cross_para_j.append(len(s1 & s2) / len(s1 | s2))

        # D3: Heaps beta
        toks = [w for ln in flat_lines for w in ln]
        if len(toks) >= 80:
            pts = [20, 40, 60, len(toks)]
            xs = [math.log(t) for t in pts]
            ys = [math.log(len(set(toks[:t]))) for t in pts]
            slope = float(np.polyfit(xs, ys, 1)[0])
            heaps_betas.append(slope)

    obs_pct = 100.0 * obs_hits / max(obs_tot, 1)
    ctrl_pct = 100.0 * ctrl_hits / max(ctrl_tot, 1)
    exc_pp = obs_pct - ctrl_pct
    # Standard error for two proportions
    p_pool = (obs_hits + ctrl_hits) / max(obs_tot + ctrl_tot, 1)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / max(obs_tot, 1) + 1.0 / max(ctrl_tot, 1)), 1e-12))
    z_d1 = (obs_pct / 100.0 - ctrl_pct / 100.0) / se

    m_in = float(np.mean(in_para_j)) if in_para_j else 0.0
    m_cr = float(np.mean(cross_para_j)) if cross_para_j else 0.0
    drop_ratio = m_cr / max(m_in, 1e-6)
    m_heaps = float(np.mean(heaps_betas)) if heaps_betas else 0.0

    return {
        "D1_adj_lev1_obs_pct": round(obs_pct, 2),
        "D1_adj_lev1_ctrl_pct": round(ctrl_pct, 2),
        "D1_adj_lev1_excess_pp": round(exc_pp, 2),
        "D1_adj_lev1_z": round(z_d1, 2),
        "D2_in_para_jacc": round(m_in, 4),
        "D2_cross_para_jacc": round(m_cr, 4),
        "D2_cross_over_in_ratio": round(drop_ratio, 3),
        "D3_heaps_beta": round(m_heaps, 4),
    }


def gen_m1_table(shape_spec, r1_p, r2_p, r3_p, seam_trans, rng):
    """M1: Combinatorial 18x72x18 table + R3->R1 seam + 1-line reset (no cross-line memory)."""
    out = []
    r1_k, r1_w = zip(*r1_p)
    r2_k, r2_w = zip(*r2_p)
    r3_k, r3_w = zip(*r3_p)
    for paras in shape_spec:
        f_out = []
        for p in paras:
            p_out = []
            for l_len in p:
                ln = []
                prev_r3 = None
                for wi in range(l_len):
                    if wi == 0 or prev_r3 not in seam_trans:
                        pre = r1_k[int(rng.choice(len(r1_k), p=r1_w))]
                    else:
                        sk, sw = zip(*seam_trans[prev_r3])
                        pre = sk[int(rng.choice(len(sk), p=sw))]
                    st = r2_k[int(rng.choice(len(r2_k), p=r2_w))]
                    sf = r3_k[int(rng.choice(len(r3_k), p=r3_w))]
                    ln.append(pre + st + sf)
                    prev_r3 = sf
                p_out.append(ln)
            f_out.append(p_out)
        out.append(f_out)
    return out


def gen_m2_self_citation(shape_spec, vocab_pool, rng, p_copy=0.45):
    """M2: Timm-Schinner style self-citation (copy from previous 1-2 lines & mutate 1 char)."""
    alpha = "acdefghiklmnopqrsty"
    out = []
    for paras in shape_spec:
        f_out = []
        recent = []
        for p in paras:
            p_out = []
            for l_len in p:
                ln = []
                for _ in range(l_len):
                    if recent and rng.random() < p_copy:
                        base = recent[int(rng.integers(0, len(recent)))]
                        if len(base) >= 3 and rng.random() < 0.70:
                            idx = int(rng.integers(0, len(base)))
                            ch = alpha[int(rng.integers(0, len(alpha)))]
                            w = base[:idx] + ch + base[idx + 1 :]
                        else:
                            w = base
                    else:
                        w = vocab_pool[int(rng.integers(0, len(vocab_pool)))]
                    ln.append(w)
                p_out.append(ln)
                recent = (recent + ln)[-20:]
            f_out.append(p_out)
        out.append(f_out)
    return out


def gen_m3_cardan_grille(shape_spec, r1_list, r2_list, r3_list, rng):
    """M3: Rugg-style 2D table read through a 3-aperture sliding grille (fixed small local pool per folio)."""
    out = []
    for paras in shape_spec:
        # 18x18 table of cells per folio/sheet (small cyclic grille shifts)
        t_r1 = [r1_list[int(rng.integers(0, len(r1_list)))] for _ in range(24)]
        t_r2 = [r2_list[int(rng.integers(0, len(r2_list)))] for _ in range(24)]
        t_r3 = [r3_list[int(rng.integers(0, len(r3_list)))] for _ in range(24)]
        f_out = []
        pos = 0
        for p in paras:
            p_out = []
            for l_len in p:
                ln = []
                for wi in range(l_len):
                    idx = (pos + wi) % 24
                    ln.append(t_r1[idx] + t_r2[(idx + 3) % 24] + t_r3[(idx + 7) % 24])
                pos = (pos + 5) % 24
                p_out.append(ln)
            f_out.append(p_out)
        out.append(f_out)
    return out


def gen_m4_latin(shape_spec, lat_words):
    """M4: Real Celsus Latin medical prose laid out into MS 408's exact folio/paragraph/line shapes."""
    out = []
    pos = 0
    n_lat = len(lat_words)
    for paras in shape_spec:
        f_out = []
        for p in paras:
            p_out = []
            for l_len in p:
                ln = [lat_words[(pos + k) % n_lat] for k in range(l_len)]
                pos += l_len
                p_out.append(ln)
            f_out.append(p_out)
        out.append(f_out)
    return out


def run_exp883() -> dict:
    print("=== Exp883 ([Hole L3-1]): 4 Competing Mechanisms Head-to-Head on 3 Discriminative Metrics ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if r.locus_class == "P"]
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    # Group MS 408 prose into folios -> paragraphs -> lines
    by_fol = defaultdict(list)
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        is_new_para = r.locus_type.startswith("@")
        by_fol[r.folio].append((is_new_para, [t.word for t in r.tokens]))

    ms408_struct = []
    shape_spec = []
    for fol, seq in sorted(by_fol.items()):
        paras = []
        cur = []
        for is_new, ws in seq:
            if is_new and cur:
                paras.append(cur)
                cur = []
            cur.append(ws)
        if cur:
            paras.append(cur)
        if sum(len(p) for p in paras) >= 6:
            ms408_struct.append(paras)
            shape_spec.append([[len(ln) for ln in p] for p in paras])

    # Extract empirical distributions for M1 & M2
    trs = [strip_with_rings(w, r1_s, r3_s) for w in all_ws]
    c1 = Counter(p for p, _, _ in trs if p in r1_set)
    c2 = Counter(st for _, st, _ in trs if st in r2_set)
    c3 = Counter(sf for _, _, sf in trs if sf in r3_set)
    r1_p = [(k, v / sum(c1.values())) for k, v in c1.items()]
    r2_p = [(k, v / sum(c2.values())) for k, v in c2.items()]
    r3_p = [(k, v / sum(c3.values())) for k, v in c3.items()]

    seam_cnt = defaultdict(Counter)
    for paras in ms408_struct:
        for p in paras:
            for ln in p:
                t_ln = [strip_with_rings(w, r1_s, r3_s) for w in ln]
                for j in range(len(t_ln) - 1):
                    if t_ln[j][2] in r3_set and t_ln[j + 1][0] in r1_set:
                        seam_cnt[t_ln[j][2]][t_ln[j + 1][0]] += 1
    seam_trans = {k: [(k2, v2 / sum(c.values())) for k2, v2 in c.items()] for k, c in seam_cnt.items()}

    _, lat_words = load_latin_benchmark(max_tokens=33000)
    vocab_pool = list(Counter(all_ws).keys())

    rng = np.random.default_rng(883)
    models = {
        "MS408_Real": ms408_struct,
        "M1_Table_18x72x18_Seam": gen_m1_table(shape_spec, r1_p, r2_p, r3_p, seam_trans, rng),
        "M2_SelfCitation_CopyMutate": gen_m2_self_citation(shape_spec, vocab_pool, rng),
        "M3_CardanGrille_Sliding": gen_m3_cardan_grille(shape_spec, sorted(r1_set), sorted(r2_set), sorted(r3_set), rng),
        "M4_1Line_Latin_Medical": gen_m4_latin(shape_spec, lat_words),
    }

    res = {}
    for name, struct in models.items():
        m = eval_3_discriminative_metrics(struct, rng)
        res[name] = m
        print(
            f"  [{name:26s}] D1_Lev1Exc={m['D1_adj_lev1_excess_pp']:+5.2f}pp (z={m['D1_adj_lev1_z']:+5.2f}) | "
            f"D2_ParaRatio={m['D2_cross_over_in_ratio']:.3f} ({m['D2_cross_para_jacc']:.3f}/{m['D2_in_para_jacc']:.3f}) | "
            f"D3_Heaps={m['D3_heaps_beta']:.4f}"
        )

    out = {
        "experiment": "Exp883_4_Competing_Mechanisms_Discriminative_Elimination_Audit",
        "n_folios_evaluated": len(ms408_struct),
        "results": res,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp883_4_competing_mechanisms_discriminative_elimination_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp883()
