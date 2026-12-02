#!/usr/bin/env python3
"""
voynich_crib_test.py — Community-Standard Automated Glossary / Crib Verification CLI
====================================================================================
Objectively evaluates ANY proposed `voynich_stem,plaintext_word` glossary CSV against
Yale Beinecke MS 408 and a historical reference corpus (default: 11th-century *Macer
Floridus*) across 4 pre-registered, zero-circularity statistical gates:

  Gate 1 — Anchor-Submatrix Relational Alignment (`200x` random-bijection permutation `p`):
           Do the proposed cribs align the off-diagonal transition (`0.6`) and folio co-occurrence
           (`0.4`) submatrices significantly above random bijections on the exact same anchor set?
  Gate 2 — Positional Slot Concordance (`Spearman r` & `p`):
           Do the proposed Voynich stems occupy the same relative line-slot quintiles as
           their proposed reference-corpus translations?
  Gate 3 — Line-Final `<EOS>` Terminator Alignment (`Spearman r` & permutation `z`):
           Do proposed clause/entry terminators (`-ary`, `-m`, etc.) align with `<EOS>`-
           enriched words in the reference corpus?
  Gate 4 — Overall Composite Verdict (`PASS / BORDERLINE / REJECT`) combining all 3 gates.

Usage:
    python3 voynich_crib_test.py --demo
    python3 voynich_crib_test.py --cribs my_glossary.csv
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp113_end_to_end_encrypted_macer_benchmark import _build_single_corpus_relational


def evaluate_crib_glossary(
    crib_pairs: list[tuple[str, str]],
    target_folios: list[list[list[str]]],
    ref_folios: list[list[list[str]]],
    n_perm: int = 200,
    seed: int = 11801,
) -> dict:
    """Score a proposed list of `(target_word, ref_word)` cribs against random permutations."""
    c_tgt = Counter(w for fl in target_folios for ws in fl for w in ws)
    c_ref = Counter(w for fl in ref_folios for ws in fl for w in ws)
    v_tgt = [w for w, _ in c_tgt.most_common(160)]
    v_ref = [w for w, _ in c_ref.most_common(160)]
    ti = {w: i for i, w in enumerate(v_tgt)}
    ri = {w: i for i, w in enumerate(v_ref)}

    valid = [(ti[tw], ri[rw]) for tw, rw in crib_pairs if tw in ti and rw in ri]
    # Deduplicate preserving order
    seen_t, seen_r, clean = set(), set(), []
    for a, b in valid:
        if a not in seen_t and b not in seen_r:
            seen_t.add(a); seen_r.add(b); clean.append((a, b))
    if len(clean) < 5:
        return {"n_valid_cribs": len(clean), "verdict": "INSUFFICIENT_CRIBS (need >= 5 in top-160 vocab)", "composite_z": 0.0}

    Tt, Ct, It, pos_t = _build_single_corpus_relational(target_folios, v_tgt)
    Tr, Cr, Ir, pos_r = _build_single_corpus_relational(ref_folios, v_ref)

    anch_t = np.array([a for a, _ in clean], dtype=int)
    anch_r = np.array([b for _, b in clean], dtype=int)

    # Gate 1: Anchor-induced relational coherence (correlation between target and ref transition/co-occurrence submatrices on the cribs + propagation sharpness)
    sub_Tt = Tt[np.ix_(anch_t, anch_t)]
    sub_Tr = Tr[np.ix_(anch_r, anch_r)]
    sub_Ct = Ct[np.ix_(anch_t, anch_t)]
    sub_Cr = Cr[np.ix_(anch_r, anch_r)]
    # Off-diagonal cosine alignment of transition & co-occurrence submatrices
    mask_off = ~np.eye(len(clean), dtype=bool)
    def _off_cos(A, B):
        va, vb = A[mask_off], B[mask_off]
        na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        return float(np.dot(va, vb) / max(na * nb, 1e-12)) if (na > 1e-12 and nb > 1e-12) else 0.0

    obs_trans_cos = _off_cos(sub_Tt, sub_Tr)
    obs_cooc_cos = _off_cos(sub_Ct, sub_Cr)
    obs_rel = 0.6 * obs_trans_cos + 0.4 * obs_cooc_cos

    # Gate 2: Positional Slot Concordance
    r_slot, p_slot = spearmanr(pos_t[anch_t], pos_r[anch_r])
    r_slot = 0.0 if np.isnan(r_slot) else float(r_slot)
    p_slot = 1.0 if np.isnan(p_slot) else float(p_slot)

    # Gate 3: Line-Final `<EOS>` Terminator Alignment (column 3 of unstandardized I is final_rate; use I_std[:, 3])
    r_eos, p_eos = spearmanr(It[anch_t, 3], Ir[anch_r, 3])
    r_eos = 0.0 if np.isnan(r_eos) else float(r_eos)

    # Permutation null (`n_perm` random bijections on the SAME anchor sets -> zero frequency bias!)
    rng = np.random.default_rng(seed)
    null_rels, null_slots, null_eos = [], [], []
    for _ in range(n_perm):
        perm_r = rng.permutation(anch_r)
        nt = _off_cos(sub_Tt, Tr[np.ix_(perm_r, perm_r)])
        nc = _off_cos(sub_Ct, Cr[np.ix_(perm_r, perm_r)])
        null_rels.append(0.6 * nt + 0.4 * nc)
        rs = spearmanr(pos_t[anch_t], pos_r[perm_r])[0]
        null_slots.append(0.0 if np.isnan(rs) else float(rs))
        re_s = spearmanr(It[anch_t, 3], Ir[perm_r, 3])[0]
        null_eos.append(0.0 if np.isnan(re_s) else float(re_s))

    arr_r = np.array(null_rels, dtype=np.float64)
    arr_s = np.array(null_slots, dtype=np.float64)
    arr_e = np.array(null_eos, dtype=np.float64)
    z_rel = float((obs_rel - arr_r.mean()) / max(arr_r.std(), 1e-6))
    p_rel = float((1 + np.sum(arr_r >= obs_rel - 1e-12)) / (n_perm + 1))
    z_slot = float((r_slot - arr_s.mean()) / max(arr_s.std(), 1e-6))
    z_eos = float((r_eos - arr_e.mean()) / max(arr_e.std(), 1e-6))
    comp_z = float((z_rel + z_slot + 0.5 * z_eos) / np.sqrt(2.25))

    if comp_z >= 2.5 and p_rel < 0.05 and r_slot > 0.25:
        verdict = "PASS (Statistically coherent crib set)"
    elif comp_z >= 1.5 and (p_rel < 0.10 or r_slot > 0.25):
        verdict = "BORDERLINE (Partial structural signal; needs more cribs)"
    else:
        verdict = "REJECT (Indistinguishable from random glossary)"

    return {
        "n_valid_cribs": len(clean),
        "relational_alignment_score": round(obs_rel, 4),
        "relational_perm_z": round(z_rel, 2),
        "relational_perm_p": round(p_rel, 4),
        "slot_concordance_r": round(r_slot, 4),
        "slot_concordance_p": round(p_slot, 4),
        "eos_alignment_r": round(r_eos, 4),
        "composite_z": round(comp_z, 2),
        "verdict": verdict,
    }


def _load_macer_folios() -> list[list[list[str]]]:
    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    folios = []
    for ch in med_db["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"]:
        fl = [[w.lower() for w in (ln.split() if isinstance(ln, str) else ln) if w.isalpha()] for ln in ch["lines"]]
        fl = [ws for ws in fl if len(ws) >= 2]
        if fl:
            folios.append(fl)
    return folios


def _load_ms408_peeled_folios() -> list[list[list[str]]]:
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_recs)
    by_f = {}
    for l in lines:
        if l.locus_class == "P" and len(l.tokens) >= 2:
            ws = [t.word for t in l.tokens]
            L = len(ws)
            sts = [peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1) for j, w in enumerate(ws)]
            by_f.setdefault(l.folio, []).append(sts)
    return [by_f[f] for f in sorted(by_f)]


def main():
    parser = argparse.ArgumentParser(description="Voynich MS 408 Automated Glossary / Crib Verification CLI")
    parser.add_argument("--cribs", type=str, help="Path to CSV with 2 columns: target_stem,ref_word")
    parser.add_argument("--demo", action="store_true", help="Run built-in positive control (true encrypted Macer cribs) vs negative control (random Voynich-Latin glossary)")
    args = parser.parse_args()

    macer = _load_macer_folios()
    if args.demo or not args.cribs:
        print("=" * 76)
        print("VOYNICH CRIB TEST CLI — BUILT-IN POSITIVE vs. NEGATIVE CONTROL DEMO")
        print("=" * 76)
        # Positive Control: 25 true cribs from Macer Even -> Macer Odd
        m_odd, m_even = macer[0::2], macer[1::2]
        shared = sorted(set(w for fl in m_odd for ws in fl for w in ws) & set(w for fl in m_even for ws in fl for w in ws))
        c_all = Counter(w for fl in macer for ws in fl for w in ws)
        top25 = sorted(shared, key=lambda w: (-c_all[w], w))[:25]
        res_pos = evaluate_crib_glossary([(w, w) for w in top25], m_even, m_odd, n_perm=200, seed=11801)
        print(f"  [Positive Control: 25 True Macer Cribs]   RelZ={res_pos['relational_perm_z']:+5.2f} (p={res_pos['relational_perm_p']:.4f}) | Slot r={res_pos['slot_concordance_r']:+.3f} | CompZ={res_pos['composite_z']:+5.2f} -> {res_pos['verdict']}")

        # Negative Control: 25 random MS 408 stems paired with top-25 Macer words
        ms_fols = _load_ms408_peeled_folios()
        c_ms = Counter(w for fl in ms_fols for ws in fl for w in ws)
        top25_ms = [w for w, _ in c_ms.most_common(25)]
        rng = np.random.default_rng(11802)
        shuf_lat = list(rng.permutation(top25))
        res_neg = evaluate_crib_glossary(list(zip(top25_ms, shuf_lat)), ms_fols, macer, n_perm=200, seed=11802)
        print(f"  [Negative Control: 25 Random MS408-Latin] RelZ={res_neg['relational_perm_z']:+5.2f} (p={res_neg['relational_perm_p']:.4f}) | Slot r={res_neg['slot_concordance_r']:+.3f} | CompZ={res_neg['composite_z']:+5.2f} -> {res_neg['verdict']}")
        return

    rows = []
    with open(args.cribs, encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) >= 2 and not row[0].strip().startswith("#") and row[0].strip().lower() not in ("voynich", "voynich_stem", "stem", "target"):
                rows.append((row[0].strip(), row[1].strip().lower()))
    ms_fols = _load_ms408_peeled_folios()
    res = evaluate_crib_glossary(rows, ms_fols, macer, n_perm=500, seed=11809)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
