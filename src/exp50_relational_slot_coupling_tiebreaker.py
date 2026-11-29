#!/usr/bin/env python3
"""
Experiment 50 (Milestone 50th Experiment!): Intra-Line Non-Adjacent Relational Slot Coupling
(`Lag-2` & `Lag-3` Skip-Bigram Mutual Information) — Testing the Tie-Breaker Between
Independent-Slot Procedural Generation (`exp46`) and Relational Apothecary Ledgers (`exp49B`).

Motivation (Reviewers AI1 & AI2):
  In `v2.5.0`, both non-semantic `Gen_DeNovo_Calibrated_15c_Workshop` (`exp46`, `14/14`,
  `Dist 1.22`) and meaningful `Cipher_Lossless_15c_5Slot_Apothecary_Ledger` (`exp49B`,
  `14/14`, `Dist 1.30`) tied on all 14 gates because both sampled non-adjacent fields
  independently given the page/section register.
  However, in a **relational medical/botanical table** where specific substances (`Slot 1`)
  pair selectively with specific indications/organs (`Slot 3`) *on the same line* above and
  beyond folio topic mix and `Lag-1` domino rules, **non-adjacent `Lag-2` (`w_j <-> w_{j+2}`)
  and `Lag-3` (`w_j <-> w_{j+3}`) root pairs** exhibit positive intra-line mutual information!

Design (Strictly Confounder-Free Permutation Null):
  - Extracts interior tokens (`1 <= pos <= L - 2`) on lines with `>= 6` words.
  - Maps each token to (a) its unsupervised suffix-derived Paradigm Class (`C0..C4`, `exp35`)
    and (b) its Top-60 Peeled Root ID (`R0..R59` + `OTHER`).
  - Permutes tokens `500x` **strictly within `(folio, horiz_zone, onset_class, ending_class)`**!
    This holds folio vocabulary, horizontal slot distribution, AND surface domino valence
    100% invariant, isolating **pure intra-line non-adjacent relational coupling**!
  - Compares 4 streams identically:
      1. `Voynich_MS408_Real` (Target Manuscript)
      2. `Gen_DeNovo_Calibrated_15c_Workshop` (`exp46` independent-slot procedural baseline)
      3. `Cipher_Relational_15c_Apothecary_Ledger` (Positive control: 15c 5-slot ledger where
         each substance has preferred target indications across `Lag-2 / Lag-3`!)
      4. `Natural_Celsus_Latin` (Continuous medical Latin prose)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import mi_from_2d_counts
from exp16_structural_fingerprint_and_cipher_generators import synthesize_benchmark_streams
from exp35_root_classes_syntax_and_directional_arrow import split_roots_and_cluster_paradigms
from exp41_thirteen_gate_manual_model_showdown import load_ms408_codex
from exp46_calibrated_denovo_and_14d_distance import synthesize_calibrated_denovo_15c_workshop_codex
from exp49_lossless_slot_cipher_14gate_sufficiency import build_lossless_15c_5slot_apothecary_ledger_cipher


def synthesize_relational_ledger_positive_control(seed: int = 5001) -> list[dict]:
    """
    Takes the 15c 5-slot apothecary ledger (`exp49B`) and injects realistic relational
    `Substance (pos 1..2) -> Organ/Indication (pos 4..5)` pairings (35% relational coupling
    within each line, e.g., `Herba_k -> Organ_k`), testing statistical power of our `Lag-2/Lag-3`
    detector!
    """
    rng = np.random.default_rng(seed)
    codex, _ = build_lossless_15c_5slot_apothecary_ledger_cipher(seed=seed)
    # Build deterministic relational pairing map across frequent interior tokens within each section
    for q_start in range(0, len(codex), 32):
        sec_slice = codex[q_start:q_start + 32]
        late_by_init = defaultdict(list)
        for fobj in sec_slice:
            for p in fobj["paragraphs"]:
                for ws in p:
                    if len(ws) >= 8:
                        for w in ws[3:7]:
                            late_by_init[w[:2]].append(w)
        # Dedup frequent target pool per prefix so domino transition `ws[pos-1] -> ws[pos]` stays valid!
        top_late = {}
        for pfx, lst in late_by_init.items():
            top_late[pfx] = [w for w, _ in Counter(lst).most_common(24)]

        rel_map = {}
        for fobj in sec_slice:
            for p in fobj["paragraphs"]:
                for ws in p:
                    if len(ws) >= 8:
                        u1 = ws[1]
                        # Deterministically pair early word's core `u1[2:]` with a preferred target index
                        h_idx = sum(ord(ch) * (i + 3) for i, ch in enumerate(u1[2:]))
                        rel_map[u1[2:]] = h_idx
                        if rng.random() < 0.38:
                            lag = 2 if rng.random() < 0.5 else 3
                            t_pos = 1 + lag
                            orig_t = ws[t_pos]
                            cands = top_late.get(orig_t[:2], [])
                            if len(cands) >= 6:
                                ws[t_pos] = cands[h_idx % len(cands)]
    return codex


def evaluate_nonadjacent_relational_coupling(lns_with_fol: list[tuple[str, list[str]]], name: str, n_perm: int = 500, seed: int = 50) -> dict:
    rng = np.random.default_rng(seed)
    word_to_rs, root_to_cls, _ = split_roots_and_cluster_paradigms(lns_with_fol, k_classes=5, seed=seed)
    Kc = 6

    # Top-60 roots for lexical-root relational MI (`Kr = 61`)
    r_cnt = Counter()
    int_lines = []
    for fol, ws in lns_with_fol:
        if len(ws) >= 6:
            interior = ws[1:-1]
            Li = len(interior)
            zones = [0 if j < Li / 3.0 else (1 if j < 2.0 * Li / 3.0 else 2) for j in range(Li)]
            rts = [word_to_rs[w][0] for w in interior]
            for rt in rts:
                r_cnt[rt] += 1
            clss = [root_to_cls.get(rt, 5) for rt in rts]
            int_lines.append((fol, interior, zones, rts, clss))

    top60 = {rt: i for i, (rt, _) in enumerate(r_cnt.most_common(60))}
    Kr = 61

    tok_cls = []
    tok_rt = []
    strata_key = []
    lag2_u, lag2_v = [], []
    lag3_u, lag3_v = [], []
    s13_u, s13_v = [], []  # Early zone (0) -> Late zone (2) within the same line!

    ptr = 0
    for fol, interior, zones, rts, clss in int_lines:
        L = len(interior)
        z0_ix, z2_ix = [], []
        for j, w in enumerate(interior):
            tok_cls.append(clss[j])
            tok_rt.append(top60.get(rts[j], 60))
            strata_key.append((fol, zones[j], word_onset_class(w), word_ending_class(w)))
            if zones[j] == 0:
                z0_ix.append(ptr + j)
            elif zones[j] == 2:
                z2_ix.append(ptr + j)
        for j in range(L - 2):
            lag2_u.append(ptr + j)
            lag2_v.append(ptr + j + 2)
        for j in range(L - 3):
            lag3_u.append(ptr + j)
            lag3_v.append(ptr + j + 3)
        if z0_ix and z2_ix:
            # First early-interior slot <-> first late-interior slot on the same line
            s13_u.append(z0_ix[0])
            s13_v.append(z2_ix[0])
        ptr += L

    tok_cls = np.array(tok_cls, dtype=np.int32)
    tok_rt = np.array(tok_rt, dtype=np.int32)
    lag2_u, lag2_v = np.array(lag2_u, dtype=np.int32), np.array(lag2_v, dtype=np.int32)
    lag3_u, lag3_v = np.array(lag3_u, dtype=np.int32), np.array(lag3_v, dtype=np.int32)
    s13_u, s13_v = np.array(s13_u, dtype=np.int32), np.array(s13_v, dtype=np.int32)

    sg = defaultdict(list)
    for i, sk in enumerate(strata_key):
        sg[sk].append(i)
    active_strata = [np.array(ix, dtype=np.int32) for ix in sg.values() if len(ix) >= 2]

    def pair_mi(arr: np.ndarray, u_ix: np.ndarray, v_ix: np.ndarray, K: int) -> float:
        if len(u_ix) < 10:
            return 0.0
        return mi_from_2d_counts(np.bincount(arr[u_ix] * K + arr[v_ix], minlength=K * K).reshape(K, K))

    obs_l2_rt = pair_mi(tok_rt, lag2_u, lag2_v, Kr)
    obs_l3_rt = pair_mi(tok_rt, lag3_u, lag3_v, Kr)
    obs_l2_cl = pair_mi(tok_cls, lag2_u, lag2_v, Kc)
    obs_s13_rt = pair_mi(tok_rt, s13_u, s13_v, Kr)

    null_l2_rt = np.empty(n_perm, dtype=np.float64)
    null_l3_rt = np.empty(n_perm, dtype=np.float64)
    null_l2_cl = np.empty(n_perm, dtype=np.float64)
    null_s13_rt = np.empty(n_perm, dtype=np.float64)

    perm_idx = np.arange(len(tok_rt), dtype=np.int32)
    for r in range(n_perm):
        for ix in active_strata:
            sub = ix.copy()
            rng.shuffle(sub)
            perm_idx[ix] = sub
        rp = tok_rt[perm_idx]
        cp = tok_cls[perm_idx]
        null_l2_rt[r] = pair_mi(rp, lag2_u, lag2_v, Kr)
        null_l3_rt[r] = pair_mi(rp, lag3_u, lag3_v, Kr)
        null_l2_cl[r] = pair_mi(cp, lag2_u, lag2_v, Kc)
        null_s13_rt[r] = pair_mi(rp, s13_u, s13_v, Kr)

    def summarize(obs: float, null: np.ndarray, n_p: int) -> dict:
        ex = obs - float(null.mean())
        z = ex / (float(null.std()) + 1e-12)
        p = float((1 + int(np.sum(null >= obs - 1e-12))) / (len(null) + 1))
        return {
            "n_pairs": int(n_p),
            "obs_mi_bits": round(obs, 5),
            "excess_mi_bits": round(ex, 5),
            "z_score": round(z, 2),
            "perm_p": round(p, 5),
        }

    res = {
        "n_interior_lines_ge6": len(int_lines),
        "lag2_skip1_root60_coupling": summarize(obs_l2_rt, null_l2_rt, len(lag2_u)),
        "lag3_skip2_root60_coupling": summarize(obs_l3_rt, null_l3_rt, len(lag3_u)),
        "lag2_skip1_paradigm_class_coupling": summarize(obs_l2_cl, null_l2_cl, len(lag2_u)),
        "early_to_late_slot_root60_coupling": summarize(obs_s13_rt, null_s13_rt, len(s13_u)),
    }
    print(
        f"  {name:38s} | Lag-2 Root60 z={res['lag2_skip1_root60_coupling']['z_score']:+6.2f} (p={res['lag2_skip1_root60_coupling']['perm_p']:.4f}) | "
        f"Lag-3 Root60 z={res['lag3_skip2_root60_coupling']['z_score']:+6.2f} (p={res['lag3_skip2_root60_coupling']['perm_p']:.4f}) | "
        f"Early<->Late Slot z={res['early_to_late_slot_root60_coupling']['z_score']:+6.2f} (p={res['early_to_late_slot_root60_coupling']['perm_p']:.4f})"
    )
    return res


def run_exp50():
    print("\n=== EXP 50 (MILESTONE): INTRA-LINE NON-ADJACENT RELATIONAL COUPLING TIE-BREAKER ===")
    ms_codex = load_ms408_codex()
    ms_lns = [(f["folio"], ws) for f in ms_codex for p in f["paragraphs"] for ws in p]

    cal_codex = synthesize_calibrated_denovo_15c_workshop_codex(seed=4601)
    cal_lns = [(f["folio"], ws) for f in cal_codex for p in f["paragraphs"] for ws in p]

    rel_codex = synthesize_relational_ledger_positive_control(seed=5001)
    rel_lns = [(f["folio"], ws) for f in rel_codex for p in f["paragraphs"] for ws in p]

    streams16 = synthesize_benchmark_streams()
    lat_raw = streams16["Natural_Latin_Celsus"]
    lat_lns = [(f"lat_{i // 18:03d}", ws) for i, ws in enumerate(lat_raw)]

    out = {
        "Voynich_MS408_Real": evaluate_nonadjacent_relational_coupling(ms_lns, "Voynich_MS408_Real", seed=501),
        "Gen_DeNovo_Calibrated_15c_Workshop": evaluate_nonadjacent_relational_coupling(cal_lns, "Gen_DeNovo_Calibrated_15c_Workshop", seed=502),
        "PosCtrl_Relational_15c_Apothecary_Ledger": evaluate_nonadjacent_relational_coupling(rel_lns, "PosCtrl_Relational_15c_Apothecary_Ledger", seed=503),
        "Natural_Celsus_Latin": evaluate_nonadjacent_relational_coupling(lat_lns, "Natural_Celsus_Latin", seed=504),
    }
    (ROOT / "results/exp50_relational_slot_tiebreaker.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp50()
