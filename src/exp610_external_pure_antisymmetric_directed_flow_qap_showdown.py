#!/usr/bin/env python3
"""
Exp610 (External Decipherment Confrontation / 勝負手):
Orthogonal Symmetric-vs-Antisymmetric Decomposition of Top-15 Function-Word QAP —
Pure Directed Flow `A = (M - M^T)/2` vs Symmetric Hub `S = (M + M^T)/2` Across
Forward European, Mirror-Reversed European, Classical Chinese, Encrypted-Latin PosCtrl,
and Shuffled-MS408 NegCtrl.

Prior-check context (src/check_prior_experiments.py):
  - Directly resolves the Exp607 open question: Exp607 showed Forward European (+3.87) >
    Mirror-Reversed European (+2.92) > Classical Chinese (+2.23), exposing a ~+2.5..+3.0 SD
    universal natural-language symmetric-hub floor.
  - Mathematically decomposes every double-centered zero-diagonal 15x15 log-PMI matrix M into:
      * S = (M + M^T) / 2  (100% undirected symmetric co-occurrence hub structure)
      * A = (M - M^T) / 2  (100% pure skew-symmetric directed transition flow; zero symmetric energy!)
  - Runs the EXACT blind Odd->Even QAP + 1,000x permutation test independently on A and on S,
    and also checks how much of M's off-diagonal variance is antisymmetric in each corpus.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp604_external_top15_function_word_transition_network_qap_showdown import (
    _build_top15_pmi_matrix,
    _chunk_words,
    _offdiag_corr,
    _qap_2opt,
)

OUT_JSON = ROOT / "results" / "exp610_external_pure_antisymmetric_directed_flow_qap_showdown.json"


def _decompose(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    S = 0.5 * (M + M.T)
    A = 0.5 * (M - M.T)
    mask = ~np.eye(M.shape[0], dtype=bool)
    e_tot = float(np.sum(M[mask] ** 2))
    e_anti = float(np.sum(A[mask] ** 2))
    frac_anti = e_anti / max(e_tot, 1e-12)
    return S, A, frac_anti


def _eval_component(
    M1_o: np.ndarray,
    M1_e: np.ndarray,
    M2_o: np.ndarray,
    M2_e: np.ndarray,
    seed: int,
) -> dict:
    perm, r_odd = _qap_2opt(M1_o, M2_o, n_restarts=18, seed=seed)
    r_even = _offdiag_corr(M1_e, M2_e, perm)
    rng = random.Random(seed + 1000)
    k = M1_e.shape[0]
    null_rs = []
    for _ in range(1000):
        rp = list(range(k))
        rng.shuffle(rp)
        null_rs.append(_offdiag_corr(M1_e, M2_e, rp))
    arr = np.array(null_rs)
    z = (r_even - arr.mean()) / max(arr.std(), 1e-9)
    p = (int(np.sum(arr >= r_even)) + 1) / 1001.0
    return {
        "train_odd_r": round(r_odd, 4),
        "blind_even_r": round(r_even, 4),
        "blind_even_z": round(float(z), 2),
        "blind_even_perm_p": round(float(p), 4),
    }


def run_exp610() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [
        [t.word for t in ln.tokens]
        for ln in lines_obj
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"
    ]
    ms_odd, ms_even = ms_b[0::2], ms_b[1::2]
    v_ms = [w for w, _ in Counter(w for ws in ms_b for w in ws).most_common(15)]

    rng = random.Random(42)
    ms_shuf = [rng.sample(ws, len(ws)) for ws in ms_b]
    ms_shuf_o, ms_shuf_e = ms_shuf[0::2], ms_shuf[1::2]

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())
    mc_w = [w.lower() for w in lat_data["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    ce_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text().split() if w.isalpha()]
    it_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text().split() if w.isalpha()]

    bc_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")[:60000]
    bc_c = [ch for ch in bc_txt if "\u4e00" <= ch <= "\u9fff"]
    sn_txt = (ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8")
    sn_c = [ch for ch in sn_txt if "\u4e00" <= ch <= "\u9fff"]

    mc_l = _chunk_words(mc_w, 7)
    ce_l = _chunk_words(ce_w, 9)
    it_l = _chunk_words(it_w, 9)
    bc_l = _chunk_words(bc_c, 9)
    sn_l = _chunk_words(sn_c, 9)

    mc_rev = [ws[::-1] for ws in mc_l]
    ce_rev = [ws[::-1] for ws in ce_l]
    it_rev = [ws[::-1] for ws in it_l]

    v_mc = [w for w, _ in Counter(mc_w).most_common(15)]
    v_ce = [w for w, _ in Counter(ce_w).most_common(15)]
    v_it = [w for w, _ in Counter(it_w).most_common(15)]
    v_bc = [w for w, _ in Counter(bc_c).most_common(15)]
    v_sn = [w for w, _ in Counter(sn_c).most_common(15)]

    mc_q0, mc_q1, mc_q2, mc_q3 = mc_l[0::4], mc_l[1::4], mc_l[2::4], mc_l[3::4]
    ep = list(range(15))
    rng.shuffle(ep)
    v_mc_enc = [v_mc[i] for i in ep]

    pairs = [
        ("PosCtrl_Encrypted_Macer_vs_Macer", mc_q0, mc_q2, mc_q1, mc_q3, v_mc_enc, v_mc, 20),
        ("Fwd_Latin_Macer", ms_odd, ms_even, mc_l[0::2], mc_l[1::2], v_ms, v_mc, 21),
        ("Rev_Latin_Macer_Mirror", ms_odd, ms_even, mc_rev[0::2], mc_rev[1::2], v_ms, v_mc, 22),
        ("Fwd_Old_Italian", ms_odd, ms_even, it_l[0::2], it_l[1::2], v_ms, v_it, 23),
        ("Rev_Old_Italian_Mirror", ms_odd, ms_even, it_rev[0::2], it_rev[1::2], v_ms, v_it, 24),
        ("Fwd_Latin_Celsus", ms_odd, ms_even, ce_l[0::2], ce_l[1::2], v_ms, v_ce, 25),
        ("Rev_Latin_Celsus_Mirror", ms_odd, ms_even, ce_rev[0::2], ce_rev[1::2], v_ms, v_ce, 26),
        ("NonEuro_Classical_Chinese_Bencao", ms_odd, ms_even, bc_l[0::2], bc_l[1::2], v_ms, v_bc, 27),
        ("NonEuro_Classical_Chinese_Shennong", ms_odd, ms_even, sn_l[0::2], sn_l[1::2], v_ms, v_sn, 28),
        ("NegCtrl_Shuffled_MS408_vs_Macer", ms_shuf_o, ms_shuf_e, mc_l[0::2], mc_l[1::2], v_ms, v_mc, 29),
    ]

    # Antisymmetric energy fraction of full corpora
    energy_fracs = {}
    for name, lines, vocab in [
        ("MS408_Currier_B", ms_b, v_ms),
        ("Latin_Macer", mc_l, v_mc),
        ("Old_Italian", it_l, v_it),
        ("Latin_Celsus", ce_l, v_ce),
        ("Classical_Chinese_Bencao", bc_l, v_bc),
        ("Classical_Chinese_Shennong", sn_l, v_sn),
        ("Shuffled_MS408", ms_shuf, v_ms),
    ]:
        _, _, fa = _decompose(_build_top15_pmi_matrix(lines, vocab))
        energy_fracs[name] = round(100.0 * fa, 2)

    results = []
    for label, l1o, l1e, l2o, l2e, v1, v2, sd in pairs:
        S1o, A1o, _ = _decompose(_build_top15_pmi_matrix(l1o, v1))
        S1e, A1e, _ = _decompose(_build_top15_pmi_matrix(l1e, v1))
        S2o, A2o, _ = _decompose(_build_top15_pmi_matrix(l2o, v2))
        S2e, A2e, _ = _decompose(_build_top15_pmi_matrix(l2e, v2))
        res_a = _eval_component(A1o, A1e, A2o, A2e, seed=sd)
        res_s = _eval_component(S1o, S1e, S2o, S2e, seed=sd + 100)
        results.append({
            "label": label,
            "pure_antisymmetric_A": res_a,
            "pure_symmetric_S": res_s,
        })

    def _grp(prefix: str, key: str) -> float:
        return round(float(np.mean([r[key]["blind_even_z"] for r in results if r["label"].startswith(prefix)])), 2)

    out = {
        "experiment": "Exp610 (External Decipherment Confrontation): Orthogonal Symmetric (`S`) vs Pure Antisymmetric Directed Flow (`A`) Top-15 QAP Showdown",
        "antisymmetric_variance_pct_of_M": energy_fracs,
        "group_mean_blind_even_z": {
            "pure_antisymmetric_A": {
                "Forward_European_mean_z": _grp("Fwd_", "pure_antisymmetric_A"),
                "MirrorReversed_European_mean_z": _grp("Rev_", "pure_antisymmetric_A"),
                "NonEuropean_ClassicalChinese_mean_z": _grp("NonEuro_", "pure_antisymmetric_A"),
            },
            "pure_symmetric_S": {
                "Forward_European_mean_z": _grp("Fwd_", "pure_symmetric_S"),
                "MirrorReversed_European_mean_z": _grp("Rev_", "pure_symmetric_S"),
                "NonEuropean_ClassicalChinese_mean_z": _grp("NonEuro_", "pure_symmetric_S"),
            },
        },
        "comparisons": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp610()
