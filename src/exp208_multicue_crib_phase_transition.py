#!/usr/bin/env python3
"""
Exp208: Known-Plaintext Crib Phase-Transition Frontier on the 4-Cue Decipherment Solver
(Exp204) — Measuring Exact Unanchored Recovery as k = 0, 3, 5, 10, 15, 20 Cribs Are Anchored.

To plan real plaintext decipherment operationally, we must know:
  (1) How many confirmed historical cribs (`k`) are needed before the 4-Cue Solver
      (`Freq + Slot + Paradigm + PMI`) triggers an avalanche on the REMAINING unanchored
      vocabulary of a slot-inflected medieval pharmacopoeia?
  (2) WHICH anchor strategy yields the highest leverage per crib:
        - Random k anchors
        - Top-Frequency k anchors (most frequent words)
        - Highest-PMI-Hub k anchors (strongest relational bridge words)

Evaluated strictly on disjoint Odd-Half Macer target vs. Even-Half Slot-Inflected Encrypted
Macer source (`Top-30` peeled stems, evaluating ONLY the `N - k` unanchored stems!).
"""
import json
import random
import re
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp204_multicue_anchored_decipherment_solver import _extract_4cue_profile

OUT_JSON = ROOT / "results" / "exp208_multicue_crib_phase_transition.json"


def _solve_with_k_anchors(
    Fs: np.ndarray,
    Ps: np.ndarray,
    Ft: np.ndarray,
    Pt: np.ndarray,
    anchored_pairs: list[tuple[int, int]],
    w_pmi: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run 4-Cue Hungarian + 3-step PMI refinement with `anchored_pairs` locked to exact truth."""
    weights = np.array([1.0, 0.7, 0.5])
    diff = (Fs[:, None, :] - Ft[None, :, :]) * weights[None, None, :]
    S_feat = -np.sum(diff ** 2, axis=2)
    S_feat_z = (S_feat - S_feat.mean()) / (S_feat.std() + 1e-12)

    K = Fs.shape[0]
    LOCK = 100.0
    S_init = S_feat_z.copy()
    for si, tj in anchored_pairs:
        S_init[si, :] = -LOCK
        S_init[:, tj] = -LOCK
        S_init[si, tj] = LOCK

    r0, c0 = linear_sum_assignment(-S_init)
    X = np.zeros((K, K), dtype=float)
    X[r0, c0] = 1.0

    S = S_init.copy()
    for _ in range(3):
        S_pmi = Ps @ X @ Pt.T
        S_pmi_z = (S_pmi - S_pmi.mean()) / (S_pmi.std() + 1e-12)
        S = S_feat_z + w_pmi * S_pmi_z
        for si, tj in anchored_pairs:
            S[si, :] = -LOCK
            S[:, tj] = -LOCK
            S[si, tj] = LOCK
        r1, c1 = linear_sum_assignment(-S)
        X = np.zeros((K, K), dtype=float)
        X[r1, c1] = 1.0

    _, assign = linear_sum_assignment(-S)
    return assign, S


def run_exp208() -> dict:
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_txt = med_lat["Macer_Floridus_DeViribusHerbarum_11c"]
    if isinstance(mac_txt, list):
        mac_txt = "\n".join(str(x) for x in mac_txt)
    macer_lines = [re.findall(r"[a-z]+", ln.lower()) for ln in str(mac_txt).splitlines()]
    macer_lines = [w for w in macer_lines if len(w) >= 3]
    if len(macer_lines) < 50:
        ws = re.findall(r"[a-z]+", str(mac_txt).lower())
        macer_lines = [ws[i:i + 8] for i in range(0, len(ws) - 8, 8)]
    macer_lines = macer_lines[:1200]

    macer_odd = macer_lines[0::2]
    macer_even = macer_lines[1::2]
    rng = random.Random(42)
    vocab_all = sorted({w for ln in macer_lines for w in ln if len(w) >= 2})
    alpha = "abcdefghiklmnopqrstuy"
    stem_map = {w: "".join(rng.choices(alpha, k=4)) for w in vocab_all}
    inv_map = {v: k for k, v in stem_map.items()}
    codas = ["y", "dy", "in", "ol", "m"]

    enc_raw, enc_peel = [], []
    for ln in macer_even:
        rr, rp = [], []
        L = len(ln)
        for j, w in enumerate(ln):
            if w not in stem_map:
                continue
            slot = min(4, int((j / max(L - 1, 1)) * 5))
            rr.append(stem_map[w] + codas[slot])
            rp.append(stem_map[w])
        if len(rr) >= 2:
            enc_raw.append(rr)
            enc_peel.append(rp)

    vs, Fs, Ps = _extract_4cue_profile(enc_raw, enc_peel, k=30)
    vt, Ft, Pt = _extract_4cue_profile(macer_odd, macer_odd, k=30)

    # All true shared (src_idx, tgt_idx) pairs
    shared_pairs = []
    for si, sw in enumerate(vs):
        tw = inv_map.get(sw)
        if tw in vt:
            shared_pairs.append((si, vt.index(tw)))

    # Rank shared pairs by (a) frequency (si ascending), (b) PMI hub degree (Ps[si].sum() descending)
    by_freq = sorted(shared_pairs, key=lambda p: p[0])
    by_hub = sorted(shared_pairs, key=lambda p: -float(Ps[p[0]].sum()))

    k_list = [0, 3, 5, 10, 15, 20]
    curves = {"Random_Anchors": [], "TopFreq_Anchors": [], "TopPMIHub_Anchors": []}

    for k in k_list:
        k_eff = min(k, len(shared_pairs) - 2)
        # 1. Random (avg over 10 seeds)
        r_t1, r_t5 = [], []
        for s_i in range(10):
            rrng = random.Random(100 + s_i)
            anc = rrng.sample(shared_pairs, k_eff) if k_eff > 0 else []
            anc_set = {p[0] for p in anc}
            rem = [p for p in shared_pairs if p[0] not in anc_set]
            assign, S = _solve_with_k_anchors(Fs, Ps, Ft, Pt, anc)
            t1 = sum(1 for si, tj in rem if assign[si] == tj) / max(len(rem), 1)
            t5 = sum(1 for si, tj in rem if tj in np.argsort(-S[si])[:5]) / max(len(rem), 1)
            r_t1.append(t1)
            r_t5.append(t5)
        curves["Random_Anchors"].append({
            "k": k,
            "n_unanchored_eval": len(shared_pairs) - k_eff,
            "unanchored_top1_pct": round(100.0 * float(np.mean(r_t1)), 2),
            "unanchored_top5_pct": round(100.0 * float(np.mean(r_t5)), 2),
        })

        # 2. TopFreq & TopPMIHub
        for sname, ordered in [("TopFreq_Anchors", by_freq), ("TopPMIHub_Anchors", by_hub)]:
            anc = ordered[:k_eff]
            anc_set = {p[0] for p in anc}
            rem = [p for p in shared_pairs if p[0] not in anc_set]
            assign, S = _solve_with_k_anchors(Fs, Ps, Ft, Pt, anc)
            t1 = sum(1 for si, tj in rem if assign[si] == tj) / max(len(rem), 1)
            t5 = sum(1 for si, tj in rem if tj in np.argsort(-S[si])[:5]) / max(len(rem), 1)
            curves[sname].append({
                "k": k,
                "n_unanchored_eval": len(shared_pairs) - k_eff,
                "unanchored_top1_pct": round(100.0 * t1, 2),
                "unanchored_top5_pct": round(100.0 * t5, 2),
            })

    k0_t1 = curves["TopPMIHub_Anchors"][0]["unanchored_top1_pct"]
    k15_hub_t1 = next(x["unanchored_top1_pct"] for x in curves["TopPMIHub_Anchors"] if x["k"] == 15)
    k15_hub_t5 = next(x["unanchored_top5_pct"] for x in curves["TopPMIHub_Anchors"] if x["k"] == 15)
    k15_rand_t1 = next(x["unanchored_top1_pct"] for x in curves["Random_Anchors"] if x["k"] == 15)

    res = {
        "experiment": "Exp208_Multicue_Crib_Phase_Transition_Frontier",
        "n_total_shared_top30_vocab": len(shared_pairs),
        "phase_transition_curves": curves,
        "headline_metrics": {
            "k0_unanchored_top1_pct": k0_t1,
            "k15_pmihub_unanchored_top1_pct": k15_hub_t1,
            "k15_pmihub_unanchored_top5_pct": k15_hub_t5,
            "k15_random_unanchored_top1_pct": k15_rand_t1,
            "hub_over_k0_top1_gain_pp": round(k15_hub_t1 - k0_t1, 2),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp208 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp208()
