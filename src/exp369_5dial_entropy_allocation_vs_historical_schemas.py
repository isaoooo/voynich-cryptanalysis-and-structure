#!/usr/bin/env python3
"""
Exp369: Quantitative 5-Dial Information-Budget Showdown — MS 408 vs. Natural Languages,
Lullian 4-Ring Combinatorial Wheels & Medieval 5-Attribute Pharmacopoeia Record Schemas!

Compares MS 408's exact 5-dial information signature `(H_joint, Indep_Ratio, Mean_NMI,
Max_Pair_MI, Min_Dial_H)` from Exp360 directly against 6 explicit historical/formal schemas:
  1. Natural_Latin_Apicius (authentic recipes, 5-seg)
  2. Natural_Latin_Macer (authentic herbal, 5-seg)
  3. Natural_OldItalian (authentic vernacular prose, 5-seg)
  4. Lullian_1305_ArsMagna_4Ring (9-letter x 4-wheel combinatorial art, Exp325/Exp329)
  5. Soft_Lullian_Coupled_Rhyme_Wheel (4-ring wheel with RF-S coupling, Exp364)
  6. Medieval_5Attr_Pharmacopoeia_Schema (structured 5-attribute record: Domain x Opener x
     Polarity x Core-Category x Functional-Case with realistic mild attribute coupling!)
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

OUT_JSON = ROOT / "results" / "exp369_5dial_entropy_allocation_vs_historical_schemas.json"


def _entropy(counts: Counter) -> float:
    n = sum(counts.values())
    if n == 0:
        return 0.0
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0))


def _profile_5d(tuples: list[tuple]) -> dict:
    mH = [_entropy(Counter(t[i] for t in tuples)) for i in range(5)]
    jH = _entropy(Counter(tuples))
    sH = sum(mH)
    mis, nmis = [], []
    for i in range(5):
        for j in range(i + 1, 5):
            hij = _entropy(Counter((t[i], t[j]) for t in tuples))
            mi = max(0.0, mH[i] + mH[j] - hij)
            mis.append(mi)
            nmis.append(mi / max(min(mH[i], mH[j]), 1e-12))
    return {
        "H_joint": round(jH, 4),
        "indep_ratio": round(jH / max(sH, 1e-12), 4),
        "mean_nmi": round(float(np.mean(nmis)), 4),
        "max_pair_mi": round(float(max(mis)), 4),
        "min_dial_H": round(float(min(mH)), 4),
        "marginal_H": [round(x, 3) for x in mH],
    }


def _latin_5seg(w: str) -> tuple:
    w = w.lower()
    return (
        w[:2] if len(w) >= 2 else w,
        w[2:3] if len(w) >= 3 else "NONE",
        next((c for c in w if c in "aeiou"), "NONE"),
        w[-3:-2] if len(w) >= 4 else "NONE",
        w[-2:] if len(w) >= 2 else w,
    )


def run_exp369() -> dict:
    r360 = json.loads((ROOT / "results/exp360_360exp_milestone_5dial_compositional_independence_and_capacity.json").read_text(encoding="utf-8"))
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    ita_words = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]

    ms = r360["MS408_All"]
    ms_5d = {
        "H_joint": ms["joint_H_5slot_bits"],
        "indep_ratio": ms["independence_ratio_joint_over_sum"],
        "mean_nmi": ms["mean_pairwise_nmi"],
        "max_pair_mi": ms["pairwise_10_sorted"][0]["mi_bits"],
        "min_dial_H": min(ms["marginal_H_bits"].values()),
        "marginal_H": [ms["marginal_H_bits"][k] for k in ("P", "G", "V", "RF", "S")],
    }

    api_5d = _profile_5d([_latin_5seg(w) for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()])
    mac_5d = _profile_5d([_latin_5seg(w) for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()])
    ita_5d = _profile_5d([_latin_5seg(w) for w in ita_words[:20000]])

    rng = np.random.default_rng(369)
    n_sim = 35000

    # Lullian 1305 Ars Magna 4-Ring (9 letters B..K x 4 rings + 1 binary mode)
    lull_tups = [
        (int(rng.integers(9)), int(rng.integers(9)), int(rng.integers(2)), int(rng.integers(9)), int(rng.integers(9)))
        for _ in range(n_sim)
    ]
    lull_5d = _profile_5d(lull_tups)

    # Soft Lullian (Zipfian 4-ring + mild RF-S rhyme coupling)
    def _zipf_p(k, alpha=1.1):
        w = np.array([1.0 / ((i + 1) ** alpha) for i in range(k)])
        return w / w.sum()

    pP, pG, pV, pRF, pS = _zipf_p(12, 1.15), _zipf_p(6, 1.3), _zipf_p(4, 0.7), _zipf_p(14, 1.0), _zipf_p(16, 1.1)
    soft_lull = []
    for _ in range(n_sim):
        p = int(rng.choice(12, p=pP))
        g = int(rng.choice(6, p=pG))
        v = int(rng.choice(4, p=pV))
        rf = int(rng.choice(14, p=pRF))
        s = (rf % 16) if rng.random() < 0.35 else int(rng.choice(16, p=pS))
        soft_lull.append((p, g, v, rf, s))
    soft_lull_5d = _profile_5d(soft_lull)

    # Medieval 5-Attribute Pharmacopoeia Record Schema:
    # Latent Domain (3: Herbal/Balneo/Recipe) + Clause/Polarity (2) drives P, V, S with mild coupling,
    # plus RF-S rhyme coupling and P-G onset coupling (matching realistic structured attribute ledger!)
    pharma_tups = []
    for _ in range(n_sim):
        dom = int(rng.choice(3, p=[0.40, 0.25, 0.35]))
        pol = int(rng.choice(2, p=[0.45, 0.55]))
        # P depends on domain
        p_w = pP.copy()
        p_w[dom * 3:(dom + 1) * 3] *= 3.5
        p = int(rng.choice(12, p=p_w / p_w.sum()))
        # G coupled mildly to P
        g_w = pG.copy()
        g_w[p % 6] *= 2.5
        g = int(rng.choice(6, p=g_w / g_w.sum()))
        # V depends on polarity & domain
        v_w = pV.copy()
        v_w[pol] *= 2.8
        v = int(rng.choice(4, p=v_w / v_w.sum()))
        # RF depends mildly on G
        rf_w = pRF.copy()
        rf_w[g % 14] *= 3.5
        rf = int(rng.choice(14, p=rf_w / rf_w.sum()))
        # S coupled to RF & V & domain
        s_w = pS.copy()
        s_w[rf % 16] *= 5.0
        s_w[(v + dom) % 16] *= 2.5
        s = int(rng.choice(16, p=s_w / s_w.sum()))
        pharma_tups.append((p, g, v, rf, s))
    pharma_5d = _profile_5d(pharma_tups)

    models = {
        "Medieval_5Attr_Pharmacopoeia_Schema": pharma_5d,
        "Soft_Lullian_Coupled_Wheel": soft_lull_5d,
        "Lullian_1305_ArsMagna_4Ring": lull_5d,
        "Natural_Latin_Macer": mac_5d,
        "Natural_Latin_Apicius": api_5d,
        "Natural_OldItalian": ita_5d,
    }

    # Compute standardized 5D Euclidean distance to MS 408
    keys_5 = ["H_joint", "indep_ratio", "mean_nmi", "max_pair_mi", "min_dial_H"]
    all_vecs = np.array([[d[k] for k in keys_5] for d in [ms_5d] + list(models.values())])
    stds = np.where(all_vecs.std(axis=0) > 1e-12, all_vecs.std(axis=0), 1.0)
    ms_z = (all_vecs[0] - all_vecs.mean(axis=0)) / stds

    ranked = []
    for idx, (name, d) in enumerate(models.items()):
        mz = (all_vecs[idx + 1] - all_vecs.mean(axis=0)) / stds
        dist = float(np.linalg.norm(mz - ms_z))
        ranked.append({"schema": name, "dist_5d_to_ms408": round(dist, 3), **d})
    ranked.sort(key=lambda x: x["dist_5d_to_ms408"])

    result = {
        "experiment": "Exp369",
        "MS408_Observed_5D": ms_5d,
        "schemas_ranked_closest_to_ms408": ranked,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp369 saved to {OUT_JSON}")
    print(f"  MS408_Observed: H={ms_5d['H_joint']:.2f}b, indep={ms_5d['indep_ratio']:.3f}, NMI={ms_5d['mean_nmi']:.3f}, maxMI={ms_5d['max_pair_mi']:.2f}b, minH={ms_5d['min_dial_H']:.2f}b")
    for r in ranked:
        print(f"  #{ranked.index(r)+1} {r['schema']:36s}: d5D={r['dist_5d_to_ms408']:.3f} | H={r['H_joint']:.2f}b, indep={r['indep_ratio']:.3f}, NMI={r['mean_nmi']:.3f}, maxMI={r['max_pair_mi']:.2f}b")
    return result


if __name__ == "__main__":
    run_exp369()
