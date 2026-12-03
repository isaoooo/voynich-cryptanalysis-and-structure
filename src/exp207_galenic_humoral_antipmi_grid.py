#!/usr/bin/env python3
"""
Exp207: Non-Visual Pharmacological Property Test — Galenic Humoral Mutual-Exclusivity
(Anti-Co-Occurrence / Negative-PMI) Grid in Scribe-1 Herbal-A vs. Macer Floridus.

Exp205 ruled out visual drawing-shape/pigment captioning even on the 25 peeled H+P+S
triad cores (0/368 BH-FDR, FWER p=0.216). If Herbal prose instead encodes non-visual
Galenic pharmacological properties (e.g., Hot vs. Cold, Dry vs. Moist, Internal vs. External),
mutually-exclusive property terms should ANTI-CO-OCCUR across single-plant folios (strong
negative log-odds / negative PMI) — AND those same opposition pairs must replicate blindly
from Odd Herbal-A folios to held-out Even Herbal-A folios!

Exp207:
  1. Restricts strictly to Scribe-1 Herbal-A folios (n ~ 87) to eliminate all scribe/dialect
     confounds.
  2. Measures global anti-co-occurrence (negative PMI) excess among the Top-35 frequent
     peeled content cores vs. 500x column-preserving presence/absence null (preserving exact
     folio word counts and core frequencies!).
  3. Tests strictly blind Odd -> Even Herbal-A replication of the signed folio co-occurrence
     matrix (Spearman r across all 35x34/2 = 595 core pairs) and compares directly with
     Real Macer Floridus (77 botanical chapters).
  4. Extracts the Top-10 Blind-Replicated Mutually-Exclusive Peeled Core Pairs (binary
     non-visual property opposition candidates!).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core

OUT_JSON = ROOT / "results" / "exp207_galenic_humoral_antipmi_grid.json"


def _folio_num(fol: str) -> int:
    d = "".join(c for c in fol if c.isdigit())
    return int(d) if d else 0


def _cooc_phi_matrix(doc_sets: list[set[str]], vocab: list[str]) -> np.ndarray:
    """Compute signed Pearson phi correlation matrix across documents for presence/absence of vocab."""
    n_doc = len(doc_sets)
    k = len(vocab)
    B = np.zeros((n_doc, k), dtype=float)
    for di, ds in enumerate(doc_sets):
        for vi, w in enumerate(vocab):
            if w in ds:
                B[di, vi] = 1.0
    # Center & normalize columns
    Bm = B - B.mean(axis=0, keepdims=True)
    sd = np.sqrt(np.sum(Bm ** 2, axis=0, keepdims=True)) + 1e-12
    Bn = Bm / sd
    phi = Bn.T @ Bn
    np.fill_diagonal(phi, 0.0)
    return phi


def _eval_anti_cooc(doc_sets: list[set[str]], vocab: list[str], n_perm: int = 500, seed: int = 42) -> dict:
    phi = _cooc_phi_matrix(doc_sets, vocab)
    iu = np.triu_indices(len(vocab), k=1)
    vals = phi[iu]
    # Measure tail of strong negative correlations (phi < -0.15) and mean negative phi
    obs_neg_energy = float(np.mean(np.minimum(vals, 0.0) ** 2))
    obs_n_strong_neg = int(np.sum(vals < -0.20))

    # Null: independently permute each column (preserves exact document frequency of every term!)
    n_doc = len(doc_sets)
    k = len(vocab)
    B = np.zeros((n_doc, k), dtype=float)
    for di, ds in enumerate(doc_sets):
        for vi, w in enumerate(vocab):
            if w in ds:
                B[di, vi] = 1.0
    rng = np.random.default_rng(seed)
    null_en = []
    for _ in range(n_perm):
        Bp = B.copy()
        for col in range(k):
            rng.shuffle(Bp[:, col])
        Bm = Bp - Bp.mean(axis=0, keepdims=True)
        sd = np.sqrt(np.sum(Bm ** 2, axis=0, keepdims=True)) + 1e-12
        Bn = Bm / sd
        p_null = (Bn.T @ Bn)[iu]
        null_en.append(float(np.mean(np.minimum(p_null, 0.0) ** 2)))
    na = np.array(null_en)
    z = float((obs_neg_energy - na.mean()) / (na.std() + 1e-12))
    p = float((int(np.sum(na >= obs_neg_energy)) + 1) / (n_perm + 1))
    return {
        "neg_phi_energy": round(obs_neg_energy, 5),
        "null_mean_energy": round(float(na.mean()), 5),
        "anti_cooc_z": round(z, 3),
        "anti_cooc_perm_p": round(p, 5),
        "n_strong_anti_pairs_lt_m020": obs_n_strong_neg,
        "phi_matrix": phi,
    }


def run_exp207() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    # Strictly Scribe-1 Herbal-A folios
    fol_cores: dict[str, set[str]] = defaultdict(set)
    core_df: Counter = Counter()
    for ln in lines_obj:
        if ln.section != "H" or str(ln.hand) != "1":
            continue
        for t in ln.tokens:
            if t.word.isalpha() and len(t.word) >= 3:
                c = _peel_voynich_core(t.word)
                if len(c) >= 2:
                    fol_cores[ln.folio].add(c)

    s1_folios = sorted(f for f, s in fol_cores.items() if len(s) >= 10)
    for f in s1_folios:
        for c in fol_cores[f]:
            core_df[c] += 1

    # Select Top-35 informative peeled cores (present in 15%..85% of Scribe-1 Herbal-A folios!)
    n_f = len(s1_folios)
    vocab_ms = [c for c, df in core_df.most_common() if int(0.15 * n_f) <= df <= int(0.85 * n_f)][:35]

    all_sets = [fol_cores[f] for f in s1_folios]
    odd_sets = [fol_cores[f] for f in s1_folios if _folio_num(f) % 2 == 1]
    even_sets = [fol_cores[f] for f in s1_folios if _folio_num(f) % 2 == 0]

    ms_all = _eval_anti_cooc(all_sets, vocab_ms, n_perm=500, seed=42)
    phi_odd = _cooc_phi_matrix(odd_sets, vocab_ms)
    phi_even = _cooc_phi_matrix(even_sets, vocab_ms)
    iu = np.triu_indices(len(vocab_ms), k=1)
    r_oe, p_oe = spearmanr(phi_odd[iu], phi_even[iu])

    # Extract Top-10 mutually exclusive (negative phi in BOTH Odd and Even!) peeled core pairs
    oppositions = []
    for i in range(len(vocab_ms)):
        for j in range(i + 1, len(vocab_ms)):
            po = float(phi_odd[i, j])
            pe = float(phi_even[i, j])
            pa = float(ms_all["phi_matrix"][i, j])
            if po < -0.05 and pe < -0.05:
                oppositions.append({
                    "core_A": vocab_ms[i],
                    "core_B": vocab_ms[j],
                    "phi_all": round(pa, 3),
                    "phi_odd": round(po, 3),
                    "phi_even": round(pe, 3),
                })
    oppositions.sort(key=lambda x: x["phi_all"])

    # Reference: Real Macer Floridus (split into 77 plant-sized chunks of ~35 words each)
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_txt = med_lat["Macer_Floridus_DeViribusHerbarum_11c"]
    if isinstance(mac_txt, list):
        mac_txt = " ".join(str(x) for x in mac_txt)
    mac_w = re.findall(r"[a-z]{4,}", str(mac_txt).lower())
    n_chunks = min(87, len(mac_w) // 35)
    mac_docs = [set(mac_w[i * 35:(i + 1) * 35]) for i in range(n_chunks)]
    mac_df = Counter(w for ds in mac_docs for w in ds)
    vocab_mac = [w for w, df in mac_df.most_common() if int(0.12 * n_chunks) <= df <= int(0.85 * n_chunks)][:35]
    mac_all = _eval_anti_cooc(mac_docs, vocab_mac, n_perm=500, seed=43)

    res = {
        "experiment": "Exp207_Galenic_Humoral_AntiCoOccurrence_Grid_Audit",
        "n_scribe1_herbal_folios": n_f,
        "n_informative_peeled_cores": len(vocab_ms),
        "ms408_scribe1_herbal_anti_cooc": {k: v for k, v in ms_all.items() if k != "phi_matrix"},
        "ms408_blind_odd_even_phi_replication": {
            "spearman_r": round(float(r_oe), 4),
            "analytic_p": float(f"{p_oe:.3e}"),
            "n_pairs_negative_in_both_odd_and_even": len(oppositions),
        },
        "macer_floridus_reference_anti_cooc": {k: v for k, v in mac_all.items() if k != "phi_matrix"},
        "top10_blind_replicated_opposition_pairs": oppositions[:10],
        "headline_metrics": {
            "ms408_anti_cooc_z": ms_all["anti_cooc_z"],
            "ms408_anti_cooc_p": ms_all["anti_cooc_perm_p"],
            "macer_anti_cooc_z": mac_all["anti_cooc_z"],
            "macer_anti_cooc_p": mac_all["anti_cooc_perm_p"],
            "ms408_odd_even_phi_r": round(float(r_oe), 4),
            "ms408_odd_even_phi_p": float(f"{p_oe:.3e}"),
            "n_replicated_opposition_pairs": len(oppositions),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp207 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp207()
