#!/usr/bin/env python3
"""
Exp210: MS 408's Exact Top-15 "Golden PMI-Hub" Decipherment Target Ledger.

Exp208 proved mathematically that anchoring the Top-15 PMI-Hub bridge stems (highest
positive PMI degree across the vocabulary) triggers a 62.5% Top-1 / 100.0% Top-5 avalanche
on the remaining unanchored stems (~2x random cribs 35.0% and 2.5x top-frequency cribs 25.0%).

Exp210 extracts MS 408's exact Top-15 Golden PMI-Hub Peeled Content Cores, verifies that
their PMI-hub centrality replicates blindly from Odd Quires to held-out Even Quires
(Spearman r & permutation p), and exports a complete decipherment profile for each hub:
  - PMI hub degree, total tokens, number of inflected forms, Top-4 surface forms
  - Mean line slot, section distribution (H, B, S, P, Z/A)
  - Top-3 co-occurring peeled-core neighbors
  - Strongest Scribe-1 Herbal-A opposition partner (from Exp207)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp207_galenic_humoral_antipmi_grid import _folio_num

OUT_JSON = ROOT / "results" / "exp210_golden_pmi_hub_top15_dossier.json"


def _pmi_matrix_for_vocab(lines: list[list[str]], vocab: list[str]) -> np.ndarray:
    v2i = {w: i for i, w in enumerate(vocab)}
    n = len(vocab)
    M = np.zeros((n, n), dtype=float)
    for ln in lines:
        idxs = [v2i[w] for w in ln if w in v2i]
        for a in range(len(idxs)):
            for b in range(a + 1, min(a + 4, len(idxs))):
                M[idxs[a], idxs[b]] += 1.0
                M[idxs[b], idxs[a]] += 1.0
    tot = M.sum() + 1e-12
    rs = M.sum(axis=1, keepdims=True) + 1e-12
    cs = M.sum(axis=0, keepdims=True) + 1e-12
    pmi = np.maximum(0.0, np.log2((M * tot) / (rs * cs) + 1e-12))
    np.fill_diagonal(pmi, 0.0)
    return pmi


def run_exp210() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_peel, odd_peel, even_peel = [], [], []
    core_cnt = Counter()
    core_forms: dict[str, Counter] = defaultdict(Counter)
    core_secs: dict[str, Counter] = defaultdict(Counter)
    core_slots: dict[str, list[float]] = defaultdict(list)

    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        if len(toks) < 3:
            continue
        peel = [_peel_voynich_core(w) for w in toks]
        peel_valid = [c for c in peel if len(c) >= 2]
        if len(peel_valid) < 2:
            continue
        all_peel.append(peel_valid)
        if _folio_num(ln.folio) % 2 == 1:
            odd_peel.append(peel_valid)
        else:
            even_peel.append(peel_valid)
        L = len(toks)
        for j, (rw, pc) in enumerate(zip(toks, peel)):
            if len(pc) < 2:
                continue
            core_cnt[pc] += 1
            core_forms[pc][rw] += 1
            core_secs[pc][ln.section] += 1
            core_slots[pc].append(j / max(L - 1, 1))

    # Top-60 frequent peeled cores
    vocab60 = [w for w, _ in core_cnt.most_common(60)]
    pmi_all = _pmi_matrix_for_vocab(all_peel, vocab60)
    pmi_odd = _pmi_matrix_for_vocab(odd_peel, vocab60)
    pmi_even = _pmi_matrix_for_vocab(even_peel, vocab60)

    deg_all = pmi_all.sum(axis=1)
    deg_odd = pmi_odd.sum(axis=1)
    deg_even = pmi_even.sum(axis=1)

    r_hub, p_hub = spearmanr(deg_odd, deg_even)
    rng = np.random.default_rng(42)
    null_rs = [float(spearmanr(deg_odd, rng.permutation(deg_even)).statistic) for _ in range(3000)]
    perm_p = float((int(np.sum(np.array(null_rs) >= r_hub)) + 1) / 3001)

    # Load Exp207 oppositions for cross-referencing
    d207 = json.loads((ROOT / "results/exp207_galenic_humoral_antipmi_grid.json").read_text(encoding="utf-8"))
    opp_map: dict[str, str] = {}
    for op in d207["top10_blind_replicated_opposition_pairs"]:
        opp_map.setdefault(op["core_A"], f"{op['core_B']} (phi={op['phi_all']:+.2f})")
        opp_map.setdefault(op["core_B"], f"{op['core_A']} (phi={op['phi_all']:+.2f})")

    order = np.argsort(deg_all)[::-1]
    top15_odd = set(np.argsort(deg_odd)[::-1][:15])
    top15_even = set(np.argsort(deg_even)[::-1][:15])
    overlap_top15 = len(top15_odd & top15_even)

    dossier = []
    for rank, idx in enumerate(order[:15], start=1):
        c = vocab60[idx]
        tot = core_cnt[c]
        sc = core_secs[c]
        nbr_idxs = np.argsort(pmi_all[idx])[::-1][:3]
        dossier.append({
            "hub_rank": rank,
            "peeled_core": c,
            "pmi_hub_degree": round(float(deg_all[idx]), 2),
            "total_tokens": tot,
            "n_surface_forms": len(core_forms[c]),
            "top4_surface_forms": [w for w, _ in core_forms[c].most_common(4)],
            "mean_line_slot": round(float(np.mean(core_slots[c])), 3),
            "section_pct": {
                "H": round(100.0 * sc["H"] / tot, 1),
                "B": round(100.0 * sc["B"] / tot, 1),
                "S": round(100.0 * sc["S"] / tot, 1),
                "P": round(100.0 * sc["P"] / tot, 1),
                "A_Z_C": round(100.0 * (sc["A"] + sc["Z"] + sc["C"]) / tot, 1),
            },
            "top3_pmi_neighbors": [vocab60[ni] for ni in nbr_idxs],
            "scribe1_opposition_partner": opp_map.get(c, "none_in_top10"),
        })

    res = {
        "experiment": "Exp210_Golden_PMI_Hub_Top15_Decipherment_Target_Ledger",
        "n_top_cores_evaluated": 60,
        "blind_odd_even_hub_centrality_replication": {
            "spearman_r": round(float(r_hub), 4),
            "analytic_p": float(f"{p_hub:.3e}"),
            "perm_p_3000x": round(perm_p, 5),
            "top15_odd_even_overlap_count": overlap_top15,
        },
        "top15_golden_pmi_hubs": dossier,
        "headline_metrics": {
            "blind_hub_odd_even_r": round(float(r_hub), 4),
            "blind_hub_odd_even_perm_p": round(perm_p, 5),
            "top15_odd_even_overlap": overlap_top15,
            "rank1_golden_hub": dossier[0]["peeled_core"],
            "rank1_hub_degree": dossier[0]["pmi_hub_degree"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp210 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp210()
