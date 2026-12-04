#!/usr/bin/env python3
"""
Exp492: Vowel-Neutralized Consonant Skeleton — Compression, Within-Folio Cohesion
& Herbal-A <-> Pharma Lf Bridge Audit!

After stripping left-margin prefixes & right-margin suffixes (dual-peeling), what
happens if we ALSO neutralize the internal vowel dial (`a, e, o, y, i` -> stripped
to a pure consonant skeleton, with fallback to original if vowel-only)?
Tests:
  1. Vocabulary compression across all 34,685 prose tokens (and matched N=20,000):
     Raw Words -> Dual-Peeled Core -> Consonant Skeleton.
  2. Within-Folio Topic Cohesion (same-folio repeat lift vs 1,000x within-section
     folio-label permutation null) across Herbal-A, Balneo, and Q20:
     Does stripping vowels SHARPEN or DILUTE same-folio lexical cohesion?
  3. Herbal-A <-> Pharma Lf Bridge: exact vocabulary coverage & enrichment of Pharma
     Lf plant-part labels inside Herbal-A prose before vs after vowel neutralization.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)

OUT_JSON = ROOT / "results" / "exp492_vowel_neutralized_consonant_skeleton_cohesion_and_compression.json"
VOWELS = set("aeoyi")


def _cons_skel(stem: str) -> str:
    cs = "".join(c for c in stem if c not in VOWELS)
    return cs if cs else "V"


def _same_folio_cohesion(folio_tokens: dict[str, list[str]], n_perm: int = 1000, seed: int = 492) -> dict:
    """Measure within-folio repeat rate of medium-frequency items (df >= 2, total 5..200) vs shuffled null."""
    tot_cnt = Counter(w for ws in folio_tokens.values() for w in ws)
    target = {w for w, c in tot_cnt.items() if 5 <= c <= 200}

    folios = sorted(folio_tokens.keys())
    flat_f = []
    flat_w = []
    for f in folios:
        for w in folio_tokens[f]:
            if w in target:
                flat_f.append(f)
                flat_w.append(w)

    if len(flat_w) < 50:
        return {"obs_same_folio_pair_pct": 0.0, "null_mean_pct": 0.0, "lift": 1.0, "perm_p": 1.0}

    def _pair_rate(f_arr: list[str], w_arr: list[str]) -> float:
        by_f = defaultdict(Counter)
        for f, w in zip(f_arr, w_arr):
            by_f[f][w] += 1
        same = sum(c * (c - 1) for cnt in by_f.values() for c in cnt.values())
        tot = sum(n * (n - 1) for cnt in by_f.values() for n in [sum(cnt.values())])
        return same / max(tot, 1)

    obs = _pair_rate(flat_f, flat_w)
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_perm, dtype=float)
    w_arr = list(flat_w)
    for k in range(n_perm):
        rng.shuffle(w_arr)
        nulls[k] = _pair_rate(flat_f, w_arr)

    null_m = float(nulls.mean())
    p = float((np.sum(nulls >= obs) + 1) / (n_perm + 1))
    return {
        "n_target_tokens": len(flat_w),
        "n_target_types": len(target),
        "obs_same_folio_pair_pct": round(obs * 100, 4),
        "null_mean_pct": round(null_m * 100, 4),
        "lift": round(obs / max(null_m, 1e-12), 3),
        "perm_p": round(p, 5),
    }


def run_exp492() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    sec_raw = defaultdict(lambda: defaultdict(list))
    sec_peel = defaultdict(lambda: defaultdict(list))
    sec_skel = defaultdict(lambda: defaultdict(list))

    all_raw, all_peel, all_skel = [], [], []
    pharma_lf_raw, pharma_lf_peel, pharma_lf_skel = [], [], []

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        fn = _fnum(ln.folio)
        if ln.section == "P" and "Lf" in lt:
            for w in ws:
                pl = _peel(w, ROT_PREFS, CLOSE_SUFS)
                pharma_lf_raw.append(w)
                pharma_lf_peel.append(pl)
                pharma_lf_skel.append(_cons_skel(pl))
            continue
        if "P" not in lt or len(ws) < 3:
            continue
        sec = (
            "Herbal_A" if (ln.section == "H" and str(ln.language) == "A")
            else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
        )
        for w in ws:
            pl = _peel(w, ROT_PREFS, CLOSE_SUFS)
            sk = _cons_skel(pl)
            all_raw.append(w)
            all_peel.append(pl)
            all_skel.append(sk)
            if sec in ("Herbal_A", "Balneo", "Q20"):
                sec_raw[sec][ln.folio].append(w)
                sec_peel[sec][ln.folio].append(pl)
                sec_skel[sec][ln.folio].append(sk)

    # 1. Compression stats
    comp = {}
    for nm, arr in [("Raw_Words", all_raw), ("Dual_Peeled_Core", all_peel), ("Consonant_Skeleton", all_skel)]:
        cnt = Counter(arr)
        v_full = len(cnt)
        v_20k = len(set(arr[:20000]))
        hapax_pct = sum(1 for c in cnt.values() if c == 1) / max(v_full, 1) * 100.0
        top50_cov = sum(c for _, c in cnt.most_common(50)) / max(len(arr), 1) * 100.0
        comp[nm] = {
            "n_tokens": len(arr),
            "vocab_full": v_full,
            "vocab_at_20k": v_20k,
            "hapax_type_pct": round(hapax_pct, 2),
            "top50_token_cov_pct": round(top50_cov, 2),
            "top10_items": [[k, int(v)] for k, v in cnt.most_common(10)],
        }

    # 2. Within-folio cohesion across 3 sections x 3 representations
    cohesion = {}
    for sec in ("Herbal_A", "Balneo", "Q20"):
        cohesion[sec] = {
            "Raw_Words": _same_folio_cohesion(sec_raw[sec], n_perm=1000, seed=492),
            "Dual_Peeled_Core": _same_folio_cohesion(sec_peel[sec], n_perm=1000, seed=493),
            "Consonant_Skeleton": _same_folio_cohesion(sec_skel[sec], n_perm=1000, seed=494),
        }

    # 3. Pharma Lf -> Herbal-A coverage
    ha_raw_set = {w for ws in sec_raw["Herbal_A"].values() for w in ws}
    ha_peel_set = {w for ws in sec_peel["Herbal_A"].values() for w in ws}
    ha_skel_set = {w for ws in sec_skel["Herbal_A"].values() for w in ws}
    lf_bridge = {
        "n_pharma_lf_tokens": len(pharma_lf_raw),
        "raw_cov_in_herbalA_pct": round(sum(1 for w in pharma_lf_raw if w in ha_raw_set) / max(len(pharma_lf_raw), 1) * 100, 2),
        "peeled_cov_in_herbalA_pct": round(sum(1 for w in pharma_lf_peel if w in ha_peel_set) / max(len(pharma_lf_peel), 1) * 100, 2),
        "skeleton_cov_in_herbalA_pct": round(sum(1 for w in pharma_lf_skel if w in ha_skel_set) / max(len(pharma_lf_skel), 1) * 100, 2),
    }

    out = {
        "experiment": "Exp492",
        "vocabulary_compression": comp,
        "within_folio_cohesion": cohesion,
        "pharma_lf_to_herbalA_bridge": lf_bridge,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp492 (Vowel-Neutralized Consonant Skeleton Audit) saved to {OUT_JSON}")
    print(f"  Vocab (full 34,685): Raw={comp['Raw_Words']['vocab_full']} -> Peeled={comp['Dual_Peeled_Core']['vocab_full']} -> Skel={comp['Consonant_Skeleton']['vocab_full']} (Top50 cov={comp['Consonant_Skeleton']['top50_token_cov_pct']:.1f}%)")
    for sec in ("Herbal_A", "Balneo", "Q20"):
        c = cohesion[sec]
        print(f"  {sec:8s} Same-Folio Lift: Raw={c['Raw_Words']['lift']:.2f}x | Peeled={c['Dual_Peeled_Core']['lift']:.2f}x | Skel={c['Consonant_Skeleton']['lift']:.2f}x (p={c['Consonant_Skeleton']['perm_p']})")
    print(f"  Pharma Lf -> Herbal-A cov: Raw={lf_bridge['raw_cov_in_herbalA_pct']}% -> Peeled={lf_bridge['peeled_cov_in_herbalA_pct']}% -> Skel={lf_bridge['skeleton_cov_in_herbalA_pct']}%")
    return out


if __name__ == "__main__":
    run_exp492()
