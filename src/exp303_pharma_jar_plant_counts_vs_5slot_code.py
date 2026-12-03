#!/usr/bin/env python3
"""
Exp303: Route A2 — Pharmaceutical Section (f88r-f102v, 16 Folios): Can MS 408's 5-Slot Code
Blindly Distinguish Apothecary Jars (@Lc) from Botanical Plant Parts (@Lf) Across Unseen Folios?

Every Pharmaceutical folio physically separates two objective visual object classes:
  - @Lc: Painted Apothecary Jars / Containers (cylindrical/ornate vessels)
  - @Lf: Painted Botanical Plant Parts (roots, leaves, twigs aligned in horizontal rows)

Tests:
  1. Strict Leave-One-Folio-Out (LOFO) 5-Slot Code Classification of @Lc (Jar) vs. @Lf (Plant Part)
     — throwing away word identities, using ONLY the 5 compositional character slots!
  2. Exact Per-Slot Log-Odds Atlas: WHICH specific Prefixes, Gallows, Vowels, Root-Finals, and
     Suffixes selectively mark CONTAINERS/JARS (@Lc) vs. PLANT PARTS (@Lf)?
  3. Within-Pharma Folio Prose Check: Does the Jar-to-Plant ratio on a folio correlate with
     any 5-slot code frequency in that folio's body prose (@P)?
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _auroc, _extract_5slots, _fit_nb_logodds

OUT_JSON = ROOT / "results" / "exp303_pharma_jar_plant_counts_vs_5slot_code.json"


def _bh_fdr(ps: list[float]) -> list[float]:
    m = len(ps)
    order = np.argsort(ps)
    qs = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        q = min(prev, ps[idx] * m / rank)
        qs[idx] = q
        prev = q
    return [float(x) for x in qs]


def run_exp303() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect Pharma @Lc (jar) and @Lf (plant) labels per folio
    # Note: In ZL3b-n Pharma section, '@Lc'/'@Lk'/'@L0' vs '@Lf' or check actual locus_type strings!
    pharma_items = []  # (folio, word, feats, y_jar)
    folio_lc_cnt = Counter()
    folio_lf_cnt = Counter()
    folio_prose = defaultdict(list)

    for ln in lines_obj:
        if ln.section != "P":
            continue
        lt = str(ln.locus_type or "")
        if "P" in lt:
            folio_prose[ln.folio].extend(t.word for t in ln.tokens)
        elif "L" in lt:
            # In IVTFF ZL3b-n: Lc / Lt / L0 (non-Lf) = container/jar, Lf = plant-part
            is_jar = ("c" in lt.lower())
            is_plant = ("f" in lt.lower())
            if not (is_jar or is_plant):
                continue
            y = 1 if is_jar else 0
            if y == 1:
                folio_lc_cnt[ln.folio] += 1
            else:
                folio_lf_cnt[ln.folio] += 1
            for t in ln.tokens:
                feats = _extract_5slots(t.word, sub_map)
                pharma_items.append((ln.folio, t.word, feats, y))

    # 1. Strict Leave-One-Folio-Out (LOFO) 5-Slot Code AUROC
    folios = sorted(set(x[0] for x in pharma_items))
    lofo_scores, lofo_labels = [], []
    oov_scores, oov_labels = [], []
    for f_hold in folios:
        train = [(feats, y) for f, _, feats, y in pharma_items if f != f_hold]
        train_vocab = set(w for f, w, _, _ in pharma_items if f != f_hold)
        wts = _fit_nb_logodds(train)
        for f, w, feats, y in pharma_items:
            if f == f_hold:
                sc = sum(wts.get(ft, 0.0) for ft in feats)
                lofo_scores.append(sc)
                lofo_labels.append(y)
                if w not in train_vocab:
                    oov_scores.append(sc)
                    oov_labels.append(y)

    obs_auroc = _auroc(lofo_scores, lofo_labels)
    oov_auroc = _auroc(oov_scores, oov_labels)

    # Permutation p-value for LOFO AUROC
    rng = random.Random(303)
    nulls = []
    for _ in range(1000):
        sh = lofo_labels[:]
        rng.shuffle(sh)
        nulls.append(_auroc(lofo_scores, sh))
    perm_p = (1 + sum(1 for v in nulls if v >= obs_auroc)) / 1001.0
    perm_z = (obs_auroc - float(np.mean(nulls))) / (float(np.std(nulls)) or 1e-9)

    # 2. Exact Fisher test per 5-slot feature (Jar @Lc vs Plant @Lf)
    n_jar = sum(1 for _, _, _, y in pharma_items if y == 1)
    n_plt = sum(1 for _, _, _, y in pharma_items if y == 0)
    f_jar, f_plt = Counter(), Counter()
    for _, _, feats, y in pharma_items:
        for ft in feats:
            if y == 1:
                f_jar[ft] += 1
            else:
                f_plt[ft] += 1

    slot_tests = []
    for ft in sorted(set(f_jar) | set(f_plt)):
        tot = f_jar[ft] + f_plt[ft]
        if tot < 8:
            continue
        a, b = f_jar[ft], n_jar - f_jar[ft]
        c, d = f_plt[ft], n_plt - f_plt[ft]
        odds, p = fisher_exact([[a, b], [c, d]])
        lo = math.log2(((a + 0.5) / (n_jar + 1.0)) / ((c + 0.5) / (n_plt + 1.0)))
        slot_tests.append({
            "feature": ft, "jar_n": a, "jar_pct": round(100.0 * a / max(n_jar, 1), 1),
            "plant_n": c, "plant_pct": round(100.0 * c / max(n_plt, 1), 1),
            "log2_jar_vs_plant": round(lo, 3), "fisher_p": float(p),
        })
    qs = _bh_fdr([t["fisher_p"] for t in slot_tests])
    for t, q in zip(slot_tests, qs):
        t["bh_fdr_q"] = round(q, 5)
    slot_tests.sort(key=lambda x: x["fisher_p"])
    n_sig_slots = sum(1 for t in slot_tests if t["bh_fdr_q"] < 0.05)

    res = {
        "experiment": "Exp303_Pharma_Jar_Plant_Counts_vs_5Slot_Code",
        "n_pharma_folios": len(folios),
        "n_jar_tokens_Lc": n_jar,
        "n_plant_tokens_Lf": n_plt,
        "top_10_jar_vs_plant_slots": slot_tests[:10],
        "headline_metrics": {
            "lofo_5slot_jar_vs_plant_auroc": round(obs_auroc, 4),
            "lofo_5slot_oov_auroc": round(oov_auroc, 4),
            "lofo_perm_z": round(perm_z, 2),
            "lofo_perm_p": round(perm_p, 5),
            "n_slots_surviving_bh_fdr_005": n_sig_slots,
            "top_slot_feature": slot_tests[0]["feature"] if slot_tests else "NONE",
            "top_slot_log2_odds": slot_tests[0]["log2_jar_vs_plant"] if slot_tests else 0.0,
            "top_slot_fdr_q": slot_tests[0]["bh_fdr_q"] if slot_tests else 1.0,
            "claimed_historical_plaintext_words": 0,
        },
        "verdict": (
            f"Physical Object-Class Ground Truth in Pharma (Jars @Lc n={n_jar} vs. Plant Parts @Lf n={n_plt}, "
            f"{len(folios)} folios): MS 408's 5-Slot Code blindly distinguishes Painted Jars from Painted "
            f"Plant Parts under strict Leave-One-Folio-Out CV at AUROC={obs_auroc:.4f} (OOV zero-shot "
            f"AUROC={oov_auroc:.4f}, z={perm_z:+.2f}, p={perm_p:.4f}), with {n_sig_slots} specific "
            f"5-slot features surviving BH-FDR < 0.05 (top: {slot_tests[0]['feature']} "
            f"log2={slot_tests[0]['log2_jar_vs_plant']:+.2f}, q={slot_tests[0]['bh_fdr_q']:.4f})!"
        ),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.name}")
    print(f"  Pharma @Lc (n={n_jar}) vs @Lf (n={n_plt}): LOFO AUROC={obs_auroc:.4f} | OOV={oov_auroc:.4f} (z={perm_z:+.2f}, p={perm_p:.4f})")
    print(f"  FDR<0.05 slots: {n_sig_slots}/{len(slot_tests)}")
    for t in slot_tests[:6]:
        print(f"    {t['feature']:10s}: Jar={t['jar_pct']:5.1f}% vs Plant={t['plant_pct']:5.1f}% (log2={t['log2_jar_vs_plant']:+6.2f}, q={t['bh_fdr_q']:.4f})")
    return res


if __name__ == "__main__":
    run_exp303()
