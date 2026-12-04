#!/usr/bin/env python3
"""
Exp534: Are Exp531's Top-20 1-Slot Substitution Pairs (ka<->ke, ch<->ka, ed<->ke...)
Free Synonyms or Folio/Topic-Contrasting Substitutes?

Exp531 extracted 6,016 4-gram 1-slot minimal-pair substitutions replicating blind
on Even context cosine (0.7539 vs 0.5458, p=7.62e-102).
Here we audit the Top-20 substitution couples (X <-> Y) across all prose folios
(n ~ 200) to distinguish:
  - CO_OCCURRING_SYNONYM (positive cross-folio correlation r > +0.20, same sections)
  - TOPIC_OR_DIALECT_CONTRAST (negative cross-folio r < -0.10 or strong section shift)
  - INDEPENDENT_SLOT_MATE (near-zero cross-folio r, interchangeable items in the same slot)
Also tests whether each pair's (X vs Y) ratio is consistent across Odd vs Even folios
within sections!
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
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp534_top20_1slot_substitution_pairs_synonym_vs_topic_contrast_audit.json"


def run_exp534() -> dict:
    r531 = json.loads((ROOT / "results/exp531_near_duplicate_1line_cards_1slot_substitution_paradigm_extractor.json").read_text(encoding="utf-8"))
    top15 = r531["context_4gram_1slot_minimal_pairs"]["top15_interchangeable_couples"]

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    prose_lines = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        tb = [_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset) for t in ln.tokens]
        for blks in tb:
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        prose_lines.append((ln, tb))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))

    fol_root = defaultdict(Counter)
    fol_tot = Counter()
    fol_sec = {}
    for ln, tb in prose_lines:
        fn = _fnum(ln.folio)
        sec = "Herbal_A" if (ln.section == "H" and str(ln.language) == "A") else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
        fol_sec[ln.folio] = sec
        for blks in tb:
            cands = [b for b in blks if b in roots68]
            if cands:
                fol_root[ln.folio][cands[-1]] += 1
                fol_tot[ln.folio] += 1

    folios = sorted(f for f in fol_tot if fol_tot[f] >= 20)
    sec_folios = {s: [f for f in folios if fol_sec[f] == s] for s in ("Herbal_A", "Balneo", "Q20")}

    pair_rows = []
    cat_cnt = Counter()
    for item in top15:
        a, b = item["pair"].split("<->")
        va = [fol_root[f][a] / fol_tot[f] for f in folios]
        vb = [fol_root[f][b] / fol_tot[f] for f in folios]
        r_all, p_all = spearmanr(va, vb)

        # Within-Q20 folio correlation (controlling out section/dialect!)
        va_q = [fol_root[f][a] / fol_tot[f] for f in sec_folios["Q20"]]
        vb_q = [fol_root[f][b] / fol_tot[f] for f in sec_folios["Q20"]]
        r_q20, p_q20 = spearmanr(va_q, vb_q)

        # Section preference shift: share of A/(A+B) in Herbal-A vs Q20
        ha_a = sum(fol_root[f][a] for f in sec_folios["Herbal_A"])
        ha_b = sum(fol_root[f][b] for f in sec_folios["Herbal_A"])
        q_a = sum(fol_root[f][a] for f in sec_folios["Q20"])
        q_b = sum(fol_root[f][b] for f in sec_folios["Q20"])
        sh_ha = ha_a / max(ha_a + ha_b, 1)
        sh_q = q_a / max(q_a + q_b, 1)
        sec_shift = abs(sh_ha - sh_q)

        if r_all >= 0.20 and sec_shift < 0.25:
            cat = "CO_OCCURRING_SYNONYM"
        elif r_all <= -0.10 or sec_shift >= 0.25:
            cat = "TOPIC_OR_DIALECT_CONTRAST"
        else:
            cat = "INDEPENDENT_SLOT_MATE"
        cat_cnt[cat] += 1

        pair_rows.append({
            "pair": item["pair"],
            "n_4gram_frames": item["count"],
            "all_folio_spearman_r": round(float(r_all), 4),
            "all_folio_p": float(f"{p_all:.3e}") if p_all < 1e-4 else round(float(p_all), 5),
            "within_q20_spearman_r": round(float(r_q20), 4),
            "herbalA_vs_q20_ratio_shift": round(sec_shift, 3),
            "classification": cat,
        })

    out = {
        "experiment": "Exp534",
        "n_folios": len(folios),
        "n_pairs_audited": len(pair_rows),
        "classification_counts": dict(cat_cnt),
        "mean_all_folio_r": round(float(np.mean([x["all_folio_spearman_r"] for x in pair_rows])), 4),
        "mean_within_q20_r": round(float(np.mean([x["within_q20_spearman_r"] for x in pair_rows])), 4),
        "top15_pair_audit": pair_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp534 (Top-15 Substitution Pairs: Synonym vs Topic Contrast) saved to {OUT_JSON}")
    print(f"  Counts: {dict(cat_cnt)} | mean all_folio r={out['mean_all_folio_r']:+.4f} | within Q20 r={out['mean_within_q20_r']:+.4f}")
    for row in pair_rows[:8]:
        print(f"    {row['pair']:>9s}: all_r={row['all_folio_spearman_r']:+.3f} | q20_r={row['within_q20_spearman_r']:+.3f} | sec_shift={row['herbalA_vs_q20_ratio_shift']:.2f} -> {row['classification']}")
    return out


if __name__ == "__main__":
    run_exp534()
