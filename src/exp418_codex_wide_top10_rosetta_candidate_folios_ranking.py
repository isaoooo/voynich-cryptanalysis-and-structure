#!/usr/bin/env python3
"""
Exp418 (Route B3): Codex-Wide Top-10 Highest-Leverage Rosetta Candidate Folios Ranking
(All 226 Folios Ranked by 4 Objective Decipherment-Leverage Axes).

Combines 4 strictly quantitative axes across every folio in MS 408 to pinpoint the exact
Top-10 highest-leverage Rosetta folios for external archival / botanical / pharmaceutical
crib matching:
  1. Same-page Label-to-Prose shared 5-dial tuple overlap (links visual labels to prose!)
  2. Within-folio rare-word self-repetition rate (repeated target terms within one page!)
  3. Blind LOFO operational slot-order correlation r (from Exp399 atlas CSV)
  4. External physical anchor presence (Zodiac / Pharma jars / Margin Key f66r / f116v / Herbal)
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots as parse_5dial

OUT_JSON = ROOT / "results" / "exp418_codex_wide_top10_rosetta_candidate_folios_ranking.json"


def run_exp418() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Load Exp399 operational atlas CSV for blind LOFO r
    lofo_map = {}
    with (ROOT / "data/ms408_400exp_224folio_operational_table_atlas.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            lofo_map[row["folio"]] = float(row["blind_lofo_slot_r"])

    # Compute global word frequencies to identify rare words (global count <= 15)
    glob_cnt = Counter()
    prose_by_f = defaultdict(list)
    label_by_f = defaultdict(list)
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        for t in ln.tokens:
            glob_cnt[t.word] += 1
            if "P" in lt:
                prose_by_f[ln.folio].append(t.word)
            elif "L" in lt or "R" in lt:
                label_by_f[ln.folio].append(t.word)

    all_folios = sorted(set(prose_by_f.keys()) | set(label_by_f.keys()))
    rows = []
    for f in all_folios:
        pws = prose_by_f.get(f, [])
        lws = label_by_f.get(f, [])
        if len(pws) + len(lws) < 20:
            continue
        # 1. Label-to-Prose shared 5-dial tuple Jaccard
        p5 = {parse_5dial(w, sub_map) for w in pws}
        l5 = {parse_5dial(w, sub_map) for w in lws}
        lp_jacc = len(p5 & l5) / max(len(p5 | l5), 1) if (p5 and l5) else 0.0

        # 2. Within-folio rare-word self-repetition rate (fraction of rare tokens appearing >=2x on same page)
        rare_toks = [w for w in (pws + lws) if glob_cnt[w] <= 15]
        rc = Counter(rare_toks)
        rare_rep = sum(c for c in rc.values() if c >= 2) / max(len(rare_toks), 1)

        # 3. Blind LOFO slot order r
        lofo_r = max(lofo_map.get(f, 0.0), 0.0)

        # 4. External physical anchor bonus (Labels + Prose co-present, or known key/anchor pages)
        sec = meta.get(f, {}).get("S", "?")
        has_both_lp = 1.0 if (len(pws) >= 30 and len(lws) >= 5) else 0.0
        ext_anchor = 1.0 if (sec in ("P", "Z", "B", "H") and has_both_lp > 0) or f in ("f66r", "f116v", "f57v") else 0.0

        rows.append({
            "folio": f,
            "section": sec,
            "currier": meta.get(f, {}).get("L", "?"),
            "n_prose": len(pws),
            "n_labels": len(lws),
            "label_prose_5dial_jaccard": round(lp_jacc, 4),
            "rare_self_rep_rate": round(rare_rep, 4),
            "blind_lofo_slot_r": round(lofo_r, 4),
            "ext_anchor_flag": int(ext_anchor),
        })

    # Standardize axes 1..3 and add ext_anchor_flag for composite Rosetta Leverage Score
    for key in ("label_prose_5dial_jaccard", "rare_self_rep_rate", "blind_lofo_slot_r"):
        vals = np.array([r[key] for r in rows])
        mu, sd = float(vals.mean()), float(vals.std()) or 1e-9
        for r in rows:
            r[key + "_z"] = (r[key] - mu) / sd

    for r in rows:
        r["rosetta_leverage_score"] = round(
            0.35 * r["label_prose_5dial_jaccard_z"]
            + 0.30 * r["rare_self_rep_rate_z"]
            + 0.20 * r["blind_lofo_slot_r_z"]
            + 0.75 * r["ext_anchor_flag"],
            3,
        )
        for k in ("label_prose_5dial_jaccard_z", "rare_self_rep_rate_z", "blind_lofo_slot_r_z"):
            del r[k]

    rows.sort(key=lambda x: x["rosetta_leverage_score"], reverse=True)
    result = {
        "experiment": "Exp418",
        "n_folios_scored": len(rows),
        "top10_rosetta_candidate_folios": rows[:10],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp418 (Codex-Wide Top-10 Rosetta Candidate Folios) saved to {OUT_JSON}")
    for i, r in enumerate(rows[:10], 1):
        print(f"  #{i:2d} {r['folio']:6s} (Sec={r['section']}, Cur={r['currier']}) | Score={r['rosetta_leverage_score']:+.3f} | LP_Jacc={r['label_prose_5dial_jaccard']:.3f} | RareRep={r['rare_self_rep_rate']:.3f} | LOFO_r={r['blind_lofo_slot_r']:+.3f} | P={r['n_prose']}, L={r['n_labels']}")
    return result


if __name__ == "__main__":
    run_exp418()
