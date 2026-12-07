#!/usr/bin/env python3
"""
Exp888 ([Hole L2-2]): Herbal-A (f1r-f66v) Folio-Specific Rare Stem Enrichment
at Visual Anchors — Paragraph-Initial P0_w0, Drawing-Wrap (<->) & W_last
=============================================================================
In Herbal-A (1 plant per page), if text directly names the drawn plant or its
specific parts at visually prominent locations, then FOLIO-SPECIFIC RARE STEMS
(stems appearing on <=3 Herbal-A folios — plant-name / unique-part candidates)
should be enriched at:
  1. Paragraph-initial P0_w0 (first word of a paragraph / page)
  2. Drawing-collision flanking words (immediately before or after <->,
     literally touching the plant illustration!)
  3. Line-final W_last
compared against normal interior prose words on the EXACT SAME Herbal-A
folios (both raw and word-length-matched len>=5 control).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp882_illustration_collision_gap_and_shortline_physical_constraint_audit import (
    clean_toks,
)


def run_exp888() -> dict:
    print("=== Exp888 ([Hole L2-2]): Herbal-A Folio-Specific Rare Stems at P0_w0, Drawing-Wrap (<->) & W_last ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def get_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    # Identify Herbal-A folios and compute Herbal-A folio document-frequency per stem
    ha_folios = {r.folio for r in lines if r.section == "H" and r.language == "A"}
    stem_df = defaultdict(set)
    for r in lines:
        if r.folio in ha_folios and r.locus_class == "P" and r.tokens:
            for t in r.tokens:
                stem_df[get_stem(t.word)].add(r.folio)
    rare_stems = {st for st, fs in stem_df.items() if len(fs) <= 3}
    unique_stems = {st for st, fs in stem_df.items() if len(fs) == 1}
    print(f"  Herbal-A folios: {len(ha_folios)} | Rare stems (<=3f): {len(rare_stems)} | Folio-unique (1f): {len(unique_stems)}")

    # Parse raw ZL3b-n.txt on Herbal-A folios to capture <-> gaps accurately
    raw_lines = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines()
    buckets = {
        "P0_w0_ParaInit": [],
        "Line_w0_Cont": [],
        "PreGap_TouchDraw": [],
        "PostGap_TouchDraw": [],
        "W_last_LineEnd": [],
        "Interior_Baseline": [],
    }

    for ln in raw_lines:
        if ln.startswith("#") or not ln.startswith("<"):
            continue
        m = re.match(r"^<(f\d+[rv]\d*)\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if fol not in ha_folios or (",@P" not in loc and ",+P" not in loc):
            continue
        is_para_init = ",@P" in loc
        if "<->" in body:
            p0, p1 = body.split("<->", 1)
            lw, rw = clean_toks(p0), clean_toks(p1)
            full = lw + rw
            if len(full) < 3:
                continue
            if is_para_init:
                buckets["P0_w0_ParaInit"].append(full[0])
            else:
                buckets["Line_w0_Cont"].append(full[0])
            buckets["W_last_LineEnd"].append(full[-1])
            if lw:
                buckets["PreGap_TouchDraw"].append(lw[-1])
            if rw:
                buckets["PostGap_TouchDraw"].append(rw[0])
            buckets["Interior_Baseline"].extend(lw[1:-1] + rw[1:-1])
        else:
            ws = clean_toks(body)
            if len(ws) < 3:
                continue
            if is_para_init:
                buckets["P0_w0_ParaInit"].append(ws[0])
            else:
                buckets["Line_w0_Cont"].append(ws[0])
            buckets["W_last_LineEnd"].append(ws[-1])
            buckets["Interior_Baseline"].extend(ws[1:-1])

    def eval_bucket(ws: list[str], base: list[str], target_set: set[str], min_len: int = 1) -> dict:
        w_f = [w for w in ws if len(w) >= min_len]
        b_f = [w for w in base if len(w) >= min_len]
        a = sum(1 for w in w_f if get_stem(w) in target_set)
        c = sum(1 for w in b_f if get_stem(w) in target_set)
        orr, pv = fisher_exact([[a, len(w_f) - a], [c, len(b_f) - c]])
        return {
            "n": len(w_f),
            "hit_pct": round(100.0 * a / max(len(w_f), 1), 2),
            "base_pct": round(100.0 * c / max(len(b_f), 1), 2),
            "or": round(float(orr), 3),
            "p": float(pv),
        }

    base_ws = buckets["Interior_Baseline"]
    results = {}
    for bname in ("P0_w0_ParaInit", "Line_w0_Cont", "PreGap_TouchDraw", "PostGap_TouchDraw", "W_last_LineEnd"):
        r_all = eval_bucket(buckets[bname], base_ws, rare_stems, min_len=1)
        r_len5 = eval_bucket(buckets[bname], base_ws, rare_stems, min_len=5)
        u_all = eval_bucket(buckets[bname], base_ws, unique_stems, min_len=1)
        results[bname] = {"rare_le3f_all": r_all, "rare_le3f_len5": r_len5, "unique_1f_all": u_all}
        print(
            f"  [{bname:18s} n={r_all['n']:4d}] Rare(<=3f): {r_all['hit_pct']:5.2f}% vs {r_all['base_pct']:5.2f}% "
            f"(OR={r_all['or']:.2f}, p={r_all['p']:.2e}) | len>=5 OR={r_len5['or']:.2f} (p={r_len5['p']:.2e}) | "
            f"Unique(1f) OR={u_all['or']:.2f} (p={u_all['p']:.2e})"
        )

    out = {
        "experiment": "Exp888_HerbalA_Drawing_Wrap_and_P0w0_FolioSpecific_Rare_Stem_Test",
        "n_herbalA_folios": len(ha_folios),
        "n_interior_baseline": len(base_ws),
        "results": results,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp888_herbalA_drawing_wrap_and_p0w0_folio_specific_rare_stem_test.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp888()
