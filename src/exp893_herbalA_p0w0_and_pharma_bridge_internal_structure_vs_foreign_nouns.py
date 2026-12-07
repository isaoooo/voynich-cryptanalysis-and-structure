#!/usr/bin/env python3
"""
Exp893 ([Hole L4-1]): Are Herbal-A Folio-Specific P0_w0 Headings (Exp890) &
Pharma Rare Bridge Words (Exp887) Alien/Foreign Proper Nouns OR Built From
Standard MS 408 Internal Morphotactics?
=============================================================================
Exp890 proved 25.5% (24/94) of Herbal-A P0_w0 words carry gallows-free folio-
specific cores (OR=6.54, p=5.4e-11), and Exp887 identified 12 Pharma rare
label->prose bridge stems.

Key Layer-4 question:
  If these headings/labels are unencoded or lightly-encoded foreign plant
  names (like Greek/Arabic/Latin botanical loanwords in a medieval herbal),
  their character-bigram surprisal under MS 408's prose char LM should spike
  sharply above length-matched ordinary MS 408 prose words!
  Conversely, if they obey MS 408's EXACT internal char-bigram grammar, then
  even the most folio-specific plant headings are formed by the SAME internal
  Voynich word-formation rules.

Positive control: real medieval Latin plant names (Macer Floridus) scored
under Celsus Latin prose char-bigram LM.
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    strip_with_rings,
)

MACER_PLANT_NAMES = [
    "artemisia", "abrotanum", "absinthium", "urtica", "allium", "plantago",
    "ruta", "apium", "althaea", "betonica", "sabina", "porrum", "chamomilla",
    "nepetam", "pulegium", "feniculum", "acidula", "portulaca", "lactuca",
    "rosa", "lilium", "satureia", "salvia", "ligusticum", "strutium",
    "cerifolium", "atriplex", "coriandrum", "nasturtium", "eruca", "papaver",
    "viola", "aristolochia", "marrubium", "iris", "enula", "hysopum",
    "asaron", "menta", "cyperus", "paeonia", "barbana", "senecio", "chelidonia",
]


def fit_bigram_lm(words: list[str]) -> tuple[dict, dict, float]:
    bg = Counter()
    ug = Counter()
    vocab = set()
    for w in words:
        s = "^" + w + "$"
        for ch in s:
            vocab.add(ch)
        for i in range(len(s) - 1):
            bg[(s[i], s[i + 1])] += 1
            ug[s[i]] += 1
    return bg, ug, float(len(vocab))


def word_bpc(w: str, bg: dict, ug: dict, v_sz: float) -> float:
    s = "^" + w + "$"
    tot = 0.0
    for i in range(len(s) - 1):
        p = (bg.get((s[i], s[i + 1]), 0) + 0.5) / (ug.get(s[i], 0) + 0.5 * v_sz)
        tot -= math.log2(p)
    return tot / max(len(s) - 1, 1)


def run_exp893() -> dict:
    print("=== Exp893 ([Hole L4-1]): Herbal-A P0_w0 & Pharma Bridge Internal Structure vs Foreign Nouns ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if r.locus_class == "P"]
    r1_set, r2_set, r3_set, gv_108 = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    alpha = "".join(sorted({c for w in all_ws for c in w}))

    def gallows_free_core(w: str) -> str:
        w_ng = re.sub(r"[pftk]", "", w)
        if not w_ng:
            return w
        _, st, _ = strip_with_rings(w_ng, r1_s, r3_s)
        return st if st else w_ng

    # Fit char bigram LM on Currier-B prose (disjoint from Currier-A Herbal-A & Pharma!)
    curb_ws = [t.word for r in lines if r.locus_class == "P" and r.language == "B" for t in r.tokens]
    bg_ms, ug_ms, v_ms = fit_bigram_lm(curb_ws)

    # Extract Herbal-A P0_w0 gallows-free rare words & length-matched Herbal-A interior baseline
    ha_folios = {r.folio for r in lines if r.section == "H" and r.language == "A"}
    ha_p0, ha_int = [], []
    df_ng = defaultdict(set)
    for r in lines:
        if r.folio not in ha_folios or r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens]
        for w in ws:
            df_ng[gallows_free_core(w)].add(r.folio)
        if r.locus_type.startswith("@"):
            ha_p0.append(ws[0])
            if len(ws) >= 3:
                ha_int.extend(ws[1:-1])
        else:
            if len(ws) >= 3:
                ha_int.extend(ws[1:-1])

    rare_ng = {s for s, fs in df_ng.items() if len(fs) <= 3}
    p0_rare_words = [w for w in ha_p0 if gallows_free_core(w) in rare_ng]

    # Load Exp887 Pharma matched label words
    r887 = json.loads((ROOT / "results/exp887_pharma_rare_matched_stems_inventory_and_herbal_folio_concentration.json").read_text(encoding="utf-8"))
    pharma_bridge_words = [rec["label_word"] for rec in r887["matched_records"]]

    def eval_group(name: str, ws: list[str], base_ws: list[str]) -> dict:
        mean_l = float(np.mean([len(w) for w in ws]))
        # Length-matched baseline (within +/-1 char of group mean length)
        lo, hi = int(round(mean_l)) - 1, int(round(mean_l)) + 1
        base_m = [w for w in base_ws if lo <= len(w) <= hi]
        s_g = [word_bpc(w, bg_ms, ug_ms, v_ms) for w in ws]
        s_b = [word_bpc(w, bg_ms, ug_ms, v_ms) for w in base_m]
        _, pv = mannwhitneyu(s_g, s_b, alternative="two-sided")
        cov_l1 = round(100.0 * sum(1 for w in ws if w in gv_108 or has_lev1_in_set(w, gv_108, alpha)) / max(len(ws), 1), 1)
        base_l1 = round(100.0 * sum(1 for w in base_m[:500] if w in gv_108 or has_lev1_in_set(w, gv_108, alpha)) / max(min(len(base_m), 500), 1), 1)
        diff = float(np.mean(s_g)) - float(np.mean(s_b))
        print(
            f"  [{name:24s} n={len(ws):3d} len={mean_l:.2f}] BPC={np.mean(s_g):.3f} vs Base={np.mean(s_b):.3f} "
            f"({diff:+.3f} b/ch, MW p={pv:.4f}) | <=L1={cov_l1:.1f}% vs Base {base_l1:.1f}%"
        )
        return {
            "n": len(ws),
            "mean_len": round(mean_l, 2),
            "bpc": round(float(np.mean(s_g)), 4),
            "base_bpc": round(float(np.mean(s_b)), 4),
            "bpc_excess": round(diff, 4),
            "mw_p": float(pv),
            "volvelle_lev1_pct": cov_l1,
            "base_lev1_pct": base_l1,
        }

    g_p0_all = eval_group("HerbalA_P0w0_All", ha_p0, ha_int)
    g_p0_rare = eval_group("HerbalA_P0w0_Rare24", p0_rare_words, ha_int)
    g_pharma = eval_group("Pharma_RareBridge_14", pharma_bridge_words, ha_int)

    # Positive Control: Real Macer Floridus Plant Names scored under Celsus Latin prose bigram LM
    _, lat_ws = load_latin_benchmark(max_tokens=33000)
    bg_l, ug_l, v_l = fit_bigram_lm(lat_ws[:20000])
    lat_base = [w for w in lat_ws[20000:25000] if 5 <= len(w) <= 10]
    s_macer = [word_bpc(w, bg_l, ug_l, v_l) for w in MACER_PLANT_NAMES]
    s_lbase = [word_bpc(w, bg_l, ug_l, v_l) for w in lat_base]
    _, p_macer = mannwhitneyu(s_macer, s_lbase, alternative="two-sided")
    d_macer = float(np.mean(s_macer)) - float(np.mean(s_lbase))
    print(
        f"  [PosCtrl_Macer_PlantNames n={len(MACER_PLANT_NAMES):3d}] BPC={np.mean(s_macer):.3f} vs LatinBase={np.mean(s_lbase):.3f} "
        f"({d_macer:+.3f} b/ch, MW p={p_macer:.2e})"
    )

    out = {
        "experiment": "Exp893_HerbalA_P0w0_and_Pharma_Bridge_Internal_Structure_vs_Foreign_Nouns",
        "herbalA_p0w0_all": g_p0_all,
        "herbalA_p0w0_rare24": g_p0_rare,
        "pharma_rare_bridge_14": g_pharma,
        "positive_control_macer_plants": {
            "n": len(MACER_PLANT_NAMES),
            "bpc": round(float(np.mean(s_macer)), 4),
            "base_bpc": round(float(np.mean(s_lbase)), 4),
            "bpc_excess": round(d_macer, 4),
            "mw_p": float(p_macer),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp893_herbalA_p0w0_and_pharma_bridge_internal_structure_vs_foreign_nouns.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp893()
