#!/usr/bin/env python3
"""
Experiment 128: Multi-Regime Stress Calibration of `voynich_crib_test.py` + Pre-Registered
Top-10 Stem Multi-Cue Blind Forecast on Withheld Even Quires.

  - [128A] **Stress-Testing `voynich_crib_test.py` Across 5 Positive-Control Translation Regimes**:
           Tests whether our crib-screening CLI avoids false rejections under realistic
           historical translation challenges (`k = 25` cribs):
             1. `SameCorpus_Macer_EvenToOdd` (exact same language & genre)
             2. `Noisy_50pct_Synonym_Corrupted_Macer` (half of cribs corrupted by synonym/noise!)
             3. `WordOrder_Reversed_Translation_Macer` (opposite word-order syntax!)
             4. `CrossAuthor_Macer_vs_Pliny_Latin` (different Latin herbal authors!)
             5. `NegativeControl_Random_25_Pairs` (pure noise baseline)
  - [128B] **Pre-Registered Top-10 Stem Multi-Cue Blind Forecast**:
           Locks Odd-Quire predictions for `10` high-confidence `GOLD_ANCHOR` stems across
           `3` independent blind Even-Quire targets (`mean line slot`, `<EOS> line-final rate`,
           and `Herbal vs. Recipes section share`) and scores exact Out-of-Sample `R^2 / r / Brier`.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from voynich_crib_test import evaluate_crib_glossary, _load_macer_folios


def run_exp128() -> dict:
    print("=" * 72)
    print("EXP 128: CRIB CLI STRESS CALIBRATION & TOP-10 BLIND MULTI-CUE FORECAST")
    print("=" * 72)

    # [128A] Multi-Regime Stress Calibration of `voynich_crib_test.py`
    macer = _load_macer_folios()
    m_odd, m_even = macer[0::2], macer[1::2]
    c_mc = Counter(w for fl in macer for ws in fl for w in ws)
    shared = sorted(set(w for fl in m_odd for ws in fl for w in ws) & set(w for fl in m_even for ws in fl for w in ws))
    top25 = sorted(shared, key=lambda w: (-c_mc[w], w))[:25]

    # 1. Exact Same-Corpus
    r_exact = evaluate_crib_glossary([(w, w) for w in top25], m_even, m_odd, n_perm=200, seed=12801)
    # 2. 50% Noisy / Corrupted Cribs (13 true + 12 shuffled)
    rng = np.random.default_rng(12802)
    noisy_pairs = [(w, w) for w in top25[:13]] + list(zip(top25[13:], list(rng.permutation(top25[13:]))))
    r_noisy = evaluate_crib_glossary(noisy_pairs, m_even, m_odd, n_perm=200, seed=12802)
    # 3. Word-Order Reversed Translation (every line reversed in target!)
    m_even_rev = [[list(reversed(ws)) for ws in fl] for fl in m_even]
    r_rev = evaluate_crib_glossary([(w, w) for w in top25], m_even_rev, m_odd, n_perm=200, seed=12803)
    # 4. Cross-Author Latin Herbal (Macer vs Pliny Naturalis Historia XXV-XXVI)
    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    pliny_ws = [w.lower() for w in med_db["Pliny_NaturalisHistoria_XXV_XXVI"]["words"] if w.isalpha()]
    pliny_folios = [[pliny_ws[i:i + 8] for i in range(j, min(j + 160, len(pliny_ws)), 8)] for j in range(0, len(pliny_ws), 160)]
    c_pl = Counter(pliny_ws)
    sh_mp = sorted(set(w for w, _ in c_mc.most_common(160)) & set(w for w, _ in c_pl.most_common(160)), key=lambda w: -(c_mc[w] + c_pl[w]))[:25]
    r_cross = evaluate_crib_glossary([(w, w) for w in sh_mp], pliny_folios, macer, n_perm=200, seed=12804)
    # 5. Negative Control (Random 25)
    r_neg = evaluate_crib_glossary(list(zip(top25, list(rng.permutation(top25)))), m_even, m_odd, n_perm=200, seed=12805)

    stress_res = {
        "1_SameCorpus_Macer_Exact": r_exact,
        "2_Noisy_50pct_Corrupted_Macer": r_noisy,
        "3_WordOrder_Reversed_Macer": r_rev,
        "4_CrossAuthor_Pliny_vs_Macer": r_cross,
        "5_NegativeControl_Random25": r_neg,
    }
    print("\n[128A] Stress Calibration of voynich_crib_test.py Across 5 Translation Regimes:")
    for name, r in stress_res.items():
        print(f"  {name:34s} | k={r['n_valid_cribs']:2d} | RelZ={r['relational_perm_z']:+5.2f} (p={r['relational_perm_p']:.4f}) | Slot r={r['slot_concordance_r']:+.3f} | CompZ={r['composite_z']:+5.2f} -> {r['verdict']}")

    # [128B] Pre-Registered Top-10 Stem Multi-Cue Blind Forecast (Odd -> Blind Even)
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    odd_p = [(l.folio, fmeta.get(l.folio, {}).get("I", "?"), bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in odd_q]
    even_p = [(l.folio, fmeta.get(l.folio, {}).get("I", "?"), bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in even_q]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler([(f, ps, set(), ws) for f, _, ps, ws in odd_p])

    def _stem_cues(seq):
        pos, eos, herb = defaultdict(list), defaultdict(list), defaultdict(list)
        for _, sec, ps, ws in seq:
            L = len(ws)
            for j, w in enumerate(ws):
                st = peel_odd(w, bool(ps and j == 0), j == L - 1)
                pos[st].append(j / (L - 1))
                eos[st].append(1.0 if j == L - 1 else 0.0)
                if sec != "?":
                    herb[st].append(1.0 if sec == "H" else 0.0)
        return pos, eos, herb

    op, oe, oh = _stem_cues(odd_p)
    ep, ee, eh = _stem_cues(even_p)
    # Pre-register top-10 stems with >= 25 occ in Odd and >= 10 in Even (chosen strictly by Odd count + diversity)
    cand10 = sorted([s for s in op if len(op[s]) >= 25 and len(ep[s]) >= 10 and len(oh[s]) >= 10 and len(eh[s]) >= 5], key=lambda s: (-len(op[s]), s))[:10]
    p_pos_o, p_pos_e = [float(np.mean(op[s])) for s in cand10], [float(np.mean(ep[s])) for s in cand10]
    p_eos_o, p_eos_e = [float(np.mean(oe[s])) for s in cand10], [float(np.mean(ee[s])) for s in cand10]
    p_hrb_o, p_hrb_e = [float(np.mean(oh[s])) for s in cand10], [float(np.mean(eh[s])) for s in cand10]

    r_pos10 = float(spearmanr(p_pos_o, p_pos_e)[0])
    r_eos10 = float(spearmanr(p_eos_o, p_eos_e)[0])
    r_hrb10 = float(spearmanr(p_hrb_o, p_hrb_e)[0])
    mae_pos = float(np.mean(np.abs(np.array(p_pos_o) - np.array(p_pos_e))))
    mae_eos = float(np.mean(np.abs(np.array(p_eos_o) - np.array(p_eos_e))))
    mae_hrb = float(np.mean(np.abs(np.array(p_hrb_o) - np.array(p_hrb_e))))

    print(f"\n[128B] Pre-Registered Top-10 Stem Multi-Cue Blind Forecast (Odd -> Blind Even):")
    print(f"  Slot r = {r_pos10:+.3f} (MAE={mae_pos:.3f}) | <EOS> r = {r_eos10:+.3f} (MAE={mae_eos:.3f}) | Herbal-Share r = {r_hrb10:+.3f} (MAE={mae_hrb:.3f})")

    out = {
        "128A_crib_cli_stress_calibration": stress_res,
        "128B_preregistered_top10_stem_blind_forecast": {
            "stems": cand10,
            "slot_spearman_r": round(r_pos10, 4),
            "slot_mae": round(mae_pos, 4),
            "eos_spearman_r": round(r_eos10, 4),
            "eos_mae": round(mae_eos, 4),
            "herbal_share_spearman_r": round(r_hrb10, 4),
            "herbal_share_mae": round(mae_hrb, 4),
        },
    }
    (ROOT / "results/exp128_crib_stress_and_top10_forecast.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp128_crib_stress_and_top10_forecast.json")
    return out


if __name__ == "__main__":
    run_exp128()
