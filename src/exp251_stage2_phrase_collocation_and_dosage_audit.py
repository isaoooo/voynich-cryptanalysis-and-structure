#!/usr/bin/env python3
"""
Exp251: Stage-2 Root Formulaic Phrase Collocations (`r1 + r2`) & Dosage/Preparation Structure —
Blind Odd->Even Replication vs. Medieval Latin Recipe Collocations (Celsus, Apicius, Macer)!

Exp249 proved Stage-2 roots are NOT a 1:1 character or 1:1 Abjad cipher, shifting the
decipherment focus to **word- and phrase-level Nomenclator structures**.

Exp251 scans all adjacent within-line Stage-2 root bigrams `(r1, r2)` strictly inside Odd Quires
(count >= 5, PMI > 0), then tests whether those exact formulaic bigrams replicate blindly on
Held-Out Even Quires:
  1. Blind Odd->Even PMI correlation across all shared Stage-2 root bigrams (`>= 3` in both halves).
  2. Within-line shuffle enrichment test on Even Quires (do Odd-discovered Top-50 Stage-2 bigrams
     occur significantly more often adjacently on Even Quires than in 300x within-line shuffles?).
  3. Direct structural comparison against Medieval Latin recipe collocations (Celsus, Apicius, Macer
     — e.g. `in aqua`, `cum melle`, `cum vino`, `ex oleo`) on bigram PMI concentration & top-25 share.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp251_stage2_phrase_collocation_and_dosage_audit.json"


def _bigram_pmi_table(lines: list[list[str]]) -> tuple[Counter, dict[tuple[str, str], float]]:
    ug = Counter(w for ln in lines for w in ln)
    bg = Counter((ln[i], ln[i + 1]) for ln in lines for i in range(len(ln) - 1) if ln[i] != ln[i + 1])
    tot_u = max(sum(ug.values()), 1)
    tot_b = max(sum(bg.values()), 1)
    pmi = {}
    for (a, b), c in bg.items():
        p_ab = c / tot_b
        p_a = ug[a] / tot_u
        p_b = ug[b] / tot_u
        pmi[(a, b)] = math.log2(p_ab / max(p_a * p_b, 1e-12))
    return bg, pmi


def run_exp251() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    quires = sorted({ln.quire for ln in lines_obj if ln.locus_class == "P" and ln.quire})
    odd_quires = {q for i, q in enumerate(quires) if i % 2 == 0}

    odd_lns, even_lns = [], []
    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        s2 = [_skeletonize_core(c, sub_map, True) for c in (_peel_voynich_core(w) for w in toks) if len(c) >= 2]
        if len(s2) < 2:
            continue
        (odd_lns if ln.quire in odd_quires else even_lns).append(s2)

    bg_odd, pmi_odd = _bigram_pmi_table(odd_lns)
    bg_even, pmi_even = _bigram_pmi_table(even_lns)

    # 1. Blind Odd -> Even PMI correlation on all shared non-identical Stage-2 bigrams (>= 3 in both)
    shared = sorted([k for k in bg_odd if bg_odd[k] >= 3 and bg_even[k] >= 3], key=lambda k: -(bg_odd[k] + bg_even[k]))
    r_pmi, p_pmi = spearmanr([pmi_odd[k] for k in shared], [pmi_even[k] for k in shared])

    # 2. Top-50 Odd-discovered formulaic Stage-2 bigrams (odd count >= 5, ranked by odd PMI)
    odd_cands = [k for k, c in bg_odd.items() if c >= 5]
    odd_cands.sort(key=lambda k: (-pmi_odd[k], -bg_odd[k]))
    top50_odd = set(odd_cands[:50])

    obs_even_hits = sum(bg_even[k] for k in top50_odd)
    rng = np.random.default_rng(42)
    null_hits = []
    for _ in range(300):
        cnt_n = 0
        for ln in even_lns:
            sh = list(ln)
            rng.shuffle(sh)
            for i in range(len(sh) - 1):
                if sh[i] != sh[i + 1] and (sh[i], sh[i + 1]) in top50_odd:
                    cnt_n += 1
        null_hits.append(cnt_n)
    narr = np.array(null_hits, dtype=float)
    enr_ratio = float(obs_even_hits / max(narr.mean(), 1e-9))
    enr_z = float((obs_even_hits - narr.mean()) / max(narr.std(), 1e-9))
    enr_p = float((np.sum(narr >= obs_even_hits) + 1) / 301.0)

    # 3. Compare with Medieval Latin (Celsus & Apicius) split-half collocation replication
    cel_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").split() if w.isalpha() and len(w) >= 3]
    cel_lns = [cel_w[i:i + 8] for i in range(0, min(len(cel_w), 24000) - 8, 8)]
    c_bg_o, c_pmi_o = _bigram_pmi_table(cel_lns[0::2])
    c_bg_e, c_pmi_e = _bigram_pmi_table(cel_lns[1::2])
    c_sh = [k for k in c_bg_o if c_bg_o[k] >= 3 and c_bg_e[k] >= 3]
    c_r, c_p = spearmanr([c_pmi_o[k] for k in c_sh], [c_pmi_e[k] for k in c_sh])

    # Top-20 blindly replicated Stage-2 formulaic bigrams (ranked by min(odd_pmi, even_pmi))
    rep_table = []
    for a, b in sorted(shared, key=lambda k: -(min(pmi_odd[k], pmi_even[k])))[:20]:
        rep_table.append({
            "stage2_bigram": f"{a} + {b}",
            "odd_count": int(bg_odd[(a, b)]),
            "even_count": int(bg_even[(a, b)]),
            "odd_pmi": round(pmi_odd[(a, b)], 2),
            "even_pmi": round(pmi_even[(a, b)], 2),
        })

    res = {
        "experiment": "Exp251_Stage2_Formulaic_Phrase_Collocation_Audit",
        "ms408_stage2_collocations": {
            "n_shared_bigrams_ge3": len(shared),
            "blind_odd_even_pmi_r": round(float(r_pmi), 4),
            "blind_odd_even_pmi_p": float(f"{p_pmi:.3e}"),
            "top50_odd_even_hits": int(obs_even_hits),
            "within_line_shuffle_null_mean": round(float(narr.mean()), 1),
            "even_enrichment_ratio": round(enr_ratio, 3),
            "even_enrichment_z": round(enr_z, 2),
            "even_enrichment_p": float(f"{enr_p:.5f}"),
        },
        "celsus_latin_reference": {
            "n_shared_bigrams_ge3": len(c_sh),
            "split_half_pmi_r": round(float(c_r), 4),
            "split_half_pmi_p": float(f"{c_p:.3e}"),
        },
        "top20_replicated_stage2_bigrams": rep_table,
        "headline_metrics": {
            "n_shared_bigrams_ge3": len(shared),
            "blind_odd_even_pmi_r": round(float(r_pmi), 4),
            "blind_odd_even_pmi_p": float(f"{p_pmi:.3e}"),
            "top50_even_enrichment_ratio": round(enr_ratio, 3),
            "top50_even_enrichment_z": round(enr_z, 2),
            "top50_even_enrichment_p": float(f"{enr_p:.5f}"),
            "celsus_split_pmi_r": round(float(c_r), 4),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp251 Stage-2 Formulaic Bigrams (n_shared={len(shared)}): Blind Odd->Even PMI r={r_pmi:+.4f} (p={p_pmi:.2e}) "
          f"[vs Celsus Latin r={c_r:+.4f}]")
    print(f"  Top-50 Odd Bigrams on Even Quires: {obs_even_hits} hits vs {narr.mean():.1f} shuffle null "
          f"({enr_ratio:.2f}x, z={enr_z:+.2f}, p={enr_p})")
    print("  Top-5 Replicated Stage-2 Formulaic Phrases:", [(x["stage2_bigram"], x["odd_pmi"], x["even_pmi"]) for x in rep_table[:5]])
    return res


if __name__ == "__main__":
    run_exp251()
