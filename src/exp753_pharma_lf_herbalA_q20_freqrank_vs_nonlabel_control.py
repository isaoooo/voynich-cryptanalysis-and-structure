#!/usr/bin/env python3
"""
Exp753 (Solid 2): Pharma @Lf -> Herbal-A vs Q20 Frequency-Rank Correlation
vs Length- & Frequency-Matched Non-Label Prose Controls
==========================================================================
Exp751 Wall U2 found that Pharma @Lf pure-content stems (n=41) show a strong
Herbal-A vs Q20 frequency-rank correlation (r=+0.462, p=0.00235). Here we test
whether this cross-section correlation is genuinely stronger for Pharma @Lf
labels than for length- and total-frequency-matched NON-LABEL prose stems,
or simply reflects the shared lexicon's general frequency hierarchy!
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


def run_exp753() -> dict:
    print("=== Exp753: Pharma @Lf Herbal-A vs Q20 Freq-Rank vs Matched Non-Label Control ===")
    meta_lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    prose_cnt, ha_cnt, q20_cnt = Counter(), Counter(), Counter()
    lf_stems, all_lab_stems = set(), set()
    for r in meta_lines:
        if r.locus_class == "P":
            sec = meta.get(r.folio, {}).get("I", "?")
            lang = meta.get(r.folio, {}).get("L", "?")
            for t in r.tokens:
                st = ms_split(t.word)[0]
                prose_cnt[st] += 1
                if sec == "H" and lang == "A":
                    ha_cnt[st] += 1
                elif sec == "S":
                    q20_cnt[st] += 1
        elif any(r.locus_type.endswith(s) for s in ("Lf", "Lc", "Ln", "Lt", "Lz", "Ls")):
            for t in r.tokens:
                st = ms_split(t.word)[0]
                all_lab_stems.add(st)
                if r.locus_type.endswith("Lf"):
                    lf_stems.add(st)

    top30 = {w for w, _ in prose_cnt.most_common(30)}
    lf_pool = sorted(s for s in lf_stems if s not in top30 and len(s) >= 3 and (ha_cnt[s] >= 1 or q20_cnt[s] >= 1))
    lf_r, lf_p = spearmanr([ha_cnt[s] for s in lf_pool], [q20_cnt[s] for s in lf_pool])

    # Non-label prose stems with len >= 3, NoTop30, attested in Herbal-A or Q20
    nonlab_all = sorted(
        s for s in prose_cnt
        if s not in top30 and s not in all_lab_stems and len(s) >= 3 and (ha_cnt[s] >= 1 or q20_cnt[s] >= 1)
    )
    nonlab_r_all, nonlab_p_all = spearmanr([ha_cnt[s] for s in nonlab_all], [q20_cnt[s] for s in nonlab_all])

    # Strict total-frequency-band matched bootstrap (2000 draws matching exact total freq bin of each Lf stem!)
    def fbin(c: int) -> int:
        if c <= 2:
            return 0
        if c <= 5:
            return 1
        if c <= 15:
            return 2
        if c <= 40:
            return 3
        return 4

    by_bin = {b: [] for b in range(5)}
    for s in nonlab_all:
        by_bin[fbin(ha_cnt[s] + q20_cnt[s])].append(s)
    lf_bins = [fbin(ha_cnt[s] + q20_cnt[s]) for s in lf_pool]

    rng = np.random.default_rng(7530)
    ctrl_rs = []
    for _ in range(2000):
        samp = []
        for b in lf_bins:
            pool_b = by_bin[b] if by_bin[b] else nonlab_all
            samp.append(pool_b[int(rng.integers(0, len(pool_b)))])
        r_s, _ = spearmanr([ha_cnt[s] for s in samp], [q20_cnt[s] for s in samp])
        if np.isfinite(r_s):
            ctrl_rs.append(float(r_s))

    ctrl_mean = float(np.mean(ctrl_rs))
    ctrl_sd = float(np.std(ctrl_rs))
    z_vs_ctrl = (float(lf_r) - ctrl_mean) / max(ctrl_sd, 1e-6)
    p_gt_ctrl = float((sum(v >= float(lf_r) - 1e-12 for v in ctrl_rs) + 1) / (len(ctrl_rs) + 1))

    # Also check both-attested (ha>=1 AND q20>=1) rate
    lf_both = sum(1 for s in lf_pool if ha_cnt[s] >= 1 and q20_cnt[s] >= 1) / len(lf_pool)
    ctrl_both_rates = []
    for _ in range(500):
        samp = [by_bin[b][int(rng.integers(0, len(by_bin[b])))] for b in lf_bins]
        ctrl_both_rates.append(sum(1 for s in samp if ha_cnt[s] >= 1 and q20_cnt[s] >= 1) / len(samp))
    ctrl_both_mean = float(np.mean(ctrl_both_rates))

    print(f"  Pharma @Lf (n={len(lf_pool)}): Herbal-A vs Q20 r={lf_r:+.4f} (p={lf_p:.2e}) | Both-present={100*lf_both:.1f}%")
    print(f"  All Non-Label (n={len(nonlab_all)}): r={nonlab_r_all:+.4f} (p={nonlab_p_all:.2e})")
    print(f"  Freq-Matched Non-Label (2000x): mean r={ctrl_mean:+.4f} +/- {ctrl_sd:.4f} | Lf z={z_vs_ctrl:+.2f}, p_gt={p_gt_ctrl:.4f} | Both-present={100*ctrl_both_mean:.1f}%")

    out = {
        "experiment": "Exp753_Pharma_Lf_HerbalA_Q20_FreqRank_vs_NonLabel_Control",
        "pharma_lf": {
            "n_stems": len(lf_pool),
            "spearman_r": round(float(lf_r), 4),
            "spearman_p": float(lf_p),
            "both_present_pct": round(100.0 * lf_both, 2),
        },
        "non_label_all": {
            "n_stems": len(nonlab_all),
            "spearman_r": round(float(nonlab_r_all), 4),
            "spearman_p": float(nonlab_p_all),
        },
        "freq_matched_non_label_2000x": {
            "mean_r": round(ctrl_mean, 4),
            "sd_r": round(ctrl_sd, 4),
            "lf_z_over_ctrl": round(z_vs_ctrl, 2),
            "p_lf_gt_ctrl": float(p_gt_ctrl),
            "both_present_pct": round(100.0 * ctrl_both_mean, 2),
        },
        "summary": {
            "lf_r": round(float(lf_r), 4),
            "ctrl_mean_r": round(ctrl_mean, 4),
            "lf_z_over_ctrl": round(z_vs_ctrl, 2),
            "p_lf_gt_ctrl": float(p_gt_ctrl),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp753_pharma_lf_herbalA_q20_freqrank_vs_nonlabel_control.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp753()
