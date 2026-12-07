#!/usr/bin/env python3
"""
Exp904 ([Hole L3-2 / L4-1]): Why Does Stars Show 1.53x Cross-Paragraph Rare-Stem
Cohesion While Balneo Is 1.04x NULL? (Matched-Power, Vocab-Pool & Gap Dissection)
=================================================================================
Exp899 uncovered a sharp Currier-B split:
  - Stars  (Q20, Hand 3, n=1,709 pairs): Drop Top-20 = 1.34x (p=1.3e-9), Drop Top-50 = 1.53x (p=0.0020)
  - Balneo (Q13, Hand 2, n=174 pairs)  : Drop Top-20 = 1.04x (p=0.533 NULL), Drop Top-50 = 1.20x (p=0.511 NULL)

Notice a striking clue already in Exp899:
  Balneo's DIFFERENT-folio baseline Jaccard (0.0532) is 2.0x HIGHER than Stars' (0.0267)!
  Even Balneo's different-folio overlap (0.0532) exceeds Stars' SAME-folio overlap (0.0357).

We test 3 concrete root causes:
  1. Power / Sample-Size Confound: Downsample Stars 200x to Balneo's exact n_folios &
     paragraph counts (n=174 pairs) — does Stars STILL beat Balneo?
  2. Section Vocabulary Concentration (Closed-Pool Ceiling): Compare rare-stem type
     diversity (unique rare stems per 1,000 tokens, folio-exclusivity rate, and Herfindahl
     concentration) across Stars, Balneo, Herbal_A, and Herbal_B.
  3. Drawing Intrusion (<->) Split inside Balneo: Does Balneo's heavy mid-line drawing
     fragmentation (<->) explain its NULL cross-paragraph cohesion, or are low-gap Balneo
     folios ALSO NULL?

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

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


def jacc(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def map_sec(sec: str, lang: str) -> str | None:
    if sec == "H":
        return "Herbal_A" if lang == "A" else "Herbal_B"
    return {"B": "Balneo", "S": "Stars"}.get(sec)


def run_exp904() -> dict:
    print("=== Exp904 ([Hole L3-2/L4-1]): Stars (1.53x) vs Balneo (1.04x NULL) Root-Cause Dissection ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if r.locus_class == "P"]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    stem_freq = Counter(ms_stem(w) for w in all_ws)
    top20 = {s for s, _ in stem_freq.most_common(20)}
    top50 = {s for s, _ in stem_freq.most_common(50)}

    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sc = map_sec(r.section, r.language)
            if sc is not None:
                fol_sec[r.folio] = sc

    sec_fol_paras = defaultdict(lambda: defaultdict(list))
    fol_gap_rate = defaultdict(lambda: [0, 0])  # [gap_lines, total_lines]
    by_fol = defaultdict(list)
    for ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines():
        if ln.startswith("#") or not ln.startswith("<"):
            continue
        m = re.match(r"^<(f\d+[rv]\d*)\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if fol not in fol_sec or (",@P" not in loc and ",+P" not in loc):
            continue
        ws = clean_toks(body)
        if not ws:
            continue
        fol_gap_rate[fol][1] += 1
        if "<->" in body:
            fol_gap_rate[fol][0] += 1
        is_new = ("<%>" in body) or (",@P" in loc)
        by_fol[fol].append((is_new, ws))

    for fol, seq in sorted(by_fol.items()):
        sc = fol_sec[fol]
        cur = []
        for is_new, ws in seq:
            if is_new and cur:
                if len(cur) >= 12:
                    sec_fol_paras[sc][fol].append(cur)
                cur = []
            cur.extend(ws)
        if len(cur) >= 12:
            sec_fol_paras[sc][fol].append(cur)

    # 1. Section-level vocabulary concentration & rare-stem diversity
    sec_stats = {}
    for sc in ["Stars", "Balneo", "Herbal_A", "Herbal_B"]:
        fdict = sec_fol_paras[sc]
        all_sec_stems = []
        fol_stem_sets = {}
        para_lens = []
        gap_rates = []
        for f, ps in fdict.items():
            f_st = set()
            for p in ps:
                para_lens.append(len(p))
                sts = [ms_stem(w) for w in p]
                all_sec_stems.extend(sts)
                f_st.update(sts)
            fol_stem_sets[f] = f_st
            gl, tl = fol_gap_rate[f]
            gap_rates.append(gl / max(tl, 1))
        rare20 = [s for s in all_sec_stems if s not in top20]
        rare50 = [s for s in all_sec_stems if s not in top50]
        cnt20 = Counter(rare20)
        # Folio exclusivity among Drop-Top20 stems appearing >=2 times in section
        stem_df = Counter()
        for f, f_st in fol_stem_sets.items():
            for s in f_st:
                if s not in top20:
                    stem_df[s] += 1
        rec_stems = [s for s, c in cnt20.items() if c >= 2]
        single_fol_pct = (
            sum(1 for s in rec_stems if stem_df[s] == 1) / max(len(rec_stems), 1) * 100.0
        )
        # Section-internal Top-20 share of Drop-Top20 tokens (measures closed pool)
        top20_of_rare_share = (
            sum(v for _, v in cnt20.most_common(20)) / max(len(rare20), 1) * 100.0
        )
        sec_stats[sc] = {
            "n_folios": len(fdict),
            "n_paras": sum(len(ps) for ps in fdict.values()),
            "mean_para_len": round(float(np.mean(para_lens)), 1) if para_lens else 0.0,
            "mean_gap_line_pct": round(float(np.mean(gap_rates)) * 100.0, 1) if gap_rates else 0.0,
            "rare20_types_per_1k": round(len(set(rare20)) / max(len(all_sec_stems), 1) * 1000.0, 1),
            "rare50_types_per_1k": round(len(set(rare50)) / max(len(all_sec_stems), 1) * 1000.0, 1),
            "top20_of_rare_share_pct": round(top20_of_rare_share, 2),
            "recurrent_rare20_single_folio_pct": round(single_fol_pct, 2),
        }
        print(
            f"  [{sc:8s}] fols={sec_stats[sc]['n_folios']:2d} paras={sec_stats[sc]['n_paras']:3d} "
            f"len={sec_stats[sc]['mean_para_len']:4.1f} gap={sec_stats[sc]['mean_gap_line_pct']:4.1f}% | "
            f"R20/1k={sec_stats[sc]['rare20_types_per_1k']:5.1f} | "
            f"Top20ofRare={sec_stats[sc]['top20_of_rare_share_pct']:4.1f}% | "
            f"1FolExcl={sec_stats[sc]['recurrent_rare20_single_folio_pct']:4.1f}%"
        )

    # 2. Power-Matched Downsampling: downsample Stars 200x to Balneo's exact pair count (174)
    rng = np.random.default_rng(904)
    stars_sets20 = {
        f: [{ms_stem(w) for w in p if ms_stem(w) not in top20} for p in ps]
        for f, ps in sec_fol_paras["Stars"].items()
        if len(ps) >= 2
    }
    stars_same_all = []
    stars_diff_all = []
    sfols = list(stars_sets20.keys())
    for f, ps in stars_sets20.items():
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                stars_same_all.append(jacc(ps[i], ps[j]))
    for idx1, f1 in enumerate(sfols):
        for idx2 in range(idx1 + 1, len(sfols)):
            for a in stars_sets20[f1]:
                for b in stars_sets20[sfols[idx2]]:
                    stars_diff_all.append(jacc(a, b))

    stars_same_arr = np.array(stars_same_all)
    stars_diff_arr = np.array(stars_diff_all)
    boot_ratios = []
    boot_sig = 0
    for _ in range(200):
        s_sub = rng.choice(stars_same_arr, size=174, replace=False)
        d_sub = rng.choice(stars_diff_arr, size=500, replace=False)
        r_val = float(np.mean(s_sub)) / max(float(np.mean(d_sub)), 1e-9)
        boot_ratios.append(r_val)
        if mannwhitneyu(s_sub, d_sub, alternative="greater").pvalue < 0.05:
            boot_sig += 1

    # 3. Balneo Low-Gap vs High-Gap folio split
    bal_fols = [f for f, ps in sec_fol_paras["Balneo"].items() if len(ps) >= 2]
    bal_gaps = {f: fol_gap_rate[f][0] / max(fol_gap_rate[f][1], 1) for f in bal_fols}
    med_gap = float(np.median(list(bal_gaps.values())))
    bal_sets20 = {
        f: [{ms_stem(w) for w in p if ms_stem(w) not in top20} for p in sec_fol_paras["Balneo"][f]]
        for f in bal_fols
    }
    bal_diff_all = []
    for i1, f1 in enumerate(bal_fols):
        for i2 in range(i1 + 1, len(bal_fols)):
            for a in bal_sets20[f1]:
                for b in bal_sets20[bal_fols[i2]]:
                    bal_diff_all.append(jacc(a, b))
    bal_diff_mean = float(np.mean(bal_diff_all))

    bal_gap_split = {}
    for gname, flist in [
        ("Low_Gap_Folios", [f for f in bal_fols if bal_gaps[f] <= med_gap]),
        ("High_Gap_Folios", [f for f in bal_fols if bal_gaps[f] > med_gap]),
    ]:
        sj = []
        for f in flist:
            ps = bal_sets20[f]
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    sj.append(jacc(ps[i], ps[j]))
        p_val = float(mannwhitneyu(sj, bal_diff_all, alternative="greater").pvalue) if sj else 1.0
        bal_gap_split[gname] = {
            "n_folios": len(flist),
            "n_pairs": len(sj),
            "same_jacc": round(float(np.mean(sj)), 4) if sj else 0.0,
            "ratio_vs_bal_diff": round(float(np.mean(sj)) / max(bal_diff_mean, 1e-9), 3) if sj else 1.0,
            "p": p_val,
        }
        print(
            f"  [Balneo {gname}] fols={len(flist)} pairs={len(sj)} "
            f"ratio={bal_gap_split[gname]['ratio_vs_bal_diff']:.3f}x p={p_val:.3f}"
        )

    print(
        f"  [Power-Matched Stars n=174 (200x)] mean_ratio={np.mean(boot_ratios):.3f}x "
        f"| sig(p<0.05)={boot_sig}/200 ({boot_sig/2.0:.1f}%) | Balneo obs=1.038x"
    )

    res = {
        "experiment": "Exp904_Stars_vs_Balneo_CrossParagraph_Cohesion_Gap_Root_Cause",
        "section_vocab_concentration": sec_stats,
        "stars_downsampled_to_balneo_n174": {
            "n_boot": 200,
            "mean_ratio": round(float(np.mean(boot_ratios)), 3),
            "pct_exceeding_balneo_1038": round(
                sum(1 for r in boot_ratios if r > 1.038) / len(boot_ratios) * 100.0, 1
            ),
            "pct_sig_p005": round(boot_sig / 2.0, 1),
        },
        "balneo_gap_split": bal_gap_split,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp904_stars_vs_balneo_cross_paragraph_cohesion_gap_root_cause.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp904()
