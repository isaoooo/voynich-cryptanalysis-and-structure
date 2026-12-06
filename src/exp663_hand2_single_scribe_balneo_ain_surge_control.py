#!/usr/bin/env python3
"""
Exp663 (堅実2・W3/W4): Single-Scribe Hand-2 Control on Balneo's Unique 53.6% `-ain` Surge (Exp659)
==================================================================================================
Exp659 discovered that while total `-in_n` is a pure-scribe feature, its internal ratio
`aiin / (aiin + ain)` is PURE_DOMAIN (Sec|Scr +32.7%, p=4.5e-6; Scr p=0.30 NULL), with Balneo
as the SOLE `-ain`-majority outlier (46.4% -aiin / 53.6% -ain vs Herbal-B 76.8%, Stars 65.9%).

Crucial confound check:
Is Balneo's `-ain` surge a TRUE global stem-wide shift under 100% Single-Scribe Hand-2 control
(Hand-2 Balneo vs Hand-2 Herbal-B vs Hand-2 Q14 Cosmo), OR is it merely driven by 2-3 high-frequency
Balneo words (`qokain`, `dain`, `okain`)?

Tests:
  1. 100% Single-Scribe Hand-2 3-Section Comparison (All tokens AND Prose-only):
     - Hand-2 Balneo (`B`) vs Hand-2 Herbal-B (`H_B`) vs Hand-2 Q14 Cosmo (`C`: f85r2/f86v3/f86v4).
  2. Leave-Top-K-Stems-Out Sensitivity Audit (within Hand-2 `B` vs `H_B`):
     - All stems -> drop `qok` -> drop `qok, d` -> drop `qok, d, ok` -> drop `qok, d, ok, ot, sh, ch`!
  3. Exact Shared-Stem Paired Test Within Hand-2 (`B` vs `H_B`):
     - Every stem `X` with >=3 (`-aiin/-ain`) tokens in BOTH Hand-2 `B` AND Hand-2 `H_B`:
       paired Wilcoxon signed-rank test + sign test (`k/N` stems shifting toward `-ain` in Balneo)!
  4. Blind Odd->Even Folio Replication within Hand-2 + Cross-Scribe Control (`H3 Stars` vs `H3 Herbal-B`).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def run_exp663() -> dict:
    print("=" * 72)
    print("EXP 663: SINGLE-SCRIBE HAND-2 CONTROL ON BALNEO'S UNIQUE -ain SURGE")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect (hand, sec_key, is_prose, is_odd, stem, sub)
    recs = []
    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        hand = fm.get("H", "")
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        if hand not in ("2", "3", "5"):
            continue
        sec_key = f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec
        if not sec_key:
            continue
        is_prose = (ln.locus_class == "P")
        is_odd = (folio_num(fol) % 2 == 1)
        for t in ln.tokens:
            w = t.word
            if w.endswith("aiin"):
                sub, st = "aiin", w[:-4]
            elif w.endswith("ain"):
                sub, st = "ain", w[:-3]
            else:
                continue
            recs.append((f"H{hand}", sec_key, is_prose, is_odd, st, sub, fol))

    def summarize(filt):
        sub_r = [r for r in recs if filt(r)]
        a = sum(1 for r in sub_r if r[5] == "aiin")
        an = sum(1 for r in sub_r if r[5] == "ain")
        tot = a + an
        return {"aiin": a, "ain": an, "n": tot, "aiin_pct": round(100.0 * a / max(1, tot), 2)}

    # 1. Single-Scribe Hand-2 3-Section Comparison
    h2_b_all = summarize(lambda r: r[0] == "H2" and r[1] == "B")
    h2_hb_all = summarize(lambda r: r[0] == "H2" and r[1] == "H_B")
    h2_c_all = summarize(lambda r: r[0] == "H2" and r[1] == "C")
    h2_b_pr = summarize(lambda r: r[0] == "H2" and r[1] == "B" and r[2])
    h2_hb_pr = summarize(lambda r: r[0] == "H2" and r[1] == "H_B" and r[2])
    h2_c_pr = summarize(lambda r: r[0] == "H2" and r[1] == "C" and r[2])

    or_all, p_all = fisher_exact([[h2_b_all["ain"], h2_b_all["aiin"]], [h2_hb_all["ain"], h2_hb_all["aiin"]]])
    or_pr, p_pr = fisher_exact([[h2_b_pr["ain"], h2_b_pr["aiin"]], [h2_hb_pr["ain"], h2_hb_pr["aiin"]]])
    or_bc, p_bc = fisher_exact([[h2_b_all["ain"], h2_b_all["aiin"]], [h2_c_all["ain"], h2_c_all["aiin"]]])
    or_hbc, p_hbc = fisher_exact([[h2_c_all["ain"], h2_c_all["aiin"]], [h2_hb_all["ain"], h2_hb_all["aiin"]]])

    print(f"  [Hand-2 All Tokens]  Balneo={h2_b_all['aiin_pct']:5.2f}% aiin (n={h2_b_all['n']}) | Herbal-B={h2_hb_all['aiin_pct']:5.2f}% (n={h2_hb_all['n']}) | Q14 Cosmo={h2_c_all['aiin_pct']:5.2f}% (n={h2_c_all['n']})")
    print(f"    B vs H_B (ain OR): OR={or_all:.3f}, p={p_all:.3e} | B vs Cosmo: OR={or_bc:.3f}, p={p_bc:.3e} | Cosmo vs H_B: OR={or_hbc:.3f}, p={p_hbc:.3e}")
    print(f"  [Hand-2 Prose Only]  Balneo={h2_b_pr['aiin_pct']:5.2f}% aiin (n={h2_b_pr['n']}) | Herbal-B={h2_hb_pr['aiin_pct']:5.2f}% (n={h2_hb_pr['n']}) | OR={or_pr:.3f}, p={p_pr:.3e}")

    # Blind Odd / Even within Hand-2
    h2_b_odd = summarize(lambda r: r[0] == "H2" and r[1] == "B" and r[3])
    h2_hb_odd = summarize(lambda r: r[0] == "H2" and r[1] == "H_B" and r[3])
    h2_b_ev = summarize(lambda r: r[0] == "H2" and r[1] == "B" and not r[3])
    h2_hb_ev = summarize(lambda r: r[0] == "H2" and r[1] == "H_B" and not r[3])
    or_odd, p_odd = fisher_exact([[h2_b_odd["ain"], h2_b_odd["aiin"]], [h2_hb_odd["ain"], h2_hb_odd["aiin"]]])
    or_ev, p_ev = fisher_exact([[h2_b_ev["ain"], h2_b_ev["aiin"]], [h2_hb_ev["ain"], h2_hb_ev["aiin"]]])
    print(f"  [Hand-2 Odd/Even]    Odd: B={h2_b_odd['aiin_pct']:.1f}% vs H_B={h2_hb_odd['aiin_pct']:.1f}% (OR={or_odd:.2f}, p={p_odd:.2e}) | Even: B={h2_b_ev['aiin_pct']:.1f}% vs H_B={h2_hb_ev['aiin_pct']:.1f}% (OR={or_ev:.2f}, p={p_ev:.2e})")

    # 2. Leave-Top-K-Stems-Out Sensitivity Audit (within Hand-2 B vs H_B)
    # Find top stems in Hand-2 Balneo
    b_stems = Counter(r[4] for r in recs if r[0] == "H2" and r[1] == "B")
    top_b_list = [st for st, _ in b_stems.most_common(10)]
    drop_sets = [
        ("all_stems", set()),
        ("drop_top1_" + top_b_list[0], {top_b_list[0]}),
        ("drop_top2", set(top_b_list[:2])),
        ("drop_top3", set(top_b_list[:3])),
        ("drop_top5", set(top_b_list[:5])),
        ("drop_top8", set(top_b_list[:8])),
    ]
    leave_out = {}
    print("\n  Leave-Top-K-Stems-Out Sensitivity (Hand-2 Balneo vs Hand-2 Herbal-B):")
    for lbl, drop in drop_sets:
        sb = summarize(lambda r, d=drop: r[0] == "H2" and r[1] == "B" and r[4] not in d)
        sh = summarize(lambda r, d=drop: r[0] == "H2" and r[1] == "H_B" and r[4] not in d)
        or_k, p_k = fisher_exact([[sb["ain"], sb["aiin"]], [sh["ain"], sh["aiin"]]])
        leave_out[lbl] = {
            "dropped": sorted(drop),
            "balneo": sb, "herbal_b": sh,
            "ain_or": round(float(or_k), 3), "p": float(f"{p_k:.4g}"),
        }
        print(f"    {lbl:18s}: B={sb['aiin_pct']:5.2f}% (n={sb['n']:3d}) vs H_B={sh['aiin_pct']:5.2f}% (n={sh['n']:3d}) | ain OR={or_k:.3f}, p={p_k:.3e}")

    # 3. Exact Shared-Stem Paired Test Within Hand-2 (B vs H_B)
    stem_h2_b = defaultdict(Counter)
    stem_h2_hb = defaultdict(Counter)
    for h, s, _, _, st, sub, _ in recs:
        if h == "H2" and s == "B":
            stem_h2_b[st][sub] += 1
        elif h == "H2" and s == "H_B":
            stem_h2_hb[st][sub] += 1

    shared_rows = []
    for st in sorted(set(stem_h2_b) & set(stem_h2_hb)):
        nb = sum(stem_h2_b[st].values())
        nh = sum(stem_h2_hb[st].values())
        if nb >= 3 and nh >= 3:
            rb = 100.0 * stem_h2_b[st]["aiin"] / nb
            rh = 100.0 * stem_h2_hb[st]["aiin"] / nh
            or_s, p_s = fisher_exact([
                [stem_h2_b[st]["ain"], stem_h2_b[st]["aiin"]],
                [stem_h2_hb[st]["ain"], stem_h2_hb[st]["aiin"]],
            ])
            shared_rows.append({
                "stem": st if st else "<bare>",
                "b_aiin_pct": round(rb, 2), "b_n": nb,
                "hb_aiin_pct": round(rh, 2), "hb_n": nh,
                "delta_aiin_pp": round(rb - rh, 2),
                "ain_or": round(float(or_s), 3), "p": float(f"{p_s:.4g}"),
            })

    shared_rows.sort(key=lambda d: -(d["b_n"] + d["hb_n"]))
    diffs = [r["delta_aiin_pp"] for r in shared_rows]
    n_shift_ain = sum(1 for d in diffs if d < 0)
    w_stat, p_wilc = wilcoxon(diffs) if len(diffs) >= 6 else (0.0, 1.0)
    print(f"\n  Shared-Stem Paired Test Within Hand-2 (N={len(shared_rows)} stems, >=3 in both B & H_B):")
    print(f"    Stems shifting toward -ain in Balneo: {n_shift_ain}/{len(shared_rows)} | mean delta={np.mean(diffs):+.2f} pp | Wilcoxon p={p_wilc:.3e}")
    for r in shared_rows[:12]:
        print(f"      stem={r['stem']:6s}: B={r['b_aiin_pct']:5.1f}% (n={r['b_n']:3d}) vs H_B={r['hb_aiin_pct']:5.1f}% (n={r['hb_n']:3d}) | delta={r['delta_aiin_pp']:+6.1f} pp (OR={r['ain_or']:.2f})")

    # 4. Cross-Scribe Control: Hand-3 Stars vs Hand-3 Herbal-B
    h3_s = summarize(lambda r: r[0] == "H3" and r[1] == "S")
    h3_hb = summarize(lambda r: r[0] == "H3" and r[1] == "H_B")
    or_h3, p_h3 = fisher_exact([[h3_s["ain"], h3_s["aiin"]], [h3_hb["ain"], h3_hb["aiin"]]])
    print(f"\n  [Hand-3 Control]     Stars={h3_s['aiin_pct']:5.2f}% aiin (n={h3_s['n']}) vs Herbal-B={h3_hb['aiin_pct']:5.2f}% (n={h3_hb['n']}) | ain OR={or_h3:.3f}, p={p_h3:.3e}")

    out = {
        "experiment": "Exp663: Single-Scribe Hand-2 Control on Balneo's Unique -ain Surge",
        "hand2_3section": {
            "all_tokens": {"B": h2_b_all, "H_B": h2_hb_all, "C": h2_c_all},
            "prose_only": {"B": h2_b_pr, "H_B": h2_hb_pr, "C": h2_c_pr},
            "B_vs_HB_all": {"ain_or": round(float(or_all), 3), "p": float(f"{p_all:.4g}")},
            "B_vs_HB_prose": {"ain_or": round(float(or_pr), 3), "p": float(f"{p_pr:.4g}")},
            "B_vs_Cosmo_all": {"ain_or": round(float(or_bc), 3), "p": float(f"{p_bc:.4g}")},
            "Cosmo_vs_HB_all": {"ain_or": round(float(or_hbc), 3), "p": float(f"{p_hbc:.4g}")},
            "odd_replication": {"B": h2_b_odd, "H_B": h2_hb_odd, "ain_or": round(float(or_odd), 3), "p": float(f"{p_odd:.4g}")},
            "even_replication": {"B": h2_b_ev, "H_B": h2_hb_ev, "ain_or": round(float(or_ev), 3), "p": float(f"{p_ev:.4g}")},
        },
        "top_balneo_stems": top_b_list,
        "leave_top_k_out": leave_out,
        "shared_stem_paired_h2": {
            "n_stems": len(shared_rows),
            "n_shift_toward_ain": n_shift_ain,
            "mean_delta_aiin_pp": round(float(np.mean(diffs)), 2) if diffs else 0.0,
            "wilcoxon_p": float(f"{p_wilc:.4g}"),
            "stems": shared_rows,
        },
        "hand3_control": {
            "S": h3_s, "H_B": h3_hb,
            "ain_or": round(float(or_h3), 3), "p": float(f"{p_h3:.4g}"),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp663_hand2_single_scribe_balneo_ain_surge_control.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp663()
