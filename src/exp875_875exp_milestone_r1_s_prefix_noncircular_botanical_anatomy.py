#!/usr/bin/env python3
"""
Exp875 (Solid 1 — 875-Experiment Milestone, Track A): Complete Codex-Wide
Anatomy of R1:s — The Sole Non-Circular Botanical/Pharma Label-Specialized Slot
=============================================================================
Exp872 proved that 14/15 Label-Specialized volvelle slots are shared across
both Circular and Non-Circular diagrams, leaving R1:s as the SOLE sharp
Non-Circular marker (Non-Circular 8.03%, led by Pharma Plants @Lf 10.7%,
vs Circular 0.70%, OR = 0.08, q < 1e-4).

Here we dissect R1:s (exact Ring-1 slot 's', distinct from 'sh'/'she') across
the ENTIRE manuscript:
  1. Section-by-section prose rate & chi-square across all 7 codex sections
     (Herbal_A, Herbal_B, Pharma, Balneo, Stars, Cosmo, Astro/Zodiac).
  2. Line-position & grammatical profile: mean_pos, W_0 rate, W_last rate,
     and R3 suffix distribution of R1:s vs non-s tokens.
  3. Same-stem D1(V:a%) contrast: do stems paired with R1:s shift toward the
     Dry Pole vs the exact same stems with other R1 prefixes?
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def map_section(sec: str, lang: str) -> str:
    if sec == "H":
        return "Herbal_A" if lang == "A" else "Herbal_B"
    return {"P": "Pharma", "B": "Balneo", "S": "Stars", "C": "Cosmo", "A": "Astro", "Z": "Zodiac"}.get(sec, "Other")


def run_exp875() -> dict:
    print("=== Exp875 (Solid 1 — 875-Exp Milestone, Track A): Complete Codex-Wide Anatomy of R1:s ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    sec_s = Counter()
    sec_tot = Counter()
    s_pos, ns_pos = [], []
    s_w0, s_wl, s_n = 0, 0, 0
    ns_w0, ns_wl, ns_n = 0, 0, 0
    s_r3 = Counter()
    ns_r3 = Counter()
    s_stems = Counter()
    stem_d1_s = defaultdict(lambda: [0, 0])   # [va, ve]
    stem_d1_ns = defaultdict(lambda: [0, 0])

    for r in lines:
        if not r.tokens:
            continue
        sec = map_section(r.section, r.language)
        n = len(r.tokens)
        for j, t in enumerate(r.tokens):
            p, st, sf = strip_with_rings(t.word, r1_s, r3_s)
            is_s = (p == "s")
            d1 = classify_d1(t.word)
            if r.locus_class == "P":
                sec_tot[sec] += 1
                if is_s:
                    sec_s[sec] += 1
                if n >= 2:
                    pos = j / (n - 1)
                    if is_s:
                        s_pos.append(pos)
                        s_n += 1
                        if j == 0:
                            s_w0 += 1
                        if j == n - 1:
                            s_wl += 1
                    else:
                        ns_pos.append(pos)
                        ns_n += 1
                        if j == 0:
                            ns_w0 += 1
                        if j == n - 1:
                            ns_wl += 1
            if is_s:
                s_r3[sf if sf else "<EMPTY>"] += 1
                s_stems[st] += 1
                if d1 == "VA":
                    stem_d1_s[st][0] += 1
                elif d1 == "VE":
                    stem_d1_s[st][1] += 1
            else:
                ns_r3[sf if sf else "<EMPTY>"] += 1
                if d1 == "VA":
                    stem_d1_ns[st][0] += 1
                elif d1 == "VE":
                    stem_d1_ns[st][1] += 1

    # 1. Section prose distribution
    sec_order = ["Herbal_A", "Pharma", "Herbal_B", "Balneo", "Stars", "Cosmo", "Astro", "Zodiac"]
    sec_table = []
    sec_rows = []
    for sc in sec_order:
        tot = sec_tot[sc]
        if tot == 0:
            continue
        cnt = sec_s[sc]
        sec_table.append([cnt, tot - cnt])
        sec_rows.append({"section": sc, "s_n": cnt, "tot_n": tot, "s_pct": round(100.0 * cnt / tot, 2)})
    chi2_sec, p_sec, dof_sec, _ = chi2_contingency(sec_table)
    v_sec = float(np.sqrt(chi2_sec / max(sum(sum(x) for x in sec_table), 1)))
    print(f"  Prose R1:s by Section: chi2={chi2_sec:.2f}, V={v_sec:.4f}, p={p_sec:.2e}")
    for row in sec_rows:
        print(f"    {row['section']:10s}: {row['s_n']:4d}/{row['tot_n']:5d} ({row['s_pct']:5.2f}%)")

    # Botanical/Pharma (Herbal_A + Pharma + Herbal_B) vs Balneo+Stars
    bot_s = sec_s["Herbal_A"] + sec_s["Pharma"] + sec_s["Herbal_B"]
    bot_t = sec_tot["Herbal_A"] + sec_tot["Pharma"] + sec_tot["Herbal_B"]
    bs_s = sec_s["Balneo"] + sec_s["Stars"]
    bs_t = sec_tot["Balneo"] + sec_tot["Stars"]
    or_bot, p_bot = fisher_exact([[bot_s, bot_t - bot_s], [bs_s, bs_t - bs_s]])
    print(f"  Botanical/Pharma ({100*bot_s/bot_t:.2f}%) vs Balneo+Stars ({100*bs_s/bs_t:.2f}%): OR={or_bot:.3f}, p={p_bot:.2e}")

    # 2. Line position & W_0 / W_last
    mw_stat, p_pos = mannwhitneyu(s_pos, ns_pos, alternative="two-sided")
    or_w0, p_w0 = fisher_exact([[s_w0, s_n - s_w0], [ns_w0, ns_n - ns_w0]])
    or_wl, p_wl = fisher_exact([[s_wl, s_n - s_wl], [ns_wl, ns_n - ns_wl]])
    print(
        f"  Line Pos: R1:s mean={np.mean(s_pos):.3f} vs non-s={np.mean(ns_pos):.3f} (MW p={p_pos:.2e}) | "
        f"W_0 OR={or_w0:.2f} (p={p_w0:.2e}) | W_last OR={or_wl:.2f} (p={p_wl:.2e})"
    )

    # 3. Same-stem D1(V:a%) contrast
    shared_stems = [st for st in stem_d1_s if sum(stem_d1_s[st]) >= 2 and sum(stem_d1_ns[st]) >= 2]
    va_s = sum(stem_d1_s[st][0] for st in shared_stems)
    ve_s = sum(stem_d1_s[st][1] for st in shared_stems)
    va_ns = sum(stem_d1_ns[st][0] for st in shared_stems)
    ve_ns = sum(stem_d1_ns[st][1] for st in shared_stems)
    or_d1, p_d1 = fisher_exact([[va_s, ve_s], [va_ns, ve_ns]])
    d1_s_pct = round(100.0 * va_s / max(va_s + ve_s, 1), 1)
    d1_ns_pct = round(100.0 * va_ns / max(va_ns + ve_ns, 1), 1)
    print(f"  Same-Stem D1(V:a%) ({len(shared_stems)} stems): R1:s {d1_s_pct}% vs Other R1 {d1_ns_pct}% (OR={or_d1:.2f}, p={p_d1:.2e})")

    out = {
        "experiment": "Exp875_875Exp_Milestone_R1_s_Prefix_NonCircular_Botanical_Anatomy",
        "prose_by_section": sec_rows,
        "section_chi2": round(float(chi2_sec), 2),
        "section_cramer_v": round(v_sec, 4),
        "section_p": float(p_sec),
        "botanical_vs_balneo_stars": {
            "bot_pct": round(100.0 * bot_s / max(bot_t, 1), 2),
            "bs_pct": round(100.0 * bs_s / max(bs_t, 1), 2),
            "or": round(float(or_bot), 3),
            "p": float(p_bot),
        },
        "line_position": {
            "s_mean_pos": round(float(np.mean(s_pos)), 4),
            "non_s_mean_pos": round(float(np.mean(ns_pos)), 4),
            "mw_p": float(p_pos),
            "w0_pct": round(100.0 * s_w0 / max(s_n, 1), 2),
            "non_s_w0_pct": round(100.0 * ns_w0 / max(ns_n, 1), 2),
            "w0_or": round(float(or_w0), 3),
            "w0_p": float(p_w0),
            "wlast_pct": round(100.0 * s_wl / max(s_n, 1), 2),
            "non_s_wlast_pct": round(100.0 * ns_wl / max(ns_n, 1), 2),
            "wlast_or": round(float(or_wl), 3),
            "wlast_p": float(p_wl),
        },
        "same_stem_d1": {
            "n_shared_stems": len(shared_stems),
            "s_d1_pct": d1_s_pct,
            "other_r1_d1_pct": d1_ns_pct,
            "or": round(float(or_d1), 3),
            "p": float(p_d1),
        },
        "top_10_r1_s_stems": [{"stem": k, "n": v} for k, v in s_stems.most_common(10)],
        "top_6_r1_s_suffixes": [{"suffix": k, "n": v} for k, v in s_r3.most_common(6)],
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp875_875exp_milestone_r1_s_prefix_noncircular_botanical_anatomy.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp875()
