#!/usr/bin/env python3
"""
Exp355: Reverse-Mapping Q20's Top Within-Paragraph Repeating Surface Words Across MS 408!

Exp352 showed that Q20 raw surface words repeat significantly inside the same paragraph
(50/50 lift = 1.283x, p = 7.45e-5). Which EXACT words drive this within-paragraph repetition,
what is their 5-slot structure, and WHERE in the rest of MS 408 (Balneo, Herbal-A, Herbal-B,
Pharma, Physical Labels) do they land?

  1. Part A — Per-Word Within-Paragraph Excess Repeat Ranking on Q20 (`df <= 50%`, appearing
     in `>= 8` Q20 paragraphs):
     For each word `w`, computes its same-paragraph co-occurrence rate (when `w` appears in
     Half-1, probability `w` appears in Half-2 of the SAME paragraph vs. OTHER paragraphs on
     the same folio). Extracts the Top-30 Q20 Paragraph-Repeating Surface Words!
  2. Part B — 5-Slot Profile of Top-30 Repeating Words vs. Frequency-Matched Non-Repeating
     Q20 Control Words (exact Fisher tests on `P`, `G`, `V`, `RF`, `S`).
  3. Part C — Cross-Manuscript Reverse Map (Balneo, Herbal-A, Herbal-B, Pharma Prose,
     Zodiac, and Physical Labels `Lp`/`Lb`/`Lz`):
     Tests whether Q20's Top-30 Repeating Words preferentially map to Balneo, Herbal-B,
     Herbal-A, or Pharma Labels compared to non-repeating Q20 control words!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp355_q20_top_repeating_surface_words_cross_section_reverse_map.json"


def run_exp355() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Segment Q20 star paragraphs (>= 15 tokens) & collect full-MS section/label counts
    q20_by_folio: dict[str, list[list[str]]] = defaultdict(list)
    sec_word_counts: dict[str, Counter] = defaultdict(Counter)
    sec_totals: Counter = Counter()

    cur_f = None
    cur_w: list[str] = []

    def _flush():
        nonlocal cur_w
        if cur_f and len(cur_w) >= 15:
            q20_by_folio[cur_f].append(list(cur_w))
        cur_w = []

    for ln in lines_obj:
        loc = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        m = fmeta.get(ln.folio, {})
        sec = m.get("I", "?")
        lang = m.get("L", "?")

        # Bucket all tokens across MS 408
        if "L" in loc:
            lb_key = f"Label_{sec}"
            for w in ws:
                sec_word_counts[lb_key][w] += 1
                sec_totals[lb_key] += 1
        elif "P" in loc:
            if sec == "H":
                sk = "Herbal-A" if lang == "A" else ("Herbal-B" if lang == "B" else "Herbal-Other")
            elif sec == "B":
                sk = "Balneo"
            elif sec == "P":
                sk = "Pharma-Prose"
            elif sec == "S" and str(ln.quire) == "T":
                sk = "Q20-Recipes"
            else:
                sk = f"Prose_{sec}"
            for w in ws:
                sec_word_counts[sk][w] += 1
                sec_totals[sk] += 1

        # Q20 paragraph segmentation
        if sec == "S" and str(ln.quire) == "T" and "P" in loc:
            if ln.folio != cur_f:
                _flush()
                cur_f = ln.folio
            elif ln.is_para_start_line:
                _flush()
            cur_w.extend(ws)
    _flush()

    all_paras = [p for plist in q20_by_folio.values() for p in plist]
    n_p = len(all_paras)
    df = Counter(w for p in all_paras for w in set(p))
    q20_freq = Counter(w for p in all_paras for w in p)

    # Compute per-word within-paragraph 50/50 excess repeat for words in >= 8 paras and df <= 50%
    cand_words = [w for w, c in df.items() if 8 <= c <= 0.50 * n_p and len(w) >= 2]
    word_stats = []
    for w in cand_words:
        same_hits, other_rates = [], []
        for f, plist in q20_by_folio.items():
            if len(plist) < 2:
                continue
            halves = [(set(p[:len(p) // 2]), set(p[len(p) // 2:])) for p in plist]
            for i, (h1, h2) in enumerate(halves):
                if w in h1:
                    same_hits.append(1.0 if w in h2 else 0.0)
                    other_rates.append(float(np.mean([
                        1.0 if w in halves[j][1] else 0.0
                        for j in range(len(plist)) if j != i
                    ])))
        if len(same_hits) < 5:
            continue
        sm = float(np.mean(same_hits))
        om = float(np.mean(other_rates))
        P, G, V, RF, S = _extract_5slots(w, sub_map)
        word_stats.append({
            "word": w,
            "q20_count": q20_freq[w],
            "q20_df_paras": df[w],
            "n_h1_occurrences": len(same_hits),
            "same_para_h2_pct": round(100.0 * sm, 2),
            "other_para_h2_pct": round(100.0 * om, 2),
            "excess_pp": round(100.0 * (sm - om), 2),
            "slots": f"{P}|{G}|{V}|{RF}|{S}",
            "P": P, "G": G, "V": V, "RF": RF, "S": S,
            "Balneo_cnt": sec_word_counts["Balneo"][w],
            "HerbalB_cnt": sec_word_counts["Herbal-B"][w],
            "HerbalA_cnt": sec_word_counts["Herbal-A"][w],
            "Pharma_cnt": sec_word_counts["Pharma-Prose"][w] + sec_word_counts["Label_P"][w],
            "Label_P_cnt": sec_word_counts["Label_P"][w],
            "Label_B_cnt": sec_word_counts["Label_B"][w],
            "Label_Z_cnt": sec_word_counts["Label_Z"][w],
        })

    word_stats.sort(key=lambda x: x["excess_pp"], reverse=True)
    top30 = word_stats[:30]
    bot30 = word_stats[-30:]

    # Part B: 5-slot enrichment in Top-30 Repeating vs Bottom-30 Non-Repeating Q20 words
    slot_compare = []
    for slot_key in ("P", "G", "V", "RF", "S"):
        vals = set(r[slot_key] for r in top30) | set(r[slot_key] for r in bot30)
        for val in sorted(vals):
            c_top = sum(1 for r in top30 if r[slot_key] == val)
            c_bot = sum(1 for r in bot30 if r[slot_key] == val)
            if c_top + c_bot < 4:
                continue
            or_v, p_v = fisher_exact([[c_top, 30 - c_top], [c_bot, 30 - c_bot]])
            slot_compare.append({
                "slot_value": val,
                "top30_count": c_top,
                "bot30_count": c_bot,
                "odds_ratio": round(float(or_v), 3) if np.isfinite(or_v) else 999.0,
                "fisher_p": float(p_v),
            })
    slot_compare.sort(key=lambda x: x["fisher_p"])

    # Part C: Cross-section reverse-map (normalized per-10k token rate in each section)
    sec_reverse = {}
    for target_sec in ("Balneo", "Herbal-B", "Herbal-A", "Pharma-Prose", "Label_P", "Label_B", "Label_Z"):
        tot_t = max(sec_totals[target_sec], 1)
        top_rates = [10000.0 * sec_word_counts[target_sec][r["word"]] / tot_t for r in top30]
        bot_rates = [10000.0 * sec_word_counts[target_sec][r["word"]] / tot_t for r in bot30]
        # Also test presence rate (>=1 hit in target section)
        top_pres = sum(1 for r in top30 if sec_word_counts[target_sec][r["word"]] > 0)
        bot_pres = sum(1 for r in bot30 if sec_word_counts[target_sec][r["word"]] > 0)
        _, p_mw = mannwhitneyu(top_rates, bot_rates, alternative="two-sided")
        or_p, p_f = fisher_exact([[top_pres, 30 - top_pres], [bot_pres, 30 - bot_pres]])
        sec_reverse[target_sec] = {
            "top30_mean_per10k": round(float(np.mean(top_rates)), 2),
            "bot30_mean_per10k": round(float(np.mean(bot_rates)), 2),
            "top30_present_n": top_pres,
            "bot30_present_n": bot_pres,
            "mw_p": float(p_mw),
            "presence_OR": round(float(or_p), 3) if np.isfinite(or_p) else 999.0,
            "presence_fisher_p": float(p_f),
        }

    result = {
        "experiment": "Exp355",
        "n_candidate_q20_words": len(word_stats),
        "top30_mean_excess_pp": round(float(np.mean([r["excess_pp"] for r in top30])), 2),
        "bot30_mean_excess_pp": round(float(np.mean([r["excess_pp"] for r in bot30])), 2),
        "partA_top_20_repeating_q20_words": top30[:20],
        "partB_5slot_enrichment_top30_vs_bot30": slot_compare[:10],
        "partC_cross_section_reverse_map": sec_reverse,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp355 saved to {OUT_JSON} (n_cand={len(word_stats)})")
    print(f"  Top-30 mean excess={result['top30_mean_excess_pp']:+.2f} pp vs Bot-30={result['bot30_mean_excess_pp']:+.2f} pp")
    print("  Top 8 Q20 Repeating Words:")
    for r in top30[:8]:
        print(f"    {r['word']:12s} ({r['slots']:28s}): +{r['excess_pp']:5.1f} pp (same={r['same_para_h2_pct']:4.1f}% vs {r['other_para_h2_pct']:4.1f}%, B={r['Balneo_cnt']}, HB={r['HerbalB_cnt']}, HA={r['HerbalA_cnt']})")
    print("  Top 4 Slot Enrichments (Top30 vs Bot30):")
    for s in slot_compare[:4]:
        print(f"    {s['slot_value']:10s}: Top30={s['top30_count']}/30 vs Bot30={s['bot30_count']}/30 (OR={s['odds_ratio']}, p={s['fisher_p']:.4f})")
    print("  Cross-Section Reverse Map (Top30 vs Bot30):")
    for sec, d in sec_reverse.items():
        print(f"    {sec:14s}: Top30={d['top30_mean_per10k']:5.1f}/10k ({d['top30_present_n']}/30) vs Bot30={d['bot30_mean_per10k']:5.1f}/10k ({d['bot30_present_n']}/30) | MW p={d['mw_p']:.4f}")
    return result


if __name__ == "__main__":
    run_exp355()
