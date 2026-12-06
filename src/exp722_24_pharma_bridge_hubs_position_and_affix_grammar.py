#!/usr/bin/env python3
"""
Exp722 (Solid 1): Line-Position & Affix Grammar of the 24 Pharma @Lf Bridge Hubs
================================================================================
Exp720 showed the 24 Pharma @Lf pure-content bridge stems span 5.33 vs 1.33 Herbal-A
folios (MW p=7.3e-10), acting as broad shared hubs rather than 1:1 plant names.
Here we test whether these 24 hubs occupy a distinct syntactic/morphological slot
(line position, W_last rate, P:qo avoidance, S:edy avoidance, liquid/bare enrichment)
relative to frequency-matched non-@Lf content stems in Herbal-A and Q20 (Stars).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


def run_exp722() -> dict:
    print("=== Exp722: Line-Position & Affix Grammar of the 24 Pharma @Lf Bridge Hubs ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in meta_lines if r.locus_class == "P"}
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    prose_cnt = Counter()
    ha_fols = defaultdict(set)
    q20_fols = defaultdict(set)
    # Track per-stem occurrences: (sec, rel_pos, is_w0, is_wl, pref, suf)
    occ_by_stem = defaultdict(list)

    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if not ws:
            continue
        sec = fol_sec.get(fol, "Other")
        L = len(ws)
        for idx, w in enumerate(ws):
            pr, st, sf = split_morph(w)
            st = ms_split(w)[0]
            prose_cnt[st] += 1
            if sec == "Herbal_A":
                ha_fols[st].add(fol)
            elif sec == "Stars":
                q20_fols[st].add(fol)
            rpos = idx / max(L - 1, 1)
            occ_by_stem[st].append((sec, rpos, idx == 0, idx == L - 1, pr, sf))

    top30 = {w for w, _ in prose_cnt.most_common(30)}
    lf_stems = set()
    for rec in meta_lines:
        if rec.section == "P" and rec.locus_type.endswith("Lf"):
            for tok in rec.tokens:
                st = ms_split(tok.word)[0]
                if st not in top30 and len(st) >= 2:
                    lf_stems.add(st)

    univ = {w for w, c in prose_cnt.items() if w not in top30 and 2 <= c <= 50}
    bridge24 = sorted(w for w in (lf_stems & univ) if ha_fols[w] and q20_fols[w])
    # Frequency-matched (>=5) non-Lf content stems
    ctrl_stems = sorted(w for w in (univ - lf_stems) if prose_cnt[w] >= 5)

    def summarize_group(stems: list[str], sec_filter: str | None) -> dict:
        recs = [r for st in stems for r in occ_by_stem[st] if sec_filter is None or r[0] == sec_filter]
        n = len(recs)
        if n == 0:
            return {"n_occ": 0}
        pos = [r[1] for r in recs]
        n_w0 = sum(1 for r in recs if r[2])
        n_wl = sum(1 for r in recs if r[3])
        n_qo = sum(1 for r in recs if r[4].startswith("qo"))
        n_edy = sum(1 for r in recs if r[5] in ("edy", "ey", "dy"))
        n_bare = sum(1 for r in recs if r[4] == "" and r[5] == "")
        n_liq = sum(1 for r in recs if r[5] in ("al", "ol", "ar", "or", "l", "r"))
        return {
            "n_occ": n,
            "mean_pos": round(float(np.mean(pos)), 4),
            "w0_pct": round(100.0 * n_w0 / n, 2),
            "wlast_pct": round(100.0 * n_wl / n, 2),
            "qo_pct": round(100.0 * n_qo / n, 2),
            "edy_ey_pct": round(100.0 * n_edy / n, 2),
            "bare_pct": round(100.0 * n_bare / n, 2),
            "liq_pct": round(100.0 * n_liq / n, 2),
            "_raw": {"pos": pos, "w0": n_w0, "wl": n_wl, "qo": n_qo, "edy": n_edy, "bare": n_bare, "liq": n_liq, "n": n},
        }

    sections = {}
    for label, sf in [("All_Prose", None), ("Herbal_A", "Herbal_A"), ("Stars_Q20", "Stars")]:
        g_b = summarize_group(bridge24, sf)
        g_c = summarize_group(ctrl_stems, sf)
        _, p_pos = mannwhitneyu(g_b["_raw"]["pos"], g_c["_raw"]["pos"], alternative="two-sided")
        or_wl, p_wl = fisher_exact([[g_b["_raw"]["wl"], g_b["_raw"]["n"] - g_b["_raw"]["wl"]], [g_c["_raw"]["wl"], g_c["_raw"]["n"] - g_c["_raw"]["wl"]]])
        or_qo, p_qo = fisher_exact([[g_b["_raw"]["qo"], g_b["_raw"]["n"] - g_b["_raw"]["qo"]], [g_c["_raw"]["qo"], g_c["_raw"]["n"] - g_c["_raw"]["qo"]]])
        or_edy, p_edy = fisher_exact([[g_b["_raw"]["edy"], g_b["_raw"]["n"] - g_b["_raw"]["edy"]], [g_c["_raw"]["edy"], g_c["_raw"]["n"] - g_c["_raw"]["edy"]]])
        or_bare, p_bare = fisher_exact([[g_b["_raw"]["bare"], g_b["_raw"]["n"] - g_b["_raw"]["bare"]], [g_c["_raw"]["bare"], g_c["_raw"]["n"] - g_c["_raw"]["bare"]]])
        g_b.pop("_raw")
        g_c.pop("_raw")
        sections[label] = {
            "bridge24": g_b,
            "ctrl_non_lf": g_c,
            "pos_mw_p": float(p_pos),
            "wlast_or": round(float(or_wl), 3),
            "wlast_p": float(p_wl),
            "qo_or": round(float(or_qo), 3),
            "qo_p": float(p_qo),
            "edy_ey_or": round(float(or_edy), 3),
            "edy_ey_p": float(p_edy),
            "bare_or": round(float(or_bare), 3),
            "bare_p": float(p_bare),
        }
        print(
            f"  {label:10s}: pos {g_b['mean_pos']:.3f} vs {g_c['mean_pos']:.3f} (p={p_pos:.2e}) | "
            f"W_last {g_b['wlast_pct']:.1f}% vs {g_c['wlast_pct']:.1f}% (OR={or_wl:.2f}, p={p_wl:.2e}) | "
            f"qo {g_b['qo_pct']:.1f}% vs {g_c['qo_pct']:.1f}% (OR={or_qo:.2f}, p={p_qo:.2e}) | "
            f"edy/ey {g_b['edy_ey_pct']:.1f}% vs {g_c['edy_ey_pct']:.1f}% (OR={or_edy:.2f}, p={p_edy:.2e})"
        )

    # Cross-section positional consistency of the 24 stems between Herbal-A and Q20
    ha_pos, q20_pos = [], []
    for st in bridge24:
        hp = [r[1] for r in occ_by_stem[st] if r[0] == "Herbal_A"]
        qp = [r[1] for r in occ_by_stem[st] if r[0] == "Stars"]
        if hp and qp:
            ha_pos.append(float(np.mean(hp)))
            q20_pos.append(float(np.mean(qp)))
    cs_r, cs_p = spearmanr(ha_pos, q20_pos)
    print(f"  24-stem Herbal-A vs Q20 mean line-pos Spearman r={cs_r:+.4f}, p={cs_p:.4f}")

    out = {
        "experiment": "Exp722_24_Pharma_Bridge_Hubs_Position_and_Affix_Grammar",
        "n_bridge_stems": len(bridge24),
        "n_ctrl_stems_ge5": len(ctrl_stems),
        "sections": sections,
        "cross_section_pos_consistency": {
            "n_stems": len(ha_pos),
            "spearman_r": round(float(cs_r), 4),
            "p": float(cs_p),
        },
        "summary": {
            "all_pos_mw_p": sections["All_Prose"]["pos_mw_p"],
            "all_wlast_or": sections["All_Prose"]["wlast_or"],
            "all_wlast_p": sections["All_Prose"]["wlast_p"],
            "all_qo_or": sections["All_Prose"]["qo_or"],
            "all_qo_p": sections["All_Prose"]["qo_p"],
            "all_edy_ey_or": sections["All_Prose"]["edy_ey_or"],
            "all_edy_ey_p": sections["All_Prose"]["edy_ey_p"],
            "cross_sec_pos_r": round(float(cs_r), 4),
            "cross_sec_pos_p": float(cs_p),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp722_24_pharma_bridge_hubs_position_and_affix_grammar.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp722()
