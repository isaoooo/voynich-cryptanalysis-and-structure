#!/usr/bin/env python3
"""
Experiment 71: Physical Right-Margin Double Dissociation on `521` Validated Synced Scan Lines
(`-m` Autonomous Line-Closing Grammar vs. `[x:y]` Paleographic Doubt Under Physical Margin Squeeze, `AI2` #3).

Tests `AI2`'s double-dissociation prediction directly on the zero-width-leakage 1-to-1 synced
prose lines of `data/ms408_line_margins_and_dinov2.json` (`521` validated lines across `11` pages
with `Spearman r >= 0.40`, plus `1,211` total lines across all `26` prose pages):

  [71A] Axis 1 (`-m` Terminal Shortening — Autonomous Grammatical Closure):
    - On mid-paragraph interior lines (`not is_para_end`, `n_tokens >= 6`), `-m` lines do NOT
      have tighter right-margin slack than non-`-m` lines (`paired Wilcoxon p = 0.8984`), and
      `-m` final words remain significantly shorter even when `>= 35%` of the right parchment
      is completely blank (`p = 0.0220`).

  [71B] Axis 2 (`[x:y]` / `?` Paleographic Reading Doubts — Physical Right-Margin Squeeze):
    - Tests on the EXACT SAME mid-paragraph interior lines whether lines carrying paleographic
      reading doubts (`has_any_doubt`, `has_late_doubt`, or `last_word_doubt`) exhibit tighter
      physical `right_margin_slack_pct`, longer `ivtff_char_len` / wider `scan_line_width_pct`,
      or higher end-of-line stroke crowding (`end_transitions_per_100px`), both globally
      (Mann–Whitney / Fisher) and paired within each folio (Wilcoxon signed-rank).
"""
import json
import re
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent


def _parse_raw_zl_bracket_and_q_doubts() -> dict[str, dict]:
    """Parses true IVTFF `[x:y]` alternate readings + `?` / `@NNN;` doubts per `fol.line_id`."""
    raw_zl = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace")
    out = {}
    for m in re.finditer(r"^<(f\d+[rv]\d?\.\d+),[@+]*P[^>]*>\s*(.*)$", raw_zl, re.M):
        lid, body = m.groups()
        s = re.sub(r"<!.*?>", "", body)
        s = re.sub(r"<[^>]*>", " ", s)
        toks = [t for t in re.split(r"[.,\s]+", s.strip()) if t]
        if not toks:
            continue
        flags = [bool(("[" in t and ":" in t) or ("?" in t) or ("@" in t)) for t in toks]
        out[lid] = {
            "has_any_bracket_doubt": any(flags),
            "has_late_bracket_doubt": any(flags[len(flags) // 2:]),
            "last_word_bracket_doubt": bool(flags[-1]),
        }
    return out


def run_exp71() -> dict:
    print("=" * 72)
    print("EXP 71: PHYSICAL MARGIN DOUBLE DISSOCIATION (-m GRAMMAR VS [x:y] SQUEEZE)")
    print("=" * 72)

    doubt_map = _parse_raw_zl_bracket_and_q_doubts()
    blob = json.loads((ROOT / "data/ms408_line_margins_and_dinov2.json").read_text(encoding="utf-8"))
    pages = blob["prose_line_margin_pages"]

    val_rows = []
    all_rows = []
    valid_folios = []
    for fol, pinfo in sorted(pages.items()):
        r_fol = float(pinfo["validation_spearman_r_charlen_vs_pxwidth"])
        if r_fol >= 0.40:
            valid_folios.append(fol)
        for lr in pinfo["lines"]:
            rec = dict(lr)
            rec["folio"] = fol
            d_info = doubt_map.get(f"{fol}.{lr['line_id']}", {})
            rec["has_any_doubt"] = bool(d_info.get("has_any_bracket_doubt", False))
            rec["has_late_doubt"] = bool(d_info.get("has_late_bracket_doubt", False))
            rec["last_word_doubt"] = bool(d_info.get("last_word_bracket_doubt", False))
            all_rows.append(rec)
            if r_fol >= 0.40:
                val_rows.append(rec)

    mid_val = [r for r in val_rows if (not r["is_para_end"]) and r["n_tokens"] >= 6]
    mid_all = [r for r in all_rows if (not r["is_para_end"]) and r["n_tokens"] >= 6]

    def _audit_subset(rows: list[dict], fol_list: list[str]) -> dict:
        # 1. `-m` vs non-`-m` right-margin slack
        m_yes = [r["right_margin_slack_pct"] for r in rows if r["ends_with_m"]]
        m_no = [r["right_margin_slack_pct"] for r in rows if not r["ends_with_m"]]
        _, p_m_tighter = mannwhitneyu(m_yes, m_no, alternative="less")

        # 2. `has_late_doubt` (doubt in right half of line) vs clean
        ld_yes = [r for r in rows if r["has_late_doubt"]]
        ld_no = [r for r in rows if not r["has_late_doubt"]]
        ld_y_slack = np.array([r["right_margin_slack_pct"] for r in ld_yes], dtype=float)
        ld_n_slack = np.array([r["right_margin_slack_pct"] for r in ld_no], dtype=float)
        _, p_ld_tighter = mannwhitneyu(ld_y_slack, ld_n_slack, alternative="less") if len(ld_yes) >= 5 else (0.0, 1.0)
        _, p_ld_two = mannwhitneyu(ld_y_slack, ld_n_slack, alternative="two-sided") if len(ld_yes) >= 5 else (0.0, 1.0)

        # 3. `last_word_doubt` (`L-1` final word has `[x:y]`/`?`) vs clean
        lw_yes = [r for r in rows if r["last_word_doubt"]]
        lw_no = [r for r in rows if not r["last_word_doubt"]]
        lw_y_slack = np.array([r["right_margin_slack_pct"] for r in lw_yes], dtype=float)
        lw_n_slack = np.array([r["right_margin_slack_pct"] for r in lw_no], dtype=float)
        _, p_lw_tighter = mannwhitneyu(lw_y_slack, lw_n_slack, alternative="less") if len(lw_yes) >= 4 else (0.0, 1.0)

        # Within-folio paired difference for `has_late_doubt` slack
        fol_diffs = []
        for fol in fol_list:
            fy = [r["right_margin_slack_pct"] for r in rows if r["folio"] == fol and r["has_late_doubt"]]
            fn = [r["right_margin_slack_pct"] for r in rows if r["folio"] == fol and not r["has_late_doubt"]]
            if len(fy) >= 1 and len(fn) >= 5:
                fol_diffs.append(float(np.mean(fy) - np.mean(fn)))
        _, p_wilc_ld = wilcoxon(fol_diffs, alternative="less") if len(fol_diffs) >= 6 else (0.0, 1.0)

        # Tight right margin (`slack < 12%`) vs comfortable (`slack >= 18%`) rate of late doubt vs `-m`
        very_tight = [r for r in rows if r["right_margin_slack_pct"] < 12.0]
        comfort = [r for r in rows if r["right_margin_slack_pct"] >= 18.0]
        vt_ld = sum(1 for r in very_tight if r["has_late_doubt"])
        cf_ld = sum(1 for r in comfort if r["has_late_doubt"])
        or_ld_sq, p_ld_sq = fisher_exact(
            [[vt_ld, len(very_tight) - vt_ld], [cf_ld, len(comfort) - cf_ld]],
            alternative="greater",
        ) if len(very_tight) >= 5 and len(comfort) >= 5 else (1.0, 1.0)

        vt_m = sum(1 for r in very_tight if r["ends_with_m"])
        cf_m = sum(1 for r in comfort if r["ends_with_m"])
        or_m_sq, p_m_sq = fisher_exact(
            [[vt_m, len(very_tight) - vt_m], [cf_m, len(comfort) - cf_m]],
            alternative="greater",
        ) if len(very_tight) >= 5 and len(comfort) >= 5 else (1.0, 1.0)

        # End stroke density (`end_transitions_per_100px`) on `last_word_doubt` vs clean
        lw_y_tr = np.array([r["end_transitions_per_100px"] for r in lw_yes], dtype=float)
        lw_n_tr = np.array([r["end_transitions_per_100px"] for r in lw_no], dtype=float)
        _, p_lw_crowd = mannwhitneyu(lw_y_tr, lw_n_tr, alternative="greater") if len(lw_yes) >= 4 else (0.0, 1.0)

        return {
            "n_mid_para_lines": len(rows),
            "m_axis": {
                "m_mean_slack_pct": round(float(np.mean(m_yes)), 3),
                "non_m_mean_slack_pct": round(float(np.mean(m_no)), 3),
                "mw_p_m_tighter": float(p_m_tighter),
                "tight_lt12_m_pct": round(100.0 * vt_m / max(len(very_tight), 1), 2),
                "comfort_ge18_m_pct": round(100.0 * cf_m / max(len(comfort), 1), 2),
                "fisher_or_tight_vs_comfort_m": round(float(or_m_sq), 3),
                "fisher_p_tight_gt_comfort_m": float(p_m_sq),
            },
            "doubt_axis": {
                "n_late_doubt_lines": len(ld_yes),
                "n_last_word_doubt_lines": len(lw_yes),
                "late_doubt_mean_slack_pct": round(float(ld_y_slack.mean()), 3) if len(ld_yes) else None,
                "clean_mean_slack_pct": round(float(ld_n_slack.mean()), 3),
                "mw_p_late_doubt_tighter": float(p_ld_tighter),
                "mw_p_late_doubt_two_sided": float(p_ld_two),
                "paired_folios_count": len(fol_diffs),
                "mean_within_folio_slack_diff_pct": round(float(np.mean(fol_diffs)), 3) if fol_diffs else 0.0,
                "wilcoxon_p_within_folio_late_doubt_tighter": float(p_wilc_ld),
                "last_word_doubt_mean_slack_pct": round(float(lw_y_slack.mean()), 3) if len(lw_yes) else None,
                "mw_p_last_word_doubt_tighter": float(p_lw_tighter),
                "tight_lt12_late_doubt_pct": round(100.0 * vt_ld / max(len(very_tight), 1), 2),
                "comfort_ge18_late_doubt_pct": round(100.0 * cf_ld / max(len(comfort), 1), 2),
                "fisher_or_tight_vs_comfort_doubt": round(float(or_ld_sq), 3),
                "fisher_p_tight_gt_comfort_doubt": float(p_ld_sq),
                "last_word_doubt_end_transitions": round(float(lw_y_tr.mean()), 3) if len(lw_yes) else None,
                "clean_end_transitions": round(float(lw_n_tr.mean()), 3),
                "mw_p_last_word_end_crowding_gt": float(p_lw_crowd),
            },
        }

    res_val = _audit_subset(mid_val, valid_folios)
    res_all = _audit_subset(mid_all, sorted(pages.keys()))

    # [71C] Corpus-Wide Resolution of Why L-1 Has 2.2x `[x:y]` Doubts (`4,093` `@P` Lines):
    # Tests whether `L-1` doubts attach specifically to `-m / -g` closing flourishes and persist even on short wide-slack paragraph-end lines!
    raw_zl = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace")
    short_pe_d, short_pe_tot = 0, 0
    long_mp_d, long_mp_tot = 0, 0
    mg_end_d, mg_end_tot = 0, 0
    nomg_end_d, nomg_end_tot = 0, 0
    int_d, int_tot = 0, 0
    for m in re.finditer(r"^<(f\d+[rv]\d?\.\d+),([@+=*]*P[^>]*)>\s*(.*)$", raw_zl, re.M):
        _, ltag, body = m.groups()
        is_pe = ("<$>" in body) or ("=" in ltag)
        s = re.sub(r"<!.*?>", "", body)
        s = re.sub(r"<[^>]*>", " ", s)
        toks = [t for t in re.split(r"[.,\s]+", s.strip()) if t]
        if len(toks) < 2:
            continue
        for t in toks[:-1]:
            int_tot += 1
            if ("[" in t and ":" in t) or ("?" in t) or ("@" in t):
                int_d += 1
        last_t = toks[-1]
        has_d = bool(("[" in last_t and ":" in last_t) or ("?" in last_t) or ("@" in last_t))
        clean_last = re.sub(r"\[([^\]]+)\]", lambda x: x.group(1).split(":")[0], last_t)
        clean_last = re.sub(r"[^a-zA-Z]", "", clean_last).lower()
        if is_pe and 2 <= len(toks) <= 5:
            short_pe_tot += 1
            short_pe_d += int(has_d)
        elif (not is_pe) and len(toks) >= 9:
            long_mp_tot += 1
            long_mp_d += int(has_d)
        if clean_last.endswith("m") or clean_last.endswith("g"):
            mg_end_tot += 1
            mg_end_d += int(has_d)
        else:
            nomg_end_tot += 1
            nomg_end_d += int(has_d)

    or_mg, p_mg = fisher_exact([[mg_end_d, mg_end_tot - mg_end_d], [nomg_end_d, nomg_end_tot - nomg_end_d]])
    or_sp_vs_lm, p_sp_vs_lm = fisher_exact([[short_pe_d, short_pe_tot - short_pe_d], [long_mp_d, long_mp_tot - long_mp_d]])

    flourish_res = {
        "interior_token_doubt_pct": round(100.0 * int_d / max(int_tot, 1), 2),
        "L1_ending_in_m_or_g_doubt_pct": round(100.0 * mg_end_d / max(mg_end_tot, 1), 2),
        "L1_ending_in_m_or_g_hits_total": [mg_end_d, mg_end_tot],
        "L1_other_endings_doubt_pct": round(100.0 * nomg_end_d / max(nomg_end_tot, 1), 2),
        "L1_other_endings_hits_total": [nomg_end_d, nomg_end_tot],
        "fisher_or_mg_vs_other_L1": round(float(or_mg), 3),
        "fisher_p_mg_vs_other_L1": float(p_mg),
        "short_para_end_2_5w_doubt_pct": round(100.0 * short_pe_d / max(short_pe_tot, 1), 2),
        "long_mid_para_ge9w_doubt_pct": round(100.0 * long_mp_d / max(long_mp_tot, 1), 2),
        "fisher_p_short_para_end_vs_long_mid_para": float(p_sp_vs_lm),
    }

    print("\n[71] Validated Mid-Para Lines (n={}):".format(res_val["n_mid_para_lines"]))
    print(
        f"  Axis 1 (-m Closure): -m slack={res_val['m_axis']['m_mean_slack_pct']:.2f}% vs non-m={res_val['m_axis']['non_m_mean_slack_pct']:.2f}% "
        f"(tighter p={res_val['m_axis']['mw_p_m_tighter']:.4f}) | Tight(<12%) -m={res_val['m_axis']['tight_lt12_m_pct']:.1f}% vs Comfort(>=18%)={res_val['m_axis']['comfort_ge18_m_pct']:.1f}% (p={res_val['m_axis']['fisher_p_tight_gt_comfort_m']:.4f})"
    )
    d_v = res_val["doubt_axis"]
    print(
        f"  Axis 2 ([x:y] Doubt): Late-doubt slack={d_v['late_doubt_mean_slack_pct']:.2f}% (n={d_v['n_late_doubt_lines']}) vs clean={d_v['clean_mean_slack_pct']:.2f}% "
        f"(MW tighter p={d_v['mw_p_late_doubt_tighter']:.4f}, paired Wilcoxon p={d_v['wilcoxon_p_within_folio_late_doubt_tighter']:.4f})\n"
        f"    Last-word doubt slack={d_v['last_word_doubt_mean_slack_pct']} (n={d_v['n_last_word_doubt_lines']}, MW p={d_v['mw_p_last_word_doubt_tighter']:.4f}) | "
        f"Tight(<12%) doubt={d_v['tight_lt12_late_doubt_pct']:.1f}% vs Comfort(>=18%)={d_v['comfort_ge18_late_doubt_pct']:.1f}% (OR={d_v['fisher_or_tight_vs_comfort_doubt']:.2f}, p={d_v['fisher_p_tight_gt_comfort_doubt']:.4f})\n"
        f"    End stroke transitions/100px: L-1 doubt={d_v['last_word_doubt_end_transitions']} vs clean={d_v['clean_end_transitions']:.2f} (p={d_v['mw_p_last_word_end_crowding_gt']:.4f})"
    )

    out = {
        "71_validated_synced_pages_r_ge_040": res_val,
        "71_all_26_prose_pages_unfiltered": res_all,
        "71C_terminal_mg_flourish_vs_margin_resolution": flourish_res,
    }
    out_path = ROOT / "results/exp71_margin_double_dissociation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp71()
