#!/usr/bin/env python3
"""
Experiment 65: Zero-Width-Leakage Line-by-Line Image×Text Margin Synchronization
(`-m` Terminal Shortening & Late `,` Gaps vs. Physical Parchment Slack).

Directly tests whether MS 408's two late-line surface phenomena — line-final `-m` word
shortening (`exp30B`, `exp63` Gate `C18`) and late-line uncertain narrow `,` gaps (`exp44B`) —
are physically forced by running out of vellum at the right edge (orthographic margin squeeze)
or operate as an autonomous line-closing rule independent of remaining parchment width:

  [65_validation] Out-of-Loop Line Synchronization Audit:
    - Line centers in `data/ms408_line_margins_and_dinov2.json` were matched to IVTFF `@P`
      lines using ONLY left-column (`12%..44%`) vertical ink peaks and vertical inter-line
      spacing regularity (zero horizontal line-width or right-margin input).
    - Validates horizontal alignment out-of-loop via `Spearman r(ivtff_char_len, scan_line_width_pct)`
      and `Para-End` vs. `Mid-Paragraph` `right_margin_slack_pct`.

  [65A] `-m` Line-Final Shortening vs. Physical Right-Margin Slack:
    1. Strictly on mid-paragraph interior lines (`not is_para_end`, `n_tokens >= 6`), compares
       `right_margin_slack_pct`, `end_transitions_per_100px`, and `last_word_len` between `-m`
       and non-`-m` lines globally (Mann-Whitney) and paired within each folio (Wilcoxon).
    2. Tests whether `-m` disappears when abundant blank vellum remains (`right_margin_slack_pct >= 35%`
       on short/paragraph-ending lines) vs. tight lines (`right_margin_slack_pct < 20%`).

  [65B] Late-Line Narrow `,` Gaps (`exp44B`) vs. Physical Margin Squeeze & Stroke Crowding:
    - Compares `right_margin_slack_pct` and `end_minus_mid_transitions_per_100px` between
      mid-paragraph lines with and without late-line narrow `,` gaps.
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent


def run_exp65() -> dict:
    print("=" * 72)
    print("EXP 65: LINE-BY-LINE PHYSICAL MARGIN SLACK VS. -m & NARROW COMMA GAPS")
    print("=" * 72)

    dpath = ROOT / "data/ms408_line_margins_and_dinov2.json"
    blob = json.loads(dpath.read_text(encoding="utf-8"))
    pages = blob["prose_line_margin_pages"]

    all_rows = []
    val_rows = []
    per_folio_r = []
    valid_folios = []

    for fol, pinfo in sorted(pages.items()):
        r_fol = float(pinfo["validation_spearman_r_charlen_vs_pxwidth"])
        per_folio_r.append(r_fol)
        for lr in pinfo["lines"]:
            rec = dict(lr)
            rec["folio"] = fol
            all_rows.append(rec)
            if r_fol >= 0.40:
                val_rows.append(rec)
        if r_fol >= 0.40:
            valid_folios.append(fol)

    r_all, p_all = spearmanr(
        [r["ivtff_char_len"] for r in all_rows],
        [r["scan_line_width_pct"] for r in all_rows],
    )
    r_val, p_val = spearmanr(
        [r["ivtff_char_len"] for r in val_rows],
        [r["scan_line_width_pct"] for r in val_rows],
    )

    para_end_slack = np.array([r["right_margin_slack_pct"] for r in val_rows if r["is_para_end"]], dtype=float)
    mid_para_slack = np.array([r["right_margin_slack_pct"] for r in val_rows if not r["is_para_end"]], dtype=float)
    _, p_pe_slack = mannwhitneyu(para_end_slack, mid_para_slack, alternative="greater")

    print(
        f"\n[Validation] Synced pages={len(valid_folios)}/{len(pages)} (r>=0.40) | "
        f"All {len(all_rows)} lines Spearman r={r_all:+.4f} (p={p_all:.3e}) | "
        f"Validated {len(val_rows)} lines r={r_val:+.4f} (p={p_val:.3e})"
    )
    print(
        f"  Para-end slack={para_end_slack.mean():.2f}% (n={len(para_end_slack)}) vs "
        f"Mid-para slack={mid_para_slack.mean():.2f}% (n={len(mid_para_slack)}) | MW p={p_pe_slack:.3e}"
    )

    # ------------------------------------------------------------------
    # [65A] Mid-paragraph `-m` lines vs non-`-m` lines + Wide-Slack Test
    # ------------------------------------------------------------------
    mid_lines = [r for r in val_rows if (not r["is_para_end"]) and r["n_tokens"] >= 6]
    m_mid = [r for r in mid_lines if r["ends_with_m"]]
    nm_mid = [r for r in mid_lines if not r["ends_with_m"]]

    m_slack = np.array([r["right_margin_slack_pct"] for r in m_mid], dtype=float)
    nm_slack = np.array([r["right_margin_slack_pct"] for r in nm_mid], dtype=float)
    _, p_m_slack_two = mannwhitneyu(m_slack, nm_slack, alternative="two-sided")
    _, p_m_tighter_one = mannwhitneyu(m_slack, nm_slack, alternative="less")

    m_wlen = np.array([r["last_word_len"] for r in m_mid], dtype=float)
    nm_wlen = np.array([r["last_word_len"] for r in nm_mid], dtype=float)
    _, p_m_wlen = mannwhitneyu(m_wlen, nm_wlen, alternative="less")

    m_crowd = np.array([r["end_transitions_per_100px"] for r in m_mid], dtype=float)
    nm_crowd = np.array([r["end_transitions_per_100px"] for r in nm_mid], dtype=float)
    _, p_m_crowd = mannwhitneyu(m_crowd, nm_crowd, alternative="two-sided")

    # Within-folio paired difference: mean(slack | ends_with_m) - mean(slack | not ends_with_m)
    fol_slack_diffs = []
    fol_wlen_diffs = []
    for fol in valid_folios:
        fm = [r for r in mid_lines if r["folio"] == fol and r["ends_with_m"]]
        fn = [r for r in mid_lines if r["folio"] == fol and not r["ends_with_m"]]
        if len(fm) >= 2 and len(fn) >= 5:
            fol_slack_diffs.append(
                float(np.mean([x["right_margin_slack_pct"] for x in fm]) - np.mean([x["right_margin_slack_pct"] for x in fn]))
            )
            fol_wlen_diffs.append(
                float(np.mean([x["last_word_len"] for x in fm]) - np.mean([x["last_word_len"] for x in fn]))
            )

    _, p_wilc_slack = wilcoxon(fol_slack_diffs, alternative="two-sided") if len(fol_slack_diffs) >= 6 else (0.0, 1.0)
    _, p_wilc_wlen = wilcoxon(fol_wlen_diffs, alternative="less") if len(fol_wlen_diffs) >= 6 else (0.0, 1.0)

    # Wide-open slack (`>= 35%` blank right parchment) vs tight lines (`< 20%` slack)
    wide_lines = [r for r in val_rows if r["right_margin_slack_pct"] >= 35.0 and r["n_tokens"] >= 2]
    tight_lines = [r for r in val_rows if r["right_margin_slack_pct"] < 20.0 and r["n_tokens"] >= 6]
    wide_m_hits = sum(1 for r in wide_lines if r["ends_with_m"])
    tight_m_hits = sum(1 for r in tight_lines if r["ends_with_m"])
    wide_m_pct = 100.0 * wide_m_hits / max(len(wide_lines), 1)
    tight_m_pct = 100.0 * tight_m_hits / max(len(tight_lines), 1)
    or_wide_vs_tight, p_wide_vs_tight = fisher_exact(
        [[wide_m_hits, len(wide_lines) - wide_m_hits], [tight_m_hits, len(tight_lines) - tight_m_hits]]
    )

    wide_m_wlen = [r["last_word_len"] for r in wide_lines if r["ends_with_m"]]
    wide_nm_wlen = [r["last_word_len"] for r in wide_lines if not r["ends_with_m"]]
    _, p_wide_wlen = (
        mannwhitneyu(wide_m_wlen, wide_nm_wlen, alternative="less")
        if len(wide_m_wlen) >= 5 and len(wide_nm_wlen) >= 5
        else (0.0, 1.0)
    )

    print(
        f"\n[65A] Mid-Para Interior Lines (n={len(mid_lines)}: -m={len(m_mid)}, non-m={len(nm_mid)}):\n"
        f"  Right-margin slack: -m={m_slack.mean():.2f}% vs non-m={nm_slack.mean():.2f}% "
        f"(MW two-sided p={p_m_slack_two:.4f}, paired folio Wilcoxon p={p_wilc_slack:.4f})\n"
        f"  Last-word length:   -m={m_wlen.mean():.2f} vs non-m={nm_wlen.mean():.2f} chars "
        f"(MW p={p_m_wlen:.3e}, paired Wilcoxon p={p_wilc_wlen:.3e})\n"
        f"  Wide-open right margin (>=35% blank): -m rate={wide_m_pct:.2f}% ({wide_m_hits}/{len(wide_lines)}) "
        f"vs Tight (<20% blank): {tight_m_pct:.2f}% ({tight_m_hits}/{len(tight_lines)}) | Fisher p={p_wide_vs_tight:.4f}\n"
        f"  Wide-open last-word length: -m={np.mean(wide_m_wlen):.2f} vs non-m={np.mean(wide_nm_wlen):.2f} (MW p={p_wide_wlen:.4e})"
    )

    # ------------------------------------------------------------------
    # [65B] Late-Line Narrow `,` Gaps vs. Physical Slack & End Crowding
    # ------------------------------------------------------------------
    c_yes = [r for r in mid_lines if r["has_late_narrow_comma"]]
    c_no = [r for r in mid_lines if not r["has_late_narrow_comma"]]

    cy_slack = np.array([r["right_margin_slack_pct"] for r in c_yes], dtype=float)
    cn_slack = np.array([r["right_margin_slack_pct"] for r in c_no], dtype=float)
    _, p_comma_slack_less = mannwhitneyu(cy_slack, cn_slack, alternative="less")
    _, p_comma_slack_two = mannwhitneyu(cy_slack, cn_slack, alternative="two-sided")

    cy_delta_tr = np.array([r["end_transitions_per_100px"] - r["mid_transitions_per_100px"] for r in c_yes], dtype=float)
    cn_delta_tr = np.array([r["end_transitions_per_100px"] - r["mid_transitions_per_100px"] for r in c_no], dtype=float)
    _, p_comma_crowd_gt = mannwhitneyu(cy_delta_tr, cn_delta_tr, alternative="greater")

    fol_comma_slack_diffs = []
    for fol in valid_folios:
        fy = [r for r in mid_lines if r["folio"] == fol and r["has_late_narrow_comma"]]
        fn = [r for r in mid_lines if r["folio"] == fol and not r["has_late_narrow_comma"]]
        if len(fy) >= 2 and len(fn) >= 5:
            fol_comma_slack_diffs.append(
                float(np.mean([x["right_margin_slack_pct"] for x in fy]) - np.mean([x["right_margin_slack_pct"] for x in fn]))
            )
    _, p_wilc_comma_slack = (
        wilcoxon(fol_comma_slack_diffs, alternative="less") if len(fol_comma_slack_diffs) >= 6 else (0.0, 1.0)
    )

    print(
        f"\n[65B] Late-Line Narrow `,` Gaps on Mid-Para Lines (comma={len(c_yes)}, clean={len(c_no)}):\n"
        f"  Right-margin slack: comma={cy_slack.mean():.2f}% vs clean={cn_slack.mean():.2f}% "
        f"(one-sided tighter MW p={p_comma_slack_less:.4e}, two-sided p={p_comma_slack_two:.4e}, paired Wilcoxon p={p_wilc_comma_slack:.4e})\n"
        f"  End-minus-Mid stroke transitions/100px: comma={cy_delta_tr.mean():+.2f} vs clean={cn_delta_tr.mean():+.2f} "
        f"(MW greater p={p_comma_crowd_gt:.4f})"
    )

    res = {
        "65_sync_validation": {
            "total_prose_pages_scanned": len(pages),
            "validated_pages_r_ge_040": len(valid_folios),
            "median_per_folio_spearman_r": round(float(np.median(per_folio_r)), 4),
            "all_lines_count": len(all_rows),
            "all_lines_spearman_r_charlen_vs_pxwidth": round(float(r_all), 4),
            "all_lines_spearman_p": float(p_all),
            "validated_lines_count": len(val_rows),
            "validated_lines_spearman_r_charlen_vs_pxwidth": round(float(r_val), 4),
            "validated_lines_spearman_p": float(p_val),
            "para_end_lines_count": int(len(para_end_slack)),
            "para_end_mean_right_slack_pct": round(float(para_end_slack.mean()), 2),
            "mid_para_mean_right_slack_pct": round(float(mid_para_slack.mean()), 2),
            "mw_p_para_end_gt_mid_slack": float(p_pe_slack),
        },
        "65A_m_shortening_vs_physical_margin": {
            "n_mid_para_lines": len(mid_lines),
            "n_m_lines": len(m_mid),
            "n_non_m_lines": len(nm_mid),
            "m_mean_right_slack_pct": round(float(m_slack.mean()), 3),
            "non_m_mean_right_slack_pct": round(float(nm_slack.mean()), 3),
            "mw_p_slack_two_sided": float(p_m_slack_two),
            "mw_p_m_tighter_one_sided": float(p_m_tighter_one),
            "paired_folios_count": len(fol_slack_diffs),
            "mean_within_folio_slack_diff_pct": round(float(np.mean(fol_slack_diffs)), 3),
            "wilcoxon_p_within_folio_slack": float(p_wilc_slack),
            "m_mean_last_word_len": round(float(m_wlen.mean()), 3),
            "non_m_mean_last_word_len": round(float(nm_wlen.mean()), 3),
            "mw_p_m_word_shorter": float(p_m_wlen),
            "wilcoxon_p_within_folio_m_shorter": float(p_wilc_wlen),
            "m_mean_end_transitions_per_100px": round(float(m_crowd.mean()), 3),
            "non_m_mean_end_transitions_per_100px": round(float(nm_crowd.mean()), 3),
            "mw_p_end_transitions_two_sided": float(p_m_crowd),
            "wide_slack_ge_35pct_lines": len(wide_lines),
            "wide_slack_m_hits": int(wide_m_hits),
            "wide_slack_m_rate_pct": round(float(wide_m_pct), 2),
            "tight_slack_lt_20pct_lines": len(tight_lines),
            "tight_slack_m_hits": int(tight_m_hits),
            "tight_slack_m_rate_pct": round(float(tight_m_pct), 2),
            "fisher_or_wide_vs_tight_m": round(float(or_wide_vs_tight), 3),
            "fisher_p_wide_vs_tight_m": float(p_wide_vs_tight),
            "wide_slack_m_mean_word_len": round(float(np.mean(wide_m_wlen)), 3),
            "wide_slack_non_m_mean_word_len": round(float(np.mean(wide_nm_wlen)), 3),
            "mw_p_wide_slack_m_shorter": float(p_wide_wlen),
        },
        "65B_late_narrow_comma_vs_margin_squeeze": {
            "n_late_comma_mid_lines": len(c_yes),
            "n_clean_mid_lines": len(c_no),
            "comma_mean_right_slack_pct": round(float(cy_slack.mean()), 3),
            "clean_mean_right_slack_pct": round(float(cn_slack.mean()), 3),
            "mw_p_comma_tighter_one_sided": float(p_comma_slack_less),
            "mw_p_comma_slack_two_sided": float(p_comma_slack_two),
            "paired_folios_count": len(fol_comma_slack_diffs),
            "mean_within_folio_comma_slack_diff_pct": round(float(np.mean(fol_comma_slack_diffs)), 3),
            "wilcoxon_p_within_folio_comma_tighter": float(p_wilc_comma_slack),
            "comma_end_minus_mid_transitions": round(float(cy_delta_tr.mean()), 3),
            "clean_end_minus_mid_transitions": round(float(cn_delta_tr.mean()), 3),
            "mw_p_comma_end_crowding_gt": float(p_comma_crowd_gt),
        },
    }

    out = ROOT / "results/exp65_line_margin_sync.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp65()
