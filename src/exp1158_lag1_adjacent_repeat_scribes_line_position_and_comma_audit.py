#!/usr/bin/env python3
"""Exp1158 (v15.252.0): Forensic Dissection of MS 408's Lag=1 Adjacent Content-Word
Repeat Excess (vs 15th-Century Latin Anti-Repeat Polarity) — Exact vs Lev=1,
Davis 5 Scribes (H1-H5), Line Position & Comma (,) vs Clear Space (.) Boundaries.

Exp1156 discovered a stark polarity reversal between MS 408 and real 15th-century
Latin manuscripts in within-paragraph lag=1 adjacent repeats of mid-frequency
(5..50) content words:
  - 15c CREMMA-Medieval-LAT: 0.36% vs 1.01% null (z=-3.915, strong anti-repeat)
  - 15c Alphita:             1.39% vs 5.90% null (z=-4.837, strong anti-repeat)
  - MS 408 (all 4 sections): 4.10%-7.56% (above null; Q20 7.56% vs 4.15%, z=+3.170)

This experiment isolates the exact physical/scribal source of that lag=1 excess:
  1. Exact lag=1 (w_i == w_{i+1}) vs Lev=1 near-repeat (lev(w_i, w_{i+1}) == 1)
     tested against 1,000x within-paragraph word-order shuffles across BOTH
     mid-frequency (5..50) content words and ALL @P prose words.
  2. Davis 5 Scribes (H1, H2, H3, H4, H5) stratification & heterogeneity test.
  3. Line-position anatomy: Line-Initial (pos 0->1), Line-Interior, Line-Final
     (pos L-2->L-1), Line-Wrap (end of line -> start of next line), and P0 vs body.
  4. Separator-type anatomy directly from raw ZL3b-n.txt: uncertain comma (,) vs
     clear space (.) boundaries (Fisher exact test & odds ratio).

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1158_lag1_adjacent_repeat_scribes_line_position_and_comma_audit.json"

LOCUS_RE = re.compile(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$")
COMMENT_RE = re.compile(r"\{[^}]*\}|<[^>]*>")
UNCERT_RE = re.compile(r"\[([^:\]]+):[^\]]*\]")


def is_lev1(a: str, b: str) -> bool:
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                diffs += 1
                if diffs > 1:
                    return False
        return diffs == 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    # la + 1 == lb
    i = j = diffs = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def clean_word_token(raw_tok: str) -> str | None:
    # Take primary reading inside [a:b], strip comments/tags, require clean alpha EVA
    s = UNCERT_RE.sub(r"\1", raw_tok)
    s = s.strip()
    if not s or "?" in s or "*" in s or "!" in s or "%" in s or "@" in s:
        return None
    if not re.fullmatch(r"[a-z]+", s):
        return None
    return s


def parse_prose_paragraphs_with_separators(zl_path: Path) -> list[dict]:
    """Parse @P prose paragraphs preserving exact separators ('.' vs ',' vs 'WRAP') and line positions."""
    _, _, fmeta = parse_ivtff(str(zl_path))

    paragraphs: list[dict] = []
    cur_para: dict | None = None

    with zl_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            m = LOCUS_RE.match(line)
            if not m:
                continue
            folio, lnum, lcode, body = m.groups()
            # Prose loci only: @P0, +P0, *P0, =P0, etc. (second char 'P')
            if len(lcode) < 2 or lcode[1] != "P":
                continue

            marker = lcode[0]
            is_p0 = marker == "@"
            meta_f = fmeta.get(folio, {})
            hand = f"H{meta_f.get('H', '?')}" if meta_f.get("H") else "?"
            lang = meta_f.get("L", "?")
            sec = meta_f.get("I", "?")

            if is_p0 or cur_para is None or cur_para["folio"] != folio:
                if cur_para is not None and cur_para["tokens"]:
                    paragraphs.append(cur_para)
                cur_para = {
                    "folio": folio,
                    "scribe": hand,
                    "currier": lang,
                    "section": sec,
                    "tokens": [],  # list of dicts: {word, line_idx, pos_in_line, line_len, is_p0, sep_after}
                    "n_lines": 0,
                }

            # Clean tags/comments from body, keep '.' and ',' separators
            body_clean = COMMENT_RE.sub("", body).strip()
            # Split capturing separators
            parts = re.split(r"([.,])", body_clean)
            line_toks: list[tuple[str | None, str | None]] = []
            idx = 0
            while idx < len(parts):
                tok_raw = parts[idx]
                sep_raw = parts[idx + 1] if idx + 1 < len(parts) else None
                w = clean_word_token(tok_raw)
                line_toks.append((w, sep_raw))
                idx += 2

            # Filter out None words while preserving whether next separator was ',' or '.'
            valid_line: list[tuple[str, str]] = []
            for k, (w, sep) in enumerate(line_toks):
                if w is None:
                    continue
                sep_type = "COMMA" if sep == "," else ("DOT" if sep == "." else "WRAP")
                valid_line.append((w, sep_type))

            if not valid_line:
                continue

            line_idx = cur_para["n_lines"]
            cur_para["n_lines"] += 1
            L = len(valid_line)
            for pos, (w, sep_type) in enumerate(valid_line):
                if pos == L - 1:
                    sep_type = "WRAP"
                cur_para["tokens"].append(
                    {
                        "word": w,
                        "line_idx": line_idx,
                        "pos_in_line": pos,
                        "line_len": L,
                        "is_p0": (line_idx == 0),
                        "sep_after": sep_type,
                    }
                )

    if cur_para is not None and cur_para["tokens"]:
        paragraphs.append(cur_para)

    return paragraphs


def perm_test_lag1(paragraphs: list[dict], target_vocab: set[str] | None, n_perm: int = 1000, seed: int = 1158) -> dict:
    """Compute observed exact & Lev=1 lag=1 rates + 1,000x within-paragraph shuffle null."""
    # Extract per-paragraph word lists
    para_words = [[t["word"] for t in p["tokens"]] for p in paragraphs if len(p["tokens"]) >= 2]

    def count_pairs(p_lists: list[list[str]]) -> tuple[int, int, int]:
        n_elig = 0
        n_exact = 0
        n_lev1 = 0
        for ws in p_lists:
            for i in range(len(ws) - 1):
                w1, w2 = ws[i], ws[i + 1]
                if target_vocab is not None and w1 not in target_vocab:
                    continue
                n_elig += 1
                if w1 == w2:
                    n_exact += 1
                elif is_lev1(w1, w2):
                    n_lev1 += 1
        return n_elig, n_exact, n_lev1

    n_elig, obs_ex, obs_l1 = count_pairs(para_words)
    if n_elig == 0:
        return {
            "n_eligible_pairs": 0,
            "exact_n": 0,
            "exact_pct": 0.0,
            "exact_null_pct": 0.0,
            "exact_z": 0.0,
            "exact_p": 1.0,
            "lev1_n": 0,
            "lev1_pct": 0.0,
            "lev1_null_pct": 0.0,
            "lev1_z": 0.0,
            "lev1_p": 1.0,
        }

    rng = np.random.default_rng(seed)
    null_ex = np.zeros(n_perm, dtype=float)
    null_l1 = np.zeros(n_perm, dtype=float)

    # Pre-convert to arrays for faster shuffling
    for r in range(n_perm):
        ex_c = 0
        l1_c = 0
        for ws in para_words:
            shuf = ws.copy()
            rng.shuffle(shuf)
            for i in range(len(shuf) - 1):
                w1, w2 = shuf[i], shuf[i + 1]
                if target_vocab is not None and w1 not in target_vocab:
                    continue
                if w1 == w2:
                    ex_c += 1
                elif is_lev1(w1, w2):
                    l1_c += 1
        null_ex[r] = 100.0 * ex_c / n_elig
        null_l1[r] = 100.0 * l1_c / n_elig

    obs_ex_pct = 100.0 * obs_ex / n_elig
    obs_l1_pct = 100.0 * obs_l1 / n_elig
    mu_ex, sd_ex = float(np.mean(null_ex)), float(np.std(null_ex, ddof=1))
    mu_l1, sd_l1 = float(np.mean(null_l1)), float(np.std(null_l1, ddof=1))
    z_ex = (obs_ex_pct - mu_ex) / max(sd_ex, 1e-9)
    z_l1 = (obs_l1_pct - mu_l1) / max(sd_l1, 1e-9)
    p_ex = float((np.sum(null_ex >= obs_ex_pct) + 1) / (n_perm + 1))
    p_l1 = float((np.sum(null_l1 >= obs_l1_pct) + 1) / (n_perm + 1))

    return {
        "n_eligible_pairs": n_elig,
        "exact_n": obs_ex,
        "exact_pct": round(obs_ex_pct, 4),
        "exact_null_pct": round(mu_ex, 4),
        "exact_ratio": round(obs_ex_pct / max(mu_ex, 1e-9), 2),
        "exact_z": round(float(z_ex), 3),
        "exact_p": round(p_ex, 5),
        "lev1_n": obs_l1,
        "lev1_pct": round(obs_l1_pct, 4),
        "lev1_null_pct": round(mu_l1, 4),
        "lev1_ratio": round(obs_l1_pct / max(mu_l1, 1e-9), 2),
        "lev1_z": round(float(z_l1), 3),
        "lev1_p": round(p_l1, 5),
    }


def run_exp1158() -> dict:
    print("=== Exp1158 (v15.252.0): Lag=1 Adjacent Repeat Excess — Exact vs Lev=1, Scribes H1-H5, Line Pos & Comma vs Dot ===")

    paragraphs = parse_prose_paragraphs_with_separators(ZL_PATH)
    word_freq = Counter(t["word"] for p in paragraphs for t in p["tokens"])
    mid_vocab = {w for w, c in word_freq.items() if 5 <= c <= 50}
    total_tokens = sum(word_freq.values())

    # 1. Global exact vs Lev=1 (All prose words & Mid-freq 5..50)
    glob_all = perm_test_lag1(paragraphs, target_vocab=None, n_perm=1000, seed=11581)
    glob_mid = perm_test_lag1(paragraphs, target_vocab=mid_vocab, n_perm=1000, seed=11582)

    # 2. Davis 5 Scribes (H1-H5) stratification
    by_scribe_paras: dict[str, list[dict]] = defaultdict(list)
    for p in paragraphs:
        if p["scribe"] in ("H1", "H2", "H3", "H4", "H5"):
            by_scribe_paras[p["scribe"]].append(p)

    scribe_results = {}
    ct_all_ex = []
    ct_mid_ex = []
    for idx, sc in enumerate(("H1", "H2", "H3", "H4", "H5")):
        ps = by_scribe_paras[sc]
        r_all = perm_test_lag1(ps, target_vocab=None, n_perm=500, seed=11583 + idx)
        r_mid = perm_test_lag1(ps, target_vocab=mid_vocab, n_perm=500, seed=11593 + idx)
        scribe_results[sc] = {
            "n_paragraphs": len(ps),
            "all_words": r_all,
            "mid_freq_5_50": r_mid,
        }
        ct_all_ex.append([r_all["exact_n"], r_all["n_eligible_pairs"] - r_all["exact_n"]])
        ct_mid_ex.append([r_mid["exact_n"], r_mid["n_eligible_pairs"] - r_mid["exact_n"]])

    chi2_sc_all, p_sc_all, _, _ = chi2_contingency(ct_all_ex)
    chi2_sc_mid, p_sc_mid, _, _ = chi2_contingency(ct_mid_ex)

    # 3. Line-position & Separator-type anatomy (exact & Lev=1, all words & mid-freq)
    def dissect_boundaries(target_vocab: set[str] | None) -> dict:
        sep_stats = {k: {"n": 0, "exact": 0, "lev1": 0} for k in ("DOT", "COMMA", "WRAP")}
        pos_stats = {
            k: {"n": 0, "exact": 0, "lev1": 0}
            for k in ("LINE_INITIAL_0_1", "LINE_INTERIOR", "LINE_FINAL_L2_L1", "LINE_WRAP")
        }
        p0_stats = {k: {"n": 0, "exact": 0, "lev1": 0} for k in ("P0_FIRST_LINE", "BODY_LINES")}
        top_exact = Counter()
        top_lev1 = Counter()

        for p in paragraphs:
            toks = p["tokens"]
            for i in range(len(toks) - 1):
                t1, t2 = toks[i], toks[i + 1]
                w1, w2 = t1["word"], t2["word"]
                if target_vocab is not None and w1 not in target_vocab:
                    continue
                ex = w1 == w2
                l1 = (not ex) and is_lev1(w1, w2)
                if ex:
                    top_exact[f"{w1} {w2}"] += 1
                elif l1:
                    top_lev1[f"{w1}->{w2}"] += 1

                # Separator
                sep = "WRAP" if t1["line_idx"] != t2["line_idx"] else t1["sep_after"]
                if sep not in sep_stats:
                    sep = "DOT"
                sep_stats[sep]["n"] += 1
                sep_stats[sep]["exact"] += int(ex)
                sep_stats[sep]["lev1"] += int(l1)

                # Line position
                if t1["line_idx"] != t2["line_idx"]:
                    pcat = "LINE_WRAP"
                elif t1["pos_in_line"] == 0:
                    pcat = "LINE_INITIAL_0_1"
                elif t2["pos_in_line"] == t2["line_len"] - 1:
                    pcat = "LINE_FINAL_L2_L1"
                else:
                    pcat = "LINE_INTERIOR"
                pos_stats[pcat]["n"] += 1
                pos_stats[pcat]["exact"] += int(ex)
                pos_stats[pcat]["lev1"] += int(l1)

                # P0 vs body
                bcat = "P0_FIRST_LINE" if t1["is_p0"] else "BODY_LINES"
                p0_stats[bcat]["n"] += 1
                p0_stats[bcat]["exact"] += int(ex)
                p0_stats[bcat]["lev1"] += int(l1)

        def finalize(d: dict) -> dict:
            out = {}
            for k, v in d.items():
                n = max(v["n"], 1)
                out[k] = {
                    "n_pairs": v["n"],
                    "exact_n": v["exact"],
                    "exact_pct": round(100.0 * v["exact"] / n, 4),
                    "lev1_n": v["lev1"],
                    "lev1_pct": round(100.0 * v["lev1"] / n, 4),
                }
            return out

        sep_f = finalize(sep_stats)
        pos_f = finalize(pos_stats)
        p0_f = finalize(p0_stats)

        # Fisher tests: COMMA vs DOT, and WITHIN_LINE vs LINE_WRAP
        or_cd_ex, p_cd_ex = fisher_exact(
            [
                [sep_stats["COMMA"]["exact"], sep_stats["COMMA"]["n"] - sep_stats["COMMA"]["exact"]],
                [sep_stats["DOT"]["exact"], sep_stats["DOT"]["n"] - sep_stats["DOT"]["exact"]],
            ]
        )
        or_cd_l1, p_cd_l1 = fisher_exact(
            [
                [sep_stats["COMMA"]["lev1"], sep_stats["COMMA"]["n"] - sep_stats["COMMA"]["lev1"]],
                [sep_stats["DOT"]["lev1"], sep_stats["DOT"]["n"] - sep_stats["DOT"]["lev1"]],
            ]
        )
        wl_n = sep_stats["DOT"]["n"] + sep_stats["COMMA"]["n"]
        wl_ex = sep_stats["DOT"]["exact"] + sep_stats["COMMA"]["exact"]
        wl_l1 = sep_stats["DOT"]["lev1"] + sep_stats["COMMA"]["lev1"]
        or_wl_ex, p_wl_ex = fisher_exact(
            [
                [wl_ex, wl_n - wl_ex],
                [sep_stats["WRAP"]["exact"], sep_stats["WRAP"]["n"] - sep_stats["WRAP"]["exact"]],
            ]
        )
        or_wl_l1, p_wl_l1 = fisher_exact(
            [
                [wl_l1, wl_n - wl_l1],
                [sep_stats["WRAP"]["lev1"], sep_stats["WRAP"]["n"] - sep_stats["WRAP"]["lev1"]],
            ]
        )

        return {
            "by_separator": sep_f,
            "by_line_position": pos_f,
            "by_p0_vs_body": p0_f,
            "comma_vs_dot_exact_or_p": [round(float(or_cd_ex), 3), round(float(p_cd_ex), 6)],
            "comma_vs_dot_lev1_or_p": [round(float(or_cd_l1), 3), round(float(p_cd_l1), 6)],
            "within_line_vs_wrap_exact_or_p": [round(float(or_wl_ex), 3), round(float(p_wl_ex), 6)],
            "within_line_vs_wrap_lev1_or_p": [round(float(or_wl_l1), 3), round(float(p_wl_l1), 6)],
            "top15_exact_pairs": top_exact.most_common(15),
            "top15_lev1_pairs": top_lev1.most_common(15),
        }

    bound_all = dissect_boundaries(target_vocab=None)
    bound_mid = dissect_boundaries(target_vocab=mid_vocab)

    # Determine verdict
    scribes_sig_exact = sum(
        1 for sc in ("H1", "H2", "H3", "H4", "H5") if scribe_results[sc]["all_words"]["exact_z"] > 2.0
    )
    scribes_sig_lev1 = sum(
        1 for sc in ("H1", "H2", "H3", "H4", "H5") if scribe_results[sc]["all_words"]["lev1_z"] > 2.0
    )
    comma_driven = bound_all["comma_vs_dot_exact_or_p"][0] > 2.0 and bound_all["comma_vs_dot_exact_or_p"][1] < 0.01

    if scribes_sig_exact >= 4 and not comma_driven:
        verdict = "CODEX_WIDE_ALL_SCRIBE_EXACT_AND_LEV1_ADJACENT_REPEAT_EXCESS_ACROSS_CLEAR_SPACES"
    elif comma_driven:
        verdict = "COMMA_BOUNDARY_HESITATION_DRIVEN_LAG1_REPEAT"
    else:
        verdict = "SCRIBE_AND_LINE_POSITION_STRUCTURED_LAG1_REPEAT_EXCESS"

    result = {
        "experiment": "Exp1158",
        "title": "Lag=1 Adjacent Content-Word Repeat Excess Dissection: Exact vs Lev=1, Davis Scribes H1-H5, Line Position & Comma vs Clear Space",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt"],
            "n_paragraphs": len(paragraphs),
            "n_prose_tokens": total_tokens,
            "n_mid_freq_5_50_types": len(mid_vocab),
            "exp1156_15c_reference": {
                "CREMMA_15c_mid_lag1_pct_vs_null_z": [0.36, 1.01, -3.915],
                "Alphita_15c_mid_lag1_pct_vs_null_z": [1.39, 5.90, -4.837],
            },
        },
        "global_lag1_permutation": {
            "all_prose_words": glob_all,
            "mid_freq_5_50": glob_mid,
        },
        "davis_5_scribes": {
            "per_scribe": scribe_results,
            "heterogeneity_chi2_all_exact": [round(float(chi2_sc_all), 3), round(float(p_sc_all), 6)],
            "heterogeneity_chi2_mid_exact": [round(float(chi2_sc_mid), 3), round(float(p_sc_mid), 6)],
            "n_scribes_z_gt_2_all_exact": scribes_sig_exact,
            "n_scribes_z_gt_2_all_lev1": scribes_sig_lev1,
        },
        "boundary_and_position_anatomy": {
            "all_prose_words": bound_all,
            "mid_freq_5_50": bound_mid,
        },
        "summary": {
            "all_words_exact_pct_vs_null_z": [
                glob_all["exact_pct"],
                glob_all["exact_null_pct"],
                glob_all["exact_z"],
                glob_all["exact_p"],
            ],
            "all_words_lev1_pct_vs_null_z": [
                glob_all["lev1_pct"],
                glob_all["lev1_null_pct"],
                glob_all["lev1_z"],
                glob_all["lev1_p"],
            ],
            "mid_5_50_exact_pct_vs_null_z": [
                glob_mid["exact_pct"],
                glob_mid["exact_null_pct"],
                glob_mid["exact_z"],
                glob_mid["exact_p"],
            ],
            "mid_5_50_lev1_pct_vs_null_z": [
                glob_mid["lev1_pct"],
                glob_mid["lev1_null_pct"],
                glob_mid["lev1_z"],
                glob_mid["lev1_p"],
            ],
            "n_scribes_z_gt_2_exact_and_lev1": [scribes_sig_exact, scribes_sig_lev1],
            "all_dot_vs_comma_vs_wrap_exact_pct": [
                bound_all["by_separator"]["DOT"]["exact_pct"],
                bound_all["by_separator"]["COMMA"]["exact_pct"],
                bound_all["by_separator"]["WRAP"]["exact_pct"],
            ],
            "all_dot_vs_comma_vs_wrap_lev1_pct": [
                bound_all["by_separator"]["DOT"]["lev1_pct"],
                bound_all["by_separator"]["COMMA"]["lev1_pct"],
                bound_all["by_separator"]["WRAP"]["lev1_pct"],
            ],
            "comma_vs_dot_exact_or_p": bound_all["comma_vs_dot_exact_or_p"],
            "within_line_vs_wrap_exact_or_p": bound_all["within_line_vs_wrap_exact_or_p"],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1158()
