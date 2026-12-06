#!/usr/bin/env python3
"""
Exp608: Unified `qo-` Blocker Audit in Currier-B — Inline `[R-Head + L-Postpos]` vs
Standalone `L-Postpos`, Suffix Classes, and Cross-Line Line-Final Triggers (incl. `-m`),
with Blind Odd->Even Folio Replication and Shuffled Negative Control.

Prior-check context (src/check_prior_experiments.py):
  - Directly tests whether Exp605's hard 8.7x inline `qo-` block after `[R-Head + L-Postpos]`
    (2.21% vs 16.39%, OR=0.115, p=1.51e-7) is specific to the 2-word `[R+L]` constituent or
    part of a unified Currier-B post-`-in/-al/-m` clause-closing rule.
  - Compares inline triggers (including direct ablation `[R+L]` vs standalone `L_POST` without
    preceding `R_HEAD`) and cross-line triggers (`line_k[-1] -> line_{k+1}[0]` on same folio),
    with blind Odd->Even folio replication and within-line word-shuffled negative control.
"""
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp608_unified_qo_blocker_audit_inline_vs_crossline.json"
R_HEADS = {"s", "or", "ol", "chol"}
L_POST = {"ain", "aiin", "al", "chckhy", "chdy", "daiin", "qokeey", "lchedy"}


def _inline_triggers(prev_w: str | None, cur_w: str) -> list[str]:
    tags = []
    in_r = prev_w in R_HEADS if prev_w is not None else False
    in_l = cur_w in L_POST
    if in_r and in_l:
        tags.append("INLINE_RL_PHRASE")
    elif in_l:
        tags.append("INLINE_L_POST_STANDALONE")
    if cur_w in R_HEADS:
        tags.append("INLINE_R_HEAD")
    if cur_w in ("aiin", "al", "daiin", "chdy", "ain", "qokeey", "lchedy", "chckhy"):
        tags.append(f"WORD_{cur_w}")
    if cur_w.startswith("qo"):
        tags.append("PREV_P:qo")
    if cur_w.endswith("m"):
        tags.append("SUF:-m")
    elif cur_w.endswith(("aiin", "ain", "in")):
        tags.append("SUF:-in")
    elif cur_w.endswith("al"):
        tags.append("SUF:-al")
    elif cur_w.endswith("ol"):
        tags.append("SUF:-ol")
    elif cur_w.endswith(("or", "ar")):
        tags.append("SUF:-or/ar")
    elif cur_w.endswith("edy"):
        tags.append("SUF:-edy")
    elif cur_w.endswith("ey"):
        tags.append("SUF:-ey")
    elif cur_w.endswith("y"):
        tags.append("SUF:-y_other")
    return tags


def _cross_triggers(end_w: str) -> list[str]:
    tags = []
    if end_w in L_POST:
        tags.append("XLINE_L_POST")
    if end_w.endswith("m"):
        tags.append("XLINE_SUF:-m")
    elif end_w.endswith(("aiin", "ain", "in")):
        tags.append("XLINE_SUF:-in")
    elif end_w.endswith(("al", "ol")):
        tags.append("XLINE_SUF:-al/ol")
    elif end_w.endswith("edy"):
        tags.append("XLINE_SUF:-edy")
    elif end_w.endswith("ey"):
        tags.append("XLINE_SUF:-ey")
    return tags


def _eval_corpus(fol_lines: dict[str, list[list[str]]]) -> dict:
    # Inline pairs: (prev_w, cur_w, next_w)
    in_tot = 0
    in_qo = 0
    in_counts = defaultdict(lambda: [0, 0])  # [n_qo, n_tot]

    xl_tot = 0
    xl_qo = 0
    xl_counts = defaultdict(lambda: [0, 0])

    for fol, lines in fol_lines.items():
        for li, ws in enumerate(lines):
            L = len(ws)
            for i in range(L - 1):
                nxt_qo = 1 if ws[i + 1].startswith("qo") else 0
                in_tot += 1
                in_qo += nxt_qo
                prev_w = ws[i - 1] if i > 0 else None
                for tg in _inline_triggers(prev_w, ws[i]):
                    in_counts[tg][0] += nxt_qo
                    in_counts[tg][1] += 1
            if li + 1 < len(lines) and L >= 2 and len(lines[li + 1]) >= 2:
                nxt_qo = 1 if lines[li + 1][0].startswith("qo") else 0
                xl_tot += 1
                xl_qo += nxt_qo
                for tg in _cross_triggers(ws[-1]):
                    xl_counts[tg][0] += nxt_qo
                    xl_counts[tg][1] += 1

    def _summarize(counts: dict, tot_n: int, tot_q: int) -> list[dict]:
        rows = []
        bg_rate = tot_q / max(tot_n, 1)
        for tg, (q, n) in sorted(counts.items()):
            if n < 20:
                continue
            a, b = q, n - q
            c, d = tot_q - q, (tot_n - n) - (tot_q - q)
            orv, pv = fisher_exact([[a, b], [c, d]])
            lor = math.log2(((a + 0.5) / (n + 1.0)) / ((c + 0.5) / (max(tot_n - n, 0) + 1.0)))
            rows.append({
                "trigger": tg,
                "n_next": n,
                "n_qo": q,
                "qo_pct": round(100.0 * q / n, 2),
                "bg_qo_pct": round(100.0 * bg_rate, 2),
                "fisher_or": round(float(orv), 3),
                "log2_or": round(lor, 3),
                "fisher_p": float(f"{pv:.3e}"),
            })
        return sorted(rows, key=lambda x: x["log2_or"])

    in_rows = _summarize(in_counts, in_tot, in_qo)
    xl_rows = _summarize(xl_counts, xl_tot, xl_qo)

    # Direct ablation: INLINE_RL_PHRASE vs INLINE_L_POST_STANDALONE
    rl_q, rl_n = in_counts["INLINE_RL_PHRASE"]
    st_q, st_n = in_counts["INLINE_L_POST_STANDALONE"]
    if rl_n > 0 and st_n > 0:
        ab_or, ab_p = fisher_exact([[rl_q, rl_n - rl_q], [st_q, st_n - st_q]])
    else:
        ab_or, ab_p = 1.0, 1.0

    return {
        "inline_baseline_qo_pct": round(100.0 * in_qo / max(in_tot, 1), 2),
        "inline_n_bigrams": in_tot,
        "crossline_baseline_qo_pct": round(100.0 * xl_qo / max(xl_tot, 1), 2),
        "crossline_n_breaks": xl_tot,
        "direct_ablation_RL_vs_standalone_L_POST": {
            "RL_qo_pct": round(100.0 * rl_q / max(rl_n, 1), 2),
            "RL_n": rl_n,
            "standalone_L_POST_qo_pct": round(100.0 * st_q / max(st_n, 1), 2),
            "standalone_L_POST_n": st_n,
            "fisher_or": round(float(ab_or), 3),
            "fisher_p": float(f"{ab_p:.3e}"),
        },
        "inline_triggers": in_rows,
        "crossline_triggers": xl_rows,
    }


def run_exp608() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_all = defaultdict(list)
    fol_odd = defaultdict(list)
    fol_even = defaultdict(list)
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3 or str(ln.language) != "B":
            continue
        ws = [t.word for t in ln.tokens]
        fol_all[ln.folio].append(ws)
        if _fnum(ln.folio) % 2 == 1:
            fol_odd[ln.folio].append(ws)
        else:
            fol_even[ln.folio].append(ws)

    full = _eval_corpus(fol_all)
    odd = _eval_corpus(fol_odd)
    even = _eval_corpus(fol_even)

    # Shuffled negative control (within-line word order shuffled)
    rng = random.Random(42)
    fol_shuf = {
        fol: [rng.sample(ws, len(ws)) for ws in lns]
        for fol, lns in fol_all.items()
    }
    shuf = _eval_corpus(fol_shuf)

    # Blind Odd->Even replication across all shared triggers (inline + crossline)
    mo = {r["trigger"]: r["log2_or"] for r in odd["inline_triggers"] + odd["crossline_triggers"]}
    me = {r["trigger"]: r["log2_or"] for r in even["inline_triggers"] + even["crossline_triggers"]}
    common = sorted(set(mo) & set(me))
    r_oe, p_oe = spearmanr([mo[k] for k in common], [me[k] for k in common])

    shuf_rl = next((r for r in shuf["inline_triggers"] if r["trigger"] == "INLINE_RL_PHRASE"), {})
    shuf_st = next((r for r in shuf["inline_triggers"] if r["trigger"] == "INLINE_L_POST_STANDALONE"), {})

    out = {
        "experiment": "Exp608: Unified Currier-B `qo-` Blocker Audit (Inline `[R+L]` vs Standalone `L_POST` vs Suffixes vs Cross-Line `-m`)",
        "full_currier_b": full,
        "blind_odd_vs_even_trigger_profile_replication": {
            "n_common_triggers": len(common),
            "spearman_r": round(float(r_oe), 4),
            "spearman_p": float(f"{p_oe:.3e}"),
        },
        "shuffled_negative_control": {
            "INLINE_RL_PHRASE": shuf_rl,
            "INLINE_L_POST_STANDALONE": shuf_st,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp608()
