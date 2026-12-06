#!/usr/bin/env python3
"""
Exp631 (Physical-Anchor Confrontation / 勝負手):
Same-Page Scribe-2 Balneo Physical-Object Dissection — Water-Tubes/Pipes (`Lt`, `S:ol/al = 33.9%`)
vs Nymphs (`Ln`, `18.8%`) vs Balneo Prose (`17.4%`), Exact `-ol` vs `-al` Split,
Same-Stem Suffix Switching (`X+ol/al` vs `X+edy`), and Prose Line-Slot Tracking!

Prior-check context (src/check_prior_experiments.py):
  - Explicitly accounts for Exp305's 5-slot LOFO null (p=0.311) between Ln and Lt, and targets
    the specific morphological outlier uncovered in Exp628: on the EXACT same Scribe-2 Balneo
    pages, `Lt` Water-Tubes surge to `33.93% S:ol/al` (2x Balneo prose 17.39%).
  - Tests:
      1. Exact Fisher enrichment of `S:ol/al`, `-ol`, and `-al` in `Lt` Tubes vs Balneo Prose
         AND `Lt` Tubes vs `Ln` Nymphs.
      2. Exact vocabulary overlap & peeled-stem suffix switching between `Lt`/`Ln` and Balneo prose.
      3. Relative line position (`0.0..1.0`) and `Comm B` line preference of `Lt` words vs `Ln`
         words when they appear inside Balneo and Q20 prose!
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp621_two_register_line_score_autocorrelation_and_continuing_m_flip import _reg_score_morph

OUT_JSON = ROOT / "results" / "exp631_balneo_tubes_Lt_vs_nymphs_Ln_same_page_olal_and_stem_switch_audit.json"


def _strip_olal(w: str) -> str:
    for suf in ("ol", "al", "or", "ar", "edy", "ey", "aiin", "ain", "in", "y"):
        if w.endswith(suf) and len(w) > len(suf) + 1:
            return w[:-len(suf)]
    return w


def run_exp631() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    lt_words, ln_words = [], []
    bal_lines, q20_lines = [], []

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if "L" in lt and lt.endswith("Lt"):
            lt_words.extend(ws)
        elif "L" in lt and lt.endswith("Ln"):
            ln_words.extend(ws)
        elif "P" in lt and str(ln.language) == "B":
            if ln.section == "B":
                bal_lines.append(ws)
            elif ln.section == "S":
                q20_lines.append(ws)

    bal_prose = [w for ws in bal_lines for w in ws]

    def _suf_test(w1: list[str], w2: list[str], pred) -> dict:
        a = sum(1 for w in w1 if pred(w))
        b = len(w1) - a
        c = sum(1 for w in w2 if pred(w))
        d = len(w2) - c
        orv, pv = fisher_exact([[a, b], [c, d]])
        return {
            "n1": len(w1), "pct1": round(100.0 * a / max(len(w1), 1), 2),
            "n2": len(w2), "pct2": round(100.0 * c / max(len(w2), 1), 2),
            "fisher_or": round(float(orv), 3),
            "fisher_p": float(f"{pv:.3e}"),
        }

    # 1. Exact -ol/al, -ol, -al tests
    suffix_tests = {
        "Lt_vs_BalneoProse_S_ol_al": _suf_test(lt_words, bal_prose, lambda w: w.endswith(("ol", "al"))),
        "Lt_vs_BalneoProse_S_ol_only": _suf_test(lt_words, bal_prose, lambda w: w.endswith("ol")),
        "Lt_vs_BalneoProse_S_al_only": _suf_test(lt_words, bal_prose, lambda w: w.endswith("al")),
        "Lt_vs_Ln_S_ol_al": _suf_test(lt_words, ln_words, lambda w: w.endswith(("ol", "al"))),
        "Lt_vs_Ln_S_ol_only": _suf_test(lt_words, ln_words, lambda w: w.endswith("ol")),
        "Ln_vs_BalneoProse_S_ol_al": _suf_test(ln_words, bal_prose, lambda w: w.endswith(("ol", "al"))),
    }

    # 2. Exact word & stem overlap with Balneo prose + same-stem suffix switching
    bal_cnt = Counter(bal_prose)
    lt_set, ln_set = set(lt_words), set(ln_words)
    lt_in_bal = [w for w in lt_words if w in bal_cnt]
    ln_in_bal = [w for w in ln_words if w in bal_cnt]

    # Check stems of Lt -ol/al words in Balneo prose
    lt_olal_words = sorted({w for w in lt_words if w.endswith(("ol", "al"))})
    stem_switches = []
    for w in lt_olal_words:
        st = _strip_olal(w)
        if len(st) < 2:
            continue
        prose_edy = bal_cnt.get(st + "edy", 0)
        prose_ey = bal_cnt.get(st + "ey", 0)
        prose_exact = bal_cnt.get(w, 0)
        if prose_edy > 0 or prose_ey > 0 or prose_exact > 0:
            stem_switches.append({
                "lt_word": w,
                "stem": st,
                "balneo_prose_exact": prose_exact,
                "balneo_prose_stem_plus_edy": prose_edy,
                "balneo_prose_stem_plus_ey": prose_ey,
            })

    # 3. Prose line-slot position & Comm B line preference of Lt vs Ln words in Balneo + Q20 prose
    def _track_in_prose(lines: list[list[str]], target_set: set[str]) -> dict:
        pos_t, pos_bg = [], []
        reg_t, reg_bg = [], []
        for ws in lines:
            L = len(ws)
            if L < 3:
                continue
            r_line = _reg_score_morph(ws)
            for i, w in enumerate(ws):
                rp = i / (L - 1)
                if w in target_set:
                    pos_t.append(rp)
                    reg_t.append(r_line)
                else:
                    pos_bg.append(rp)
                    reg_bg.append(r_line)
        p_pos = float(mannwhitneyu(pos_t, pos_bg, alternative="two-sided").pvalue) if len(pos_t) >= 5 else 1.0
        p_reg = float(mannwhitneyu(reg_t, reg_bg, alternative="two-sided").pvalue) if len(reg_t) >= 5 else 1.0
        return {
            "n_occ": len(pos_t),
            "mean_line_pos": round(float(np.mean(pos_t)), 4) if pos_t else 0.0,
            "bg_line_pos": round(float(np.mean(pos_bg)), 4) if pos_bg else 0.0,
            "pos_mwu_p": float(f"{p_pos:.3e}"),
            "mean_host_line_reg": round(float(np.mean(reg_t)), 4) if reg_t else 0.0,
            "bg_host_line_reg": round(float(np.mean(reg_bg)), 4) if reg_bg else 0.0,
            "host_reg_mwu_p": float(f"{p_reg:.3e}"),
        }

    out = {
        "experiment": "Exp631 (Physical-Anchor Confrontation): Same-Page Scribe-2 Balneo Water-Tubes (`Lt`) vs Nymphs (`Ln`) `S:ol/al` & Stem-Switch Audit",
        "counts": {
            "Lt_tokens": len(lt_words),
            "Lt_unique": len(lt_set),
            "Lt_exact_match_in_balneo_prose_pct": round(100.0 * len(lt_in_bal) / max(len(lt_words), 1), 2),
            "Ln_tokens": len(ln_words),
            "Ln_unique": len(ln_set),
            "Ln_exact_match_in_balneo_prose_pct": round(100.0 * len(ln_in_bal) / max(len(ln_words), 1), 2),
        },
        "suffix_enrichment_tests": suffix_tests,
        "lt_olal_words_list": lt_olal_words,
        "lt_olal_same_stem_switches_in_balneo_prose": stem_switches,
        "prose_tracking_in_balneo": {
            "Lt_words_in_Balneo_prose": _track_in_prose(bal_lines, lt_set),
            "Ln_words_in_Balneo_prose": _track_in_prose(bal_lines, ln_set),
        },
        "prose_tracking_in_q20": {
            "Lt_words_in_Q20_prose": _track_in_prose(q20_lines, lt_set),
            "Ln_words_in_Q20_prose": _track_in_prose(q20_lines, ln_set),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp631()
