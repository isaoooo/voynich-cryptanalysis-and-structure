#!/usr/bin/env python3
"""
Exp571 (External Physical-Anchor Probe / 勝負手 — Zodiac Solstice Suffix Shift & Pharma @Lf -y vs -ol/-or Prose Transfer):

Prior-check context (src/check_prior_experiments.py):
  - Attacks W3 (confronting suffix roles with physical diagram anchors while avoiding Exp475's
    already-falsified Pharma shelf-tier null).
  - Exp568 Part B proved that physical object labels surge in `-y` (Pharma @Lc jars 100%, Zodiac @Lz 66%,
    Pharma @Lf plants 54%, Balneo @Ln 50%) while `-ol/-or` concentrates specifically in Pharma @Lf plants (42%).
  - Exp327/485 proved Zodiac `@Lz` labels flip vowels `V:a <-> V:e` across the Solstice boundary.

Two Direct Physical-Anchor Tests:
  1. Part A — Zodiac 12-Month Solstice Cycle (`@Lz` labels across `f70v2`–`f73v`):
     Does the `-y` vs `-ey/-edy` vs `-ol/-or` suffix distribution on Zodiac `@Lz` nymph labels shift
     between Pre-Solstice (Pisces–Gemini) vs Post-Solstice (Cancer–Sagittarius), and is it independent
     of the `V:a <-> V:e` solstice flip?
  2. Part B — Pharma `@Lf` Plant-Part Labels (`Lf_Y` `-y` vs `Lf_OLOR` `-ol/-or`) Transfer to Prose:
     When `@Lf` plant-part labels reappear in Q20 Recipes or Herbal-A Prose (exact word OR stem match),
     do `Lf_Y` (`-y`) vs `Lf_OLOR` (`-ol/-or`) labels differ in (a) transfer rate into Q20/Herbal-A
     and (b) their syntactic line position inside Q20/Herbal-A prose (Mann-Whitney U + Odd/Even)?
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
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp571_physical_label_suffixes_zodiac_solstice_and_pharma_prose_transfer.json"
SUFS6 = ["edy", "ey", "in", "or", "ol", "y"]

PRE_SOLSTICE = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2"}
POST_SOLSTICE = {"f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"}


def _split_stem_suf(w: str) -> tuple[str, str]:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return w[:-len(s)], (s if s in SUFS6 else "other")
    return w, "other"


def run_exp571() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Part A: Zodiac @Lz labels by Pre vs Post Solstice
    zod_pre, zod_post = Counter(), Counter()
    # Part B: Pharma @Lf labels split into Lf_Y vs Lf_OLOR
    lf_y_words, lf_olor_words = set(), set()
    lf_y_stems, lf_olor_stems = set(), set()

    # Collect Q20 and Herbal-A prose word positions & frequencies
    q20_word_pos = defaultdict(list)
    q20_stem_pos = defaultdict(list)
    ha_word_pos = defaultdict(list)
    ha_stem_pos = defaultdict(list)
    q20_word_odd = defaultdict(list)
    q20_word_evn = defaultdict(list)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        sec = ln.section
        fol = ln.folio
        if "L" in lt:
            if sec == "Z":
                for t in ln.tokens:
                    _, sf = _split_stem_suf(t.word)
                    if sf in SUFS6:
                        if fol in PRE_SOLSTICE:
                            zod_pre[sf] += 1
                        elif fol in POST_SOLSTICE:
                            zod_post[sf] += 1
            elif sec == "P" and ("Lf" in lt or "Lp" in lt):
                for t in ln.tokens:
                    st, sf = _split_stem_suf(t.word)
                    if sf == "y":
                        lf_y_words.add(t.word)
                        lf_y_stems.add(st)
                    elif sf in ("ol", "or"):
                        lf_olor_words.add(t.word)
                        lf_olor_stems.add(st)
        elif "P" in lt and len(ln.tokens) >= 3:
            words = [t.word for t in ln.tokens]
            L = len(words)
            odd = _fnum(fol) % 2 == 1
            if sec == "S":
                for i, w in enumerate(words):
                    p = i / max(L - 1, 1)
                    st, _ = _split_stem_suf(w)
                    q20_word_pos[w].append(p)
                    q20_stem_pos[st].append(p)
                    (q20_word_odd if odd else q20_word_evn)[w].append(p)
            elif sec == "H" and str(ln.language) == "A":
                for i, w in enumerate(words):
                    p = i / max(L - 1, 1)
                    st, _ = _split_stem_suf(w)
                    ha_word_pos[w].append(p)
                    ha_stem_pos[st].append(p)

    # Part A stats: Zodiac Pre vs Post Solstice
    mat_z = np.array([[zod_pre[s] for s in SUFS6], [zod_post[s] for s in SUFS6]], dtype=float)
    chi2_z, p_z, _, _ = chi2_contingency(mat_z + 0.5)
    # Focused Fisher: -y vs (-ey + -edy) Pre vs Post Solstice
    pre_y, pre_ee = zod_pre["y"], zod_pre["ey"] + zod_pre["edy"]
    post_y, post_ee = zod_post["y"], zod_post["ey"] + zod_post["edy"]
    or_zy, p_zy = fisher_exact([[pre_y, pre_ee], [post_y, post_ee]])

    # Part B stats: Pharma @Lf_Y vs @Lf_OLOR transfer into Q20 and Herbal-A
    # Exclude overlap stems/words if any
    lf_y_in_q20 = sum(1 for w in lf_y_words if w in q20_word_pos)
    lf_ol_in_q20 = sum(1 for w in lf_olor_words if w in q20_word_pos)
    or_q20_tr, p_q20_tr = fisher_exact([
        [lf_y_in_q20, len(lf_y_words) - lf_y_in_q20],
        [lf_ol_in_q20, len(lf_olor_words) - lf_ol_in_q20],
    ])

    lf_y_in_ha = sum(1 for w in lf_y_words if w in ha_word_pos)
    lf_ol_in_ha = sum(1 for w in lf_olor_words if w in ha_word_pos)
    or_ha_tr, p_ha_tr = fisher_exact([
        [lf_y_in_ha, len(lf_y_words) - lf_y_in_ha],
        [lf_ol_in_ha, len(lf_olor_words) - lf_ol_in_ha],
    ])

    # Syntactic line position of transferred Lf_Y vs Lf_OLOR exact words in Q20 & Herbal-A
    pos_q20_y = [p for w in lf_y_words for p in q20_word_pos.get(w, [])]
    pos_q20_ol = [p for w in lf_olor_words for p in q20_word_pos.get(w, [])]
    _, p_q20_pos = mannwhitneyu(pos_q20_y, pos_q20_ol) if pos_q20_y and pos_q20_ol else (0, 1.0)

    pos_q20_y_odd = [p for w in lf_y_words for p in q20_word_odd.get(w, [])]
    pos_q20_ol_odd = [p for w in lf_olor_words for p in q20_word_odd.get(w, [])]
    pos_q20_y_evn = [p for w in lf_y_words for p in q20_word_evn.get(w, [])]
    pos_q20_ol_evn = [p for w in lf_olor_words for p in q20_word_evn.get(w, [])]
    _, p_q20_pos_odd = mannwhitneyu(pos_q20_y_odd, pos_q20_ol_odd) if pos_q20_y_odd and pos_q20_ol_odd else (0, 1.0)
    _, p_q20_pos_evn = mannwhitneyu(pos_q20_y_evn, pos_q20_ol_evn) if pos_q20_y_evn and pos_q20_ol_evn else (0, 1.0)

    pos_ha_y = [p for w in lf_y_words for p in ha_word_pos.get(w, [])]
    pos_ha_ol = [p for w in lf_olor_words for p in ha_word_pos.get(w, [])]
    _, p_ha_pos = mannwhitneyu(pos_ha_y, pos_ha_ol) if pos_ha_y and pos_ha_ol else (0, 1.0)

    def _pcts(c: Counter) -> dict:
        tot = max(sum(c.values()), 1)
        return {s: round(100.0 * c[s] / tot, 1) for s in SUFS6}

    out = {
        "experiment": "Exp571 (External Physical-Anchor Probe): Zodiac Solstice Suffix Shift & Pharma @Lf -y vs -ol/-or Prose Transfer",
        "part_a_zodiac_solstice_6suffix": {
            "pre_solstice_n": sum(zod_pre.values()),
            "post_solstice_n": sum(zod_post.values()),
            "pre_solstice_pcts": _pcts(zod_pre),
            "post_solstice_pcts": _pcts(zod_post),
            "chi2_6suffix": round(float(chi2_z), 2),
            "chi2_p": float(f"{p_z:.3e}"),
            "y_vs_edyey_pre_vs_post_or": round(float(or_zy), 3),
            "y_vs_edyey_pre_vs_post_p": float(f"{p_zy:.3e}"),
        },
        "part_b_pharma_lf_y_vs_olor_prose_transfer": {
            "n_lf_y_types": len(lf_y_words),
            "n_lf_olor_types": len(lf_olor_words),
            "q20_transfer_y_pct": round(100.0 * lf_y_in_q20 / max(len(lf_y_words), 1), 1),
            "q20_transfer_olor_pct": round(100.0 * lf_ol_in_q20 / max(len(lf_olor_words), 1), 1),
            "q20_transfer_fisher_or": round(float(or_q20_tr), 3),
            "q20_transfer_fisher_p": float(f"{p_q20_tr:.3e}"),
            "herbalA_transfer_y_pct": round(100.0 * lf_y_in_ha / max(len(lf_y_words), 1), 1),
            "herbalA_transfer_olor_pct": round(100.0 * lf_ol_in_ha / max(len(lf_olor_words), 1), 1),
            "herbalA_transfer_fisher_or": round(float(or_ha_tr), 3),
            "herbalA_transfer_fisher_p": float(f"{p_ha_tr:.3e}"),
            "q20_line_pos_lf_y_mean": round(float(np.mean(pos_q20_y)), 4) if pos_q20_y else None,
            "q20_line_pos_lf_olor_mean": round(float(np.mean(pos_q20_ol)), 4) if pos_q20_ol else None,
            "q20_line_pos_n_y_ol": [len(pos_q20_y), len(pos_q20_ol)],
            "q20_line_pos_mwu_p": float(f"{p_q20_pos:.3e}"),
            "q20_line_pos_odd_y_vs_ol": [round(float(np.mean(pos_q20_y_odd)), 4), round(float(np.mean(pos_q20_ol_odd)), 4)],
            "q20_line_pos_odd_p": float(f"{p_q20_pos_odd:.3e}"),
            "q20_line_pos_even_y_vs_ol": [round(float(np.mean(pos_q20_y_evn)), 4), round(float(np.mean(pos_q20_ol_evn)), 4)],
            "q20_line_pos_even_p": float(f"{p_q20_pos_evn:.3e}"),
            "herbalA_line_pos_lf_y_mean": round(float(np.mean(pos_ha_y)), 4) if pos_ha_y else None,
            "herbalA_line_pos_lf_olor_mean": round(float(np.mean(pos_ha_ol)), 4) if pos_ha_ol else None,
            "herbalA_line_pos_n_y_ol": [len(pos_ha_y), len(pos_ha_ol)],
            "herbalA_line_pos_mwu_p": float(f"{p_ha_pos:.3e}"),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp571 Part A (Zodiac Solstice): Pre (n={sum(zod_pre.values())}) {_pcts(zod_pre)} vs Post (n={sum(zod_post.values())}) {_pcts(zod_post)}")
    print(f"  6-suffix chi2={chi2_z:.2f} (p={p_z:.3e}) | -y vs -edy/-ey Pre vs Post OR={or_zy:.3f} (p={p_zy:.3e})")
    print(f"Exp571 Part B (Pharma @Lf -y vs -ol/-or transfer):")
    print(f"  Q20 transfer : Lf_Y {lf_y_in_q20}/{len(lf_y_words)} ({out['part_b_pharma_lf_y_vs_olor_prose_transfer']['q20_transfer_y_pct']}%) vs Lf_OLOR {lf_ol_in_q20}/{len(lf_olor_words)} ({out['part_b_pharma_lf_y_vs_olor_prose_transfer']['q20_transfer_olor_pct']}%) | OR={or_q20_tr:.2f} (p={p_q20_tr:.2e})")
    print(f"  HerbA transf : Lf_Y {lf_y_in_ha}/{len(lf_y_words)} ({out['part_b_pharma_lf_y_vs_olor_prose_transfer']['herbalA_transfer_y_pct']}%) vs Lf_OLOR {lf_ol_in_ha}/{len(lf_olor_words)} ({out['part_b_pharma_lf_y_vs_olor_prose_transfer']['herbalA_transfer_olor_pct']}%) | OR={or_ha_tr:.2f} (p={p_ha_tr:.2e})")
    print(f"  Q20 line pos : Lf_Y {out['part_b_pharma_lf_y_vs_olor_prose_transfer']['q20_line_pos_lf_y_mean']} (n={len(pos_q20_y)}) vs Lf_OLOR {out['part_b_pharma_lf_y_vs_olor_prose_transfer']['q20_line_pos_lf_olor_mean']} (n={len(pos_q20_ol)}) | p={p_q20_pos:.2e} (Odd p={p_q20_pos_odd:.2e}, Even p={p_q20_pos_evn:.2e})")
    print(f"  HerbA pos    : Lf_Y {out['part_b_pharma_lf_y_vs_olor_prose_transfer']['herbalA_line_pos_lf_y_mean']} (n={len(pos_ha_y)}) vs Lf_OLOR {out['part_b_pharma_lf_y_vs_olor_prose_transfer']['herbalA_line_pos_lf_olor_mean']} (n={len(pos_ha_ol)}) | p={p_ha_pos:.2e}")
    return out


if __name__ == "__main__":
    run_exp571()
