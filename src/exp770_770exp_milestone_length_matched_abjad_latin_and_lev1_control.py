#!/usr/bin/env python3
"""
Exp770 (Solid 1 — 770-Experiment Milestone): Length-Matched Abjad Latin &
Strict Lev<=1 Control for Exp769's Whole-MS S3 (Lev>2) Lexicon Collapse
=========================================================================
Exp769 found that 90.9% of MS 408 peeled content stems sit inside Top-100 +
Lev<=2, leaving S3 (Lev>2) at 9.1% share, 11.7% LOFO (<20% chance) & 0.28%
repeat vs raw Latin S3 at 63.5% share, 100% LOFO & 6.90% repeat.

Here we rigorously eliminate the string-length confound via 2 controls:
  Control A (Full Unpeeled MS 408 Words vs Shorter Abjad Latin & Trunc-5 Latin):
    MS 408 unpeeled words average ~5.1c, LONGER than Abjad Latin (~4.3c) and
    Trunc-5 Latin (~4.4c), so any Lev<=2 advantage is stacked AGAINST MS 408!
  Control B (Strict Lev<=1 vs Lev>1 on Peeled MS 408 Stems vs Abjad Latin):
    Even tightening the radius to a single-character edit (Lev<=1), compare S3
    share, LOFO accuracy, and within-folio repeat rate!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev
from exp769_whole_ms_nontop100_orthodist_topic_and_latin_control import lofo_centroid_acc


def to_abjad(w: str) -> str:
    s = "".join(ch for ch in w.lower() if ch not in "aeiou")
    return s if len(s) >= 3 else ""


def analyze_radius(docs: list[tuple[str, list[str]]], radius: int) -> dict:
    all_cnt = Counter(w for _, ws in docs for w in ws if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100_list = [w for w, _ in all_cnt.most_common(100)]
    top100_set = set(top100_list)

    cat = {}
    lens = []
    for s, c in all_cnt.items():
        if s in top30 or len(s) < 3:
            continue
        lens.extend([len(s)] * c)
        if s in top100_set:
            cat[s] = "S1_Ranks31_100"
        elif any(lev(s, t) <= radius for t in top100_list):
            cat[s] = f"S2_LevLE{radius}"
        else:
            cat[s] = f"S3_LevGT{radius}"

    tot_toks = sum(1 for _, ws in docs for w in ws if w in cat)
    out = {"mean_len": round(float(np.mean(lens)), 2), "n_folios": len(docs), "strata": {}}
    for st in ("S1_Ranks31_100", f"S2_LevLE{radius}", f"S3_LevGT{radius}"):
        fol_cnts = []
        st_toks = rep_types = tot_types = 0
        for sec, ws in docs:
            c = Counter(w for w in ws if cat.get(w) == st)
            fol_cnts.append((sec, c))
            st_toks += sum(c.values())
            tot_types += len(c)
            rep_types += sum(1 for v in c.values() if v >= 2)
        out["strata"][st] = {
            "share_pct": round(100.0 * st_toks / max(tot_toks, 1), 2),
            "lofo_pct": lofo_centroid_acc(fol_cnts),
            "folrep_pct": round(100.0 * rep_types / max(tot_types, 1), 2),
        }
    return out


def run_exp770() -> dict:
    print("=== Exp770 (770-Exp Milestone): Length-Matched Abjad Latin & Lev<=1 Control ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    fol_raw = defaultdict(list)
    fol_peel = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                for t in r.tokens:
                    fol_raw[r.folio].append(t.word)
                    fol_peel[r.folio].append(ms_split(t.word)[0])

    ms_raw_docs = [(fol_sec[f], fol_raw[f]) for f in sorted(fol_raw.keys()) if len(fol_raw[f]) >= 40]
    ms_peel_docs = [(fol_sec[f], fol_peel[f]) for f in sorted(fol_peel.keys()) if len(fol_peel[f]) >= 40]

    lat_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_ws = [w.lower() for w in lat_json["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apicius_ws = [w.lower() for w in lat_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    celsus_ws = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]

    abj_docs, trunc5_docs = [], []
    for sec, ws in [("Macer", macer_ws), ("Apicius", apicius_ws), ("Celsus", celsus_ws)]:
        abj = [to_abjad(w) for w in ws if to_abjad(w)]
        tr5 = [w[:5] for w in ws if len(w) >= 3]
        for i in range(0, min(len(abj) - 160, 50 * 160), 160):
            abj_docs.append((sec, abj[i : i + 160]))
        for i in range(0, min(len(tr5) - 160, 50 * 160), 160):
            trunc5_docs.append((sec, tr5[i : i + 160]))

    res_ctrlA = {
        "MS408_RawWords_r2": analyze_radius(ms_raw_docs, radius=2),
        "Latin_Abjad_r2": analyze_radius(abj_docs, radius=2),
        "Latin_Trunc5_r2": analyze_radius(trunc5_docs, radius=2),
    }
    res_ctrlB = {
        "MS408_Peeled_r1": analyze_radius(ms_peel_docs, radius=1),
        "MS408_RawWords_r1": analyze_radius(ms_raw_docs, radius=1),
        "Latin_Abjad_r1": analyze_radius(abj_docs, radius=1),
    }

    print("  --- Control A: Radius Lev<=2 (Full Unpeeled MS 408 vs SHORTER Abjad & Trunc-5 Latin) ---")
    for k, v in res_ctrlA.items():
        s3 = v["strata"]["S3_LevGT2"]
        print(f"    {k:20s} (mean len={v['mean_len']:.2f}c): S3 share={s3['share_pct']:5.1f}% | LOFO={s3['lofo_pct']:5.1f}% | FolRep={s3['folrep_pct']:5.2f}%")

    print("  --- Control B: Strict Radius Lev<=1 (Single-Char Edit from Top-100) ---")
    for k, v in res_ctrlB.items():
        s3 = v["strata"]["S3_LevGT1"]
        print(f"    {k:20s} (mean len={v['mean_len']:.2f}c): S3 share={s3['share_pct']:5.1f}% | LOFO={s3['lofo_pct']:5.1f}% | FolRep={s3['folrep_pct']:5.2f}%")

    res = {
        "experiment": "Exp770_770Exp_Milestone_Length_Matched_Abjad_Latin_and_Lev1_Control",
        "control_A_radius2_length_matched": res_ctrlA,
        "control_B_radius1_strict": res_ctrlB,
        "summary": {
            "ms408_raw_r2_share": res_ctrlA["MS408_RawWords_r2"]["strata"]["S3_LevGT2"]["share_pct"],
            "ms408_raw_r2_lofo": res_ctrlA["MS408_RawWords_r2"]["strata"]["S3_LevGT2"]["lofo_pct"],
            "ms408_raw_r2_folrep": res_ctrlA["MS408_RawWords_r2"]["strata"]["S3_LevGT2"]["folrep_pct"],
            "abjad_r2_share": res_ctrlA["Latin_Abjad_r2"]["strata"]["S3_LevGT2"]["share_pct"],
            "abjad_r2_lofo": res_ctrlA["Latin_Abjad_r2"]["strata"]["S3_LevGT2"]["lofo_pct"],
            "abjad_r2_folrep": res_ctrlA["Latin_Abjad_r2"]["strata"]["S3_LevGT2"]["folrep_pct"],
            "ms408_peel_r1_lofo": res_ctrlB["MS408_Peeled_r1"]["strata"]["S3_LevGT1"]["lofo_pct"],
            "abjad_r1_lofo": res_ctrlB["Latin_Abjad_r1"]["strata"]["S3_LevGT1"]["lofo_pct"],
        },
    }
    out = ROOT / "results/exp770_770exp_milestone_length_matched_abjad_latin_and_lev1_control.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp770()
