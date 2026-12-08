#!/usr/bin/env python3
"""
Exp1087 (Layer-4 Direct Diagnostic — Herbal-A Frequency/Hapax Asymmetry Trap Audit & Pure-Interior
1st-Half [Morphology] -> 2nd-Half [Uses] Shift vs Real Herbals, Naibbe & Self-Citation):
Directly resolves the two open questions raised by Exp1084:
  Part A (Defeating the Frequency/Hapax Asymmetry Trap in Herbal-A Re-Mention):
    In Exp1084, Herbal-A's P0 and Top-3 TF-IDF 2nd-half re-mention fell to 0.08x-0.55x of unmatched
    random body words. Here we test whether that deficit is a frequency/hapax selection artifact
    (TF-IDF/P0 picking rare/hapax words while random body picks high-frequency words) or a true
    anti-repetition constraint by comparing against a STRICTLY corpus-frequency-matched, non-hapax
    (freq >= 2) random body baseline across Raw Word, Gallows-Stripped P0, and No-a/e Skeleton.
  Part B (Pure-Interior 1st-Half vs 2nd-Half Lexical Shift Showdown):
    Excludes Line-1/P0 AND Final-Line (or first/last 15% tokens) to test whether Herbal-A exhibits
    the classic herbal progression (morphology/habitat in 1st half -> medicinal uses in 2nd half)
    compared side-by-side against:
      - Real Herbals: Shennong Bencao Jing, Bencao Gangmu, Celsus Book V,
      - Non-Herbal / Generative Controls: Greshko Naibbe (Herbal-A template) & Timm-Schinner Self-Citation.
Graceful fallback if local_data/corpora_full/ is absent.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1085_stars_q20_recipe_paragraph_remention_and_first_vs_second_half_shift_vs_real_recipes import eval_recipe_collection
from exp1084_herbalA_headword_plant_name_remention_and_recipe_citation_vs_real_herbals import parse_chinese_bencao, parse_celsus_xml_chapters


def run_exp1087() -> dict:
    print("=== Exp1087 (Layer-4 Diagnostic): Herbal-A Freq-Matched Non-Hapax Re-Mention & Pure-Interior 1st->2nd Shift ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def peel_no_ae(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        sk = re.sub(r"[ae]", "", st if st else w)
        return sk if sk else "<V>"

    def strip_gal(w: str) -> str:
        return w[1:] if len(w) >= 3 and w[0] in ("p", "f", "t", "k") else w

    # Group Herbal-A folios preserving line boundaries
    ha_fol_lines = defaultdict(list)
    for r in lines:
        if r.locus_class == "P" and r.section == "H" and r.language == "A":
            ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
            if ws:
                ha_fol_lines[r.folio].append(ws)
    ha_fols = sorted(ha_fol_lines.keys())
    ha_lengths = [sum(len(ln) for ln in ha_fol_lines[f]) for f in ha_fols]

    rng = np.random.default_rng(1087)
    results = {}

    # 1. MS 408 Herbal-A across 3 lexical levels
    for name, xform, gal_strip in [
        ("MS408_HerbalA_RawWord", lambda w: w, False),
        ("MS408_HerbalA_GalStripP0", lambda w: w, True),
        ("MS408_HerbalA_NoAE_Skeleton", peel_no_ae, False),
    ]:
        top_stop = {t for t, _ in Counter(xform(w) for w in all_p_ws).most_common(20)} | {"<V>"}
        docs = []
        for f in ha_fols:
            l_list = ha_fol_lines[f]
            flat = [xform(w) for ln in l_list for w in ln]
            p0 = xform(strip_gal(l_list[0][0]) if gal_strip else l_list[0][0])
            # Pure interior: strictly exclude Line-1 AND Final-Line
            inter = [xform(w) for ln in l_list[1:-1] for w in ln] if len(l_list) >= 3 else []
            docs.append({"p0": p0, "tokens": flat, "interior": inter})
        res = eval_recipe_collection(docs, top_stop, rng)
        results[name] = res
        pa, pb = res["part_a_remention_and_sharing"], res["part_b_pure_interior_1st_vs_2nd_shift"]
        print(
            f"  [{name:30s} n={pa['n_evaluated_paras']:3d}] Raw_Top3={pa['top3_all_vs_rand']['ratio_vs_base']:.2f}x -> "
            f"FreqMatched_NH Top3={pa['top3_nonhapax_vs_freq_matched']['rate_pct']:.1f}% vs {pa['top3_nonhapax_vs_freq_matched']['base_rate_pct']:.1f}% ({pa['top3_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x, p2s={pa['top3_nonhapax_vs_freq_matched']['p_2sided']:.3f}) | "
            f"P0_NH={pa['p0_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x (p2s={pa['p0_nonhapax_vs_freq_matched']['p_2sided']:.3f}) | "
            f"1st->2nd JSD z={pb['jsd_swap_z']:+.2f} (p={pb['jsd_swap_p']:.4f}) CV5={pb['cv5_paired_1st_vs_2nd_acc']*100:.1f}%"
        )

    # 2. Real Historical Herbals from local_data/corpora_full/
    corp_dir = ROOT / "local_data/corpora_full"
    for cname, fname in [("Real_Shennong_Bencao", "shennong_bencao.txt"), ("Real_Bencao_Gangmu", "bencao_gangmu.txt")]:
        fp = corp_dir / fname
        if fp.exists():
            ents = parse_chinese_bencao(fp, max_entries=250)
            all_bg = [t for e in ents for t in e["first_half"] + e["second_half"]]
            stop_cn = {t for t, _ in Counter(all_bg).most_common(30)}
            docs = []
            for e in ents:
                toks = e["first_half"] + e["second_half"]
                k = max(3, int(0.15 * len(toks)))
                docs.append({"p0": e["head_p0"][0], "tokens": toks, "interior": toks[k:-k]})
            res = eval_recipe_collection(docs, stop_cn, rng)
            results[cname] = res
            pa, pb = res["part_a_remention_and_sharing"], res["part_b_pure_interior_1st_vs_2nd_shift"]
            print(
                f"  [{cname:30s} n={pa['n_evaluated_paras']:3d}] FreqMatched_NH Top3={pa['top3_nonhapax_vs_freq_matched']['rate_pct']:.1f}% vs {pa['top3_nonhapax_vs_freq_matched']['base_rate_pct']:.1f}% ({pa['top3_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x) | "
                f"Title_NH={pa['p0_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x | "
                f"1st->2nd JSD z={pb['jsd_swap_z']:+.2f} (p={pb['jsd_swap_p']:.4f}) CV5={pb['cv5_paired_1st_vs_2nd_acc']*100:.1f}%"
            )

    if (corp_dir / "celsus_lat5.xml").exists():
        ch5 = parse_celsus_xml_chapters(corp_dir / "celsus_lat5.xml")
        stop_c5 = {w for w, _ in Counter(w for ch in ch5 for w in ch).most_common(35)}
        docs = []
        for ch in ch5:
            k = max(3, int(0.15 * len(ch)))
            docs.append({"p0": ch[0], "tokens": ch, "interior": ch[k:-k]})
        res = eval_recipe_collection(docs, stop_c5, rng)
        results["Real_Celsus_BookV_Materia"] = res
        pa, pb = res["part_a_remention_and_sharing"], res["part_b_pure_interior_1st_vs_2nd_shift"]
        print(
            f"  [{'Real_Celsus_BookV_Materia':30s} n={pa['n_evaluated_paras']:3d}] FreqMatched_NH Top3={pa['top3_nonhapax_vs_freq_matched']['rate_pct']:.1f}% vs {pa['top3_nonhapax_vs_freq_matched']['base_rate_pct']:.1f}% ({pa['top3_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x) | "
            f"1st->2nd JSD z={pb['jsd_swap_z']:+.2f} (p={pb['jsd_swap_p']:.4f}) CV5={pb['cv5_paired_1st_vs_2nd_acc']*100:.1f}%"
        )

    # 3. Generative / Cipher Controls mapped onto the exact 95-folio Herbal-A length template:
    #    (a) Greshko Naibbe official ciphertext, (b) Timm-Schinner local self-citation generator
    naibbe_p = ROOT / "data/greshko_naibbe/pliny_naibbe_official_ciphertext.txt"
    if not naibbe_p.exists():
        cands = list((ROOT / "data/greshko_naibbe").glob("*.txt"))
        naibbe_p = cands[0] if cands else None
    if naibbe_p and naibbe_p.exists():
        n_ws = re.findall(r"[a-z]+", naibbe_p.read_text(encoding="utf-8", errors="ignore").lower())
        if len(n_ws) >= sum(ha_lengths):
            stop_n = {w for w, _ in Counter(n_ws[:sum(ha_lengths)]).most_common(20)}
            docs, pos = [], 0
            for L in ha_lengths:
                seg = n_ws[pos:pos + L]; pos += L
                k = max(2, int(0.15 * len(seg)))
                docs.append({"p0": seg[0], "tokens": seg, "interior": seg[k:-k]})
            res = eval_recipe_collection(docs, stop_n, rng)
            results["Ctrl_Greshko_Naibbe"] = res
            pa, pb = res["part_a_remention_and_sharing"], res["part_b_pure_interior_1st_vs_2nd_shift"]
            print(
                f"  [{'Ctrl_Greshko_Naibbe':30s} n={pa['n_evaluated_paras']:3d}] FreqMatched_NH Top3={pa['top3_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x (p2s={pa['top3_nonhapax_vs_freq_matched']['p_2sided']:.3f}) | "
                f"1st->2nd JSD z={pb['jsd_swap_z']:+.2f} (p={pb['jsd_swap_p']:.4f}) CV5={pb['cv5_paired_1st_vs_2nd_acc']*100:.1f}%"
            )

    # Timm-Schinner local self-citation control on exact Herbal-A 95-folio length template
    ha_vocab = [w for f in ha_fols for ln in ha_fol_lines[f] for w in ln]
    ts_docs = []
    for L in ha_lengths:
        seg = []
        for i in range(L):
            if seg and rng.random() < 0.35:
                w = seg[max(0, len(seg) - int(rng.integers(1, min(len(seg), 18) + 1)))]
            else:
                w = ha_vocab[int(rng.integers(len(ha_vocab)))]
            seg.append(w)
        k = max(2, int(0.15 * len(seg)))
        ts_docs.append({"p0": seg[0], "tokens": seg, "interior": seg[k:-k]})
    stop_ts = {w for w, _ in Counter(w for d in ts_docs for w in d["tokens"]).most_common(20)}
    res = eval_recipe_collection(ts_docs, stop_ts, rng)
    results["Ctrl_TimmSchinner_SelfCit"] = res
    pa, pb = res["part_a_remention_and_sharing"], res["part_b_pure_interior_1st_vs_2nd_shift"]
    print(
        f"  [{'Ctrl_TimmSchinner_SelfCit':30s} n={pa['n_evaluated_paras']:3d}] FreqMatched_NH Top3={pa['top3_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x (p2s={pa['top3_nonhapax_vs_freq_matched']['p_2sided']:.3f}) | "
        f"1st->2nd JSD z={pb['jsd_swap_z']:+.2f} (p={pb['jsd_swap_p']:.4f}) CV5={pb['cv5_paired_1st_vs_2nd_acc']*100:.1f}%"
    )

    out = {
        "experiment": "Exp1087",
        "title": "Herbal-A Frequency-Matched Non-Hapax Re-Mention Audit & Pure-Interior 1st->2nd Half Shift vs Real Herbals, Naibbe & Self-Citation",
        "results": results,
    }
    out_path = ROOT / "results/exp1087_herbalA_freq_matched_non_hapax_remention_and_first_vs_second_half_shift_vs_controls.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1087()
