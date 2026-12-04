#!/usr/bin/env python3
"""
Exp472: Cross-Section Tracking of Herbal-A's #1/#2 Visual-Text Anchor Stems —
Where Do the Long Compound w0 -l/-ol Words (Low-Green Plants) Appear in Pharma Lf,
Q20 Recipes (Early vs Mid vs Late), Balneo, and Zodiac?

Extracts all long compound w0 words (len >= 5) ending in S:l or S:ol from Scribe-1
Herbal-A folios (especially the Top-25 Low-Green / High-w0-l/ol plants), peels their
rotating left-margin prefix, and tracks BOTH raw words and peeled stems across:
  1. Pharma Lf (Top-Shelf vs Bottom-Shelf!)
  2. Q20 Starred Recipes (Zone 1 Early vs Zone 2 Mid vs Zone 3 Late!)
  3. Cross-Section Enrichment (Herbal-A vs Herbal-B vs Pharma vs Balneo vs Q20 vs Zodiac)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp472_herbalA_compound_w0_l_ol_stems_cross_section_tracking.json"
ROT_PREFS = ("qo", "ch", "sh", "o", "d")


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _peel_rot(w: str) -> str:
    for p in ROT_PREFS:
        if w.startswith(p) and len(w) > len(p) + 2:
            return w[len(p):]
    return w


def run_exp472() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    v_folios = vdesc["folios"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Collect all Herbal-A compound w0 words (len >= 5) with suffix S:l or S:ol
    comp_w0_raw = Counter()
    comp_w0_peeled = Counter()
    folio_comp_rate = defaultdict(lambda: [0, 0])

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4:
            continue
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1" and ln.folio in v_folios:
            w0 = ws[0]
            s0 = _extract_5slots(w0, sub_map)[4]
            folio_comp_rate[ln.folio][1] += 1
            if s0 in ("S:l", "S:ol") and len(w0) >= 5:
                folio_comp_rate[ln.folio][0] += 1
                comp_w0_raw[w0] += 1
                comp_w0_peeled[_peel_rot(w0)] += 1

    target_raw = set(comp_w0_raw.keys())
    target_peeled = {st for st, c in comp_w0_peeled.items() if c >= 2 and len(st) >= 3}

    # 2. Track across all sections + Q20 paragraph positions + Pharma Lf
    sec_tot = Counter()
    sec_hit_raw = Counter()
    sec_hit_pl = Counter()

    q20_hit_pos, q20_other_pos = [], []
    pharma_lf_hits = Counter()
    pharma_lf_tot = 0

    # Group Q20 paragraphs to compute normalized token position (0.0 start .. 1.0 end)
    q20_paras = []
    cur_p = []
    last_f = None
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.section == "P" and "Lf" in lt:
            for w in ws:
                pharma_lf_tot += 1
                if w in target_raw or _peel_rot(w) in target_peeled:
                    pharma_lf_hits[w] += 1

        sec = None
        if ln.section == "H" and str(ln.language) == "A":
            sec = "Herbal_A"
        elif ln.section == "H" and str(ln.language) == "B":
            sec = "Herbal_B"
        elif ln.section == "P":
            sec = "Pharma"
        elif 75 <= fn <= 84:
            sec = "Balneo"
        elif 103 <= fn <= 116:
            sec = "Q20_Recipes"
        elif ln.section == "Z":
            sec = "Zodiac"

        if sec:
            for w in ws:
                sec_tot[sec] += 1
                if w in target_raw:
                    sec_hit_raw[sec] += 1
                if _peel_rot(w) in target_peeled:
                    sec_hit_pl[sec] += 1

        if 103 <= fn <= 116 and "P" in lt and ws:
            if ln.folio != last_f or ln.is_para_start_line:
                if len(cur_p) >= 10:
                    q20_paras.append(cur_p)
                cur_p = list(ws)
                last_f = ln.folio
            else:
                cur_p.extend(ws)
    if len(cur_p) >= 10:
        q20_paras.append(cur_p)

    for para in q20_paras:
        L = len(para)
        for idx, w in enumerate(para):
            rel = idx / max(L - 1, 1)
            if w in target_raw or _peel_rot(w) in target_peeled:
                q20_hit_pos.append(rel)
            else:
                q20_other_pos.append(rel)

    u_stat, p_q20_pos = mannwhitneyu(q20_hit_pos, q20_other_pos, alternative="two-sided") if q20_hit_pos else (0.0, 1.0)

    # Compare Herbal-A vs Balneo rate of target peeled stems
    or_hb, p_hb = fisher_exact([
        [sec_hit_pl["Herbal_A"], sec_tot["Herbal_A"] - sec_hit_pl["Herbal_A"]],
        [sec_hit_pl["Balneo"], sec_tot["Balneo"] - sec_hit_pl["Balneo"]],
    ])

    sec_profile = {}
    for s in ("Herbal_A", "Pharma", "Herbal_B", "Q20_Recipes", "Balneo", "Zodiac"):
        sec_profile[s] = {
            "total_tokens": int(sec_tot[s]),
            "raw_hit_pct": round(100.0 * sec_hit_raw[s] / max(sec_tot[s], 1), 2),
            "peeled_stem_hit_pct": round(100.0 * sec_hit_pl[s] / max(sec_tot[s], 1), 2),
        }

    result = {
        "experiment": "Exp472",
        "n_unique_herbalA_compound_w0_l_ol": len(target_raw),
        "n_recurrent_peeled_stems_ge2": len(target_peeled),
        "top15_compound_w0_raw": [{"word": w, "count": int(c)} for w, c in comp_w0_raw.most_common(15)],
        "top15_peeled_stems": [{"stem": st, "count": int(c)} for st, c in comp_w0_peeled.most_common(15)],
        "cross_section_profile": sec_profile,
        "herbalA_vs_balneo_peeled_stem_OR": round(float(or_hb), 3),
        "herbalA_vs_balneo_fisher_p": float(p_hb),
        "pharma_lf_matches": {
            "total_lf_tokens": pharma_lf_tot,
            "n_hits": int(sum(pharma_lf_hits.values())),
            "hit_pct": round(100.0 * sum(pharma_lf_hits.values()) / max(pharma_lf_tot, 1), 2),
            "top_lf_words": [{"word": w, "count": int(c)} for w, c in pharma_lf_hits.most_common(10)],
        },
        "q20_recipe_position": {
            "n_hits": len(q20_hit_pos),
            "mean_rel_pos_hits": round(float(np.mean(q20_hit_pos)), 4) if q20_hit_pos else 0.0,
            "mean_rel_pos_other": round(float(np.mean(q20_other_pos)), 4) if q20_other_pos else 0.0,
            "mw_p_two_sided": round(float(p_q20_pos), 5),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp472 (Herbal-A Compound w0 -l/-ol Stems Cross-Section Tracking) saved to {OUT_JSON}")
    print(f"  Top-8 peeled stems: {[d['stem'] for d in result['top15_peeled_stems'][:8]]}")
    for s, d in sec_profile.items():
        print(f"    {s:12s}: raw={d['raw_hit_pct']:5.2f}% | peeled={d['peeled_stem_hit_pct']:5.2f}%")
    print(f"  Herbal-A vs Balneo peeled OR={or_hb:.2f} (p={p_hb:.3e})")
    print(f"  Pharma Lf hits: {result['pharma_lf_matches']['n_hits']}/{pharma_lf_tot} ({result['pharma_lf_matches']['hit_pct']}%) | top={[d['word'] for d in result['pharma_lf_matches']['top_lf_words'][:6]]}")
    qp = result["q20_recipe_position"]
    print(f"  Q20 recipe pos: hits={qp['mean_rel_pos_hits']:.4f} vs other={qp['mean_rel_pos_other']:.4f} (n={qp['n_hits']}, MW p={qp['mw_p_two_sided']:.5f})")
    return result


if __name__ == "__main__":
    run_exp472()
