#!/usr/bin/env python3
"""
Exp354: 5-Slot Factor Ablation of Quire-20 Within-Paragraph Echo!

Exp352 revealed a striking dissociation on Q20's 280 star-paragraphs:
  - Raw Surface Words echo strongly within the same paragraph (50/50: 1.283x, p = 7.45e-5;
    20/80: 1.225x, p = 0.0217),
  - Yet peeling off outer affixes (`Stage-2 Peeled Roots`) destroys the echo (20/80: 1.052x,
    p = 0.470; 50/50: 1.133x, p = 0.110)!

This experiment performs a controlled 10-way representation ablation on the EXACT same 280 Q20
star-paragraphs (23 folios) to isolate WHICH slot(s) carry Q20's paragraph-level identity:
  1. Full_Surface_Word (`w`)
  2. 5Slot_Tuple (`P|G|V|RF|S`)
  3. Outer_Frame_PS (`P|S` — Prefix + Suffix ONLY, no root/vowel/gallows!)
  4. Onset_PG (`P|G`)
  5. Rhyme_VS (`V|S`)
  6. Inner_Core_GVRF (`G|V|RF` — NO prefix, NO suffix!)
  7. Drop_Suffix_PGVRF (`P|G|V|RF`)
  8. Drop_Prefix_GVRFS (`G|V|RF|S`)
  9. Stage2_Peeled_Root (skeletonized core)
  10. WithinFolio_Shuffled_Surface_Null (exact ~1.00x floor)

Tested at BOTH `50/50` split-half AND `20/80` Start->Body, and at BOTH `df <= 50%` AND `df <= 25%`!
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp354_q20_paragraph_echo_5slot_factor_ablation.json"


def _eval_echo(folio_paras: dict[str, list[list[str]]], frac: float, max_df_frac: float) -> tuple[dict, list[float]]:
    all_p = [p for plist in folio_paras.values() for p in plist]
    n_p = len(all_p)
    df = Counter(t for p in all_p for t in set(p))
    content = {t for t, c in df.items() if c <= max_df_frac * n_p and len(t) >= 2}

    same_r, other_r, excess = [], [], []
    for f in sorted(folio_paras):
        plist = folio_paras[f]
        if len(plist) < 2:
            continue
        sp = [(set(p[:max(2, int(round(frac * len(p))))]) & content,
               set(p[max(2, int(round(frac * len(p)))):]) & content) for p in plist]
        for i, (st, bd) in enumerate(sp):
            if not st:
                continue
            s_val = len(st & bd) / len(st)
            o_val = float(np.mean([
                len(st & sp[j][1]) / len(st) for j in range(len(sp)) if j != i
            ]))
            same_r.append(s_val)
            other_r.append(o_val)
            excess.append(s_val - o_val)

    if len(same_r) < 6:
        return {"n_paras": len(same_r), "n_types": len(content), "same_pct": 0.0, "other_pct": 0.0, "diff_pp": 0.0, "lift": 1.0, "p": 1.0}, excess
    sm, om = float(np.mean(same_r)), float(np.mean(other_r))
    _, p_w = wilcoxon(same_r, other_r, alternative="greater")
    return {
        "n_paras": len(same_r),
        "n_types": len(content),
        "same_pct": round(100.0 * sm, 2),
        "other_pct": round(100.0 * om, 2),
        "diff_pp": round(100.0 * (sm - om), 2),
        "lift": round(sm / max(om, 1e-12), 3),
        "wilcoxon_p_greater": float(p_w),
    }, excess


def run_exp354() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Extract Q20 star-paragraphs (>= 15 tokens)
    raw_by_folio: dict[str, list[list[str]]] = defaultdict(list)
    cur_f = None
    cur_w: list[str] = []

    def _flush():
        nonlocal cur_w
        if cur_f and len(cur_w) >= 15:
            raw_by_folio[cur_f].append(list(cur_w))
        cur_w = []

    for ln in lines_obj:
        if ln.section != "S" or str(ln.quire) != "T":
            continue
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if ln.folio != cur_f:
            _flush()
            cur_f = ln.folio
        elif ln.is_para_start_line:
            _flush()
        cur_w.extend(ws)
    _flush()

    # Build 10 representations
    reps: dict[str, dict[str, list[list[str]]]] = {
        k: defaultdict(list) for k in (
            "Full_Surface_Word",
            "5Slot_Tuple",
            "Outer_Frame_PS",
            "Onset_PG",
            "Rhyme_VS",
            "Inner_Core_GVRF",
            "Drop_Suffix_PGVRF",
            "Drop_Prefix_GVRFS",
            "Stage2_Peeled_Root",
            "WithinFolio_Shuffled_Surface_Null",
        )
    }

    rng = random.Random(354)
    for f, plist in sorted(raw_by_folio.items()):
        flat_raw = [w for p in plist for w in p]
        rng.shuffle(flat_raw)
        pos = 0
        for p in plist:
            reps["Full_Surface_Word"][f].append(p)
            reps["WithinFolio_Shuffled_Surface_Null"][f].append(flat_raw[pos:pos + len(p)])
            pos += len(p)

            s5, ps, pg, vs, gvrf, pgvrf, gvrfs, sks = [], [], [], [], [], [], [], []
            for w in p:
                P, G, V, RF, S = _extract_5slots(w, sub_map)
                s5.append(f"{P}|{G}|{V}|{RF}|{S}")
                ps.append(f"{P}|{S}")
                pg.append(f"{P}|{G}")
                vs.append(f"{V}|{S}")
                gvrf.append(f"{G}|{V}|{RF}")
                pgvrf.append(f"{P}|{G}|{V}|{RF}")
                gvrfs.append(f"{G}|{V}|{RF}|{S}")
                c = _peel_voynich_core(w)
                sk = _skeletonize_core(c, sub_map)
                sks.append(sk if sk else c)
            reps["5Slot_Tuple"][f].append(s5)
            reps["Outer_Frame_PS"][f].append(ps)
            reps["Onset_PG"][f].append(pg)
            reps["Rhyme_VS"][f].append(vs)
            reps["Inner_Core_GVRF"][f].append(gvrf)
            reps["Drop_Suffix_PGVRF"][f].append(pgvrf)
            reps["Drop_Prefix_GVRFS"][f].append(gvrfs)
            reps["Stage2_Peeled_Root"][f].append(sks)

    res_50_df50, res_50_df25, res_20_df50 = {}, {}, {}
    ex_50_df50 = {}
    for name, fdict in reps.items():
        res_50_df50[name], ex_50_df50[name] = _eval_echo(fdict, 0.50, 0.50)
        res_50_df25[name], _ = _eval_echo(fdict, 0.50, 0.25)
        res_20_df50[name], _ = _eval_echo(fdict, 0.20, 0.50)

    # Rank by 50/50 df<=50% lift
    ranked_50 = sorted(
        [{"representation": k, **v} for k, v in res_50_df50.items()],
        key=lambda x: x["lift"],
        reverse=True,
    )

    result = {
        "experiment": "Exp354",
        "n_q20_folios": len(raw_by_folio),
        "n_q20_paragraphs": sum(len(v) for v in raw_by_folio.values()),
        "partA_50_50_df50_ablation_ranked": ranked_50,
        "partB_50_50_df25_rare_items": res_50_df25,
        "partC_20_80_df50_start_to_body": res_20_df50,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp354 saved to {OUT_JSON}")
    print("  --- 50/50 Split-Half (df <= 50%) Ranked by Lift ---")
    for row in ranked_50:
        r25 = res_50_df25[row["representation"]]
        r20 = res_20_df50[row["representation"]]
        print(f"    {row['representation']:34s}: 50/50={row['lift']:.3f}x (p={row['wilcoxon_p_greater']:.2e}) | df25={r25['lift']:.3f}x (p={r25['wilcoxon_p_greater']:.2e}) | 20/80={r20['lift']:.3f}x (p={r20['wilcoxon_p_greater']:.2e})")
    return result


if __name__ == "__main__":
    run_exp354()
