#!/usr/bin/env python3
"""
Exp353: Cross-Section Universality of the 3-Zone Paragraph Grammar (`Start -> Middle -> End`)
and Within-Paragraph Echo Across Herbal-A (Scribe 1), Balneo (Scribe 2) & Q20 Recipes (Scribe 3)!

Tests whether Exp350's two flagship discoveries on Quire 20 (17/22 FDR 3-Zone Grammar AND
Zero Within-Paragraph `Start -> Body` Ingredient Echo) are unique to Q20 recipes OR universal
across Currier A (Herbal-A) and Currier B (Balneo & Q20):
  1. Part A — Cross-Section 44D 3-Zone Signature Alignment (`Herbal-A <-> Balneo <-> Q20`):
     Computes the 44D `(Start-Mid, End-Mid)` 5-slot signature independently on Herbal-A, Balneo,
     and Q20 paragraphs (`>= 15` tokens) and tests all 3 pairwise Spearman correlations!
  2. Part B — Within-Paragraph `Start (20%) -> Body (80%)` Content-Root Echo across Herbal-A,
     Balneo, and Q20 (paired vs. same-folio other paragraphs, Wilcoxon).
  3. Part C — Within-Paragraph `First-50% -> Second-50%` Content-Root Burstiness across Herbal-A,
     Balneo, and Q20 (testing whether ANY section of MS 408 exhibits within-paragraph lexical
     coherence beyond folio-level vocabulary!).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22

OUT_JSON = ROOT / "results" / "exp353_cross_section_3zone_grammar_and_paragraph_echo_herbalA_balneo_q20.json"


def _bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    qvals = [1.0] * n
    prev = 1.0
    for rank_idx in range(n - 1, -1, -1):
        i = order[rank_idx]
        q = min(prev, pvals[i] * n / (rank_idx + 1))
        qvals[i] = q
        prev = q
    return qvals


def _slot_vec(words: list[str], feat_keys: list[str], sub_map: dict[str, str]) -> np.ndarray:
    c = Counter()
    for w in words:
        for ft in _extract_5slots(w, sub_map):
            c[ft] += 1
    tot = max(len(words), 1)
    return np.array([c[k] / tot for k in feat_keys], dtype=float)


def _measure_echo(folio_paras: dict[str, list[list[str]]], frac: float) -> dict:
    all_p = [p for plist in folio_paras.values() for p in plist]
    n_p = len(all_p)
    df = Counter(t for p in all_p for t in set(p))
    content = {t for t, c in df.items() if c <= 0.50 * n_p and len(t) >= 2}

    same_r, other_r = [], []
    for plist in folio_paras.values():
        if len(plist) < 2:
            continue
        sp = [(set(p[:max(2, int(round(frac * len(p))))]) & content,
               set(p[max(2, int(round(frac * len(p)))):]) & content) for p in plist]
        for i, (st, bd) in enumerate(sp):
            if not st:
                continue
            same_r.append(len(st & bd) / len(st))
            other_r.append(float(np.mean([
                len(st & sp[j][1]) / len(st) for j in range(len(sp)) if j != i
            ])))
    if len(same_r) < 6:
        return {"n_paragraphs": len(same_r), "same_pct": 0.0, "other_pct": 0.0, "lift": 1.0, "p": 1.0}
    sm, om = float(np.mean(same_r)), float(np.mean(other_r))
    _, p_w = wilcoxon(same_r, other_r, alternative="greater")
    return {
        "n_paragraphs": len(same_r),
        "same_pct": round(100.0 * sm, 2),
        "other_pct": round(100.0 * om, 2),
        "lift": round(sm / max(om, 1e-12), 3),
        "wilcoxon_p_greater": float(p_w),
    }


def run_exp353() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    feat_keys = sorted(r[1] for r in RULEBOOK_22)

    def _sec_bucket(ln) -> str | None:
        m = fmeta.get(ln.folio, {})
        sec = m.get("I", "?")
        lang = m.get("L", "?")
        if sec == "H" and lang == "A":
            return "Herbal-A"
        if sec == "B":
            return "Balneo"
        if sec == "S" and str(ln.quire) == "T":
            return "Q20-Recipes"
        return None

    # Segment paragraphs per section & folio
    sec_folio_paras: dict[str, dict[str, list[list[str]]]] = {
        "Herbal-A": defaultdict(list),
        "Balneo": defaultdict(list),
        "Q20-Recipes": defaultdict(list),
    }

    cur_sec, cur_f, cur_w = None, None, []

    def _flush():
        nonlocal cur_w
        if cur_sec and cur_f and len(cur_w) >= 15:
            sec_folio_paras[cur_sec][cur_f].append(list(cur_w))
        cur_w = []

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        sb = _sec_bucket(ln)
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if sb != cur_sec or ln.folio != cur_f:
            _flush()
            cur_sec = sb
            cur_f = ln.folio
        elif ln.is_para_start_line:
            _flush()
        if sb is not None:
            cur_w.extend(ws)
    _flush()

    # Compute 3-zone 44D signature & FDR count per section
    sigs_44d = {}
    section_summaries = {}
    for sec in ("Herbal-A", "Balneo", "Q20-Recipes"):
        paras = [p for plist in sec_folio_paras[sec].values() for p in plist]
        svs, mvs, evs = [], [], []
        for ws in paras:
            n = len(ws)
            k1 = max(2, int(round(0.20 * n)))
            k2 = min(n - 2, int(round(0.80 * n)))
            if k2 <= k1:
                k1, k2 = n // 3, 2 * n // 3
            svs.append(_slot_vec(ws[:k1], feat_keys, sub_map))
            mvs.append(_slot_vec(ws[k1:k2], feat_keys, sub_map))
            evs.append(_slot_vec(ws[k2:], feat_keys, sub_map))
        S_m, M_m, E_m = np.vstack(svs), np.vstack(mvs), np.vstack(evs)
        sigs_44d[sec] = np.concatenate([S_m.mean(axis=0) - M_m.mean(axis=0), E_m.mean(axis=0) - M_m.mean(axis=0)])

        pvals = []
        feat_stats = {}
        for i, k in enumerate(feat_keys):
            try:
                _, pf = friedmanchisquare(S_m[:, i], M_m[:, i], E_m[:, i])
            except ValueError:
                pf = 1.0
            pvals.append(float(pf))
            feat_stats[k] = {
                "start_pct": round(100.0 * float(S_m[:, i].mean()), 2),
                "mid_pct": round(100.0 * float(M_m[:, i].mean()), 2),
                "end_pct": round(100.0 * float(E_m[:, i].mean()), 2),
                "friedman_p": float(pf),
            }
        qs = _bh_fdr(pvals)
        n_fdr = sum(1 for q in qs if q < 0.05)

        # Peeled roots per folio for echo tests
        peeled_fp = {}
        for f, plist in sec_folio_paras[sec].items():
            peeled_fp[f] = [
                [(_skeletonize_core(_peel_voynich_core(w), sub_map) or _peel_voynich_core(w)) for w in p]
                for p in plist
            ]

        section_summaries[sec] = {
            "n_folios_with_paras": len(sec_folio_paras[sec]),
            "n_paragraphs_ge15": len(paras),
            "n_3zone_fdr_lt_005": n_fdr,
            "key_markers": {
                "G:p": feat_stats["G:p"],
                "G:f": feat_stats["G:f"],
                "P:ch": feat_stats["P:ch"],
                "V:a": feat_stats["V:a"],
                "S:edy": feat_stats["S:edy"],
            },
            "echo_start20_to_body80": _measure_echo(peeled_fp, 0.20),
            "echo_first50_to_second50": _measure_echo(peeled_fp, 0.50),
        }

    # Pairwise 44D cross-section correlations
    pairs_44d = {}
    for s1, s2 in [("Herbal-A", "Q20-Recipes"), ("Balneo", "Q20-Recipes"), ("Herbal-A", "Balneo")]:
        r, p = spearmanr(sigs_44d[s1], sigs_44d[s2])
        pairs_44d[f"{s1}_vs_{s2}"] = {
            "spearman_r_44d": round(float(r), 4),
            "p_value": float(p),
        }

    result = {
        "experiment": "Exp353",
        "partA_cross_section_44d_3zone_alignment": pairs_44d,
        "section_profiles_and_echo": section_summaries,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp353 saved to {OUT_JSON}")
    print("  --- Part A: Cross-Section 44D 3-Zone Grammar Alignment ---")
    for k, v in pairs_44d.items():
        print(f"    {k:28s}: r={v['spearman_r_44d']:+.4f} (p={v['p_value']:.3e})")
    print("  --- Part B/C: Per-Section 3-Zone FDR & Within-Paragraph Echo ---")
    for sec, s in section_summaries.items():
        e20 = s["echo_start20_to_body80"]
        e50 = s["echo_first50_to_second50"]
        print(f"    {sec:12s} (n={s['n_paragraphs_ge15']:3d}): 3-zone={s['n_3zone_fdr_lt_005']:2d}/22 FDR | 20/80 echo={e20['same_pct']:5.2f}% vs {e20['other_pct']:5.2f}% ({e20['lift']:.3f}x, p={e20['wilcoxon_p_greater']:.2e}) | 50/50={e50['same_pct']:5.2f}% vs {e50['other_pct']:5.2f}% ({e50['lift']:.3f}x, p={e50['wilcoxon_p_greater']:.2e})")
    return result


if __name__ == "__main__":
    run_exp353()
