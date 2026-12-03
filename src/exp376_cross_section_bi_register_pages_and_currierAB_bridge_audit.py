#!/usr/bin/env python3
"""
Exp376: Full-Manuscript Bi-Register Folio Scanner — Are There Other Pages Like `f66r`
(Mixing Currier-A and Currier-B Registers on the Exact Same Leaf)?

Exp372 proved `f66r` mixes Currier-A top-margin labels (`+0.851`, OR=2.04 in Currier A) with
Currier-B body prose (`-0.799`, Q20-Recipes) on the exact same folio.

This experiment scans ALL ~225 folios of MS 408 for TWO types of within-folio bi-register splits:
  1. Part A — Labels-vs-Prose Bi-Register Split on the Exact Same Folio (`>= 10` labels AND
     `>= 30` prose tokens on the same leaf): tests every qualifying folio with Mann-Whitney on
     `Herbal-A minus Q20` 5-dial LLR (+ BH-FDR)!
  2. Part B — Within-Prose Paragraph-to-Paragraph Register Split (`>= 3` paragraphs on the same
     folio): tests whether ANY prose folio mixes Currier-A paragraphs and Currier-B paragraphs
     on the exact same page (measuring within-folio `max(para_LLR) - min(para_LLR)` & Kruskal-Wallis)!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import kruskal, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp376_cross_section_bi_register_pages_and_currierAB_bridge_audit.json"


def _bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: pvals[i])
    qvals = [1.0] * n
    prev = 1.0
    for rank_idx in range(n - 1, -1, -1):
        i = order[rank_idx]
        q = min(prev, pvals[i] * n / (rank_idx + 1))
        qvals[i] = q
        prev = q
    return qvals


def _train_5dial_nb(samples):
    cls_counts = Counter()
    dial_counts = defaultdict(lambda: [Counter() for _ in range(5)])
    vocab_per_dial = [set() for _ in range(5)]
    for tup, cls in samples:
        cls_counts[cls] += 1
        for i in range(5):
            dial_counts[cls][i][tup[i]] += 1
            vocab_per_dial[i].add(tup[i])
    return {"cls_counts": cls_counts, "dial_counts": dial_counts, "vocab_sizes": [len(v) for v in vocab_per_dial]}


def _log_prob_5dial(nb, tup, cls):
    tot_c = nb["cls_counts"][cls]
    return sum(math.log((nb["dial_counts"][cls][i][tup[i]] + 1.0) / (tot_c + max(nb["vocab_sizes"][i], 1))) for i in range(5))


def run_exp376() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    train_samples = []
    fol_labels: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    fol_prose: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    fol_paras: dict[str, list[list[tuple[str, ...]]]] = defaultdict(list)

    cur_f, cur_p = None, []

    def _flush():
        nonlocal cur_p
        if cur_f and len(cur_p) >= 10:
            fol_paras[cur_f].append(list(cur_p))
        cur_p = []

    for ln in lines_obj:
        loc = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        f = ln.folio
        m = fmeta.get(f, {})
        sec, lang = m.get("I", "?"), m.get("L", "?")
        tups = [_extract_5slots(w, sub_map) for w in ws]

        if "P" in loc:
            if sec == "H" and lang == "A":
                for t in tups:
                    train_samples.append((t, "CurA"))
            elif sec == "S" and str(ln.quire) == "T":
                for t in tups:
                    train_samples.append((t, "CurB"))
            fol_prose[f].extend(tups)
            if f != cur_f:
                _flush()
                cur_f = f
            elif ln.is_para_start_line:
                _flush()
            cur_p.extend(tups)
        elif "L" in loc or "R" in loc:
            fol_labels[f].extend(tups)
    _flush()

    nb = _train_5dial_nb(train_samples)

    def _llr(t):
        return _log_prob_5dial(nb, t, "CurA") - _log_prob_5dial(nb, t, "CurB")

    # Part A: Same-Folio Labels vs Prose Bi-Register Scan
    lp_rows = []
    for f in sorted(set(fol_labels) & set(fol_prose)):
        if len(fol_labels[f]) < 10 or len(fol_prose[f]) < 30:
            continue
        ll_l = [_llr(t) for t in fol_labels[f]]
        ll_p = [_llr(t) for t in fol_prose[f]]
        _, p_mw = mannwhitneyu(ll_l, ll_p, alternative="two-sided")
        ml, mp = float(np.mean(ll_l)), float(np.mean(ll_p))
        lp_rows.append({
            "folio": f,
            "section": fmeta.get(f, {}).get("I", "?"),
            "currier_lang": fmeta.get(f, {}).get("L", "?"),
            "n_labels": len(ll_l),
            "n_prose": len(ll_p),
            "label_llr": round(ml, 4),
            "prose_llr": round(mp, 4),
            "diff_label_minus_prose": round(ml - mp, 4),
            "crosses_zero_biregister": bool((ml > 0 and mp < 0) or (ml < 0 and mp > 0)),
            "mw_p": float(p_mw),
        })
    qs_a = _bh_fdr([r["mw_p"] for r in lp_rows])
    for r, q in zip(lp_rows, qs_a):
        r["q_fdr"] = round(float(q), 5)
    lp_rows.sort(key=lambda x: x["mw_p"])
    sig_lp = [r for r in lp_rows if r["q_fdr"] < 0.05]

    # Part B: Within-Prose Paragraph-to-Paragraph Register Split (>= 3 paragraphs)
    para_rows = []
    for f, plist in sorted(fol_paras.items()):
        if len(plist) < 3:
            continue
        groups = [[_llr(t) for t in p] for p in plist]
        means = [float(np.mean(g)) for g in groups]
        kw_s, kw_p = kruskal(*groups)
        para_rows.append({
            "folio": f,
            "section": fmeta.get(f, {}).get("I", "?"),
            "currier_lang": fmeta.get(f, {}).get("L", "?"),
            "n_paras": len(plist),
            "min_para_llr": round(min(means), 3),
            "max_para_llr": round(max(means), 3),
            "span_llr": round(max(means) - min(means), 3),
            "crosses_zero": bool(min(means) < -0.2 and max(means) > 0.2),
            "kw_stat": round(float(kw_s), 2),
            "kw_p": float(kw_p),
        })
    qs_b = _bh_fdr([r["kw_p"] for r in para_rows])
    for r, q in zip(para_rows, qs_b):
        r["q_fdr"] = round(float(q), 5)
    para_rows.sort(key=lambda x: x["kw_p"])
    sig_para = [r for r in para_rows if r["q_fdr"] < 0.05]
    bireg_para = [r for r in sig_para if r["crosses_zero"]]

    result = {
        "experiment": "Exp376",
        "partA_same_folio_labels_vs_prose_scan": {
            "n_folios_tested": len(lp_rows),
            "n_fdr_lt_005": len(sig_lp),
            "n_biregister_crossing_zero_fdr": sum(1 for r in sig_lp if r["crosses_zero_biregister"]),
            "top_10_folios": lp_rows[:10],
        },
        "partB_within_prose_paragraph_register_split": {
            "n_folios_ge3_paras": len(para_rows),
            "n_fdr_lt_005": len(sig_para),
            "n_crossing_zero_fdr": len(bireg_para),
            "top_10_split_folios": para_rows[:10],
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp376 saved to {OUT_JSON}")
    print(f"  Part A Same-Folio Labels vs Prose: {len(sig_lp)}/{len(lp_rows)} FDR < 0.05 (bireg crossing zero: {result['partA_same_folio_labels_vs_prose_scan']['n_biregister_crossing_zero_fdr']})")
    for r in lp_rows[:5]:
        print(f"    {r['folio']:6s} ({r['section']}/{r['currier_lang']}): L={r['label_llr']:+.3f} vs P={r['prose_llr']:+.3f} (diff={r['diff_label_minus_prose']:+.3f}, q={r['q_fdr']:.4f}, bi={r['crosses_zero_biregister']})")
    print(f"  Part B Within-Prose Para Splits: {len(sig_para)}/{len(para_rows)} FDR < 0.05 (crossing zero: {len(bireg_para)})")
    for r in para_rows[:5]:
        print(f"    {r['folio']:6s} ({r['section']}/{r['currier_lang']}, {r['n_paras']}p): min={r['min_para_llr']:+.2f}..max={r['max_para_llr']:+.2f} (KW={r['kw_stat']}, q={r['q_fdr']:.4f}, bi={r['crosses_zero']})")
    return result


if __name__ == "__main__":
    run_exp376()
