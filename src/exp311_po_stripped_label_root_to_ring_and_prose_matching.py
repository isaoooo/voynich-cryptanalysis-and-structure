#!/usr/bin/env python3
"""
Exp311: Level-1 Label Prefix (P:o) Stripping — Does Peeling 'o-' Reveal Hidden Same-Folio
Label <-> Ring and Label <-> Prose Matches Missed by Exact-Word Matching?

In Exp310, Hand-4 Celestial Labels (Ls Stars 57.1%, Lz Zodiac 66.9%) surged on Prefix P:o
compared to their own Ring text (A_Rings 29.5%, Z_Rings 39.2%). Meanwhile, Exp306 found that
exact-word same-folio Label -> Prose recurrence was null (1.02x-1.15x).

This experiment tests whether 'o-' acts as a productive Labelization Operator:
  1. Same-Folio Recurrence After Peeling 'o-' (and Stage-2 Root):
     - Zodiac Lz -> own-folio Z_Rings (12 folios, 5,000x folio permutation)
     - Astro Ls -> own-folio A_Rings (4 folios)
     - Pharma Lf -> own-folio P@P prose (15 folios, 5,000x folio permutation)
  2. Productive 'o-' Labelization Pairing (o+X in Labels vs bare X or [ch/sh/d/qo]+X in Rings/Prose):
     - Measures how often an o-prefixed label 'o+X' (len(X)>=3) has its exact bare stem X attested
       in Ring/Prose text, compared to non-o labels losing their first char (Fisher's exact!).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp305_all_label_types_5slot_physical_taxonomy import _classify_label_class

OUT_JSON = ROOT / "results" / "exp311_po_stripped_label_root_to_ring_and_prose_matching.json"


def _peel_o(w: str) -> str:
    if len(w) >= 4 and w.startswith("o"):
        return w[1:]
    return w


def _peel_affix_stem(w: str) -> str:
    """Light deterministic prefix+suffix peel to isolate the core root."""
    s = w
    for pref in ("qo", "ch", "sh", "ot", "ok", "op", "of", "ol", "or", "da", "o", "d", "y"):
        if len(s) > len(pref) + 2 and s.startswith(pref):
            s = s[len(pref):]
            break
    for suf in ("aiin", "ain", "edy", "eey", "ody", "ey", "dy", "ol", "or", "al", "ar", "am", "an", "in", "y"):
        if len(s) > len(suf) + 1 and s.endswith(suf):
            s = s[:-len(suf)]
            break
    return s


def _same_folio_perm(folio_a: dict[str, set[str]], folio_b: dict[str, set[str]], n_perm: int = 5000, seed: int = 311) -> dict:
    folios = sorted(f for f in folio_a if f in folio_b and folio_a[f] and folio_b[f])
    if len(folios) < 3:
        return {"n_folios": len(folios), "obs_hits": 0, "total": 0, "obs_rate": 0.0, "null_rate": 0.0, "fold": 1.0, "z": 0.0, "p": 1.0}
    total = sum(len(folio_a[f]) for f in folios)
    obs = sum(len(folio_a[f] & folio_b[f]) for f in folios)
    rng = random.Random(seed)
    b_list = [folio_b[f] for f in folios]
    nulls = []
    for _ in range(n_perm):
        perm = list(range(len(folios)))
        rng.shuffle(perm)
        nulls.append(sum(len(folio_a[folios[i]] & b_list[perm[i]]) for i in range(len(folios))))
    mu = float(np.mean(nulls))
    sd = float(np.std(nulls)) + 1e-12
    z = (obs - mu) / sd
    p = (sum(1 for v in nulls if v >= obs) + 1) / (n_perm + 1)
    return {
        "n_folios": len(folios),
        "obs_hits": int(obs),
        "total": int(total),
        "obs_rate": round(obs / max(1, total), 4),
        "null_rate": round(mu / max(1, total), 4),
        "fold": round((obs / max(1, total)) / max(mu / max(1, total), 1e-9), 2),
        "z": round(float(z), 2),
        "p": float(p),
    }


def run_exp311() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect per-folio sets for Zodiac, Astro, Pharma
    z_lz_raw, z_lz_o, z_lz_stem = defaultdict(set), defaultdict(set), defaultdict(set)
    z_ring_raw, z_ring_o, z_ring_stem = defaultdict(set), defaultdict(set), defaultdict(set)

    p_lf_raw, p_lf_o, p_lf_stem = defaultdict(set), defaultdict(set), defaultdict(set)
    p_pr_raw, p_pr_o, p_pr_stem = defaultdict(set), defaultdict(set), defaultdict(set)

    # Global Ring + Prose vocabulary for productive 'o-' operator test
    ring_prose_vocab = set()
    label_tokens_by_cls = defaultdict(list)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        cls = _classify_label_class(ln.section, lt)
        if cls is not None:
            for t in ln.tokens:
                label_tokens_by_cls[cls].append(t.word)
                if cls == "Lz":
                    z_lz_raw[ln.folio].add(t.word)
                    z_lz_o[ln.folio].add(_peel_o(t.word))
                    z_lz_stem[ln.folio].add(_peel_affix_stem(t.word))
                elif cls == "Lf":
                    p_lf_raw[ln.folio].add(t.word)
                    p_lf_o[ln.folio].add(_peel_o(t.word))
                    p_lf_stem[ln.folio].add(_peel_affix_stem(t.word))
        elif "P" in lt or any(ch in lt for ch in ("C", "R")):
            for t in ln.tokens:
                ring_prose_vocab.add(t.word)
                if ln.section == "Z" and any(ch in lt for ch in ("C", "R")):
                    z_ring_raw[ln.folio].add(t.word)
                    z_ring_o[ln.folio].add(_peel_o(t.word))
                    z_ring_stem[ln.folio].add(_peel_affix_stem(t.word))
                elif ln.section == "P" and "P" in lt:
                    p_pr_raw[ln.folio].add(t.word)
                    p_pr_o[ln.folio].add(_peel_o(t.word))
                    p_pr_stem[ln.folio].add(_peel_affix_stem(t.word))

    # 1. Same-folio recurrence: raw vs o-peeled vs core-stem
    zodiac_recurrence = {
        "raw_exact": _same_folio_perm(z_lz_raw, z_ring_raw, seed=3111),
        "o_peeled": _same_folio_perm(z_lz_o, z_ring_o, seed=3112),
        "core_stem": _same_folio_perm(z_lz_stem, z_ring_stem, seed=3113),
    }
    pharma_recurrence = {
        "raw_exact": _same_folio_perm(p_lf_raw, p_pr_raw, seed=3114),
        "o_peeled": _same_folio_perm(p_lf_o, p_pr_o, seed=3115),
        "core_stem": _same_folio_perm(p_lf_stem, p_pr_stem, seed=3116),
    }

    # 2. Productive 'o-' Labelization Operator Test across all 6 label classes:
    # For unique label words len >= 4:
    #   Group A: starts with 'o' -> check if w[1:] is attested in ring_prose_vocab
    #   Group B: does NOT start with 'o' -> check if w[1:] is attested in ring_prose_vocab (control!)
    o_operator_by_class = {}
    tot_o_hit, tot_o_n, tot_no_hit, tot_no_n = 0, 0, 0, 0
    top_o_pairs = []

    for cls in ["Lc", "Lf", "Ln", "Lt", "Ls", "Lz"]:
        uniq = sorted({w for w in label_tokens_by_cls[cls] if len(w) >= 4})
        o_ws = [w for w in uniq if w.startswith("o")]
        no_ws = [w for w in uniq if not w.startswith("o")]
        oh = sum(1 for w in o_ws if w[1:] in ring_prose_vocab)
        nh = sum(1 for w in no_ws if w[1:] in ring_prose_vocab)
        tot_o_hit += oh
        tot_o_n += len(o_ws)
        tot_no_hit += nh
        tot_no_n += len(no_ws)
        or_v, pv = fisher_exact([[oh, len(o_ws) - oh], [nh, len(no_ws) - nh]])
        o_operator_by_class[cls] = {
            "o_pref_n": len(o_ws),
            "o_peel_attested_n": oh,
            "o_peel_rate": round(oh / max(1, len(o_ws)), 4),
            "non_o_n": len(no_ws),
            "non_o_peel_attested_n": nh,
            "non_o_peel_rate": round(nh / max(1, len(no_ws)), 4),
            "odds_ratio": round(float(or_v), 2) if np.isfinite(or_v) else 999.0,
            "fisher_p": float(pv),
        }
        for w in o_ws:
            if w[1:] in ring_prose_vocab and len(top_o_pairs) < 20:
                top_o_pairs.append({"class": cls, "label": w, "attested_bare_stem": w[1:]})

    or_all, p_all = fisher_exact([[tot_o_hit, tot_o_n - tot_o_hit], [tot_no_hit, tot_no_n - tot_no_hit]])
    o_operator_pooled = {
        "o_pref_n": tot_o_n,
        "o_peel_attested_n": tot_o_hit,
        "o_peel_rate": round(tot_o_hit / max(1, tot_o_n), 4),
        "non_o_n": tot_no_n,
        "non_o_peel_attested_n": tot_no_hit,
        "non_o_peel_rate": round(tot_no_hit / max(1, tot_no_n), 4),
        "odds_ratio": round(float(or_all), 2),
        "fisher_p": float(p_all),
    }

    out = {
        "experiment": "Exp311_Po_Stripped_Label_Root_To_Ring_And_Prose_Matching",
        "same_folio_zodiac_Lz_to_Z_Rings": zodiac_recurrence,
        "same_folio_pharma_Lf_to_P_Prose": pharma_recurrence,
        "productive_o_labelization_operator_pooled": o_operator_pooled,
        "productive_o_labelization_by_class": o_operator_by_class,
        "sample_o_to_bare_pairs": top_o_pairs,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp311 DONE -> {OUT_JSON.name}")
    print("  Zodiac Lz -> Own-Folio Z_Rings:")
    for k, v in zodiac_recurrence.items():
        print(f"    {k:10s}: {v['obs_hits']}/{v['total']} ({v['obs_rate']*100:.1f}% vs null {v['null_rate']*100:.1f}%, {v['fold']:.2f}x, z={v['z']:+.2f}, p={v['p']:.4f})")
    print("  Pharma Lf -> Own-Folio P@P Prose:")
    for k, v in pharma_recurrence.items():
        print(f"    {k:10s}: {v['obs_hits']}/{v['total']} ({v['obs_rate']*100:.1f}% vs null {v['null_rate']*100:.1f}%, {v['fold']:.2f}x, z={v['z']:+.2f}, p={v['p']:.4f})")
    print(f"  Productive 'o-' Labelization Operator (Pooled): o-peel attested={o_operator_pooled['o_peel_rate']*100:.1f}% ({tot_o_hit}/{tot_o_n}) vs non-o 1-char peel={o_operator_pooled['non_o_peel_rate']*100:.1f}% ({tot_no_hit}/{tot_no_n}), OR={or_all:.2f}, p={p_all:.2e}")
    for cls, r in o_operator_by_class.items():
        print(f"    {cls}: o-peel={r['o_peel_rate']*100:.1f}% vs non-o={r['non_o_peel_rate']*100:.1f}% (OR={r['odds_ratio']:.2f}, p={r['fisher_p']:.3e})")
    return out


if __name__ == "__main__":
    run_exp311()
