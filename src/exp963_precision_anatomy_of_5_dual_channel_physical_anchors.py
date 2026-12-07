#!/usr/bin/env python3
"""
Exp963 ([Hole L4-2]): Precision Contextual & Morphological Anatomy of the
5 Dual-Channel Physical Anchor Stems (`ees, eod, eol, eos, kee`)
=========================================================================
Exp961 identified exactly 5 rare anchor stems (`ees, eod, eol, eos, kee`)
that appear in BOTH #1 Pharma 12 Bridges AND #2 Zodiac 26 Rare Labels.

Here we build their complete structural dossier across MS 408:
  - Exact Pharma (@Lf vs @Lc) and Zodiac (@Lz folio) label attestations
  - Codex prose distribution across sections (H, B, P, S, C/T) and Currier A/B
  - Exact prefix/suffix morphological paradigm (number of distinct surface forms)
  - Top 3 left-neighbor and right-neighbor words in codex prose
  - Within-line slot position, W_0, W_last, and Line-0 rates

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)

DUAL5 = ["ees", "eod", "eol", "eos", "kee"]


def run_exp963() -> dict:
    print("=== Exp963 ([Hole L4-2]): Precision Anatomy of the 5 Dual-Channel Anchors ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_full(w: str) -> tuple[str, str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return p, (rem if rem else w), s

    d_info = {
        st: {
            "pharma_labels": [],
            "zodiac_labels": [],
            "prose_tokens": 0,
            "prose_folios": set(),
            "sections": Counter(),
            "curA": 0,
            "curB": 0,
            "positions": [],
            "w0": 0,
            "wlast": 0,
            "l0": 0,
            "prefixes": Counter(),
            "suffixes": Counter(),
            "surface_forms": Counter(),
            "left_nbrs": Counter(),
            "right_nbrs": Counter(),
        }
        for st in DUAL5
    }

    for r in lines:
        if not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        nw = len(ws)
        if r.locus_class == "L":
            for w in ws:
                _, st, _ = strip_full(w)
                if st in d_info:
                    if r.section == "P":
                        d_info[st]["pharma_labels"].append(f"{r.folio}:{r.locus_type}:{w}")
                    elif r.section == "Z":
                        d_info[st]["zodiac_labels"].append(f"{r.folio}:{w}")
        elif r.locus_class == "P":
            for wi, w in enumerate(ws):
                pre, st, suf = strip_full(w)
                if st not in d_info:
                    continue
                rec = d_info[st]
                rec["prose_tokens"] += 1
                rec["prose_folios"].add(r.folio)
                rec["sections"][r.section] += 1
                if r.language == "A":
                    rec["curA"] += 1
                elif r.language == "B":
                    rec["curB"] += 1
                rec["positions"].append(wi / max(nw - 1, 1))
                if wi == 0:
                    rec["w0"] += 1
                if wi == nw - 1:
                    rec["wlast"] += 1
                if r.is_para_start_line:
                    rec["l0"] += 1
                rec["prefixes"][pre if pre else "BARE"] += 1
                rec["suffixes"][suf if suf else "BARE"] += 1
                rec["surface_forms"][w] += 1
                if wi > 0:
                    rec["left_nbrs"][ws[wi - 1]] += 1
                if wi < nw - 1:
                    rec["right_nbrs"][ws[wi + 1]] += 1

    dossiers = []
    for st in DUAL5:
        rec = d_info[st]
        tot = max(rec["prose_tokens"], 1)
        ca, cb = rec["curA"], rec["curB"]
        dos = {
            "stem": st,
            "prose_tokens": rec["prose_tokens"],
            "n_prose_folios": len(rec["prose_folios"]),
            "n_surface_types": len(rec["surface_forms"]),
            "n_prefixes": len(rec["prefixes"]),
            "n_suffixes": len(rec["suffixes"]),
            "curA_pct": round(ca / max(ca + cb, 1) * 100.0, 1),
            "mean_slot": round(float(np.mean(rec["positions"])), 3) if rec["positions"] else 0.0,
            "w0_pct": round(rec["w0"] / tot * 100.0, 1),
            "wlast_pct": round(rec["wlast"] / tot * 100.0, 1),
            "l0_pct": round(rec["l0"] / tot * 100.0, 1),
            "sections": dict(rec["sections"]),
            "top_prefixes": dict(rec["prefixes"].most_common(4)),
            "top_suffixes": dict(rec["suffixes"].most_common(4)),
            "top_surface_forms": [w for w, _ in rec["surface_forms"].most_common(5)],
            "top_left_neighbors": [w for w, _ in rec["left_nbrs"].most_common(3)],
            "top_right_neighbors": [w for w, _ in rec["right_nbrs"].most_common(3)],
            "pharma_labels": rec["pharma_labels"],
            "zodiac_labels": rec["zodiac_labels"],
        }
        dossiers.append(dos)
        print(
            f"  {st:4s} | toks={dos['prose_tokens']:2d} ({dos['n_prose_folios']:2d}f, {dos['n_surface_types']:2d} forms) | "
            f"CurA={dos['curA_pct']:4.1f}% | slot={dos['mean_slot']:.3f} (W0={dos['w0_pct']:4.1f}%, Wl={dos['wlast_pct']:4.1f}%) | "
            f"P_lbls={len(dos['pharma_labels'])}, Z_lbls={len(dos['zodiac_labels'])} | top={dos['top_surface_forms'][:3]}"
        )

    out = {
        "experiment": "Exp963_Precision_Anatomy_of_5_Dual_Channel_Physical_Anchors",
        "dual5_stems": DUAL5,
        "dossiers": dossiers,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp963_precision_anatomy_of_5_dual_channel_physical_anchors.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp963()
