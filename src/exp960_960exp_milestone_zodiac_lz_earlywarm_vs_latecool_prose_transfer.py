#!/usr/bin/env python3
"""
Exp960 ([960-Experiment Milestone — Hole L2-3 / L4-2]): #2 Priority Crib
Channel Anatomy — Zodiac 12-Month @Lz Rare Labels: Early/Warm vs Late/Cool
Transfer into Codex Prose Sections & Syntactic Slots
===========================================================================
Exp959 discovered a 4/4 double dissociation in #1 Pharma (@Lf Plant-Part
-> W_last & Currier-A vs @Lc Jar -> W_0 & Currier-B, all p <= 0.0035).

Now we test #2 Priority Crib Channel (Zodiac @Lz rare labels, Utility 73.1):
  Partition the 12 Zodiac folios into Early/Warm (f70v2..f72r3, ranks 1-7)
  vs Late/Cool (f72v3..f73v, ranks 8-12). Do rare @Lz stems exclusive to
  Early/Warm vs Late/Cool transfer into different codex prose dialects
  (Currier A vs B), sections (Herbal, Balneo, Stars), or line slots
  (W_0, W_last, mean_slot)?

Zero historical plaintext words are claimed; NULL differences are reported
honestly.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)

EARLY_WARM_FOLS = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
LATE_COOL_FOLS = {"f72v3", "f72v2", "f72v1", "f73r", "f73v"}
ZODIAC_RANK = {
    "f70v2": 1, "f70v1": 2, "f71r": 3, "f71v": 4, "f72r1": 5, "f72r2": 6,
    "f72r3": 7, "f72v3": 8, "f72v2": 9, "f72v1": 10, "f73r": 11, "f73v": 12,
}


def run_exp960() -> dict:
    print("=== Exp960 (960-Exp Milestone): Zodiac @Lz Early/Warm vs Late/Cool Prose Transfer Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    prose_cnt = Counter()
    prose_pos = defaultdict(list)
    prose_w0 = Counter()
    prose_wl = Counter()
    prose_curA = Counter()
    prose_curB = Counter()
    prose_sec = defaultdict(Counter)

    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        nw = len(ws)
        for wi, w in enumerate(ws):
            st = strip_core(w)
            prose_cnt[st] += 1
            prose_pos[st].append(wi / max(nw - 1, 1))
            if wi == 0:
                prose_w0[st] += 1
            if wi == nw - 1:
                prose_wl[st] += 1
            if r.language == "A":
                prose_curA[st] += 1
            elif r.language == "B":
                prose_curB[st] += 1
            prose_sec[st][r.section] += 1

    top50 = {s for s, _ in prose_cnt.most_common(50)}

    z_early_cnt = Counter()
    z_late_cnt = Counter()
    z_ranks = defaultdict(list)
    for r in lines:
        if r.section != "Z" or r.locus_class != "L" or not r.tokens:
            continue
        for t in r.tokens:
            if not re.match(r"^[a-z]+$", t.word):
                continue
            st = strip_core(t.word)
            if st in top50 or len(st) < 2:
                continue
            if r.folio in EARLY_WARM_FOLS:
                z_early_cnt[st] += 1
            elif r.folio in LATE_COOL_FOLS:
                z_late_cnt[st] += 1
            if r.folio in ZODIAC_RANK:
                z_ranks[st].append(ZODIAC_RANK[r.folio])

    early_only = sorted(s for s in z_early_cnt if s not in z_late_cnt and prose_cnt[s] >= 1)
    late_only = sorted(s for s in z_late_cnt if s not in z_early_cnt and prose_cnt[s] >= 1)
    both_el = sorted(s for s in z_early_cnt if s in z_late_cnt)

    def pool_metrics(stems: list[str]) -> dict:
        tot = sum(prose_cnt[s] for s in stems)
        w0 = sum(prose_w0[s] for s in stems)
        wl = sum(prose_wl[s] for s in stems)
        ca = sum(prose_curA[s] for s in stems)
        cb = sum(prose_curB[s] for s in stems)
        pos_all = [p for s in stems for p in prose_pos[s]]
        h_cnt = sum(prose_sec[s]["H"] for s in stems)
        b_cnt = sum(prose_sec[s]["B"] for s in stems)
        s_cnt = sum(prose_sec[s]["S"] for s in stems)
        return {
            "n_stems_in_prose": len(stems),
            "n_prose_tokens": tot,
            "mean_slot": round(float(np.mean(pos_all)), 4) if pos_all else 0.0,
            "w0_pct": round(w0 / max(tot, 1) * 100.0, 2),
            "wlast_pct": round(wl / max(tot, 1) * 100.0, 2),
            "curA_pct": round(ca / max(ca + cb, 1) * 100.0, 2),
            "herbal_pct": round(h_cnt / max(tot, 1) * 100.0, 2),
            "balneo_pct": round(b_cnt / max(tot, 1) * 100.0, 2),
            "stars_pct": round(s_cnt / max(tot, 1) * 100.0, 2),
            "raw": {"tot": tot, "w0": w0, "wl": wl, "ca": ca, "cb": cb, "b": b_cnt, "s": s_cnt, "h": h_cnt},
        }

    m_e = pool_metrics(early_only)
    m_l = pool_metrics(late_only)

    pos_e = [p for s in early_only for p in prose_pos[s]]
    pos_l = [p for s in late_only for p in prose_pos[s]]
    _, p_slot = mannwhitneyu(pos_e, pos_l, alternative="two-sided") if (pos_e and pos_l) else (0.0, 1.0)
    or_ab, p_ab = fisher_exact([[m_e["raw"]["ca"], m_e["raw"]["cb"]], [m_l["raw"]["ca"], m_l["raw"]["cb"]]])
    or_w0, p_w0 = fisher_exact([[m_e["raw"]["w0"], m_e["raw"]["tot"] - m_e["raw"]["w0"]], [m_l["raw"]["w0"], m_l["raw"]["tot"] - m_l["raw"]["w0"]]])
    or_wl, p_wl = fisher_exact([[m_e["raw"]["wl"], m_e["raw"]["tot"] - m_e["raw"]["wl"]], [m_l["raw"]["wl"], m_l["raw"]["tot"] - m_l["raw"]["wl"]]])
    or_bal, p_bal = fisher_exact([[m_e["raw"]["b"], m_e["raw"]["tot"] - m_e["raw"]["b"]], [m_l["raw"]["b"], m_l["raw"]["tot"] - m_l["raw"]["b"]]])

    print(f"  Zodiac Rare @Lz Stems: Early_only={len(early_only)} (toks={m_e['n_prose_tokens']}), Late_only={len(late_only)} (toks={m_l['n_prose_tokens']}), Shared={len(both_el)}")
    print(f"    Slot   : Early={m_e['mean_slot']:.4f} vs Late={m_l['mean_slot']:.4f} (MW p={p_slot:.4f})")
    print(f"    W_0    : Early={m_e['w0_pct']:5.2f}% vs Late={m_l['w0_pct']:5.2f}% (OR={or_w0:.2f}, p={p_w0:.4f})")
    print(f"    W_last : Early={m_e['wlast_pct']:5.2f}% vs Late={m_l['wlast_pct']:5.2f}% (OR={or_wl:.2f}, p={p_wl:.4f})")
    print(f"    CurA%  : Early={m_e['curA_pct']:5.2f}% vs Late={m_l['curA_pct']:5.2f}% (OR={or_ab:.2f}, p={p_ab:.4e})")
    print(f"    Balneo%: Early={m_e['balneo_pct']:5.2f}% vs Late={m_l['balneo_pct']:5.2f}% (OR={or_bal:.2f}, p={p_bal:.4e})")

    out = {
        "experiment": "Exp960_960Exp_Milestone_Zodiac_Lz_EarlyWarm_vs_LateCool_Prose_Transfer",
        "overlap_summary": {
            "early_only_in_prose": len(early_only),
            "late_only_in_prose": len(late_only),
            "shared_early_and_late": len(both_el),
        },
        "early_warm_prose_profile": {k: v for k, v in m_e.items() if k != "raw"},
        "late_cool_prose_profile": {k: v for k, v in m_l.items() if k != "raw"},
        "tests_early_vs_late": {
            "mean_slot_mw_p": round(float(p_slot), 5),
            "w0_or": round(float(or_w0), 3),
            "w0_fisher_p": round(float(p_w0), 5),
            "wlast_or": round(float(or_wl), 3),
            "wlast_fisher_p": round(float(p_wl), 5),
            "curA_or": round(float(or_ab), 3),
            "curA_fisher_p": float(f"{p_ab:.3e}"),
            "balneo_or": round(float(or_bal), 3),
            "balneo_fisher_p": float(f"{p_bal:.3e}"),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp960_960exp_milestone_zodiac_lz_earlywarm_vs_latecool_prose_transfer.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp960()
