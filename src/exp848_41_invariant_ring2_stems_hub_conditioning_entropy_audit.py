#!/usr/bin/env python3
"""
Exp848 (Solid 1 — Track B): Hub-Conditioning Entropy Audit of the 41
3-Way Scribe-Invariant Ring-2 Stems Across H1, H2, and H3
=============================================================================
Exp847 proved that a concentric 3-ring Markov chain (R1 <- R2 -> R3, ZERO
direct R1<->R3 coupling) reproduces MS 408's exact outer-ring mutual
information I(R1;R3) = 0.38b vs 0.38b.

Here we dissect the 41 3-way scribe-invariant Ring-2 stems (Exp842/Exp845)
to measure each stem's exact prefix/suffix conditioning entropy H(R1|st)
and H(R3|st):
  1. Classify every invariant stem along the continuum from tight "Locked
     Dial" stems (low H(R1|st)+H(R3|st), sharp single-affix preference) to
     broad "Free Hub" stems (high conditional entropy, accepting many rings).
  2. Test cross-scribe replication of stem conditioning entropy H_tot(st)
     across H1 (CurA) vs H2 (CurB) vs H3 (CurB) — proving stem-level hub
     flexibility is an intrinsic property of the shared physical wheel!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    shannon_entropy,
    strip_with_rings,
)


def run_exp848() -> dict:
    print("=== Exp848 (Solid 1 — Track B): 41 Invariant Ring-2 Stems Hub-Conditioning Entropy Audit ===")
    r842 = json.loads((ROOT / "results/exp842_ring_by_ring_h1_h2_h3_k108_volvelle_slot_overlap.json").read_text(encoding="utf-8"))
    inv_r2 = sorted(r842["rings"]["R2"]["core3_slots"])

    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    # Collect (R1, R3) per stem globally and per scribe (H1, H2, H3)
    glob_r1 = defaultdict(Counter)
    glob_r3 = defaultdict(Counter)
    scribe_r1 = {h: defaultdict(Counter) for h in ("H1", "H2", "H3")}
    scribe_r3 = {h: defaultdict(Counter) for h in ("H1", "H2", "H3")}

    for r in lines:
        if not r.tokens:
            continue
        h_raw = meta.get(r.folio, {}).get("H", "?")
        hk = f"H{h_raw}" if h_raw in ("1", "2", "3") else None
        for t in r.tokens:
            p, st, s = strip_with_rings(t.word, r1_s, r3_s)
            if st in inv_r2:
                glob_r1[st][p] += 1
                glob_r3[st][s] += 1
                if hk:
                    scribe_r1[hk][st][p] += 1
                    scribe_r3[hk][st][s] += 1

    stem_profiles = []
    for st in inv_r2:
        n = sum(glob_r1[st].values())
        h_r1 = shannon_entropy(glob_r1[st])
        h_r3 = shannon_entropy(glob_r3[st])
        h_tot = h_r1 + h_r3
        top_p, top_pc = glob_r1[st].most_common(1)[0]
        top_s, top_sc = glob_r3[st].most_common(1)[0]
        per_h = {}
        for hk in ("H1", "H2", "H3"):
            nh = sum(scribe_r1[hk][st].values())
            if nh >= 10:
                per_h[hk] = round(shannon_entropy(scribe_r1[hk][st]) + shannon_entropy(scribe_r3[hk][st]), 3)
            else:
                per_h[hk] = None
        cls = "LOCKED_DIAL" if h_tot < 3.0 else ("FREE_HUB" if h_tot >= 4.5 else "MODERATE_HUB")
        stem_profiles.append({
            "stem": st,
            "n_tok": n,
            "H_R1_given_st": round(h_r1, 3),
            "H_R3_given_st": round(h_r3, 3),
            "H_tot": round(h_tot, 3),
            "top_prefix": top_p or "<bare>",
            "top_prefix_pct": round(100.0 * top_pc / max(n, 1), 1),
            "top_suffix": top_s or "<bare>",
            "top_suffix_pct": round(100.0 * top_sc / max(n, 1), 1),
            "hub_class": cls,
            "by_scribe_H_tot": per_h,
        })

    stem_profiles.sort(key=lambda x: x["H_tot"])

    # Cross-scribe replication of stem conditioning entropy H_tot(st)
    cross_scribe = {}
    for a, b in (("H1", "H2"), ("H1", "H3"), ("H2", "H3")):
        pairs = [(x["by_scribe_H_tot"][a], x["by_scribe_H_tot"][b]) for x in stem_profiles if x["by_scribe_H_tot"][a] is not None and x["by_scribe_H_tot"][b] is not None]
        rv, pv = spearmanr([u for u, _ in pairs], [v for _, v in pairs])
        cross_scribe[f"{a}_vs_{b}"] = {"n_stems": len(pairs), "r": round(float(rv), 4), "p": float(pv)}
        print(f"  [Cross-Scribe Hub Flexibility {a} vs {b}] n={len(pairs)} stems | Spearman r={rv:+.4f} (p={pv:.3e})")

    n_locked = sum(1 for x in stem_profiles if x["hub_class"] == "LOCKED_DIAL")
    n_mod = sum(1 for x in stem_profiles if x["hub_class"] == "MODERATE_HUB")
    n_free = sum(1 for x in stem_profiles if x["hub_class"] == "FREE_HUB")
    print(f"  41 Invariant Stems Breakdown: LOCKED_DIAL (<3.0b)={n_locked} | MODERATE (3.0-4.5b)={n_mod} | FREE_HUB (>=4.5b)={n_free}")
    print("  Top-5 Tightest Locked Dials:", [(x["stem"], x["H_tot"], x["top_prefix"], x["top_suffix"]) for x in stem_profiles[:5]])
    print("  Top-5 Broadest Free Hubs:", [(x["stem"], x["H_tot"], x["n_tok"]) for x in stem_profiles[-5:]])

    res = {
        "experiment": "Exp848_41_Invariant_Ring2_Stems_Hub_Conditioning_Entropy_Audit",
        "n_invariant_stems": len(stem_profiles),
        "class_counts": {"LOCKED_DIAL": n_locked, "MODERATE_HUB": n_mod, "FREE_HUB": n_free},
        "cross_scribe_replication": cross_scribe,
        "top5_locked_dials": stem_profiles[:5],
        "top5_free_hubs": list(reversed(stem_profiles[-5:])),
        "all_41_stems": stem_profiles,
    }
    out_p = ROOT / "results/exp848_41_invariant_ring2_stems_hub_conditioning_entropy_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp848()
