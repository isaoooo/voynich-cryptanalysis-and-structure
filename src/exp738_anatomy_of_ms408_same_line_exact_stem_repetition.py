#!/usr/bin/env python3
"""
Exp738 (Solid 2): Anatomy of MS 408's Positive Same-Line Exact Stem Repetition (d0 = +0.49pp)
=============================================================================================
Exp735/736 revealed that MS 408 has POSITIVE same-line exact stem repetition (d0=+0.49pp in
CurB, +1.87pp in CurA), whereas authentic Latin (Apicius/Macer -0.44..-0.28pp) and even
Hoax6_DiagramAware (-0.86pp) show NEGATIVE d0 repetition. Here we dissect MS 408's same-line
exact stem repetitions:
  1. Adjacent (Lag-1: |i-j|==1) vs Non-Adjacent (Lag-2+: |i-j|>=2) within-paragraph perm z
  2. Exact surface copy (same affix) vs Inflected stem repeat (different affix on same stem!)
  3. Universality across all 5 Davis Scribes (Hand 1..5) & Top-8 repeating stems
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps


def rep_lag_anatomy(name: str, para_lines: dict[str, list[list[tuple[str, str]]]], n_shuf: int = 80, seed: int = 738) -> dict:
    rng = np.random.default_rng(seed)

    def rates(pl: dict[str, list[list[tuple[str, str]]]]) -> tuple[float, float, float, float]:
        l1_h = l1_t = l2_h = l2_t = 0
        same_af = diff_af = 0
        for lns in pl.values():
            for ln in lns:
                L = len(ln)
                for i in range(L):
                    si, ai = ln[i]
                    for j in range(i + 1, L):
                        sj, aj = ln[j]
                        eq = 1 if si == sj else 0
                        if j - i == 1:
                            l1_h += eq
                            l1_t += 1
                        else:
                            l2_h += eq
                            l2_t += 1
                        if eq:
                            if ai == aj:
                                same_af += 1
                            else:
                                diff_af += 1
        tot_eq = same_af + diff_af
        return (
            100.0 * l1_h / max(l1_t, 1),
            100.0 * l2_h / max(l2_t, 1),
            100.0 * same_af / max(tot_eq, 1),
            100.0 * diff_af / max(tot_eq, 1),
        )

    o1, o2, o_sa, o_da = rates(para_lines)
    n1, n2, n_sa = [], [], []
    for _ in range(n_shuf):
        sh = {}
        for pid, lns in para_lines.items():
            lens = [len(ln) for ln in lns]
            pool = [x for ln in lns for x in ln]
            rng.shuffle(pool)
            out_lns, idx = [], 0
            for L in lens:
                out_lns.append(pool[idx : idx + L])
                idx += L
            sh[pid] = out_lns
        r1, r2, rsa, _ = rates(sh)
        n1.append(r1)
        n2.append(r2)
        n_sa.append(rsa)

    def zstat(o: float, ns: list[float]) -> dict:
        mu, sd = float(np.mean(ns)), float(np.std(ns))
        z = (o - mu) / sd if sd > 1e-12 else 0.0
        p = (sum(1 for x in ns if x >= o) + 1) / (n_shuf + 1)
        return {"obs_pct": round(o, 3), "null_pct": round(mu, 3), "exc_pp": round(o - mu, 3), "z": round(float(z), 2), "p": round(float(p), 4)}

    s1 = zstat(o1, n1)
    s2 = zstat(o2, n2)
    ssa = zstat(o_sa, n_sa)
    print(
        f"  {name:12s}: Lag1 {s1['exc_pp']:+.3f}pp (z={s1['z']:+.2f}, p={s1['p']:.4f}) | "
        f"Lag2+ {s2['exc_pp']:+.3f}pp (z={s2['z']:+.2f}, p={s2['p']:.4f}) | "
        f"DiffAffix={o_da:.1f}% (SameAffix {o_sa:.1f}% vs null {ssa['null_pct']:.1f}%, z={ssa['z']:+.2f})"
    )
    return {
        "name": name,
        "lag1_exact_rep": s1,
        "lag2plus_exact_rep": s2,
        "diff_affix_pct": round(o_da, 2),
        "same_affix_vs_null": ssa,
    }


def run_exp738() -> dict:
    print("=== Exp738: Anatomy of MS 408's Positive Same-Line Exact Stem Repetition ===")
    meta_lines, _, folio_meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    para_B, para_A = defaultdict(list), defaultdict(list)
    para_by_hand = defaultdict(lambda: defaultdict(list))
    rep_stems = Counter()
    for pid, fol, toks, seps in recs:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) < 5:
            continue
        pairs = [ms_split(w) for w in ws[1:-1]]
        d = fol_dial.get(fol)
        h = folio_meta.get(fol, {}).get("H", "?")
        if d == "B":
            para_B[pid].append(pairs)
        elif d == "A":
            para_A[pid].append(pairs)
        if h in ("1", "2", "3", "4", "5"):
            para_by_hand[h][pid].append(pairs)
        # Count same-line repeating stems
        sts = [p[0] for p in pairs]
        for st, c in Counter(sts).items():
            if c >= 2:
                rep_stems[st] += c - 1

    para_B = {k: v for k, v in para_B.items() if len(v) >= 2}
    para_A = {k: v for k, v in para_A.items() if len(v) >= 2}

    rB = rep_lag_anatomy("Currier_B", para_B, n_shuf=80, seed=7381)
    rA = rep_lag_anatomy("Currier_A", para_A, n_shuf=80, seed=7382)

    hands_out = {}
    for h in ("1", "2", "3", "4", "5"):
        ph = {k: v for k, v in para_by_hand[h].items() if len(v) >= 2}
        if len(ph) >= 5:
            hands_out[f"Hand_{h}"] = rep_lag_anatomy(f"Hand_{h}", ph, n_shuf=50, seed=7380 + int(h))

    top8 = [{"stem": s, "extra_sameline_repeats": c} for s, c in rep_stems.most_common(8)]
    print(f"  Top-8 same-line repeating stems: {[(x['stem'], x['extra_sameline_repeats']) for x in top8]}")

    out = {
        "experiment": "Exp738_Anatomy_of_MS408_SameLine_Exact_Stem_Repetition",
        "Currier_B": rB,
        "Currier_A": rA,
        "by_scribe": hands_out,
        "top8_repeating_stems": top8,
        "summary": {
            "curB_lag1_z": rB["lag1_exact_rep"]["z"],
            "curB_lag2plus_z": rB["lag2plus_exact_rep"]["z"],
            "curB_lag2plus_p": rB["lag2plus_exact_rep"]["p"],
            "curB_diff_affix_pct": rB["diff_affix_pct"],
            "curA_lag1_z": rA["lag1_exact_rep"]["z"],
            "curA_lag2plus_z": rA["lag2plus_exact_rep"]["z"],
            "curA_lag2plus_p": rA["lag2plus_exact_rep"]["p"],
            "n_hands_lag2plus_gt_2": sum(1 for v in hands_out.values() if v["lag2plus_exact_rep"]["z"] >= 2.0),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp738_anatomy_of_ms408_same_line_exact_stem_repetition.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp738()
