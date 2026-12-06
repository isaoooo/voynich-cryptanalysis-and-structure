#!/usr/bin/env python3
"""
Exp556: 4-Layer Within-Folio Paragraph Retrieval Ablation (68 Roots, 29 Modifiers, Outer Affixes, Line-0 Non-p/f).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W1/W2 (5.705 bits/word residual diversity inside a single folio).
  - Exp539/545: Line-0 non-p/f pure roots preview their own paragraph body (p=3.85e-7).
  - Exp550/553: Body 68 pure roots (29.49%) + 29 modifiers (27.99%) combine to 32.05% Top-1
                within-folio paragraph retrieval (vs 19.87% chance).

Tests on 468 multi-paragraph Currier-B/Other paragraphs (even body lines h1 vs odd body lines h2 + Line 0):
  Evaluate 4 feature layers individually, all 4 combined (equal-weight cosine average),
  and leave-one-layer-out ablation (-Roots, -Mods, -Affixes, -Line0) on Top-1 retrieval (All / Odd / Even)
  plus paired Wilcoxon on own-vs-peer cosine lift!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp556_within_folio_4layer_paragraph_retrieval_ablation.json"


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1) & set(c2)
    dot = sum(c1[k] * c2[k] for k in keys)
    n1 = sum(v * v for v in c1.values()) ** 0.5
    n2 = sum(v * v for v in c2.values()) ** 0.5
    return float(dot / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def _affixes(w: str) -> list[str]:
    out = []
    for p in ROT_PREFS:
        if w.startswith(p) and len(w) > len(p) + 1:
            out.append(f"P:{p}")
            break
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            out.append(f"S:{s}")
            break
    return out


def run_exp556() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    all_prose = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        tb = [_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset) for t in ln.tokens]
        for blks in tb:
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        all_prose.append((ln, tb))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))
    mods29 = set(b for b in top97 if b not in roots68)

    paras = []
    cur, cur_fol, cur_ok = [], None, False
    for ln, tb in all_prose:
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_ok:
                paras.append((cur_fol, cur))
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        ld = []
        for t, blks in zip(ln.tokens, tb):
            rts = [b for b in blks if b in roots68]
            mds = [b for b in blks if b in mods29]
            ld.append((t.word, rts[-1] if rts else "", mds, _affixes(t.word)))
        cur.append(ld)
    if len(cur) >= 3 and cur_ok:
        paras.append((cur_fol, cur))

    def _cnts(lns):
        cr, cm, ca = Counter(), Counter(), Counter()
        for ld in lns:
            for w, rt, mds, afs in ld:
                if rt:
                    cr[rt] += 1
                for m in mds:
                    cm[m] += 1
                for a in afs:
                    ca[a] += 1
        return cr, cm, ca

    by_folio = defaultdict(list)
    recs = []
    for fol, pl in paras:
        body = pl[1:]
        if len(body) < 2:
            continue
        r1, m1, a1 = _cnts(body[0::2])
        r2, m2, a2 = _cnts(body[1::2])
        l0_nonpf = Counter(rt for w, rt, _, _ in pl[0] if rt and "p" not in w and "f" not in w)
        recs.append({
            "fol": fol, "odd": _fnum(fol) % 2 == 1,
            "r1": r1, "r2": r2, "m1": m1, "m2": m2, "a1": a1, "a2": a2, "l0": l0_nonpf,
        })
        by_folio[fol].append(len(recs) - 1)

    configs = {
        "L1_Roots68_only": ["roots"],
        "L2_Mods29_only": ["mods"],
        "L3_Affixes_only": ["affix"],
        "L4_Line0_nonpf_only": ["line0"],
        "ALL_4_LAYERS": ["roots", "mods", "affix", "line0"],
        "ABL_minus_Roots68": ["mods", "affix", "line0"],
        "ABL_minus_Mods29": ["roots", "affix", "line0"],
        "ABL_minus_Affixes": ["roots", "mods", "line0"],
        "ABL_minus_Line0": ["roots", "mods", "affix"],
    }

    hits = {k: {"All": [0, 0], "Odd": [0, 0], "Even": [0, 0]} for k in configs}
    lifts = {k: [] for k in configs}
    chance_sum = 0.0
    n_tot = 0

    for i, rec in enumerate(recs):
        f_ids = by_folio[rec["fol"]]
        if len(f_ids) < 2:
            continue
        par = "Odd" if rec["odd"] else "Even"
        chance_sum += 1.0 / len(f_ids)
        n_tot += 1
        # Precompute 4 layer score vectors over f_ids
        sc_map = {
            "roots": {j: _cos(rec["r1"], recs[j]["r2"]) for j in f_ids},
            "mods": {j: _cos(rec["m1"], recs[j]["m2"]) for j in f_ids},
            "affix": {j: _cos(rec["a1"], recs[j]["a2"]) for j in f_ids},
            "line0": {j: _cos(rec["l0"], recs[j]["r2"]) for j in f_ids},
        }
        for cname, layers in configs.items():
            comb = {j: float(np.mean([sc_map[L][j] for L in layers])) for j in f_ids}
            best = max(f_ids, key=lambda j: comb[j])
            hit = 1 if best == i else 0
            for grp in ("All", par):
                hits[cname][grp][0] += hit
                hits[cname][grp][1] += 1
            peer_mean = float(np.mean([comb[j] for j in f_ids if j != i]))
            lifts[cname].append(comb[i] - peer_mean)

    def _pct(pair):
        return round(100.0 * pair[0] / max(pair[1], 1), 2)

    summary = {}
    for cname in configs:
        arr = np.array(lifts[cname])
        pw = float(wilcoxon(arr, alternative="greater")[1])
        summary[cname] = {
            "top1_all_pct": _pct(hits[cname]["All"]),
            "top1_odd_pct": _pct(hits[cname]["Odd"]),
            "top1_even_pct": _pct(hits[cname]["Even"]),
            "mean_cos_lift": round(float(np.mean(arr)), 4),
            "wilcoxon_p": float(f"{pw:.3e}") if pw < 1e-4 else round(pw, 5),
        }

    full_acc = summary["ALL_4_LAYERS"]["top1_all_pct"]
    drops = {
        "drop_without_Roots68_pp": round(full_acc - summary["ABL_minus_Roots68"]["top1_all_pct"], 2),
        "drop_without_Mods29_pp": round(full_acc - summary["ABL_minus_Mods29"]["top1_all_pct"], 2),
        "drop_without_Affixes_pp": round(full_acc - summary["ABL_minus_Affixes"]["top1_all_pct"], 2),
        "drop_without_Line0_pp": round(full_acc - summary["ABL_minus_Line0"]["top1_all_pct"], 2),
    }

    res = {
        "experiment": "Exp556",
        "title": "4-Layer Within-Folio Paragraph Retrieval Ablation (68 Roots, 29 Modifiers, Outer Affixes, Line-0 Non-p/f)",
        "prior_check": ["Exp539", "Exp545", "Exp550", "Exp553"],
        "n_paragraphs": n_tot,
        "chance_baseline_pct": round(100.0 * chance_sum / max(n_tot, 1), 2),
        "layer_results": summary,
        "ablation_marginal_drops_pp": drops,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp556()
