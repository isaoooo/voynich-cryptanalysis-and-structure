#!/usr/bin/env python3
"""
Exp543: Line-0 Words 1..end p/f Gallows Stripping — Do Header-Mode Words Collapse to
Ordinary Body Words of Their OWN Paragraph?

Prior-check context:
  - Exp22 / Exp447: tested ONLY paragraph-initial Word 0 (mostly Herbal-A): 35-45% of p/f
    hapaxes collapse to attested words; same-folio echo lift 1.37x (p=0.036).
  - Exp540: in Currier-B/Other prose, p/f gallows are 17.3x enriched across Line-0 Words 1..end
    (NOT only Word 0) -> unexplored population.
  - Exp539: Line 0 previews its own body above same-folio peers (pure roots, p=3.7e-8).

Tests on Currier-B/Other prose paragraphs (>= 3 lines):
  1. Collapse rate: fraction of Line-0 Words 1..end p/f tokens whose minimal gallows-collapse
     candidates (p/f -> t/k/ch/sh/"") are attested (>=2) outside Line 0, vs a CONTROL population
     of Body-line k/t tokens collapsed by the symmetric rule (k/t -> p/f/ch/sh/"").
  2. Own-body echo: does a collapsed base appear in the paragraph's OWN body (lines 1..N) more
     often than in same-folio OTHER paragraph bodies? (paired Wilcoxon over paragraphs +
     1,000x within-folio label permutation).
  3. Word 0 vs Words 1..end comparison, and blind Odd vs Even folio replication.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp543_line0_words1plus_pf_stripping_vs_own_body.json"


def _collapse(w: str, src=("p", "f"), reps=("t", "k", "ch", "sh", "")) -> set:
    out = set()
    for g in src:
        if g in w:
            for rep in reps:
                w2 = w.replace(g, rep, 1)
                if len(w2) >= 2 and w2 != w:
                    out.add(w2)
    return out


def run_exp543() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    rng = random.Random(543)

    paras = []
    cur, cur_fol, cur_ok = [], None, False
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_ok:
                paras.append((cur_fol, cur))
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 3 and cur_ok:
        paras.append((cur_fol, cur))

    # Attestation counts strictly OUTSIDE Line 0 of every paragraph
    non_l0 = Counter()
    for _, pl in paras:
        for ws in pl[1:]:
            non_l0.update(ws)
    # also count all non-Line-0 prose lines across the codex (incl. Herbal-A) for attestation
    by_folio = defaultdict(list)
    for idx, (fol, _) in enumerate(paras):
        by_folio[fol].append(idx)
    bodies = [set(w for ws in pl[1:] for w in ws) for _, pl in paras]

    def _attested(cands, own_body_idx=None):
        return [c for c in cands if non_l0[c] >= 2]

    # 1. Collapse rates
    groups = {"L0_W0_pf": [0, 0], "L0_W1plus_pf": [0, 0], "Body_kt_control": [0, 0]}
    oe = {"Odd": [0, 0], "Even": [0, 0]}
    for fol, pl in paras:
        par = "Odd" if _fnum(fol) % 2 == 1 else "Even"
        for wi, w in enumerate(pl[0]):
            if "p" in w or "f" in w:
                hit = 1 if _attested(_collapse(w)) else 0
                key = "L0_W0_pf" if wi == 0 else "L0_W1plus_pf"
                groups[key][0] += hit
                groups[key][1] += 1
                if wi >= 1:
                    oe[par][0] += hit
                    oe[par][1] += 1
        for ws in pl[1:]:
            for w in ws:
                if ("k" in w or "t" in w) and not ("p" in w or "f" in w):
                    cands = _collapse(w, src=("k", "t"), reps=("p", "f", "ch", "sh", ""))
                    # exclude trivial self-collapse back via p/f (those are rare) — use same attestation
                    hit = 1 if _attested(cands) else 0
                    groups["Body_kt_control"][0] += hit
                    groups["Body_kt_control"][1] += 1

    def pct(a):
        return round(100.0 * a[0] / max(a[1], 1), 2)

    w1 = groups["L0_W1plus_pf"]
    ctl = groups["Body_kt_control"]
    or_c, p_c = fisher_exact([[w1[0], w1[1] - w1[0]], [ctl[0], ctl[1] - ctl[0]]])

    # 2. Own-body echo of collapsed bases (Words 1..end), paragraphs with >=1 same-folio peer
    own_rates, peer_rates = [], []
    oe_diff = {"Odd": [], "Even": []}
    records = []
    para_items = []
    for idx, (fol, pl) in enumerate(paras):
        peers = [j for j in by_folio[fol] if j != idx]
        bases_list = []
        for wi, w in enumerate(pl[0]):
            if wi == 0 or not ("p" in w or "f" in w):
                continue
            att = _attested(_collapse(w))
            if att:
                bases_list.append((w, att))
        if not bases_list or not peers:
            continue
        para_items.append((idx, peers, bases_list))
        own = np.mean([1.0 if any(b in bodies[idx] for b in att) else 0.0 for _, att in bases_list])
        peer = np.mean([np.mean([1.0 if any(b in bodies[j] for b in att) else 0.0 for _, att in bases_list]) for j in peers])
        own_rates.append(own)
        peer_rates.append(peer)
        par = "Odd" if _fnum(fol) % 2 == 1 else "Even"
        oe_diff[par].append(own - peer)
        for w, att in bases_list[:2]:
            if len(records) < 12 and any(b in bodies[idx] for b in att):
                records.append({"folio": fol, "line0_word": w, "collapsed_bases_in_own_body": sorted(b for b in att if b in bodies[idx])[:3]})

    diffs = [a - b for a, b in zip(own_rates, peer_rates)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    p_w = float(wilcoxon(nz, alternative="greater")[1]) if len(nz) >= 6 else 1.0

    # Within-folio label permutation (swap own-body with a random same-folio peer body)
    obs = float(np.mean(own_rates)) if own_rates else 0.0
    ge = 0
    n_perm = 1000
    for _ in range(n_perm):
        vals = []
        for idx, peers, bl in para_items:
            pick = rng.choice([idx] + peers)
            vals.append(np.mean([1.0 if any(b in bodies[pick] for b in att) else 0.0 for _, att in bl]))
        if np.mean(vals) >= obs - 1e-12:
            ge += 1
    p_perm = (ge + 1) / (n_perm + 1)

    res = {
        "experiment": "Exp543",
        "title": "Line-0 Words 1..end p/f Gallows Stripping vs Own-Body Echo",
        "prior_check": ["Exp22", "Exp294", "Exp447", "Exp539", "Exp540"],
        "n_currierB_other_paragraphs": len(paras),
        "collapse_rates": {
            "L0_W0_pf": {"n": groups["L0_W0_pf"][1], "attested_collapse_pct": pct(groups["L0_W0_pf"])},
            "L0_W1plus_pf": {"n": w1[1], "attested_collapse_pct": pct(w1)},
            "Body_kt_symmetric_control": {"n": ctl[1], "attested_collapse_pct": pct(ctl)},
            "w1plus_vs_control_fisher_or": round(float(or_c), 3),
            "w1plus_vs_control_fisher_p": float(f"{p_c:.3e}") if p_c < 1e-4 else round(float(p_c), 5),
            "blind_odd_w1plus_pct": pct(oe["Odd"]),
            "blind_even_w1plus_pct": pct(oe["Even"]),
        },
        "own_body_echo_w1plus": {
            "n_paragraphs": len(own_rates),
            "own_body_echo_pct": round(100.0 * obs, 2),
            "same_folio_peer_echo_pct": round(100.0 * float(np.mean(peer_rates)), 2) if peer_rates else 0.0,
            "lift_ratio": round(obs / max(float(np.mean(peer_rates)), 1e-9), 3) if peer_rates else 0.0,
            "wilcoxon_p": float(f"{p_w:.3e}") if p_w < 1e-4 else round(p_w, 5),
            "within_folio_perm_p_1000x": round(p_perm, 4),
            "odd_mean_diff": round(float(np.mean(oe_diff["Odd"])) if oe_diff["Odd"] else 0.0, 4),
            "even_mean_diff": round(float(np.mean(oe_diff["Even"])) if oe_diff["Even"] else 0.0, 4),
        },
        "examples": records,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp543()
