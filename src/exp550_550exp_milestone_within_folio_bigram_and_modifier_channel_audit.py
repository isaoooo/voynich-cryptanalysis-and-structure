#!/usr/bin/env python3
"""
Exp550 (550-Experiment Milestone): Within-Folio Paragraph Differentiation — Pure 68 Roots vs
2-Root Bigrams vs 29 Modifier Blocks (15 Left-Head + 14 Right-Core).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W1/W2 (5.705 bits/word residual diversity inside a folio).
  - Exp317: 5-slot phrase sequences show burstiness within recipes.
  - Exp511/513: 15 Left-Head & 14 Right-Core modifier blocks systematically shift line position.
  - Exp547: Single pure-68 roots do NOT form a fixed Odd->Even paragraph-switching hierarchy (p=0.833).

Tests on multi-paragraph Currier-B/Other folios (>= 3 paragraphs of >= 3 lines, BODY lines 1..N only):
  1. Split-half within-paragraph vs same-folio-other-paragraph cosine lift (even body lines vs odd body
     lines of each paragraph!) across 4 feature channels:
       (a) Single pure-68 roots
       (b) Adjacent pure-68 2-root bigrams
       (c) 29 Modifier blocks (15 Left-Head + 14 Right-Core)
       (d) Raw surface words (upper-bound reference)
  2. Test whether the 29 modifier blocks have a blind Odd->Even replicating within-folio paragraph
     dispersion hierarchy (unlike single pure-68 roots in Exp547).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp550_550exp_milestone_within_folio_bigram_and_modifier_channel_audit.json"


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1) & set(c2)
    dot = sum(c1[k] * c2[k] for k in keys)
    n1 = sum(v * v for v in c1.values()) ** 0.5
    n2 = sum(v * v for v in c2.values()) ** 0.5
    return float(dot / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def run_exp550() -> dict:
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
        line_data = []
        for t, blks in zip(ln.tokens, tb):
            rts = [b for b in blks if b in roots68]
            mds = [b for b in blks if b in mods29]
            line_data.append((t.word, rts[-1] if rts else "", mds))
        cur.append(line_data)
    if len(cur) >= 3 and cur_ok:
        paras.append((cur_fol, cur))

    # Build per-paragraph half-body representations (even body lines vs odd body lines, strictly Lines 1..N)
    def _extract_feats(lines_subset):
        c_rt, c_bg, c_md, c_rw = Counter(), Counter(), Counter(), Counter()
        for ld in lines_subset:
            prev_rt = ""
            for w, rt, mds in ld:
                c_rw[w] += 1
                if rt:
                    c_rt[rt] += 1
                    if prev_rt:
                        c_bg[(prev_rt, rt)] += 1
                    prev_rt = rt
                else:
                    prev_rt = ""
                for m in mds:
                    c_md[m] += 1
        return {"single_68roots": c_rt, "root_bigrams": c_bg, "modifiers_29": c_md, "raw_words": c_rw}

    by_folio = defaultdict(list)
    p_recs = []
    for idx, (fol, pl) in enumerate(paras):
        body = pl[1:]
        if len(body) < 2:
            continue
        h1 = _extract_feats(body[0::2])
        h2 = _extract_feats(body[1::2])
        full_md = h1["modifiers_29"] + h2["modifiers_29"]
        p_recs.append({"fol": fol, "odd": _fnum(fol) % 2 == 1, "h1": h1, "h2": h2, "full_md": full_md})
        by_folio[fol].append(len(p_recs) - 1)

    channels = {}
    for ch in ("single_68roots", "root_bigrams", "modifiers_29", "raw_words"):
        own_v, peer_v = [], []
        oe = {"Odd": [], "Even": []}
        for i, rec in enumerate(p_recs):
            peers = [j for j in by_folio[rec["fol"]] if j != i]
            if not peers:
                continue
            oc = _cos(rec["h1"][ch], rec["h2"][ch])
            pc = float(np.mean([0.5 * (_cos(rec["h1"][ch], p_recs[j]["h2"][ch]) + _cos(rec["h2"][ch], p_recs[j]["h1"][ch])) for j in peers]))
            own_v.append(oc)
            peer_v.append(pc)
            oe["Odd" if rec["odd"] else "Even"].append(oc - pc)
        diffs = np.array(own_v) - np.array(peer_v)
        p_w = float(wilcoxon(diffs, alternative="greater")[1]) if len(diffs) >= 10 else 1.0
        channels[ch] = {
            "n_paragraphs": len(diffs),
            "own_para_split_cos": round(float(np.mean(own_v)), 4),
            "same_folio_peer_cos": round(float(np.mean(peer_v)), 4),
            "delta": round(float(np.mean(diffs)), 4),
            "lift_ratio": round(float(np.mean(own_v)) / max(float(np.mean(peer_v)), 1e-6), 3),
            "wilcoxon_p": float(f"{p_w:.3e}") if p_w < 1e-4 else round(p_w, 5),
            "odd_delta": round(float(np.mean(oe["Odd"])), 4),
            "even_delta": round(float(np.mean(oe["Even"])), 4),
        }

    # 2. Modifier-29 within-folio paragraph dispersion blind Odd->Even check
    multi_fols = {f: [p_recs[i]["full_md"] for i in ids] for f, ids in by_folio.items() if len(ids) >= 3}

    def _disp(fsub):
        cs, ds = defaultdict(float), defaultdict(int)
        for fol, plist in fsub.items():
            lens = np.array([sum(c.values()) for c in plist], dtype=float)
            if lens.sum() == 0:
                continue
            probs = lens / lens.sum()
            K = len(plist)
            for m in mods29:
                obs = np.array([c[m] for c in plist], dtype=float)
                if obs.sum() < 3:
                    continue
                exp = obs.sum() * probs
                cs[m] += float(np.sum((obs - exp) ** 2 / np.maximum(exp, 1e-9)))
                ds[m] += (K - 1)
        return {m: cs[m] / ds[m] for m in mods29 if ds[m] >= 5}

    d_odd = _disp({f: p for f, p in multi_fols.items() if _fnum(f) % 2 == 1})
    d_even = _disp({f: p for f, p in multi_fols.items() if _fnum(f) % 2 == 0})
    sh = sorted(set(d_odd) & set(d_even))
    r_m_oe, p_m_oe = spearmanr([d_odd[m] for m in sh], [d_even[m] for m in sh]) if len(sh) >= 5 else (0.0, 1.0)

    res = {
        "experiment": "Exp550",
        "title": "550-Experiment Milestone: Within-Folio Paragraph Differentiation Across 4 Channels (Roots, Bigrams, 29 Modifiers, Raw Words)",
        "prior_check": ["Exp317", "Exp511", "Exp513", "Exp547"],
        "split_half_own_para_vs_same_folio_peer": channels,
        "modifier29_dispersion_odd_even": {
            "n_shared_modifiers": len(sh),
            "spearman_r": round(float(r_m_oe), 4),
            "p_value": round(float(p_m_oe), 5),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp550()
