#!/usr/bin/env python3
"""
Exp544: Do Line-0 Top-6 Framing Roots (fch, pch, pa, tsh, ted, to) Classify Their Paragraph?

Prior-check context:
  - Exp320: Word-0 paragraph-initial gallows class vs Q20 3-archetype membership = NULL (p = 0.616).
    -> We DO NOT re-test Word-0 gallows as the typing key; we include it only as an internal
       negative-control comparator.
  - Exp539: Top-6 roots repeat in own body only 13.1% (framing), Other-62 57.3% (topic preview).
  - Exp540: Top-6 roots 8.2x enriched across Line-0 Words 1..end.

Tests on Currier-B/Other prose paragraphs (>= 3 lines; Q20 reported separately):
  1. Assign each paragraph a FRAME label = the dominant Top-6 root among Line-0 pure roots
     (excluding Word 0), or NONE.
  2. Does the frame label predict the paragraph's BODY pure-root distribution? Mean within-label
     JSD-to-label-centroid vs 1,000x within-section label permutation.
  3. Blind Odd->Even replication: label-specific body root profiles learned on Odd folios predict
     Even-folio paragraph labels (nearest-centroid accuracy vs permutation).
  4. Does the frame label predict body length (lines, tokens)? Kruskal-Wallis.
  5. Comparator: same tests using Word-0 gallows class (p/f/k/t/none), the Exp320 key.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kruskal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp544_line0_top6_framing_roots_vs_paragraph_typology.json"
TOP6 = ["fch", "pch", "pa", "tsh", "ted", "to"]


def _vec(cnt: Counter, vocab: list) -> np.ndarray:
    v = np.array([cnt[r] for r in vocab], dtype=float) + 0.1
    return v / v.sum()


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def _cohesion(labels, vecs):
    groups = defaultdict(list)
    for lab, v in zip(labels, vecs):
        groups[lab].append(v)
    tot, n = 0.0, 0
    for lab, vs in groups.items():
        if len(vs) < 3:
            continue
        c = np.mean(vs, axis=0)
        for v in vs:
            tot += _jsd(v, c)
            n += 1
    return tot / max(n, 1)


def _gallows_class(w: str) -> str:
    for g in ("p", "f", "k", "t"):
        if g in w:
            return g
    return "none"


def run_exp544() -> dict:
    rng = random.Random(544)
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

    def _sec(ln):
        fn = _fnum(ln.folio)
        if 75 <= fn <= 84:
            return "Balneo"
        if 103 <= fn <= 116:
            return "Q20"
        if ln.section == "H" and str(ln.language) == "B":
            return "Herbal_B"
        if ln.section == "H" and str(ln.language) == "A":
            return "Herbal_A"
        return "Other_Prose"

    paras = []
    cur, cur_fol, cur_sec = [], None, None
    for ln, tb in all_prose:
        sec = _sec(ln)
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_sec != "Herbal_A":
                paras.append((cur_fol, cur_sec, cur))
            cur, cur_fol, cur_sec = [], ln.folio, sec
        toks = []
        for t, blks in zip(ln.tokens, tb):
            cands = [b for b in blks if b in roots68]
            toks.append((t.word, cands[-1] if cands else ""))
        cur.append(toks)
    if len(cur) >= 3 and cur_sec != "Herbal_A":
        paras.append((cur_fol, cur_sec, cur))

    body_vocab_cnt = Counter()
    recs = []
    for fol, sec, pl in paras:
        l0_roots = [rt for wi, (w, rt) in enumerate(pl[0]) if wi >= 1 and rt]
        t6 = Counter(r for r in l0_roots if r in TOP6)
        frame = t6.most_common(1)[0][0] if t6 else "NONE"
        g0 = _gallows_class(pl[0][0][0]) if pl[0] else "none"
        body = Counter(rt for ln_ in pl[1:] for _, rt in ln_ if rt and rt not in TOP6)
        body_vocab_cnt.update(body)
        recs.append({
            "folio": fol, "sec": sec, "frame": frame, "g0": g0, "body": body,
            "n_lines": len(pl), "n_tokens": sum(len(x) for x in pl[1:]),
            "odd": _fnum(fol) % 2 == 1,
        })
    vocab = [r for r, c in body_vocab_cnt.most_common(40)]
    for r in recs:
        r["vec"] = _vec(r["body"], vocab)

    def _analyze(key: str, subset: list) -> dict:
        labs = [r[key] for r in subset]
        vecs = [r["vec"] for r in subset]
        secs = [r["sec"] for r in subset]
        obs = _cohesion(labs, vecs)
        # within-section label permutation
        idx_by_sec = defaultdict(list)
        for i, s in enumerate(secs):
            idx_by_sec[s].append(i)
        le = 0
        n_perm = 1000
        null = []
        for _ in range(n_perm):
            perm = list(labs)
            for s, ids in idx_by_sec.items():
                vals = [labs[i] for i in ids]
                rng.shuffle(vals)
                for i, v in zip(ids, vals):
                    perm[i] = v
            c = _cohesion(perm, vecs)
            null.append(c)
            if c <= obs + 1e-12:
                le += 1
        p_coh = (le + 1) / (n_perm + 1)

        # blind Odd -> Even nearest-centroid classification
        odd = [r for r in subset if r["odd"]]
        even = [r for r in subset if not r["odd"]]
        cents = {}
        for lab in set(r[key] for r in odd):
            vs = [r["vec"] for r in odd if r[key] == lab]
            if len(vs) >= 3:
                cents[lab] = np.mean(vs, axis=0)
        ev = [r for r in even if r[key] in cents]
        def _acc(lbls):
            hit = 0
            for r, l in zip(ev, lbls):
                pred = min(cents, key=lambda k: _jsd(r["vec"], cents[k]))
                hit += int(pred == l)
            return hit / max(len(ev), 1)
        acc = _acc([r[key] for r in ev])
        ge = 0
        for _ in range(500):
            sh = [r[key] for r in ev]
            rng.shuffle(sh)
            if _acc(sh) >= acc - 1e-12:
                ge += 1
        p_acc = (ge + 1) / 501
        maj = Counter(r[key] for r in ev).most_common(1)[0][1] / max(len(ev), 1) if ev else 0.0

        # length
        grp_lines = defaultdict(list)
        grp_tok = defaultdict(list)
        for r in subset:
            grp_lines[r[key]].append(r["n_lines"])
            grp_tok[r[key]].append(r["n_tokens"])
        g_ok = [k for k in grp_lines if len(grp_lines[k]) >= 5]
        if len(g_ok) >= 2:
            p_len = float(kruskal(*[grp_lines[k] for k in g_ok])[1])
            p_tok = float(kruskal(*[grp_tok[k] for k in g_ok])[1])
        else:
            p_len = p_tok = 1.0
        return {
            "n_paragraphs": len(subset),
            "label_counts": dict(Counter(labs).most_common()),
            "within_label_body_jsd": round(obs, 5),
            "null_mean_jsd": round(float(np.mean(null)), 5),
            "cohesion_perm_p_1000x": round(p_coh, 4),
            "blind_odd_to_even_acc": round(acc, 4),
            "blind_even_majority_baseline": round(maj, 4),
            "blind_acc_perm_p_500x": round(p_acc, 4),
            "n_even_classified": len(ev),
            "kruskal_lines_p": round(p_len, 5),
            "kruskal_tokens_p": round(p_tok, 5),
            "mean_lines_by_label": {k: round(float(np.mean(v)), 2) for k, v in grp_lines.items() if len(v) >= 5},
        }

    res = {
        "experiment": "Exp544",
        "title": "Line-0 Top-6 Framing Roots (Words 1..end) vs Paragraph Body Typology",
        "prior_check": ["Exp318", "Exp320", "Exp539", "Exp540"],
        "n_paragraphs": len(recs),
        "body_vocab_size": len(vocab),
        "ALL_CurrierB_Other": {
            "frame_top6_key": _analyze("frame", recs),
            "comparator_word0_gallows_key_exp320": _analyze("g0", recs),
        },
        "Q20_only": {
            "frame_top6_key": _analyze("frame", [r for r in recs if r["sec"] == "Q20"]),
            "comparator_word0_gallows_key_exp320": _analyze("g0", [r for r in recs if r["sec"] == "Q20"]),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp544()
