#!/usr/bin/env python3
"""
Exp554: Does an -m Continuing Line-End Shift the Next Line's 1-Line Canonical Template or Topic?

Prior-check context (src/check_prior_experiments.py):
  - Exp13: Char-level Ending->Onset domino resets to ~0% across line wraps (p=0.489).
  - Exp525: 16 canonical 1-line 3-zone (E/M/L) templates cover half of unseen pages.
  - Exp546/548/551: Length-matched (8..12w) -m continuing lines differ internally (p=0.008)
    and suppress next-line w0 qo- across 4/4 sections (OR=0.398, p=2.3e-5).

Tests on exact length-matched (8..12w) Currier-B/Other continuing body lines:
  1. Next-line canonical 3-zone template distribution (compressed E/M/L skeleton) after -m vs non-m
     (JSD + 500x within-length-stratum permutation).
  2. Template switch rate: is template(line i+1) != template(line i) higher or lower after -m?
  3. Line-to-next-line pure-68 root cosine similarity after -m vs non-m (continuity vs topic shift).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp554_m_to_next_line_1line_template_and_card_shift_audit.json"
STRATA = {8, 9, 10, 11, 12}


def _jsd(c1: Counter, c2: Counter, vocab: list) -> float:
    p = np.array([c1[k] for k in vocab], dtype=float) + 0.5
    q = np.array([c2[k] for k in vocab], dtype=float) + 0.5
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1) & set(c2)
    dot = sum(c1[k] * c2[k] for k in keys)
    n1 = sum(v * v for v in c1.values()) ** 0.5
    n2 = sum(v * v for v in c2.values()) ** 0.5
    return float(dot / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def _compress_zones(zs: list[str]) -> str:
    out = []
    for z in zs:
        if not out or out[-1] != z:
            out.append(z)
    return "".join(out[:5]) if out else "NONE"


def run_exp554() -> dict:
    rng = random.Random(554)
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

    # Learn 3-zone (E/M/L) pure-68 root partition strictly on Odd folios
    rpos = defaultdict(list)
    for ln, tb in all_prose:
        if _fnum(ln.folio) % 2 != 1:
            continue
        L = len(ln.tokens)
        for wi, blks in enumerate(tb):
            cands = [b for b in blks if b in roots68]
            if cands:
                rpos[cands[-1]].append(wi / max(L - 1, 1))
    means = {r: float(np.mean(v)) for r, v in rpos.items() if v}
    q1, q2 = np.quantile(list(means.values()), [0.333, 0.667])
    zone = {r: ("E" if m <= q1 else ("L" if m >= q2 else "M")) for r, m in means.items()}

    paras = []
    cur, cur_fol, cur_ok = [], None, False
    for ln, tb in all_prose:
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_ok:
                paras.append((cur_fol, cur))
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        rts = []
        for t, blks in zip(ln.tokens, tb):
            cands = [b for b in blks if b in roots68]
            rts.append((t.word, cands[-1] if cands else ""))
        cur.append(rts)
    if len(cur) >= 3 and cur_ok:
        paras.append((cur_fol, cur))

    items = []
    for fol, pl in paras:
        odd = _fnum(fol) % 2 == 1
        for li in range(1, len(pl) - 1):
            ws = pl[li]
            n = len(ws)
            if n not in STRATA:
                continue
            nxt = pl[li + 1]
            t_cur = _compress_zones([zone[rt] for _, rt in ws if rt in zone])
            t_nxt = _compress_zones([zone[rt] for _, rt in nxt if rt in zone])
            c_cur = Counter(rt for _, rt in ws[:-1] if rt)
            c_nxt = Counter(rt for _, rt in nxt if rt)
            items.append({
                "odd": odd, "n": n, "is_m": ws[-1][0].endswith("m"),
                "t_cur": t_cur, "t_nxt": t_nxt,
                "switched": t_cur != t_nxt,
                "cos_cur_nxt": _cos(c_cur, c_nxt),
            })

    top16_t = [t for t, _ in Counter(it["t_nxt"] for it in items).most_common(16)]
    t_vocab = top16_t + ["OTHER"]

    def _tnxt_jsd(flags):
        cm, cnm = Counter(), Counter()
        for it, fl in zip(items, flags):
            k = it["t_nxt"] if it["t_nxt"] in top16_t else "OTHER"
            (cm if fl else cnm)[k] += 1
        return _jsd(cm, cnm, t_vocab)

    obs_flags = [it["is_m"] for it in items]
    obs_jsd = _tnxt_jsd(obs_flags)
    idx_by_n = defaultdict(list)
    for i, it in enumerate(items):
        idx_by_n[it["n"]].append(i)

    ge = 0
    n_perm = 500
    for _ in range(n_perm):
        perm = list(obs_flags)
        for n, ids in idx_by_n.items():
            vals = [obs_flags[i] for i in ids]
            rng.shuffle(vals)
            for i, v in zip(ids, vals):
                perm[i] = v
        if _tnxt_jsd(perm) >= obs_jsd - 1e-12:
            ge += 1

    # Template switch rate
    a = sum(1 for it in items if it["is_m"] and it["switched"])
    b = sum(1 for it in items if it["is_m"] and not it["switched"])
    c = sum(1 for it in items if not it["is_m"] and it["switched"])
    d = sum(1 for it in items if not it["is_m"] and not it["switched"])
    or_sw, p_sw = fisher_exact([[a, b], [c, d]])

    # Topic cosine continuity
    m_cos = [it["cos_cur_nxt"] for it in items if it["is_m"]]
    nm_cos = [it["cos_cur_nxt"] for it in items if not it["is_m"]]
    p_cos = float(mannwhitneyu(m_cos, nm_cos, alternative="two-sided")[1])

    res = {
        "experiment": "Exp554",
        "title": "Does an -m Line-End Shift the Next Line's Canonical 1-Line Template or Topic Continuity?",
        "prior_check": ["Exp13", "Exp525", "Exp546", "Exp548", "Exp551"],
        "n_continuing_lines_8_to_12w": len(items),
        "next_line_template_distribution": {
            "jsd_bits": round(obs_jsd, 5),
            "length_stratified_perm_p_500x": round((ge + 1) / (n_perm + 1), 4),
        },
        "template_switch_rate": {
            "after_m_switch_pct": round(100.0 * a / max(a + b, 1), 2),
            "after_nonm_switch_pct": round(100.0 * c / max(c + d, 1), 2),
            "fisher_or": round(float(or_sw), 3),
            "fisher_p": round(float(p_sw), 5),
        },
        "cur_to_next_line_root_cosine": {
            "after_m_mean_cos": round(float(np.mean(m_cos)), 4),
            "after_nonm_mean_cos": round(float(np.mean(nm_cos)), 4),
            "mw_p": round(p_cos, 5),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp554()
