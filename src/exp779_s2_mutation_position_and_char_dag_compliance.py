#!/usr/bin/env python3
"""
Exp779 (Solid 1): Exact Stem Position & Character-DAG Compliance of MS 408
S2 (Lev==1) Parent->Child Mutations
==========================================================================
Exp776 showed that 60.0% of 1-char insertions in same-folio (Parent, Child)
pairs are just 4 characters (+e, +o, +l, +d), shared across Hand-1 (CurA)
and Hand-3 (CurB) (r=+0.683, p=0.0025).

Here we test whether these 1-char mutations are accidental random copying
slips OR grammar-compliant procedural variations obeying MS 408's L->R
character-precedence DAG (Exp494):
  1. Exact stem position (Start vs Middle vs End) of INS and SUB edits vs
     uniform-position expectation.
  2. Character-DAG pair-order compliance (%) and mean adjacent bigram
     log2-probability of observed Child stems vs two matched Monte Carlo
     controls generated from the EXACT SAME Parent stems (200 draws):
       - RandPos_SameChar: exact same inserted/substituted char at a random
         position in the Parent stem.
       - RandPos_BgChar: background-frequency char at a random position.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev


def exact_edit_with_pos(parent: str, child: str) -> tuple[str, str, int]:
    """Return (op_type, char_or_pair, position_index) for Lev==1 (parent -> child)."""
    lp, lc = len(parent), len(child)
    if lp == lc:
        for i, (a, b) in enumerate(zip(parent, child)):
            if a != b:
                return "SUB", f"{a}->{b}", i
    elif lc == lp + 1:
        i = 0
        while i < lp and parent[i] == child[i]:
            i += 1
        return "INS", child[i], i
    elif lp == lc + 1:
        i = 0
        while i < lc and parent[i] == child[i]:
            i += 1
        return "DEL", parent[i], i
    return "OTHER", "?", -1


def pos_bucket(pos: int, length: int) -> str:
    if pos == 0:
        return "Start"
    if pos >= length - 1:
        return "End"
    return "Middle"


def run_exp779() -> dict:
    print("=== Exp779 (Solid 1): Stem Position & Char-DAG Compliance of S2 Mutations ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    fol_stems = defaultdict(list)
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                for t in r.tokens:
                    fol_stems[r.folio].append(ms_split(t.word)[0])

    valid_fols = [f for f in sorted(fol_stems.keys()) if len(fol_stems[f]) >= 40]
    all_cnt = Counter(w for f in valid_fols for w in fol_stems[f] if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}
    r31_100 = top100 - top30

    # Build global MS 408 stem character-precedence DAG & adjacent bigram model
    pair_order = Counter()
    adj_bi = Counter()
    adj_uni = Counter()
    bg_chars = Counter()
    for w, c in all_cnt.items():
        for ch in w:
            bg_chars[ch] += c
        padded = "^" + w + "$"
        for a, b in zip(padded, padded[1:]):
            adj_bi[(a, b)] += c
            adj_uni[a] += c
        for i in range(len(w)):
            for j in range(i + 1, len(w)):
                if w[i] != w[j]:
                    pair_order[(w[i], w[j])] += c

    V_ch = len(bg_chars) + 2
    bg_keys = sorted(bg_chars.keys())
    bg_probs = np.array([bg_chars[k] for k in bg_keys], dtype=float)
    bg_probs /= bg_probs.sum()

    def dag_compliance(w: str) -> float:
        ok = tot = 0
        for i in range(len(w)):
            for j in range(i + 1, len(w)):
                if w[i] == w[j]:
                    continue
                tot += 1
                if pair_order[(w[i], w[j])] >= pair_order[(w[j], w[i])]:
                    ok += 1
        return ok / tot if tot > 0 else 1.0

    def bigram_ll(w: str, alpha: float = 0.5) -> float:
        padded = "^" + w + "$"
        ll = 0.0
        for a, b in zip(padded, padded[1:]):
            p = (adj_bi[(a, b)] + alpha) / (adj_uni[a] + alpha * V_ch)
            ll += np.log2(p)
        return ll / (len(padded) - 1)

    parents = {}
    for s in all_cnt:
        if s in top100 or len(s) < 3:
            continue
        ps = [t for t in r31_100 if lev(s, t) == 1]
        if ps:
            parents[s] = ps

    pairs = []
    for f in valid_fols:
        ws = fol_stems[f]
        active_p = {w for w in ws if w in r31_100}
        seen_s = set()
        for w in ws:
            if w in parents and w not in seen_s:
                ps = [p for p in parents[w] if p in active_p]
                if ps:
                    seen_s.add(w)
                    best_p = max(ps, key=lambda x: all_cnt[x])
                    ot, lbl, pos = exact_edit_with_pos(best_p, w)
                    if ot in ("INS", "SUB"):
                        pairs.append((ot, lbl, pos, best_p, w))

    rng = np.random.default_rng(779)
    n_mc = 200

    def eval_group(sub_pairs: list, label: str) -> dict:
        pos_cnt = Counter()
        exp_pos = Counter()
        obs_dag = []
        obs_bi = []
        for ot, lbl, pos, p, c in sub_pairs:
            L = len(c) if ot == "INS" else len(p)
            pos_cnt[pos_bucket(pos, L)] += 1
            for k in range(L):
                exp_pos[pos_bucket(k, L)] += 1.0 / L
            obs_dag.append(dag_compliance(c))
            obs_bi.append(bigram_ll(c))

        obs_dag_m = float(np.mean(obs_dag)) * 100.0
        obs_bi_m = float(np.mean(obs_bi))

        same_dag_mc, same_bi_mc = [], []
        bg_dag_mc, bg_bi_mc = [], []
        for _ in range(n_mc):
            sd, sb, bd, bb = [], [], [], []
            for ot, lbl, _, p, _ in sub_pairs:
                if ot == "INS":
                    ch = lbl
                    rpos = int(rng.integers(0, len(p) + 1))
                    m1 = p[:rpos] + ch + p[rpos:]
                    bch = bg_keys[int(rng.choice(len(bg_keys), p=bg_probs))]
                    rpos2 = int(rng.integers(0, len(p) + 1))
                    m2 = p[:rpos2] + bch + p[rpos2:]
                else:
                    tgt_ch = lbl.split("->")[1]
                    rpos = int(rng.integers(0, len(p)))
                    m1 = p[:rpos] + tgt_ch + p[rpos + 1:]
                    bch = bg_keys[int(rng.choice(len(bg_keys), p=bg_probs))]
                    rpos2 = int(rng.integers(0, len(p)))
                    m2 = p[:rpos2] + bch + p[rpos2 + 1:]
                sd.append(dag_compliance(m1))
                sb.append(bigram_ll(m1))
                bd.append(dag_compliance(m2))
                bb.append(bigram_ll(m2))
            same_dag_mc.append(float(np.mean(sd)) * 100.0)
            same_bi_mc.append(float(np.mean(sb)))
            bg_dag_mc.append(float(np.mean(bd)) * 100.0)
            bg_bi_mc.append(float(np.mean(bb)))

        def z_and_p(obs, arr):
            arr = np.array(arr)
            m, s = float(arr.mean()), float(arr.std(ddof=1))
            z = (obs - m) / max(s, 1e-9)
            p_val = float((np.sum(arr >= obs) + 1) / (len(arr) + 1))
            return round(m, 3), round(z, 2), p_val

        sd_m, sd_z, sd_p = z_and_p(obs_dag_m, same_dag_mc)
        sb_m, sb_z, sb_p = z_and_p(obs_bi_m, same_bi_mc)
        bd_m, bd_z, bd_p = z_and_p(obs_dag_m, bg_dag_mc)
        bb_m, bb_z, bb_p = z_and_p(obs_bi_m, bg_bi_mc)

        n = len(sub_pairs)
        pos_pct = {k: round(100.0 * pos_cnt[k] / max(n, 1), 1) for k in ("Start", "Middle", "End")}
        exp_pct = {k: round(100.0 * exp_pos[k] / max(n, 1), 1) for k in ("Start", "Middle", "End")}

        print(f"  [{label}] n={n}: Pos Start/Mid/End={pos_pct['Start']}%/{pos_pct['Middle']}%/{pos_pct['End']}% (Unif {exp_pct['Start']}%/{exp_pct['Middle']}%/{exp_pct['End']}%)")
        print(f"    DAG Compliance: Obs={obs_dag_m:.2f}% vs RandPos_SameChar={sd_m:.2f}% (z={sd_z:+.2f}, p={sd_p:.4f}) | RandPos_BgChar={bd_m:.2f}% (z={bd_z:+.2f}, p={bd_p:.4f})")
        print(f"    Bigram Log2P  : Obs={obs_bi_m:.3f} vs RandPos_SameChar={sb_m:.3f} (z={sb_z:+.2f}, p={sb_p:.4f}) | RandPos_BgChar={bb_m:.3f} (z={bb_z:+.2f}, p={bb_p:.4f})")

        return {
            "n_pairs": n,
            "pos_pct": pos_pct,
            "uniform_exp_pct": exp_pct,
            "obs_dag_pct": round(obs_dag_m, 2),
            "randpos_samechar_dag_pct": sd_m,
            "randpos_samechar_dag_z": sd_z,
            "randpos_samechar_dag_p": sd_p,
            "randpos_bgchar_dag_pct": bd_m,
            "randpos_bgchar_dag_z": bd_z,
            "randpos_bgchar_dag_p": bd_p,
            "obs_bigram_ll": round(obs_bi_m, 3),
            "randpos_samechar_bi_ll": sb_m,
            "randpos_samechar_bi_z": sb_z,
            "randpos_samechar_bi_p": sb_p,
            "randpos_bgchar_bi_ll": bb_m,
            "randpos_bgchar_bi_z": bb_z,
            "randpos_bgchar_bi_p": bb_p,
        }

    ins_p = [x for x in pairs if x[0] == "INS"]
    sub_p = [x for x in pairs if x[0] == "SUB"]
    res_ins = eval_group(ins_p, "INS")
    res_sub = eval_group(sub_p, "SUB")
    res_all = eval_group(pairs, "ALL_INS_SUB")

    res = {
        "experiment": "Exp779_S2_Mutation_Position_and_Char_DAG_Compliance",
        "INS": res_ins,
        "SUB": res_sub,
        "ALL_INS_SUB": res_all,
    }
    out_p = ROOT / "results/exp779_s2_mutation_position_and_char_dag_compliance.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp779()
