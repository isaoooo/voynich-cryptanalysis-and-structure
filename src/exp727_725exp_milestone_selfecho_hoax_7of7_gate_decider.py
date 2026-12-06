#!/usr/bin/env python3
"""
Exp727 (Core Bet — 725-Experiment Milestone): Can a Zero-Meaning Self-Echo Procedural Hoax
Pass ALL 8/8 Statistical Gates (Exp721 7 Gates + Exp723 Distant-Pair Within-Para Null)?
==========================================================================================
Exp721 showed single-knob procedural hoaxes reached 6/7; Exp723 then proved that 100% of
Currier B's within-paragraph same-line pairing (Gate 7, z=+4.81) was orthographic echo
(Lev<=2), with strictly distant stems at z=-0.41 (p=0.65 NULL).
Here we test Hoax5_Regime_SelfEcho_Seam: a 100% zero-meaning procedural generator with:
  (1) 5 folio-level topic regimes (Fano burstiness >= 1.15)
  (2) 4-state seam-coupled affixes with physical line-break reset (AfInt, Wrap, sdL1, sdL2)
  (3) Purely mechanical same-line 1-char orthographic echo (copies a prior interior stem on
      the same line and mutates 1 char to an attested neighbor stem, then shuffles interior!)
If Hoax5 passes ALL 8/8 statistical gates, it proves definitively that ZERO statistical
gates on text alone can rule out a zero-meaning procedural hoax — making cross-section
physical/diagram anchors (like Exp720/722/726) the ONLY path to falsifying hoax models.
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
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps
from exp721_720exp_milestone_adversarial_hoax_vs_shared_lexicon_showdown import eval_7gates, pipe_split
from exp723_currierB_sameline_pairs_orthographic_echo_vs_lexical_audit import distant_sameline_excess, is_ortho_close


def gen_hoax5_selfecho(n_lines: int = 1800, seed: int = 727) -> tuple[list[list[str]], dict[str, list[list[str]]]]:
    rng = np.random.default_rng(seed)
    # Build 300 realistic 3-4 char stems grouped in orthographic families (Lev<=2 neighbors!)
    roots = ["ch", "sh", "ok", "ot", "ol", "or", "ar", "al", "lk", "pc", "tc", "kc", "ee", "ai", "da"]
    tails = ["e", "o", "a", "d", "k", "t", "l", "r", "n", "s", "h", "i", "c", "p", "f", "m", "y", "ee", "eo", "ch"]
    body_st = []
    for rt in roots:
        for tl in tails:
            body_st.append(rt + tl)
    w0_st = [f"w0{i:02d}" for i in range(25)]
    wl_st = [f"wl{i:02d}" for i in range(25)]

    # Precompute orthographic neighbor map (Lev<=2 or shared 2-char prefix, excluding self)
    ortho_nbrs = {}
    for s in body_st[:80]:
        ortho_nbrs[s] = [t for t in body_st[:80] if t != s and is_ortho_close(s, t)]

    # 4-state seam-coupled affix grammar
    states = [
        (["", "o", "d"], ["", "r", "l"]),
        (["", "o", "s"], ["l", "r", "n"]),
        (["qo", "qok", "ch"], ["edy", "ey", "dy"]),
        (["sh", "ot", "ok"], ["aiin", "ain", "edy"]),
    ]
    T = np.array([
        [0.45, 0.30, 0.20, 0.05],
        [0.40, 0.30, 0.10, 0.20],
        [0.15, 0.10, 0.40, 0.35],
        [0.10, 0.20, 0.45, 0.25],
    ])

    # 5 distinct topic regimes (each emphasizes a different slice of top-80 stems -> Fano ~ 1.25)
    regimes = [body_st[r * 16 : (r + 1) * 16] + list(rng.choice(body_st[80:], size=14, replace=False)) for r in range(5)]

    lines = []
    para_int = defaultdict(list)
    for i in range(n_lines):
        para_id = f"p{i // 10}"
        if i % 60 == 0:
            reg = regimes[(i // 60) % 5]
            extra = list(rng.choice(body_st[80:], size=8, replace=False))
            active = reg + extra
            wts = 1.0 / np.arange(1, len(active) + 1)
            wts /= wts.sum()
        L = int(rng.choice([6, 7, 8, 9]))
        st_cur = 0
        ln_stems = [str(rng.choice(w0_st))]
        interior = [str(rng.choice(active, p=wts)) for _ in range(L - 2)]

        # Purely mechanical same-line orthographic echo: 35% chance to mutate an interior stem into an ortho-close neighbor
        for k in range(len(interior) - 1):
            if interior[k] in ortho_nbrs and ortho_nbrs[interior[k]] and rng.random() < 0.35:
                # Choose an ortho-close neighbor that is also in active regime if possible
                cands = [c for c in ortho_nbrs[interior[k]] if c in active]
                if not cands:
                    cands = ortho_nbrs[interior[k]]
                interior[k + 1] = str(rng.choice(cands))
        rng.shuffle(interior)  # strictly unordered!
        ln_stems = ln_stems + interior + [str(rng.choice(wl_st))]

        ln = []
        for j, st in enumerate(ln_stems):
            prefs, sufs = states[st_cur]
            pr = str(rng.choice(prefs))
            sf = str(rng.choice(sufs))
            if j == L - 1:
                sf = "m" if rng.random() < 0.35 else "y"
            ln.append(f"{pr}|{st}|{sf}")
            st_cur = int(rng.choice(4, p=T[st_cur]))
        lines.append(ln)
        para_int[para_id].append(interior)

    return lines, para_int


def eval_8gates(name: str, lines: list[list[str]], para_int: dict[str, list[list[str]]], splitter, is_piped: bool, seed: int) -> dict:
    r7 = eval_7gates(name, lines, para_int, splitter, is_piped, seed=seed)
    top45 = {w for w, _ in Counter(w for lns in para_int.values() for ln in lns for w in ln).most_common(45)}
    dist_p = distant_sameline_excess(para_int, top45, n_shuf=60, seed=seed + 500)
    g8 = bool(dist_p["perm_z"] < 2.0)
    r7["WPara_Distant_z"] = dist_p["perm_z"]
    r7["gates"]["G8_Distant_WithinPara_Null_lt_2"] = g8
    r7["n_gates_passed_of_8"] = int(r7["n_gates_passed"]) + (1 if g8 else 0)
    return r7


def run_exp727() -> dict:
    print("=== Exp727 (725-Exp Milestone): Can Zero-Meaning Self-Echo Hoax Pass ALL 8/8 Gates? ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    ms_B_lines = []
    ms_B_para = defaultdict(list)
    for pid, fol, toks, seps in recs:
        if fol_dial.get(fol) != "B":
            continue
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            ms_B_lines.append(ws)
            ms_B_para[pid].append([ms_split(w)[0] for w in ws[1:-1]])
    ms_B_para = {k: v for k, v in ms_B_para.items() if len(v) >= 2}

    h5_lns, h5_p = gen_hoax5_selfecho(n_lines=1800, seed=7271)

    rows = [
        eval_8gates("MS408_Real_CurB", ms_B_lines, ms_B_para, ms_split, False, seed=72700),
        eval_8gates("Hoax5_Regime_SelfEcho", h5_lns, h5_p, pipe_split, True, seed=72710),
    ]
    for r in rows:
        print(
            f"  {r['name']:22s}: StInt={r['StInt']:+.3f} AfInt={r['AfInt']:+.3f} Wrap={r['Wrap']:4.1f}% "
            f"sdL1={r['sdL1']:+5.1f} sdL2={r['sdL2']:+5.1f} Fano={r['Fano']:.2f} "
            f"WParaZ={r['WithinPara_z']:+5.2f} DistZ={r['WPara_Distant_z']:+5.2f} | {r['n_gates_passed_of_8']}/8"
        )

    by_nm = {r["name"]: r for r in rows}
    out = {
        "experiment": "Exp727_725Exp_Milestone_SelfEcho_Hoax_8Gate_Decider",
        "milestone": "725-Experiment Milestone",
        "systems": rows,
        "summary": {
            "ms408_gates_of_8": by_nm["MS408_Real_CurB"]["n_gates_passed_of_8"],
            "hoax5_selfecho_gates_of_8": by_nm["Hoax5_Regime_SelfEcho"]["n_gates_passed_of_8"],
            "hoax5_fano": by_nm["Hoax5_Regime_SelfEcho"]["Fano"],
            "hoax5_wpara_z": by_nm["Hoax5_Regime_SelfEcho"]["WithinPara_z"],
            "hoax5_distant_z": by_nm["Hoax5_Regime_SelfEcho"]["WPara_Distant_z"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp727_725exp_milestone_selfecho_hoax_7of7_gate_decider.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp727()
