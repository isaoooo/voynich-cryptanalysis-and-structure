#!/usr/bin/env python3
"""
Exp736 (Core Bet): 10-Gate Grand Showdown — 1-Line Structured Latin Record vs
Diagram-Blind Hoax5 vs Diagram-Aware Hoax6 vs MS 408 Real
==============================================================================
Combines ALL 8 text-only gates (Exp727) + Gate 9 (Multi-Line Exact Stem Repeat d1 z>=2.5
while d2 Ortho Echo decays) + Gate 10 (Diagram-Label Stem W_last Lock OR>=1.8)!
Tests 4 competing architectures head-to-head:
  1. MS408_Real_CurB (10/10 target)
  2. Latin_1Line_SOV_Record (Authentic Apicius formatted as 1-line records with content-noun
     labels placed at W_last + 4-state seam-coupled affixes)
  3. Hoax5_DiagramBlind_SelfEcho (Exp727: 8/8 on text gates, random label pool)
  4. Hoax6_DiagramAware_SelfEcho (Zero-meaning procedural hoaxer who ALSO draws diagram labels
     from the W_last stem pool + adds 2-line exact-repeat topical drift!)
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps
from exp721_720exp_milestone_adversarial_hoax_vs_shared_lexicon_showdown import pipe_split
from exp723_currierB_sameline_pairs_orthographic_echo_vs_lexical_audit import is_ortho_close
from exp724_24_bridge_hubs_vs_medieval_latin_materia_medica_structure import lat_stem
from exp727_725exp_milestone_selfecho_hoax_7of7_gate_decider import eval_8gates, gen_hoax5_selfecho
from exp732_multiline_decay_halflife_of_stem_echo_and_exact_repeat import decay_curve


def gen_latin_1line_record(apicius_lines: list[list[str]], seed: int = 7361) -> tuple[list[list[str]], dict[str, list[list[str]]], set[str]]:
    """Reformat authentic Apicius into 1-line records with frequent content nouns at W_last + 4-state seam affixes."""
    rng = np.random.default_rng(seed)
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
    st_cnt = Counter(lat_stem(w) for ln in apicius_lines for w in ln if len(lat_stem(w)) >= 3)
    # Top-40 mid-frequency Latin nouns act as diagram-label stems placed preferentially at W_last
    top_nouns = {w for w, c in st_cnt.most_common(90)[20:65]}

    lines, para_int = [], defaultdict(list)
    for idx, ln in enumerate(apicius_lines):
        sts = [lat_stem(w) for w in ln if len(lat_stem(w)) >= 2]
        if len(sts) < 5:
            continue
        # Move one diagram-label noun to W_last if present (SOV/label-final 1-line record!)
        for k in range(1, len(sts) - 1):
            if sts[k] in top_nouns:
                sts = sts[:k] + sts[k + 1 :] + [sts[k]]
                break
        st_cur = 0
        out_ln = []
        for j, st in enumerate(sts):
            prefs, sufs = states[st_cur]
            pr = str(rng.choice(prefs))
            sf = str(rng.choice(sufs))
            if j == len(sts) - 1:
                sf = "m" if rng.random() < 0.35 else "y"
            out_ln.append(f"{pr}|{st}|{sf}")
            st_cur = int(rng.choice(4, p=T[st_cur]))
        lines.append(out_ln)
        para_int[f"ap_{idx // 8}"].append(sts[1:-1])
    para_int = {k: v for k, v in para_int.items() if len(v) >= 6}
    return lines, para_int, top_nouns


def gen_hoax6_diagram_aware(n_lines: int = 1800, seed: int = 7362) -> tuple[list[list[str]], dict[str, list[list[str]]], set[str]]:
    """Zero-meaning procedural hoaxer who ALSO draws diagram labels from W_last pool + 2-line exact repeat!"""
    rng = np.random.default_rng(seed)
    roots = ["ch", "sh", "ok", "ot", "ol", "or", "ar", "al", "lk", "pc", "tc", "kc", "ee", "ai", "da"]
    tails = ["e", "o", "a", "d", "k", "t", "l", "r", "n", "s", "h", "i", "c", "p", "f", "m", "y", "ee", "eo", "ch"]
    body_st = [rt + tl for rt in roots for tl in tails]
    w0_st = [f"w0{i:02d}" for i in range(25)]
    # Shared diagram-label pool that sits preferentially at W_last (simulating diagram-aware hoaxer)
    diag_pool = set(body_st[60:95])
    ortho_nbrs = {s: [t for t in body_st[:80] if t != s and is_ortho_close(s, t)] for s in body_st[:80]}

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
    regimes = [body_st[r * 16 : (r + 1) * 16] + list(rng.choice(body_st[95:], size=14, replace=False)) for r in range(5)]

    lines, para_int = [], defaultdict(list)
    prev_int: list[str] = []
    for i in range(n_lines):
        para_id = f"p{i // 10}"
        if i % 60 == 0:
            reg = regimes[(i // 60) % 5]
            extra = list(rng.choice(body_st[95:], size=8, replace=False))
            active = reg + extra
            wts = 1.0 / np.arange(1, len(active) + 1)
            wts /= wts.sum()
            prev_int = []
        L = int(rng.choice([6, 7, 8, 9]))
        st_cur = 0
        interior = [str(rng.choice(active, p=wts)) for _ in range(L - 2)]
        # 2-line exact repeat persistence (copy 1 stem from previous line inside paragraph)
        if prev_int and (i % 10 != 0) and rng.random() < 0.50:
            interior[0] = str(rng.choice(prev_int))
        # Same-line 1-char ortho echo
        for k in range(len(interior) - 1):
            if interior[k] in ortho_nbrs and ortho_nbrs[interior[k]] and rng.random() < 0.35:
                cands = [c for c in ortho_nbrs[interior[k]] if c in active] or ortho_nbrs[interior[k]]
                interior[k + 1] = str(rng.choice(cands))
        rng.shuffle(interior)
        prev_int = list(interior)

        # W_last draws 45% from diagram-label pool (diagram-aware hoaxer!)
        wl = str(rng.choice(sorted(diag_pool))) if rng.random() < 0.45 else str(rng.choice(active, p=wts))
        ln_stems = [str(rng.choice(w0_st))] + interior + [wl]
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

    para_int = {k: v for k, v in para_int.items() if len(v) >= 6}
    return lines, para_int, diag_pool


def eval_10gates(name: str, lines: list[list[str]], para_int: dict[str, list[list[str]]], diag_stems: set[str], splitter, is_piped: bool, seed: int) -> dict:
    r8 = eval_8gates(name, lines, para_int, splitter, is_piped, seed=seed)
    # Gate 9: Multi-line exact stem repeat persistence (d1 rep z >= 2.5)
    p6 = {k: v for k, v in para_int.items() if len(v) >= 6}
    dc = decay_curve(name, p6, n_shuf=50, seed=seed + 700)
    d1_rep_z = dc["lags"]["d1"]["rep_z"]
    g9 = bool(d1_rep_z >= 2.5)

    # Gate 10: Diagram-label stem W_last lock (OR >= 1.8)
    wl_h = wl_t = in_h = in_t = 0
    for ln in lines:
        if len(ln) < 4:
            continue
        sts = [splitter(w)[0] for w in ln]
        for idx in range(1, len(sts)):
            hit = 1 if sts[idx] in diag_stems else 0
            if idx == len(sts) - 1:
                wl_h += hit
                wl_t += 1
            else:
                in_h += hit
                in_t += 1
    or_wl, p_wl = fisher_exact([[wl_h, wl_t - wl_h], [in_h, in_t - in_h]])
    g10 = bool(or_wl >= 1.8 and p_wl < 0.01)

    r8["d1_rep_z"] = d1_rep_z
    r8["diag_wlast_or"] = round(float(or_wl), 2)
    r8["gates"]["G9_MultiLine_ExactRep_z_ge_25"] = g9
    r8["gates"]["G10_DiagLabel_Wlast_OR_ge_18"] = g10
    r8["n_gates_passed_of_10"] = int(r8["n_gates_passed_of_8"]) + (1 if g9 else 0) + (1 if g10 else 0)
    return r8


def run_exp736() -> dict:
    print("=== Exp736 (Core Bet): 10-Gate Grand Showdown — Structured Latin vs Diagram-Aware Hoax ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    ms_B_lines, ms_B_para = [], defaultdict(list)
    prose_cnt = Counter()
    for pid, fol, toks, seps in recs:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        sts = [ms_split(w)[0] for w in ws]
        prose_cnt.update(sts)
        if fol_dial.get(fol) == "B" and len(ws) >= 5:
            ms_B_lines.append(ws)
            ms_B_para[pid].append(sts[1:-1])
    ms_B_para = {k: v for k, v in ms_B_para.items() if len(v) >= 2}
    top30 = {w for w, _ in prose_cnt.most_common(30)}
    ms_diag = {ms_split(t.word)[0] for r in meta_lines if any(r.locus_type.endswith(s) for s in ("Lf", "Lc", "Ln", "Lt", "Lz", "Ls")) for t in r.tokens if ms_split(t.word)[0] not in top30 and len(ms_split(t.word)[0]) >= 3}

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    ap_raw = lat_data["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]
    lat_lns, lat_p, lat_diag = gen_latin_1line_record(ap_raw, seed=7361)

    h5_lns, h5_p = gen_hoax5_selfecho(n_lines=1800, seed=7362)
    h5_diag = set(sorted({pipe_split(w)[0] for ln in h5_lns for w in ln})[:35])

    h6_lns, h6_p, h6_diag = gen_hoax6_diagram_aware(n_lines=1800, seed=7363)

    rows = [
        eval_10gates("MS408_Real_CurB", ms_B_lines, ms_B_para, ms_diag, ms_split, False, seed=73600),
        eval_10gates("Latin_1Line_SOV_Rec", lat_lns, lat_p, lat_diag, pipe_split, True, seed=73610),
        eval_10gates("Hoax5_DiagramBlind", h5_lns, h5_p, h5_diag, pipe_split, True, seed=73620),
        eval_10gates("Hoax6_DiagramAware", h6_lns, h6_p, h6_diag, pipe_split, True, seed=73630),
    ]
    print("\n--- 10-GATE SCORECARD ---")
    for r in rows:
        print(
            f"  {r['name']:20s}: {r['n_gates_passed_of_10']:2d}/10 | "
            f"StInt={r['StInt']:+.3f} WParaZ={r['WithinPara_z']:+5.2f} DistZ={r['WPara_Distant_z']:+5.2f} "
            f"d1RepZ={r['d1_rep_z']:+5.2f} DiagWlastOR={r['diag_wlast_or']:5.2f}"
        )

    by_nm = {r["name"]: r for r in rows}
    out = {
        "experiment": "Exp736_10Gate_Showdown_Structured_Latin_vs_DiagramAware_Hoax",
        "systems": rows,
        "summary": {
            "ms408_of_10": by_nm["MS408_Real_CurB"]["n_gates_passed_of_10"],
            "latin_1line_of_10": by_nm["Latin_1Line_SOV_Rec"]["n_gates_passed_of_10"],
            "hoax5_blind_of_10": by_nm["Hoax5_DiagramBlind"]["n_gates_passed_of_10"],
            "hoax6_aware_of_10": by_nm["Hoax6_DiagramAware"]["n_gates_passed_of_10"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp736_1line_structured_latin_record_vs_diagram_aware_hoax_showdown.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp736()
