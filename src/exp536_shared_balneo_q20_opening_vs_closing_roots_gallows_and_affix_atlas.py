#!/usr/bin/env python3
"""
Exp536: Dissecting the Shared Balneo<->Q20 Vertical Paragraph Grammar —
Consensus Opening vs Closing Roots, Gallows/Affix Drivers & Line-0 Confound Control!

Exp535 discovered that Balneo (Scribe 2) and Q20 (Scribe 3) share the EXACT SAME
vertical opening & closing pure roots (r=+0.5514, p=0.00019, n=41).
Here we:
  1. List the Top-8 Consensus Opening Roots & Top-8 Consensus Closing Roots across
     Balneo + Q20, and correlate vertical position against 5 morphological markers:
     p/f-gallows rate, k/t-gallows rate, qo- prefix rate, -edy suffix rate, -m closer rate.
  2. CRITICAL CONFOUND CONTROL: Test whether Balneo<->Q20 vertical root correlation
     survives strictly INSIDE paragraph interiors (removing Line 0 @P0 completely!)
     vs whether it is driven primarily by Line 0's paragraph-opening header!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp536_shared_balneo_q20_opening_vs_closing_roots_gallows_and_affix_atlas.json"


def run_exp536() -> dict:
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

    # Build paragraphs for Balneo & Q20, keeping raw words for morphological marker rates
    sec_paras = defaultdict(list)
    cur, cur_fol, cur_sec = [], None, None
    morph_tot = Counter()
    morph_pf = Counter()
    morph_kt = Counter()
    morph_qo = Counter()
    morph_edy = Counter()
    morph_m = Counter()

    for ln, tb in all_prose:
        fn = _fnum(ln.folio)
        sec = "Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other")
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_sec in ("Balneo", "Q20"):
                sec_paras[cur_sec].append(cur)
            cur, cur_fol, cur_sec = [], ln.folio, sec
        seq = []
        for t, blks in zip(ln.tokens, tb):
            cands = [b for b in blks if b in roots68]
            if not cands:
                continue
            rt = cands[-1]
            seq.append(rt)
            if sec in ("Balneo", "Q20"):
                w = t.word
                morph_tot[rt] += 1
                if ("p" in w) or ("f" in w):
                    morph_pf[rt] += 1
                if ("k" in w) or ("t" in w):
                    morph_kt[rt] += 1
                if w.startswith("qo"):
                    morph_qo[rt] += 1
                if w.endswith("edy"):
                    morph_edy[rt] += 1
                if w.endswith("m") or w.endswith("g"):
                    morph_m[rt] += 1
        cur.append(seq)
    if len(cur) >= 3 and cur_sec in ("Balneo", "Q20"):
        sec_paras[cur_sec].append(cur)

    # Compute full-paragraph vpos AND interior-only (excluding Line 0) vpos!
    vpos_full = {s: defaultdict(list) for s in ("Balneo", "Q20")}
    vpos_no_l0 = {s: defaultdict(list) for s in ("Balneo", "Q20")}
    for sec in ("Balneo", "Q20"):
        for plines in sec_paras[sec]:
            m = len(plines)
            for li, seq in enumerate(plines):
                for rt in seq:
                    vpos_full[sec][rt].append(li / (m - 1))
                    if li >= 1 and m >= 4:
                        vpos_no_l0[sec][rt].append((li - 1) / (m - 2))

    shared = [r for r in sorted(roots68) if len(vpos_full["Balneo"][r]) >= 10 and len(vpos_full["Q20"][r]) >= 10]
    r_full, p_full = spearmanr(
        [float(np.mean(vpos_full["Balneo"][r])) for r in shared],
        [float(np.mean(vpos_full["Q20"][r])) for r in shared],
    )

    shared_no_l0 = [r for r in sorted(roots68) if len(vpos_no_l0["Balneo"][r]) >= 8 and len(vpos_no_l0["Q20"][r]) >= 8]
    r_no_l0, p_no_l0 = spearmanr(
        [float(np.mean(vpos_no_l0["Balneo"][r])) for r in shared_no_l0],
        [float(np.mean(vpos_no_l0["Q20"][r])) for r in shared_no_l0],
    ) if len(shared_no_l0) >= 8 else (0.0, 1.0)

    # Correlate joint vpos against morphological markers
    rows = []
    for r in shared:
        vb = float(np.mean(vpos_full["Balneo"][r]))
        vq = float(np.mean(vpos_full["Q20"][r]))
        vj = 0.5 * (vb + vq)
        nt = max(morph_tot[r], 1)
        rows.append({
            "root": r,
            "joint_vpos": round(vj, 4),
            "balneo_vpos": round(vb, 4),
            "q20_vpos": round(vq, 4),
            "pf_gallows_pct": round(100.0 * morph_pf[r] / nt, 1),
            "kt_gallows_pct": round(100.0 * morph_kt[r] / nt, 1),
            "qo_pct": round(100.0 * morph_qo[r] / nt, 1),
            "edy_pct": round(100.0 * morph_edy[r] / nt, 1),
            "m_closer_pct": round(100.0 * morph_m[r] / nt, 1),
        })
    rows.sort(key=lambda x: x["joint_vpos"])

    v_arr = [x["joint_vpos"] for x in rows]
    def _mc(key):
        rv, pv = spearmanr(v_arr, [x[key] for x in rows])
        return {"spearman_r": round(float(rv), 4), "p_value": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5)}

    morph_drivers = {
        "pf_gallows_pct": _mc("pf_gallows_pct"),
        "kt_gallows_pct": _mc("kt_gallows_pct"),
        "qo_pct": _mc("qo_pct"),
        "edy_pct": _mc("edy_pct"),
        "m_closer_pct": _mc("m_closer_pct"),
    }

    out = {
        "experiment": "Exp536",
        "n_shared_balneo_q20_roots": len(shared),
        "balneo_vs_q20_full_paragraph": {"spearman_r": round(float(r_full), 4), "p_value": float(f"{p_full:.3e}") if p_full < 1e-4 else round(float(p_full), 5)},
        "balneo_vs_q20_line0_removed_control": {
            "n_roots_tested": len(shared_no_l0),
            "spearman_r": round(float(r_no_l0), 4),
            "p_value": float(f"{p_no_l0:.3e}") if p_no_l0 < 1e-4 else round(float(p_no_l0), 5),
        },
        "morphological_drivers_of_vertical_pos": morph_drivers,
        "top8_consensus_opening_roots": rows[:8],
        "top8_consensus_closing_roots": rows[-8:][::-1],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp536 (Shared Balneo<->Q20 Vertical Grammar Dissection) saved to {OUT_JSON}")
    print(f"  Full para r={r_full:+.4f} (p={p_full:.3e}) | Line-0 REMOVED r={r_no_l0:+.4f} (p={p_no_l0:.3e}, n={len(shared_no_l0)})")
    for k, d in morph_drivers.items():
        print(f"  Driver {k:16s}: r={d['spearman_r']:+.4f} (p={d['p_value']})")
    print(f"  Top-6 Opening: {[x['root'] for x in rows[:6]]} | Top-6 Closing: {[x['root'] for x in rows[-6:][::-1]]}")
    return out


if __name__ == "__main__":
    run_exp536()
