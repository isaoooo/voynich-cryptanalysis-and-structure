#!/usr/bin/env python3
"""
Exp535: Is Paragraph Vertical Progression (Opening -> Middle -> Short Closing)
Universal Across Herbal-A, Balneo & Q20 — And Do the SAME Roots Open & Close?

Exp532 proved Q20 starred paragraphs progress vertically (Opening vs Closing JSD
p=0.002, Blind Odd->Even vertical root pos r=+0.5013).
Here we extend the exact same test to Herbal-A and Balneo paragraphs (>= 3 lines):
  1. Card length profile (Opening -> Middle -> Closing) in Herbal-A, Balneo, Q20.
  2. Opening vs Closing pure-68 root JSD (500x perm) in Herbal-A and Balneo.
  3. Cross-section correlation of per-root vertical paragraph positions
     (Q20 vs Balneo, Q20 vs Herbal-A, Balneo vs Herbal-A): do the EXACT SAME
     roots open paragraphs and close paragraphs across the entire codex?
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
from exp527_1line_templates_by_section_and_paragraph_header_vs_body import _perm_jsd_p

OUT_JSON = ROOT / "results" / "exp535_herbalA_and_balneo_paragraph_vertical_progression_vs_q20.json"


def run_exp535() -> dict:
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

    sec_paras = defaultdict(list)
    cur, cur_fol, cur_sec = [], None, None
    for ln, tb in all_prose:
        fn = _fnum(ln.folio)
        sec = "Herbal_A" if (ln.section == "H" and str(ln.language) == "A") else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_sec in ("Herbal_A", "Balneo", "Q20"):
                sec_paras[cur_sec].append((cur_fol, cur))
            cur, cur_fol, cur_sec = [], ln.folio, sec
        seq = [cands[-1] for blks in tb if (cands := [b for b in blks if b in roots68])]
        cur.append((len(ln.tokens), seq))
    if len(cur) >= 3 and cur_sec in ("Herbal_A", "Balneo", "Q20"):
        sec_paras[cur_sec].append((cur_fol, cur))

    sec_res = {}
    sec_vpos = {s: defaultdict(list) for s in ("Herbal_A", "Balneo", "Q20")}

    for s_idx, sec in enumerate(("Herbal_A", "Balneo", "Q20")):
        paras = sec_paras[sec]
        op_r, md_r, cl_r = [], [], []
        op_l, md_l, cl_l = [], [], []
        vo, ve = defaultdict(list), defaultdict(list)
        for fol, plines in paras:
            is_odd = (_fnum(fol) % 2 == 1)
            m = len(plines)
            for li, (tlen, seq) in enumerate(plines):
                vrel = li / (m - 1)
                for r in seq:
                    sec_vpos[sec][r].append(vrel)
                    (vo if is_odd else ve)[r].append(vrel)
                if li == 0:
                    op_r.extend(seq); op_l.append(tlen)
                elif li == m - 1:
                    cl_r.extend(seq); cl_l.append(tlen)
                else:
                    md_r.extend(seq); md_l.append(tlen)
        jsd_oc, p_oc = _perm_jsd_p(op_r, cl_r, seed=5350 + s_idx, n_perm=500)
        cm = [r for r in roots68 if len(vo[r]) >= 5 and len(ve[r]) >= 5]
        r_oe, p_oe = spearmanr([float(np.mean(vo[r])) for r in cm], [float(np.mean(ve[r])) for r in cm]) if len(cm) >= 8 else (0.0, 1.0)
        sec_res[sec] = {
            "n_paragraphs": len(paras),
            "len_open_mid_close": [round(float(np.mean(op_l)), 2), round(float(np.mean(md_l)), 2), round(float(np.mean(cl_l)), 2)],
            "open_vs_close_jsd_bits": round(jsd_oc, 4),
            "open_vs_close_perm_p": round(p_oc, 4),
            "odd_even_vpos_r": round(float(r_oe), 4),
            "odd_even_vpos_p": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
            "n_roots_oe": len(cm),
        }

    def _xsec(s1, s2):
        cm = [r for r in roots68 if len(sec_vpos[s1][r]) >= 10 and len(sec_vpos[s2][r]) >= 10]
        if len(cm) < 8:
            return {"n_shared": len(cm), "spearman_r": 0.0, "p_value": 1.0}
        rv, pv = spearmanr([float(np.mean(sec_vpos[s1][r])) for r in cm], [float(np.mean(sec_vpos[s2][r])) for r in cm])
        return {"n_shared": len(cm), "spearman_r": round(float(rv), 4), "p_value": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5)}

    xsec = {
        "Balneo_vs_Q20": _xsec("Balneo", "Q20"),
        "HerbalA_vs_Q20": _xsec("Herbal_A", "Q20"),
        "HerbalA_vs_Balneo": _xsec("Herbal_A", "Balneo"),
    }

    out = {
        "experiment": "Exp535",
        "by_section": sec_res,
        "cross_section_vertical_root_pos": xsec,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp535 (Codex-Wide Paragraph Vertical Progression) saved to {OUT_JSON}")
    for sec, d in sec_res.items():
        print(f"  {sec:8s} (n={d['n_paragraphs']:3d}): len={d['len_open_mid_close']} | O-vs-C JSD={d['open_vs_close_jsd_bits']:.4f}b (p={d['open_vs_close_perm_p']}) | Odd->Even vpos r={d['odd_even_vpos_r']:+.3f} (p={d['odd_even_vpos_p']})")
    for k, d in xsec.items():
        print(f"  Cross-sec {k:18s}: r={d['spearman_r']:+.4f} (p={d['p_value']}, n={d['n_shared']})")
    return out


if __name__ == "__main__":
    run_exp535()
