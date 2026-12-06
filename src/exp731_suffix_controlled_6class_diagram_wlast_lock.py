#!/usr/bin/env python3
"""
Exp731 (Solid 1): Strict Suffix-Controlled Audit of the 6-Class Diagram Label W_last Lock
=========================================================================================
Exp728 proved 5/6 physical diagram label classes obey a strong length-matched W_last lock
in prose (len3+ OR=2.18..5.17). Here we test a critical confound: is that W_last lock caused
simply by diagram-label stems taking line-final suffixes (-m, -y_bare, -l/-r), OR does it
survive STRICTLY HOLDING THE EXACT SURFACE SUFFIX CONSTANT (via Mantel-Haenszel suffix
stratification and within-suffix Fisher tests on -y_bare, -l/-r, and BARE/OTHER)?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp726_length_matched_control_of_24_pharma_bridge_wlast_lock import mantel_haenszel_or


def suf_bucket(w: str, sf: str) -> str:
    if w.endswith("m") or w.endswith("g"):
        return "S_m"
    if sf in ("edy", "ey", "dy"):
        return "S_edy_ey"
    if sf in ("aiin", "ain", "in", "n"):
        return "S_in"
    if sf in ("al", "ol", "ar", "or", "l", "r"):
        return "S_liq"
    if w.endswith("y"):
        return "S_y_bare"
    return "S_other"


def run_exp731() -> dict:
    print("=== Exp731: Strict Suffix-Controlled Audit of 6-Class Diagram Label W_last Lock ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    prose_cnt = Counter()
    occ_by_stem = defaultdict(list)
    for _, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if not ws:
            continue
        L = len(ws)
        for idx, w in enumerate(ws):
            _, _, sf = split_morph(w)
            st = ms_split(w)[0]
            prose_cnt[st] += 1
            occ_by_stem[st].append((idx == L - 1, suf_bucket(w, sf)))

    top30 = {w for w, _ in prose_cnt.most_common(30)}
    univ = {w for w, c in prose_cnt.items() if w not in top30 and 2 <= c <= 50 and len(w) >= 3}

    label_stems = set()
    for r in meta_lines:
        if any(r.locus_type.endswith(suf) for suf in ("Lf", "Lc", "Ln", "Lt", "Lz", "Ls")):
            for tok in r.tokens:
                st = ms_split(tok.word)[0]
                if st in univ:
                    label_stems.add(st)

    ctrl_stems = sorted(w for w in (univ - label_stems) if prose_cnt[w] >= 5)
    lab_list = sorted(label_stems)

    # Pooled len>=3 unadjusted OR
    b_all = [r for s in lab_list for r in occ_by_stem[s]]
    c_all = [r for s in ctrl_stems for r in occ_by_stem[s]]
    b_wl = sum(1 for r in b_all if r[0])
    c_wl = sum(1 for r in c_all if r[0])
    or_raw, p_raw = fisher_exact([[b_wl, len(b_all) - b_wl], [c_wl, len(c_all) - c_wl]])

    # Exact suffix-stratified audit
    buckets = ["S_m", "S_y_bare", "S_liq", "S_in", "S_edy_ey", "S_other"]
    strata = {}
    tabs_all, tabs_nom = [], []
    for bk in buckets:
        bo = [r[0] for r in b_all if r[1] == bk]
        co = [r[0] for r in c_all if r[1] == bk]
        bw = sum(1 for x in bo if x)
        cw = sum(1 for x in co if x)
        tab = [[bw, len(bo) - bw], [cw, len(co) - cw]]
        if bo and co:
            tabs_all.append(tab)
            if bk != "S_m":
                tabs_nom.append(tab)
            or_b, p_b = fisher_exact(tab)
        else:
            or_b, p_b = 1.0, 1.0
        strata[bk] = {
            "n_lab": len(bo),
            "n_ctrl": len(co),
            "lab_wlast_pct": round(100.0 * bw / max(len(bo), 1), 2),
            "ctrl_wlast_pct": round(100.0 * cw / max(len(co), 1), 2),
            "or": round(float(or_b), 3),
            "p": float(p_b),
        }
        print(
            f"  {bk:9s} (n={len(bo):4d} vs {len(co):4d}): "
            f"W_last {strata[bk]['lab_wlast_pct']:5.1f}% vs {strata[bk]['ctrl_wlast_pct']:5.1f}% (OR={or_b:.2f}, p={p_b:.2e})"
        )

    mh_all = mantel_haenszel_or(tabs_all)
    mh_nom = mantel_haenszel_or(tabs_nom)
    # Pooled zero-m exact Fisher
    b_nm = [r[0] for r in b_all if r[1] != "S_m"]
    c_nm = [r[0] for r in c_all if r[1] != "S_m"]
    or_nm, p_nm = fisher_exact([[sum(b_nm), len(b_nm) - sum(b_nm)], [sum(c_nm), len(c_nm) - sum(c_nm)]])

    print(f"  Raw len>=3 OR={or_raw:.2f} (p={p_raw:.2e}) | Zero-m OR={or_nm:.2f} (p={p_nm:.2e})")
    print(f"  Mantel-Haenszel suffix-stratified common OR: All={mh_all:.3f} | Zero-m={mh_nom:.3f}")

    out = {
        "experiment": "Exp731_Suffix_Controlled_6Class_Diagram_Wlast_Lock",
        "n_label_stems_len3p": len(lab_list),
        "n_ctrl_stems_len3p": len(ctrl_stems),
        "raw_or": round(float(or_raw), 3),
        "raw_p": float(p_raw),
        "zero_m_or": round(float(or_nm), 3),
        "zero_m_p": float(p_nm),
        "mh_suffix_stratified_or_all": round(mh_all, 3),
        "mh_suffix_stratified_or_zero_m": round(mh_nom, 3),
        "strata": strata,
        "summary": {
            "raw_or": round(float(or_raw), 3),
            "mh_all_or": round(mh_all, 3),
            "mh_zero_m_or": round(mh_nom, 3),
            "s_liq_or": strata["S_liq"]["or"],
            "s_liq_p": strata["S_liq"]["p"],
            "s_other_or": strata["S_other"]["or"],
            "s_other_p": strata["S_other"]["p"],
            "s_ybare_or": strata["S_y_bare"]["or"],
            "s_ybare_p": strata["S_y_bare"]["p"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp731_suffix_controlled_6class_diagram_wlast_lock.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp731()
