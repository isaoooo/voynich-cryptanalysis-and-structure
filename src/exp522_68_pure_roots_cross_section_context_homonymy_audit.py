#!/usr/bin/env python3
"""
Exp522: Homonymy / Many-to-One Compression Audit Across MS 408's 68 Pure Roots!

If MS 408's 97 atomic blocks compress a larger vocabulary many-to-one (Exp520),
then a single Voynich root shared across Herbal-A, Balneo, and Q20 should show
strong cross-section context drift (different neighbors in Herbal-A vs Q20 =
different merged underlying words), exceeding its within-section Odd<->Even
context reliability!
We test:
  1. Within-section Odd<->Even context cosine vs Cross-section (Herbal-A vs Q20,
     Balneo vs Q20) context cosine across all shared MS 408 pure roots (Wilcoxon).
  2. Benchmark MS 408's Homonymy Gap directly against:
     (a) Uncompressed Latin stems (Macer vs Apicius), and
     (b) C1 2-Char Consonant-Compressed Latin (Macer vs Apicius)!
  3. Rank MS 408's most homonymous (drifting) vs most stable (monosemous) roots!
"""
import json
import re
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
from exp521_latin_3compression_mechanisms_vs_ms408_97blocks_showdown import _c1_cons2

OUT_JSON = ROOT / "results" / "exp522_68_pure_roots_cross_section_context_homonymy_audit.json"


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1.keys()) & set(c2.keys())
    num = sum(c1[k] * c2[k] for k in keys)
    n1 = float(np.sqrt(sum(v * v for v in c1.values())))
    n2 = float(np.sqrt(sum(v * v for v in c2.values())))
    return float(num / max(n1 * n2, 1e-9))


def _homonymy_audit(lines_a: list[list[str]], lines_b: list[list[str]], vocab_set: set[str], min_cnt: int = 12) -> dict:
    def _ctx(lines):
        c_all = defaultdict(Counter)
        c_odd = defaultdict(Counter)
        c_even = defaultdict(Counter)
        freq = Counter()
        for idx, ln in enumerate(lines):
            is_odd = (idx % 2 == 1)
            for j, w in enumerate(ln):
                if w not in vocab_set:
                    continue
                freq[w] += 1
                for dj, tag in ((-1, "L:"), (1, "R:")):
                    if 0 <= j + dj < len(ln):
                        nb = tag + ln[j + dj]
                        c_all[w][nb] += 1
                        (c_odd if is_odd else c_even)[w][nb] += 1
        return freq, c_all, c_odd, c_even

    fa, ca, cao, cae = _ctx(lines_a)
    fb, cb, cbo, cbe = _ctx(lines_b)
    shared = [w for w in vocab_set if fa[w] >= min_cnt and fb[w] >= min_cnt]

    rows = []
    for w in shared:
        within_a = _cos(cao[w], cae[w])
        within_b = _cos(cbo[w], cbe[w])
        within_mean = 0.5 * (within_a + within_b)
        cross_ab = _cos(ca[w], cb[w])
        gap = within_mean - cross_ab
        rows.append({
            "unit": w,
            "count_A": int(fa[w]),
            "count_B": int(fb[w]),
            "within_reliability_cos": round(within_mean, 4),
            "cross_domain_cos": round(cross_ab, 4),
            "homonymy_gap": round(gap, 4),
        })
    rows.sort(key=lambda x: x["homonymy_gap"], reverse=True)
    gaps = [r["homonymy_gap"] for r in rows]
    wp = float(wilcoxon(gaps).pvalue) if len(gaps) >= 6 else 1.0
    return {
        "n_shared_units": len(rows),
        "mean_within_cos": round(float(np.mean([r["within_reliability_cos"] for r in rows])), 4) if rows else 0.0,
        "mean_cross_cos": round(float(np.mean([r["cross_domain_cos"] for r in rows])), 4) if rows else 0.0,
        "mean_homonymy_gap": round(float(np.mean(gaps)), 4) if gaps else 0.0,
        "wilcoxon_p_gap_gt_0": float(f"{wp:.3e}") if wp < 1e-4 else round(wp, 5),
        "top5_most_drifting": rows[:5],
        "top5_most_stable": rows[-5:][::-1],
    }


def run_exp522() -> dict:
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
    parsed = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        sec = "Herbal_A" if (ln.section == "H" and str(ln.language) == "A") else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
        tb = []
        for t in ln.tokens:
            blks = _split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset)
            tb.append(blks)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        parsed.append((sec, tb))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))

    sec_lines = defaultdict(list)
    for sec, tb in parsed:
        if sec in ("Herbal_A", "Balneo", "Q20"):
            seq = [([b for b in blks if b in roots68][-1] if any(b in roots68 for b in blks) else "__O__") for blks in tb]
            sec_lines[sec].append(seq)

    ms_hq = _homonymy_audit(sec_lines["Herbal_A"], sec_lines["Q20"], roots68, min_cnt=12)
    ms_bq = _homonymy_audit(sec_lines["Balneo"], sec_lines["Q20"], roots68, min_cnt=12)

    # Benchmark against Latin Macer vs Apicius (Uncompressed vs C1 2-char consonant compressed)
    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    def _lat_lines(key, fld, fn):
        out_l = []
        for ln in lat_data[key][fld]:
            ws = [fn(w) for w in (ln if isinstance(ln, list) else re.findall(r"[A-Za-z]+", str(ln))) if len(re.sub(r"[^a-z]", "", w.lower())) >= 2]
            if len(ws) >= 3:
                out_l.append(ws)
        return out_l

    mac_raw = _lat_lines("Macer_Floridus_DeViribusHerbarum_11c", "authentic_hexameter_lines", lambda w: re.sub(r"[^a-z]", "", w.lower())[:4])
    api_raw = _lat_lines("Apicius_DeReCoquinaria_LibriI_III", "authentic_recipe_clause_lines", lambda w: re.sub(r"[^a-z]", "", w.lower())[:4])
    lat_raw_top = set(w for w, _ in Counter(w for ln in (mac_raw + api_raw) for w in ln).most_common(120))
    lat_raw_aud = _homonymy_audit(mac_raw, api_raw, lat_raw_top, min_cnt=8)

    mac_c1 = _lat_lines("Macer_Floridus_DeViribusHerbarum_11c", "authentic_hexameter_lines", _c1_cons2)
    api_c1 = _lat_lines("Apicius_DeReCoquinaria_LibriI_III", "authentic_recipe_clause_lines", _c1_cons2)
    lat_c1_top = set(w for w, _ in Counter(w for ln in (mac_c1 + api_c1) for w in ln).most_common(120))
    lat_c1_aud = _homonymy_audit(mac_c1, api_c1, lat_c1_top, min_cnt=8)

    out = {
        "experiment": "Exp522",
        "MS408_HerbalA_vs_Q20": ms_hq,
        "MS408_Balneo_vs_Q20": ms_bq,
        "Latin_Uncompressed_Macer_vs_Apicius": lat_raw_aud,
        "Latin_C1_Cons2_Macer_vs_Apicius": lat_c1_aud,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp522 (Cross-Section Context Homonymy Audit) saved to {OUT_JSON}")
    for k, d in [("MS408 H-vs-Q20", ms_hq), ("MS408 B-vs-Q20", ms_bq), ("Latin Uncomp  ", lat_raw_aud), ("Latin C1 Cons2", lat_c1_aud)]:
        print(f"  {k}: n={d['n_shared_units']:2d} | within={d['mean_within_cos']:.3f} | cross={d['mean_cross_cos']:.3f} | gap={d['mean_homonymy_gap']:+.3f} (p={d['wilcoxon_p_gap_gt_0']})")
    return out


if __name__ == "__main__":
    run_exp522()
