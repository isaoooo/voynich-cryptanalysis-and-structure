#!/usr/bin/env python3
"""
Exp471: Dual-Margin Unmasked Pure Stems — Testing Herbal-A Left-to-Right Same-Folio
Cohesion (w0 <-> wLast) and Herbal-A <-> Pharma Lf <-> Q20 3-Section Triangle!

Peels BOTH the autonomous left-margin prefix (qo, ch, sh, o, d) AND the right-margin
closing suffix (-m, -g, -y, -r, -l, -n, -s, -in, -dy, -ey, -ol, -or, -al, -ar) to test:
  1. Left-to-Right Same-Folio Cohesion: Do peeled w0 stems and peeled wLast stems on
     the SAME Herbal-A plant folio share exact stems above 1000x cross-folio null?
  2. Herbal-A Margins (w0 + wLast) vs Pharma Lf: Raw vs Dual-Peeled overlap.
  3. Rare/Medium (freq <= 30) 3-Section Triangle (Herbal-A x Pharma Lf x Q20) on
     Dual-Peeled Stems vs Raw Words!
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp471_dual_margin_unmasked_stems_herbalA_to_pharma_lf_bridge.json"
ROT_PREFS = ("qo", "ch", "sh", "o", "d")
CLOSE_SUFS = ("aiin", "edy", "ain", "iin", "ey", "dy", "ol", "or", "al", "ar", "in", "am", "om", "ym", "m", "g", "y", "r", "l", "n", "s")


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _dual_peel(w: str) -> str:
    s = w
    for p in ROT_PREFS:
        if s.startswith(p) and len(s) > len(p) + 2:
            s = s[len(p):]
            break
    for sf in CLOSE_SUFS:
        if s.endswith(sf) and len(s) > len(sf) + 1:
            s = s[:-len(sf)]
            break
    return s


def run_exp471() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ha_w0 = defaultdict(set)
    ha_wl = defaultdict(set)
    ha_all_raw, lf_raw, q20_raw = Counter(), Counter(), Counter()
    ha_all_pl, lf_pl, q20_pl = Counter(), Counter(), Counter()

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.section == "P" and "Lf" in lt:
            for w in ws:
                if len(w) >= 2:
                    lf_raw[w] += 1
                    pl = _dual_peel(w)
                    if len(pl) >= 2:
                        lf_pl[pl] += 1
        if "P" not in lt or len(ws) < 4:
            continue
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            if not ln.is_para_start_line:
                p0 = _dual_peel(ws[0])
                pl = _dual_peel(ws[-1])
                if len(p0) >= 2:
                    ha_w0[ln.folio].add(p0)
                if len(pl) >= 2:
                    ha_wl[ln.folio].add(pl)
            for w in ws:
                ha_all_raw[w] += 1
                p = _dual_peel(w)
                if len(p) >= 2:
                    ha_all_pl[p] += 1
        elif 103 <= fn <= 116 and str(ln.hand) == "3":
            for w in ws:
                q20_raw[w] += 1
                p = _dual_peel(w)
                if len(p) >= 2:
                    q20_pl[p] += 1

    # 1. Herbal-A Left (w0 peeled) <-> Right (wLast peeled) Same-Folio Jaccard Cohesion
    folios = sorted(f for f in ha_w0 if len(ha_w0[f]) >= 3 and len(ha_wl[f]) >= 3)

    def _mean_jacc(f_right_order):
        vals = []
        for fl, fr in zip(folios, f_right_order):
            a, b = ha_w0[fl], ha_wl[fr]
            vals.append(len(a & b) / max(len(a | b), 1))
        return float(np.mean(vals))

    obs_jacc = _mean_jacc(folios)
    rng = random.Random(4710)
    null_jacc = []
    for _ in range(1000):
        fr_sh = list(folios)
        rng.shuffle(fr_sh)
        null_jacc.append(_mean_jacc(fr_sh))
    nj_m = float(np.mean(null_jacc))
    p_jacc = (1 + sum(x >= obs_jacc - 1e-12 for x in null_jacc)) / 1001.0

    # 2. Rare/Medium (total freq <= 30) 3-Section Triangle (Herbal-A x Pharma Lf x Q20)
    def _triangle_test(ha_c: Counter, lf_c: Counter, q20_c: Counter) -> dict:
        tot_c = ha_c + lf_c + q20_c
        vocab = [w for w, c in tot_c.items() if 2 <= c <= 30]
        # Among vocab appearing in Herbal-A, does appearing in Pharma Lf predict appearing in Q20?
        ha_v = [w for w in vocab if ha_c[w] >= 1]
        a = sum(1 for w in ha_v if lf_c[w] >= 1 and q20_c[w] >= 1)
        b = sum(1 for w in ha_v if lf_c[w] >= 1 and q20_c[w] == 0)
        c = sum(1 for w in ha_v if lf_c[w] == 0 and q20_c[w] >= 1)
        d = sum(1 for w in ha_v if lf_c[w] == 0 and q20_c[w] == 0)
        or_v, p_v = fisher_exact([[a, b], [c, d]])
        top_tri = sorted([w for w in ha_v if lf_c[w] >= 1 and q20_c[w] >= 1], key=lambda w: -(lf_c[w] + ha_c[w] + q20_c[w]))[:12]
        return {
            "n_herbalA_rare_med_vocab": len(ha_v),
            "n_3section_triangle_hits": a,
            "contingency_2x2": [[a, b], [c, d]],
            "odds_ratio": round(float(or_v), 3),
            "fisher_p": float(p_v),
            "top_triangle_items": top_tri,
        }

    tri_raw = _triangle_test(ha_all_raw, lf_raw, q20_raw)
    tri_pl = _triangle_test(ha_all_pl, lf_pl, q20_pl)

    result = {
        "experiment": "Exp471",
        "herbalA_left_w0_vs_right_wLast_peeled_same_folio_cohesion": {
            "n_folios": len(folios),
            "obs_mean_jaccard": round(obs_jacc, 4),
            "cross_folio_null_jaccard": round(nj_m, 4),
            "ratio": round(obs_jacc / max(nj_m, 1e-9), 3),
            "perm_p_gt": round(float(p_jacc), 4),
        },
        "rare_med_3section_triangle_raw": tri_raw,
        "rare_med_3section_triangle_dual_peeled": tri_pl,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp471 (Dual-Margin Unmasked Stems: w0<->wLast & 3-Section Triangle) saved to {OUT_JSON}")
    co = result["herbalA_left_w0_vs_right_wLast_peeled_same_folio_cohesion"]
    print(f"  Herbal-A w0<->wLast peeled Jaccard: {co['obs_mean_jaccard']:.4f} vs {co['cross_folio_null_jaccard']:.4f} ({co['ratio']:.2f}x, p={co['perm_p_gt']:.4f})")
    print(f"  3-Section Triangle (freq<=30) RAW:         hits={tri_raw['n_3section_triangle_hits']}, OR={tri_raw['odds_ratio']:.2f}, p={tri_raw['fisher_p']:.3e}")
    print(f"  3-Section Triangle (freq<=30) DUAL-PEELED: hits={tri_pl['n_3section_triangle_hits']}, OR={tri_pl['odds_ratio']:.2f}, p={tri_pl['fisher_p']:.3e} | top={tri_pl['top_triangle_items'][:8]}")
    return result


if __name__ == "__main__":
    run_exp471()
