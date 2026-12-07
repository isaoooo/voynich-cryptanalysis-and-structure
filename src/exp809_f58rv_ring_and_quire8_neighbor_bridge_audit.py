#!/usr/bin/env python3
"""
Exp809 (Solid 1 — Track A): Ring-by-Ring f57v Bridge & Full Quire-8 ($Q=H)
Spatial Mapping of f58r/f58v
==========================================================================
Exp806 proved that Quire-8 f58r/f58v (Hand 3, Currier A, D1 V:a=85.2%)
directly bridges its physical neighbor f57v (WordHit 14.80% vs Q20 8.52%,
OR=1.87, p=6.21e-8; StemHit 46.27% vs 37.26%, OR=1.45, p=1.31e-6).

Here we map this bridge with full spatial precision:
  1. Ring-by-Ring Breakdown (R1=54, R3=30, R4=33): Which exact ring(s) of
     f57v drive the f58r/f58v word & stem enrichment over Q20 Stars?
  2. Full Quire-8 ($Q=H) Spatial Scan: Compute f57v WordHit%, StemHit%, and
     D1(V:a)% for EVERY folio in Quire 8 to test whether the bridge is
     sharply localized to f58r/f58v or shared across all of Quire 8.
  3. Within-Folio Localization: Inside f58r/f58v, are f57v-shared tokens
     concentrated in Line-0 / line-initial positions or spread through prose?
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


def peel_stem(w: str) -> str:
    return ms_split(w)[1]


def d1_va_pct(words: list[str]) -> float:
    na = sum(1 for w in words if ("al" in w or "ar" in w or "aiin" in w or "ain" in w) and not ("ey" in w or "ee" in w or "edy" in w))
    ne = sum(1 for w in words if ("ey" in w or "ee" in w or "edy" in w) and not ("al" in w or "ar" in w or "aiin" in w or "ain" in w))
    return round(100.0 * na / max(na + ne, 1), 1)


def run_exp809() -> dict:
    print("=== Exp809 (Solid 1 — Track A): Ring-by-Ring f57v Bridge & Full Quire-8 Spatial Scan ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    f57v_rings = {}
    q8_folios = defaultdict(list)
    f58_pos_words = {"init": [], "body": []}
    q20_words = []

    for r in lines:
        if not r.tokens:
            continue
        ws = [t.word for t in r.tokens]
        q = meta.get(r.folio, {}).get("Q", "?")
        sec = map_section(r.section, r.language)

        if r.folio == "f57v" and r.locus_type in ("@Cc", "+Cc"):
            f57v_rings[int(r.line_id)] = ws
        elif r.locus_class == "P":
            if q == "H":
                q8_folios[r.folio].extend(ws)
            if r.folio in ("f58r", "f58v"):
                for idx, w in enumerate(ws):
                    if idx == 0 or r.locus_type.startswith("@P0"):
                        f58_pos_words["init"].append(w)
                    else:
                        f58_pos_words["body"].append(w)
            elif sec == "Stars" and r.folio not in ("f58r", "f58v"):
                q20_words.extend(ws)

    f58_words = q8_folios["f58r"] + q8_folios["f58v"]
    ring_map = {
        "R1_Outer_54": [w for w in f57v_rings[2] if len(w) >= 2],
        "R3_Mid_30": [w for w in f57v_rings[4] if len(w) >= 2],
        "R4_Inner_33": [w for w in f57v_rings[5] if len(w) >= 2],
    }

    print("  1. Ring-by-Ring f57v Bridge (f58r/v vs Q20 Stars):")
    ring_res = {}
    for rname, rtoks in ring_map.items():
        wset = set(rtoks)
        sset = {peel_stem(w) for w in rtoks if len(peel_stem(w)) >= 2}
        f58_wh = sum(1 for w in f58_words if w in wset)
        q20_wh = sum(1 for w in q20_words if w in wset)
        or_w, p_w = fisher_exact([[f58_wh, len(f58_words) - f58_wh], [q20_wh, len(q20_words) - q20_wh]])

        f58_sh = sum(1 for w in f58_words if peel_stem(w) in sset)
        q20_sh = sum(1 for w in q20_words if peel_stem(w) in sset)
        or_s, p_s = fisher_exact([[f58_sh, len(f58_words) - f58_sh], [q20_sh, len(q20_words) - q20_sh]])

        ring_res[rname] = {
            "n_multichar_types": len(wset),
            "f58rv_word_pct": round(100.0 * f58_wh / len(f58_words), 2),
            "q20_word_pct": round(100.0 * q20_wh / len(q20_words), 2),
            "word_or": round(float(or_w), 3),
            "word_p": float(p_w),
            "f58rv_stem_pct": round(100.0 * f58_sh / len(f58_words), 2),
            "q20_stem_pct": round(100.0 * q20_sh / len(q20_words), 2),
            "stem_or": round(float(or_s), 3),
            "stem_p": float(p_s),
        }
        print(
            f"     [{rname:11s}] (V={len(wset):2d}) Word: {ring_res[rname]['f58rv_word_pct']:5.2f}% vs {ring_res[rname]['q20_word_pct']:5.2f}% "
            f"(OR={or_w:4.2f}, p={p_w:.2e}) | Stem: {ring_res[rname]['f58rv_stem_pct']:5.2f}% vs {ring_res[rname]['q20_stem_pct']:5.2f}% (OR={or_s:4.2f}, p={p_s:.2e})"
        )

    # 2. Full Quire-8 ($Q=H) Scan
    all_f57v_w = {w for toks in ring_map.values() for w in toks}
    all_f57v_s = {peel_stem(w) for w in all_f57v_w if len(peel_stem(w)) >= 2}
    print("  2. Full Quire-8 ($Q=H) Folio-by-Folio Scan:")
    q8_scan = []
    other_q8_words = []
    for fol in sorted(q8_folios.keys()):
        ws = q8_folios[fol]
        wh = sum(1 for w in ws if w in all_f57v_w)
        sh = sum(1 for w in ws if peel_stem(w) in all_f57v_s)
        m = meta.get(fol, {})
        row = {
            "folio": fol, "H": m.get("H", "?"), "L": m.get("L", "?"), "I": m.get("I", "?"),
            "n_tok": len(ws),
            "D1_va_pct": d1_va_pct(ws),
            "f57v_word_pct": round(100.0 * wh / max(len(ws), 1), 2),
            "f57v_stem_pct": round(100.0 * sh / max(len(ws), 1), 2),
        }
        q8_scan.append(row)
        if fol not in ("f58r", "f58v"):
            other_q8_words.extend(ws)
        print(
            f"     {fol:5s} (H={row['H']}, L={row['L']}, I={row['I']}, n={row['n_tok']:3d}): "
            f"D1(V:a)={row['D1_va_pct']:5.1f}% | f57v_Word={row['f57v_word_pct']:5.2f}% | f57v_Stem={row['f57v_stem_pct']:5.2f}%"
        )

    f58_wh_all = sum(1 for w in f58_words if w in all_f57v_w)
    oq8_wh_all = sum(1 for w in other_q8_words if w in all_f57v_w)
    or_q8, p_q8 = fisher_exact([[f58_wh_all, len(f58_words) - f58_wh_all], [oq8_wh_all, len(other_q8_words) - oq8_wh_all]])
    print(
        f"     f58r/v vs Other Quire-8 Folios: WordHit {100*f58_wh_all/len(f58_words):.2f}% vs "
        f"{100*oq8_wh_all/max(len(other_q8_words),1):.2f}% (OR={or_q8:.2f}, p={p_q8:.4f})"
    )

    # 3. Within-f58r/v Localization (Line-Init/Header vs Body)
    ini_h = sum(1 for w in f58_pos_words["init"] if w in all_f57v_w)
    bod_h = sum(1 for w in f58_pos_words["body"] if w in all_f57v_w)
    or_loc, p_loc = fisher_exact([
        [ini_h, len(f58_pos_words["init"]) - ini_h],
        [bod_h, len(f58_pos_words["body"]) - bod_h],
    ])
    print(
        f"  3. Within-f58r/v Localization: Init/L0={100*ini_h/len(f58_pos_words['init']):.2f}% vs "
        f"Body={100*bod_h/len(f58_pos_words['body']):.2f}% (OR={or_loc:.2f}, p={p_loc:.4f})"
    )

    res = {
        "experiment": "Exp809_f58rv_Ring_and_Quire8_Neighbor_Bridge_Audit",
        "ring_breakdown": ring_res,
        "quire8_scan": q8_scan,
        "f58rv_vs_other_q8": {
            "f58rv_word_pct": round(100.0 * f58_wh_all / len(f58_words), 2),
            "other_q8_word_pct": round(100.0 * oq8_wh_all / max(len(other_q8_words), 1), 2),
            "or": round(float(or_q8), 3),
            "p": float(p_q8),
        },
        "within_f58rv_localization": {
            "init_l0_pct": round(100.0 * ini_h / len(f58_pos_words["init"]), 2),
            "body_pct": round(100.0 * bod_h / len(f58_pos_words["body"]), 2),
            "or": round(float(or_loc), 3),
            "p": float(p_loc),
        },
    }
    out_p = ROOT / "results/exp809_f58rv_ring_and_quire8_neighbor_bridge_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp809()
