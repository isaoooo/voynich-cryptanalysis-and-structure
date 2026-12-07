#!/usr/bin/env python3
"""
Exp806 (Solid 1 — Track A): Forensic Bridge Audit of Quire-8 f58r/f58v
(Right Beside the f57v 4-Ring Wheel) vs Quire-20 Stars, f57v & All Sections
===========================================================================
Exp803 revealed that Exp801's strong bimodal split (Ashman D=6.87) inside
the 25 Stars/Text-only folios is NOT a split inside Quire 20 at all:
  - High-S_sol cluster (n=2): f58r (+0.891) & f58v (+0.439) [Quire 8, Hand 3]
  - Low-S_sol  cluster (n=23): ALL 23 Quire-20 Stars folios (mean -3.43) [Hand 3]

Why does the SAME scribe (Hand 3) write f58r/f58v at the Summer/Dry pole
right after the f57v 4-ring wheel, while writing all 23 Quire-20 Stars folios
at the Winter/Wet pole?

Here we run a direct forensic audit of f58r/f58v:
  1. Metadata & Dialect Anatomy: Verify f58r/f58v Currier dialect, Hand, Quire,
     D1(V:a), D6(-edy), qo-, -in_n, -y_bare, and Line-0 p/f profile vs Q20 Stars,
     Herbal_B (H3), Herbal_A (H1), Pharma (H1), and Balneo (H2).
  2. Vocabulary & Peeled-Stem Cosine Similarity: Which section of MS 408 is
     f58r/f58v closest to lexically?
  3. Direct f57v Bridge Test: Do f58r/f58v share significantly more multi-char
     tokens or peeled stems with their physical neighbor f57v than Quire-20
     Stars folios do (Fisher exact)?
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


def peel_stem(w: str) -> str:
    return ms_split(w)[1]


def cosine(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    num = sum(c1[k] * c2[k] for k in common)
    den = math.sqrt(sum(v * v for v in c1.values()) * sum(v * v for v in c2.values()))
    return num / den if den > 0 else 0.0


def profile_words(words: list[str], line0_words: list[str]) -> dict:
    n = max(len(words), 1)
    na = sum(1 for w in words if ("al" in w or "ar" in w or "aiin" in w or "ain" in w) and not ("ey" in w or "ee" in w or "edy" in w))
    ne = sum(1 for w in words if ("ey" in w or "ee" in w or "edy" in w) and not ("al" in w or "ar" in w or "aiin" in w or "ain" in w))
    ned = sum(1 for w in words if "edy" in w)
    ney = sum(1 for w in words if ("ey" in w or "ee" in w) and "edy" not in w)
    qo = sum(1 for w in words if w.startswith("qo"))
    inn = sum(1 for w in words if w.endswith("in"))
    yb = sum(1 for w in words if w.endswith("y") and not w.endswith(("dy", "ey")))
    l0_pf = sum(1 for w in line0_words if w.startswith(("p", "f")))
    return {
        "n_tok": len(words),
        "D1_va_pct": round(100.0 * na / max(na + ne, 1), 1),
        "D6_edy_pct": round(100.0 * ned / max(ned + ney, 1), 1),
        "qo_pct": round(100.0 * qo / n, 1),
        "in_pct": round(100.0 * inn / n, 1),
        "ybare_pct": round(100.0 * yb / n, 1),
        "l0_pf_pct": round(100.0 * l0_pf / max(len(line0_words), 1), 1),
        "mean_len": round(sum(len(w) for w in words) / n, 2),
    }


def run_exp806() -> dict:
    print("=== Exp806 (Solid 1 — Track A): Forensic Bridge Audit of Quire-8 f58r/f58v Beside f57v ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    f58_meta = {f: meta.get(f, {}) for f in ("f57v", "f58r", "f58v")}
    print(f"  IVTFF Metadata: f57v={f58_meta['f57v']} | f58r={f58_meta['f58r']} | f58v={f58_meta['f58v']}")

    dom_words = defaultdict(list)
    dom_l0 = defaultdict(list)
    f57v_toks = []

    summer_zod = {"f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
    winter_zod = {"f72v3", "f72v2", "f72v1", "f73r", "f73v", "f70v2"}

    for r in lines:
        if not r.tokens:
            continue
        ws = [t.word for t in r.tokens]
        h = meta.get(r.folio, {}).get("H", "?")
        sec = map_section(r.section, r.language)

        if r.folio == "f57v" and r.locus_type in ("@Cc", "+Cc"):
            f57v_toks.extend(w for w in ws if len(w) >= 2)
        elif r.folio in ("f58r", "f58v") and r.locus_class == "P":
            dom_words["f58rv_Q8_H3"].extend(ws)
            if r.locus_type.startswith("@P0") or r.line_id == "1":
                dom_l0["f58rv_Q8_H3"].extend(ws)
        elif r.locus_class == "P":
            if sec == "Stars" and r.folio not in ("f58r", "f58v"):
                dom_words["Q20_Stars_H3"].extend(ws)
                if r.locus_type.startswith("@P0"):
                    dom_l0["Q20_Stars_H3"].extend(ws)
            elif sec == "Herbal_B" and h == "3":
                dom_words["Herbal_B_H3"].extend(ws)
                if r.locus_type.startswith("@P0"):
                    dom_l0["Herbal_B_H3"].extend(ws)
            elif sec == "Herbal_B" and h == "2":
                dom_words["Herbal_B_H2"].extend(ws)
                if r.locus_type.startswith("@P0"):
                    dom_l0["Herbal_B_H2"].extend(ws)
            elif sec == "Herbal_A":
                dom_words["Herbal_A_H1"].extend(ws)
                if r.locus_type.startswith("@P0"):
                    dom_l0["Herbal_A_H1"].extend(ws)
            elif sec == "Pharma":
                dom_words["Pharma_Prose_H1"].extend(ws)
                if r.locus_type.startswith("@P0"):
                    dom_l0["Pharma_Prose_H1"].extend(ws)
            elif sec == "Balneo":
                dom_words["Balneo_Prose_H2"].extend(ws)
                if r.locus_type.startswith("@P0"):
                    dom_l0["Balneo_Prose_H2"].extend(ws)
        elif r.locus_type.endswith("Lz"):
            if r.folio in summer_zod:
                dom_words["Zodiac_Summer_Lz"].extend(ws)
            elif r.folio in winter_zod:
                dom_words["Zodiac_Winter_Lz"].extend(ws)

    profiles = {k: profile_words(v, dom_l0[k]) for k, v in dom_words.items()}
    f58_w = Counter(dom_words["f58rv_Q8_H3"])
    f58_s = Counter(peel_stem(w) for w in dom_words["f58rv_Q8_H3"])

    cos_results = {}
    for k, ws in dom_words.items():
        if k == "f58rv_Q8_H3":
            continue
        cw = cosine(f58_w, Counter(ws))
        cs = cosine(f58_s, Counter(peel_stem(w) for w in ws))
        cos_results[k] = {"word_cos": round(cw, 4), "stem_cos": round(cs, 4)}

    ranked = sorted(cos_results.items(), key=lambda x: -x[1]["stem_cos"])
    print("  1. Morphological Profile Comparison:")
    for k in ("f58rv_Q8_H3", "Q20_Stars_H3", "Herbal_B_H3", "Herbal_A_H1", "Pharma_Prose_H1", "Balneo_Prose_H2"):
        p = profiles[k]
        print(
            f"     [{k:15s}] n={p['n_tok']:5d} | D1(V:a)={p['D1_va_pct']:5.1f}% | D6(-edy)={p['D6_edy_pct']:5.1f}% | "
            f"qo={p['qo_pct']:4.1f}% | in={p['in_pct']:4.1f}% | y_bare={p['ybare_pct']:4.1f}%"
        )

    print("  2. Lexical & Stem Cosine Similarity to f58r/f58v (ranked by Stem Cos):")
    for k, v in ranked:
        print(f"     vs {k:17s}: StemCos={v['stem_cos']:.4f} | WordCos={v['word_cos']:.4f}")

    # 3. Direct f57v Bridge Test: f58r/v vs Q20_Stars token/stem overlap with f57v multi-char tokens
    f57v_wset = set(f57v_toks)
    f57v_sset = {peel_stem(w) for w in f57v_toks if len(peel_stem(w)) >= 2}

    f58_ws = dom_words["f58rv_Q8_H3"]
    q20_ws = dom_words["Q20_Stars_H3"]
    f58_w_hit = sum(1 for w in f58_ws if w in f57v_wset)
    q20_w_hit = sum(1 for w in q20_ws if w in f57v_wset)
    or_w, p_w = fisher_exact([[f58_w_hit, len(f58_ws) - f58_w_hit], [q20_w_hit, len(q20_ws) - q20_w_hit]])

    f58_s_hit = sum(1 for w in f58_ws if peel_stem(w) in f57v_sset)
    q20_s_hit = sum(1 for w in q20_ws if peel_stem(w) in f57v_sset)
    or_s, p_s = fisher_exact([[f58_s_hit, len(f58_ws) - f58_s_hit], [q20_s_hit, len(q20_ws) - q20_s_hit]])

    print(
        f"  3. Direct f57v Bridge (f58r/v vs Q20 Stars): "
        f"WordHit={100*f58_w_hit/len(f58_ws):.2f}% vs {100*q20_w_hit/len(q20_ws):.2f}% (OR={or_w:.2f}, p={p_w:.4f}) | "
        f"StemHit={100*f58_s_hit/len(f58_ws):.2f}% vs {100*q20_s_hit/len(q20_ws):.2f}% (OR={or_s:.2f}, p={p_s:.4f})"
    )

    res = {
        "experiment": "Exp806_Quire8_f58rv_Forensic_Bridge_Audit_Beside_f57v",
        "metadata": f58_meta,
        "profiles": profiles,
        "cosine_ranking": [{"domain": k, **v} for k, v in ranked],
        "f57v_bridge_test": {
            "n_f57v_multichar_types": len(f57v_wset),
            "f58rv_word_hit_pct": round(100.0 * f58_w_hit / len(f58_ws), 2),
            "q20_word_hit_pct": round(100.0 * q20_w_hit / len(q20_ws), 2),
            "word_or": round(float(or_w), 3),
            "word_p": float(p_w),
            "f58rv_stem_hit_pct": round(100.0 * f58_s_hit / len(f58_ws), 2),
            "q20_stem_hit_pct": round(100.0 * q20_s_hit / len(q20_ws), 2),
            "stem_or": round(float(or_s), 3),
            "stem_p": float(p_s),
        },
    }
    out_p = ROOT / "results/exp806_quire8_f58rv_forensic_bridge_audit_beside_f57v.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp806()
