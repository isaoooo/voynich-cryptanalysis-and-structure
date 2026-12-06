#!/usr/bin/env python3
"""
Exp734 (Solid 1): Reverse-Search of W_last Diagram-Label Share Across All 5 Prose Sections
==========================================================================================
Exp731 proved diagram-label stems lock intrinsically to W_last (MH Zero-m OR=2.74, p=1.1e-13).
Here we run the converse across ALL 5 prose sections (Herbal_A, Balneo, Stars/Q20, Herbal_B,
Pharma): restricting strictly to non-Top-30, len>=3, zero-m content tokens, what fraction of
W_last tokens vs Interior tokens (W_1..W_{L-2}) use an attested physical diagram-label stem?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


def run_exp734() -> dict:
    print("=== Exp734: Reverse-Search of W_last Diagram-Label Share Across All 5 Prose Sections ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in meta_lines if r.locus_class == "P"}
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    prose_cnt = Counter()
    sec_lines = defaultdict(list)
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 4:
            sts = [ms_split(w)[0] for w in ws]
            prose_cnt.update(sts)
            sec_lines[fol_sec.get(fol, "Other")].append((ws, sts))

    top30 = {w for w, _ in prose_cnt.most_common(30)}
    label_stems = set()
    for r in meta_lines:
        if any(r.locus_type.endswith(s) for s in ("Lf", "Lc", "Ln", "Lt", "Lz", "Ls")):
            for t in r.tokens:
                st = ms_split(t.word)[0]
                if st not in top30 and len(st) >= 3:
                    label_stems.add(st)

    sections_order = ["Herbal_A", "Balneo", "Stars", "Herbal_B", "Pharma"]
    results = {}
    n_sig = 0
    for sec in sections_order:
        wl_hit = wl_tot = 0
        in_hit = in_tot = 0
        for ws, sts in sec_lines[sec]:
            L = len(ws)
            for idx, (w, st) in enumerate(zip(ws, sts)):
                if idx == 0:
                    continue
                if st in top30 or len(st) < 3 or w.endswith("m") or w.endswith("g"):
                    continue
                is_lab = 1 if st in label_stems else 0
                if idx == L - 1:
                    wl_hit += is_lab
                    wl_tot += 1
                else:
                    in_hit += is_lab
                    in_tot += 1
        or_v, p_v = fisher_exact([[wl_hit, wl_tot - wl_hit], [in_hit, in_tot - in_hit]])
        if or_v > 1.0 and p_v < 0.05:
            n_sig += 1
        wl_pct = round(100.0 * wl_hit / max(wl_tot, 1), 2)
        in_pct = round(100.0 * in_hit / max(in_tot, 1), 2)
        results[sec] = {
            "wlast_lab_pct": wl_pct,
            "wlast_n": wl_tot,
            "interior_lab_pct": in_pct,
            "interior_n": in_tot,
            "or": round(float(or_v), 3),
            "p": float(p_v),
        }
        print(f"  {sec:10s}: W_last={wl_pct:5.1f}% (n={wl_tot:4d}) vs Interior={in_pct:5.1f}% (n={in_tot:5d}) | OR={or_v:.2f}, p={p_v:.2e}")

    out = {
        "experiment": "Exp734_Wlast_Diagram_Label_Share_Across_5_Prose_Sections",
        "n_unique_label_stems_len3p": len(label_stems),
        "sections": results,
        "summary": {
            "n_sections_sig_of_5": n_sig,
            "herbalA_or": results["Herbal_A"]["or"],
            "herbalA_p": results["Herbal_A"]["p"],
            "balneo_or": results["Balneo"]["or"],
            "balneo_p": results["Balneo"]["p"],
            "stars_or": results["Stars"]["or"],
            "stars_p": results["Stars"]["p"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp734_wlast_diagram_label_share_across_5_prose_sections.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp734()
