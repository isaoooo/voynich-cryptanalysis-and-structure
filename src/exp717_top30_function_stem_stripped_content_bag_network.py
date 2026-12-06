#!/usr/bin/env python3
"""
Exp717 (Solid 2): Does Stripping Top-30 Function Stems Reveal an Encyclopedia-Like
Content-Stem Network in MS 408?
==================================================================================
Exp715 found that MS 408's full folio stem bags had much higher nearest-neighbor cosine
(0.452) and cross-section bridge rate (97.4%) than Real Latin 5-Works (0.245, 83.1%),
placing MS 408 closer in 4D to Flat Zipf (1.074) than Latin (2.011).

This experiment strips the Top-30 highest-frequency stems uniformly from EVERY system
(removing closed-class/function-stem fog) and re-runs the exact same 4D bag-network
comparison (kNN_C, NN_cos, IDF_sd, EffV).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import euro_split, ms_split
from exp715_meaningful_encyclopedia_bag_vs_procedural_bag_network import analyze_bag_network


def strip_top_k(pages: list[tuple[str, list[str]]], k: int = 30) -> list[tuple[str, list[str]]]:
    glob = Counter(w for _, sts in pages for w in sts)
    top_k = {w for w, _ in glob.most_common(k)}
    return [(sec, [w for w in sts if w not in top_k]) for sec, sts in pages]


def run_exp717() -> dict:
    print("=== Exp717: Top-30 Function-Stem Stripped Content-Bag Network Showdown ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in meta_lines if r.locus_class == "P"}
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    ms_by_fol = defaultdict(list)
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        ms_by_fol[fol].extend(ms_split(w)[0] for w in ws)
    ms_pages = [(fol_sec.get(f, "Other"), sts) for f, sts in sorted(ms_by_fol.items()) if len(sts) >= 30]

    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    cels_ws = [euro_split(w.lower())[0] for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))]
    lat_works = {
        "Macer": [euro_split(w.lower())[0] for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()],
        "Apicius": [euro_split(w.lower())[0] for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()],
        "Pliny": [euro_split(w.lower())[0] for w in med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"] if w.isalpha()],
        "Isidore": [euro_split(w.lower())[0] for w in med["Isidore_Etymologiae_LiberXVII_Herbs"]["words"] if w.isalpha()],
        "Celsus": cels_ws[:8000],
    }
    enc_pages = [(wn, ws[i:i + 160]) for wn, ws in lat_works.items() for i in range(0, len(ws) - 159, 160)]
    macer_pages = [("Macer", lat_works["Macer"][i:i + 160]) for i in range(0, len(lat_works["Macer"]) - 159, 160)]

    rng = np.random.default_rng(7171)
    ms_glob = Counter(w for _, sts in ms_pages for w in sts)
    vocab_list = [w for w, _ in ms_glob.most_common()]
    base_p = np.array([ms_glob[w] for w in vocab_list], dtype=float)
    base_p /= base_p.sum()
    sec_names = ["S1", "S2", "S3", "S4", "S5"]
    sec_ps = {s: rng.dirichlet(np.maximum(base_p * 80.0, 0.05)) for s in sec_names}
    proc_pages = [(sec_names[idx % 5], list(rng.choice(vocab_list, size=len(sts), p=rng.dirichlet(np.maximum(sec_ps[sec_names[idx % 5]] * 120.0, 0.02))))) for idx, (_, sts) in enumerate(ms_pages)]
    flat_pages = [(sec, list(rng.choice(vocab_list, size=len(sts), p=base_p))) for sec, sts in ms_pages]
    ts_ws = [ms_split(w.lower())[0] for w in re.findall(r"[A-Za-z]+", (ROOT / "data/external_benchmarks/timm_schinner_official_generated_text.txt").read_text(encoding="utf-8", errors="ignore"))]
    ts_pages = [(f"TS{i // 4000}", ts_ws[i:i + 160]) for i in range(0, min(len(ts_ws), 32000) - 159, 160)]

    # Strip Top-30 stems from EVERY system identically
    rows = [
        analyze_bag_network("MS408_ContentStems_NoTop30", strip_top_k(ms_pages, 30), seed=7170),
        analyze_bag_network("Real_Latin_5Works_NoTop30", strip_top_k(enc_pages, 30), seed=7171),
        analyze_bag_network("Real_Latin_Macer_NoTop30", strip_top_k(macer_pages, 30), seed=7172),
        analyze_bag_network("Procedural_5Sec_NoTop30", strip_top_k(proc_pages, 30), seed=7173),
        analyze_bag_network("Procedural_FlatZipf_NoTop30", strip_top_k(flat_pages, 30), seed=7174),
        analyze_bag_network("SelfCitation_TS_NoTop30", strip_top_k(ts_pages, 30), seed=7175),
    ]

    fkeys = ["knn5_clustering", "nn_max_cosine", "idf_std", "eff_vocab_ratio"]
    mat = np.array([[r[k] for k in fkeys] for r in rows], dtype=float)
    sds = mat.std(axis=0)
    sds[sds < 1e-9] = 1.0
    zmat = (mat - mat.mean(axis=0)) / sds
    for idx, r in enumerate(rows):
        r["dist_4d_to_ms408"] = round(float(np.linalg.norm(zmat[0] - zmat[idx])), 3)

    ranked = sorted(rows[1:], key=lambda x: x["dist_4d_to_ms408"])
    for r in [rows[0]] + ranked:
        print(
            f"  {r['name']:28s}: kNN_C={r['knn5_clustering']:.3f} NN_cos={r['nn_max_cosine']:.3f} "
            f"IDF_sd={r['idf_std']:.3f} EffV={r['eff_vocab_ratio']:.3f} Br={r['bridge_stem_pct']:4.1f}% | d4D={r['dist_4d_to_ms408']:.3f}"
        )

    out = {
        "experiment": "Exp717_Top30_FunctionStem_Stripped_Content_Bag_Network",
        "target_ms408": rows[0],
        "ranked_closest_to_ms408": ranked,
        "summary": {
            "rank1_closest": ranked[0]["name"],
            "rank1_d4d": ranked[0]["dist_4d_to_ms408"],
            "latin_5works_d4d": next(r["dist_4d_to_ms408"] for r in ranked if r["name"] == "Real_Latin_5Works_NoTop30"),
            "flat_zipf_d4d": next(r["dist_4d_to_ms408"] for r in ranked if r["name"] == "Procedural_FlatZipf_NoTop30"),
            "ms408_nn_cos_notop30": rows[0]["nn_max_cosine"],
            "ms408_bridge_pct_notop30": rows[0]["bridge_stem_pct"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp717_top30_function_stem_stripped_content_bag_network.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp717()
