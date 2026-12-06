#!/usr/bin/env python3
"""
Exp769 (Core Bet — Layer 3 vs Layer 4 Whole-Manuscript Lexicon Audit):
Does MS 408's Ortho-Distant Non-Top-100 Vocabulary (Lev>2 from Top-100)
Carry Open-Lexicon Topic Content Like Medieval Latin, or Collapse?
======================================================================
Exp765 proved that 100% of Herbal-A's R/V vocabulary coherence lives inside
Top-100 stems + their Lev<=2 orthographic variants (NonTop100 Lev>2 = 0.00x).

Here we scale this exact 3-stratum decomposition to the ENTIRE MS 408 corpus
(5 major prose sections: Herbal_A, Herbal_B, Balneo, Pharma, Stars) vs an
authentic 3-Genre Medieval Latin Positive Control (Macer Floridus Herbal,
Celsus Medical, Apicius Recipes — sliced into matched ~160-word folios):
  S1_Ranks31_100          : Medium-high frequency common stems
  S2_NonTop100_LevLE2     : Non-Top100 stems within Lev<=2 of ANY Top-100 stem
  S3_NonTop100_OrthoDist  : Non-Top100 stems with Lev>2 from ALL Top-100 stems

On EACH stratum, we measure:
  1. Token Share (% of all NoTop30 len>=3 tokens)
  2. Strict Leave-One-Folio-Out (LOFO) Section/Genre Classification Accuracy
     (cosine-nearest centroid on TF-IDF strictly within that stratum)
  3. Within-Folio Same-Stem Repeat Rate (fraction of S3 types in a folio that
     repeat >=2 times in the same folio — testing topical burstiness!)
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev


def lofo_centroid_acc(fol_cnts: list[tuple[str, Counter]]) -> float:
    """Strict Leave-One-Folio-Out cosine centroid accuracy on TF-IDF vectors."""
    n = len(fol_cnts)
    if n < 10:
        return 0.0
    # Build global DF
    df = Counter()
    for _, c in fol_cnts:
        for k in c:
            df[k] += 1
    kept = [k for k, d in df.items() if d >= 2]
    if not kept:
        return 0.0
    k_idx = {k: i for i, k in enumerate(kept)}
    idf = np.array([np.log((n + 1) / (df[k] + 1)) + 1.0 for k in kept])
    vecs = np.zeros((n, len(kept)), dtype=float)
    labels = [sec for sec, _ in fol_cnts]
    for i, (_, c) in enumerate(fol_cnts):
        for k, cnt in c.items():
            if k in k_idx:
                vecs[i, k_idx[k]] = cnt * idf[k_idx[k]]
        nm = np.linalg.norm(vecs[i])
        if nm > 0:
            vecs[i] /= nm

    uniq_secs = sorted(set(labels))
    sec_sums = {s: np.zeros(len(kept), dtype=float) for s in uniq_secs}
    for i, s in enumerate(labels):
        sec_sums[s] += vecs[i]

    correct = 0
    for i, true_s in enumerate(labels):
        if np.linalg.norm(vecs[i]) == 0:
            continue
        best_s, best_sim = None, -1e9
        for s in uniq_secs:
            cent = sec_sums[s] - vecs[i] if s == true_s else sec_sums[s]
            cn = np.linalg.norm(cent)
            sim = float(np.dot(vecs[i], cent) / cn) if cn > 0 else -1.0
            if sim > best_sim:
                best_sim = sim
                best_s = s
        if best_s == true_s:
            correct += 1
    return round(100.0 * correct / n, 2)


def analyze_corpus(name: str, docs: list[tuple[str, list[str]]]) -> dict:
    all_cnt = Counter(w for _, ws in docs for w in ws)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100_list = [w for w, _ in all_cnt.most_common(100)]
    top100_set = set(top100_list)

    cat = {}
    for s in all_cnt:
        if s in top30 or len(s) < 3:
            continue
        if s in top100_set:
            cat[s] = "S1_Ranks31_100"
        elif any(lev(s, t) <= 2 for t in top100_list):
            cat[s] = "S2_NonTop100_LevLE2"
        else:
            cat[s] = "S3_NonTop100_OrthoDist"

    tot_toks = sum(1 for _, ws in docs for w in ws if w in cat)
    out = {"n_folios": len(docs), "n_classes": len({s for s, _ in docs}), "total_content_tokens": tot_toks, "strata": {}}
    for st in ("S1_Ranks31_100", "S2_NonTop100_LevLE2", "S3_NonTop100_OrthoDist"):
        fol_cnts = []
        st_toks = 0
        rep_types = 0
        tot_types = 0
        nonempty_fols = 0
        for sec, ws in docs:
            c = Counter(w for w in ws if cat.get(w) == st)
            fol_cnts.append((sec, c))
            st_toks += sum(c.values())
            if c:
                nonempty_fols += 1
                tot_types += len(c)
                rep_types += sum(1 for v in c.values() if v >= 2)
        acc = lofo_centroid_acc(fol_cnts)
        out["strata"][st] = {
            "token_share_pct": round(100.0 * st_toks / max(tot_toks, 1), 2),
            "n_tokens": st_toks,
            "nonempty_folios_pct": round(100.0 * nonempty_fols / max(len(docs), 1), 1),
            "within_folio_repeat_type_pct": round(100.0 * rep_types / max(tot_types, 1), 2),
            "lofo_acc_pct": acc,
        }
    return out


def run_exp769() -> dict:
    print("=== Exp769 (Core Bet): Whole-MS NonTop100 Ortho-Distant Lexicon Audit vs 3-Genre Medieval Latin ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    fol_stems = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                for t in r.tokens:
                    fol_stems[r.folio].append(ms_split(t.word)[0])

    ms_docs = [(fol_sec[f], fol_stems[f]) for f in sorted(fol_stems.keys()) if len(fol_stems[f]) >= 40]
    ms_res = analyze_corpus("MS408_5Sec_Peeled", ms_docs)

    # Authentic 3-Genre Medieval Latin Positive Control (Macer, Celsus, Apicius) matched to ~160 words/folio
    lat_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_ws = [w.lower() for w in lat_json["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apicius_ws = [w.lower() for w in lat_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    celsus_ws = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]

    lat_docs = []
    for sec, ws in [("Macer_Herbal", macer_ws), ("Apicius_Recipes", apicius_ws), ("Celsus_Medical", celsus_ws)]:
        # Cap at 60 folios of 160 words each -> 180 matched folios total
        for i in range(0, min(len(ws) - 160, 60 * 160), 160):
            lat_docs.append((sec, ws[i : i + 160]))
    lat_res = analyze_corpus("Latin_3Genre_Raw", lat_docs)

    for label, d in [("MS 408 (5-Sec Peeled)", ms_res), ("Medieval Latin (3-Genre)", lat_res)]:
        print(f"  --- {label} (n={d['n_folios']} folios, {d['total_content_tokens']} content toks) ---")
        for st, v in d["strata"].items():
            print(f"    {st:24s}: share={v['token_share_pct']:5.1f}% | LOFO={v['lofo_acc_pct']:5.1f}% | FolRep={v['within_folio_repeat_type_pct']:5.2f}% | NonEmpty={v['nonempty_folios_pct']:5.1f}%")

    ms_s3 = ms_res["strata"]["S3_NonTop100_OrthoDist"]
    lat_s3 = lat_res["strata"]["S3_NonTop100_OrthoDist"]
    ratio_s3_share = round(lat_s3["token_share_pct"] / max(ms_s3["token_share_pct"], 0.01), 2)

    res = {
        "experiment": "Exp769_Whole_MS_NonTop100_OrthoDist_Topic_and_Latin_Control",
        "ms408_5sec": ms_res,
        "latin_3genre": lat_res,
        "summary": {
            "ms408_s3_share_pct": ms_s3["token_share_pct"],
            "latin_s3_share_pct": lat_s3["token_share_pct"],
            "latin_over_ms408_s3_share_ratio": ratio_s3_share,
            "ms408_s3_lofo_pct": ms_s3["lofo_acc_pct"],
            "latin_s3_lofo_pct": lat_s3["lofo_acc_pct"],
            "ms408_s3_folrep_pct": ms_s3["within_folio_repeat_type_pct"],
            "latin_s3_folrep_pct": lat_s3["within_folio_repeat_type_pct"],
            "ms408_s2_lofo_pct": ms_res["strata"]["S2_NonTop100_LevLE2"]["lofo_acc_pct"],
        },
    }
    out = ROOT / "results/exp769_whole_ms_nontop100_orthodist_topic_and_latin_control.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp769()
