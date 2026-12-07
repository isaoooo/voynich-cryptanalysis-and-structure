#!/usr/bin/env python3
"""
Exp997 ([Hole L4-1 Decisive Ablation]): Does Herbal-A's Residual Within-Leaf
RareSide MI (0.0111b) Survive Within-Paragraph Deduplication?
=============================================================================
Exp993 found that after conditioning out the physical leaf (R+V), Herbal-B had
0.0000b RareSide MI (NULL), while Herbal-A retained a small RareSide = 0.0111b
(z=+2.3) and Stars retained 0.0269b (z=+3.6).

Crucial confound check:
  Does that tiny within-leaf RareSide MI come from TRUE cross-paragraph
  page-specific vocabulary (e.g., naming the specific plant drawn on Recto vs
  Verso), OR is it an artifact of within-paragraph self-repetition / rolling
  echo (Exp886)?

Ablation: Deduplicate rare stems strictly WITHIN EACH PARAGRAPH (each rare stem
counted at most ONCE per paragraph), then re-measure within-leaf RareSide MI
across MS 408 Herbal-A, Stars, Balneo, and matched Latin controls (Celsus, Macer).

Honest reporting whether it survives or collapses. Zero plaintext words claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp978_three_part_word_entropy_decomposition_prefix_stem_suffix_vs_latin import (
    LAT_PREFS,
    LAT_SUFS,
    split_affixes,
)
from exp993_within_leaf_r_vs_v_residual_page_specific_topic_mi_vs_latin import (
    raw_mi_from_docs,
)


def rare_side_mi(leaf_pairs_paras: list[tuple[list[list[str]], list[list[str]]]], top50: set[str], dedup_para: bool, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    pairs = []
    for rp, vp in leaf_pairs_paras:
        if dedup_para:
            r_toks = [w for p in rp for w in sorted(set(p)) if w not in top50]
            v_toks = [w for p in vp for w in sorted(set(p)) if w not in top50]
        else:
            r_toks = [w for p in rp for w in p if w not in top50]
            v_toks = [w for p in vp for w in p if w not in top50]
        if len(r_toks) >= 5 and len(v_toks) >= 5:
            pairs.append((r_toks, v_toks))

    tot_tok = sum(len(r) + len(v) for r, v in pairs)
    if tot_tok == 0:
        return 0.0, 0.0
    obs_sum = 0.0
    null_sums = np.zeros(50, dtype=float)
    for r, v in pairs:
        nr, nv = len(r), len(v)
        nt = nr + nv
        wl = nt / tot_tok
        obs_sum += wl * raw_mi_from_docs([r, v])
        flat = r + v
        for s_i in range(50):
            perm = rng.permutation(nt)
            null_sums[s_i] += wl * raw_mi_from_docs([[flat[p] for p in perm[:nr]], [flat[p] for p in perm[nr:]]])
    mu = float(np.mean(null_sums))
    sd = max(float(np.std(null_sums)), 1e-6)
    return round(max(0.0, obs_sum - mu), 4), round((obs_sum - mu) / sd, 2)


def run_exp997() -> dict:
    print("=== Exp997 ([Hole L4-1]): Within-Paragraph Deduplication Ablation of Within-Leaf RareSide MI ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    sec_fol_paras = defaultdict(lambda: defaultdict(list))
    cur_f = None
    cur_sec = None
    cur_p = []
    for r in lines:
        if r.locus_class != "P":
            continue
        key = None
        if r.section == "H" and r.language == "A":
            key = "MS408_Herbal_A"
        elif r.section == "S":
            key = "MS408_Stars"
        elif r.section == "B":
            key = "MS408_Balneo"
        if not key:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        sts = [(strip_with_rings(w, r1_s, r3_s)[1] or w) for w in ws]
        if r.folio != cur_f or r.is_para_start_line:
            if cur_p and cur_sec and cur_f:
                sec_fol_paras[cur_sec][cur_f].append(cur_p)
            cur_f, cur_sec, cur_p = r.folio, key, []
        cur_p.extend(sts)
    if cur_p and cur_sec and cur_f:
        sec_fol_paras[cur_sec][cur_f].append(cur_p)

    results = []
    for idx, (sec_name, min_tok) in enumerate([
        ("MS408_Herbal_A", 40),
        ("MS408_Stars", 100),
        ("MS408_Balneo", 80),
    ]):
        fmap = sec_fol_paras[sec_name]
        all_cnt = Counter(w for ps in fmap.values() for p in ps for w in p)
        top50 = {w for w, _ in all_cnt.most_common(50)}
        leaves = sorted({f[:-1] for f in fmap})
        pairs = []
        for lf in leaves:
            rp, vp = fmap.get(lf + "r", []), fmap.get(lf + "v", [])
            if sum(len(p) for p in rp) >= min_tok and sum(len(p) for p in vp) >= min_tok:
                pairs.append((rp, vp))
        raw_b, raw_z = rare_side_mi(pairs, top50, dedup_para=False, seed=997 + idx * 10)
        ded_b, ded_z = rare_side_mi(pairs, top50, dedup_para=True, seed=997 + idx * 10 + 1)
        ret = round(100.0 * ded_b / max(raw_b, 1e-6), 1) if raw_b > 0 else 0.0
        results.append({
            "name": sec_name,
            "n_leaves": len(pairs),
            "raw_rare_side_bits": raw_b,
            "raw_z": raw_z,
            "para_dedup_rare_side_bits": ded_b,
            "para_dedup_z": ded_z,
            "retention_pct": ret,
        })

    # Matched Latin controls (chunk into pseudo-paragraphs of 45 words, 8 paras/side = 360 words/side)
    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:8640]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:8640]
    for idx, (cname, ws) in enumerate([("Ctrl_Celsus_12L", celsus), ("Ctrl_Macer_12L", macer)]):
        stems = [split_affixes(w, LAT_PREFS, LAT_SUFS)[1] for w in ws]
        top50 = {w for w, _ in Counter(stems).most_common(50)}
        pairs = []
        for k in range(12):
            r_side = stems[2 * k * 360 : (2 * k + 1) * 360]
            v_side = stems[(2 * k + 1) * 360 : (2 * k + 2) * 360]
            rp = [r_side[j * 45 : (j + 1) * 45] for j in range(8)]
            vp = [v_side[j * 45 : (j + 1) * 45] for j in range(8)]
            pairs.append((rp, vp))
        raw_b, raw_z = rare_side_mi(pairs, top50, dedup_para=False, seed=9975 + idx * 10)
        ded_b, ded_z = rare_side_mi(pairs, top50, dedup_para=True, seed=9975 + idx * 10 + 1)
        ret = round(100.0 * ded_b / max(raw_b, 1e-6), 1) if raw_b > 0 else 0.0
        results.append({
            "name": cname,
            "n_leaves": len(pairs),
            "raw_rare_side_bits": raw_b,
            "raw_z": raw_z,
            "para_dedup_rare_side_bits": ded_b,
            "para_dedup_z": ded_z,
            "retention_pct": ret,
        })

    for r in results:
        print(
            f"  {r['name']:18s} ({r['n_leaves']:2d}L): Raw={r['raw_rare_side_bits']:.4f}b (z={r['raw_z']:+4.1f}) "
            f"-> ParaDedup={r['para_dedup_rare_side_bits']:.4f}b (z={r['para_dedup_z']:+4.1f}) | Retention={r['retention_pct']:5.1f}%"
        )

    out = {
        "experiment": "Exp997_HerbalA_Residual_Within_Leaf_Rare_MI_Paragraph_Echo_Ablation",
        "results": results,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp997_herbalA_residual_within_leaf_rare_mi_paragraph_echo_ablation.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp997()
