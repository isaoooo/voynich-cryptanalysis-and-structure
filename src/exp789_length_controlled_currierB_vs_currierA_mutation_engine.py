#!/usr/bin/env python3
"""
Exp789 (Solid 2): Folio-Length-Controlled Currier B (Stars/Balneo) vs Currier A
(Herbal_A) Mutation Engine Comparison
===============================================================================
Exp786 found that Parent-First temporal order (+7.41pp / +5.17pp) and r0->r2
reverse-collapse cosine gain (+37.2% / +16.9%) were strongest in long-folio
Currier B sections (Stars, Balneo) and weak/negative in short-folio Herbal_A
(-1.54pp / -7.9%).

Is that a pure FOLIO-LENGTH sampling artifact (~300 tok/folio in Stars/Balneo
vs ~80 tok/folio in Herbal_A), OR a genuine Currier B vs Currier A difference?
  1. Downsample Stars & Balneo into contiguous ~80-token chunks (matching
     Herbal_A's exact folio length) and re-measure W2 (CoOcc), W3 (Parent-First),
     and W4 (r0->r2 Cosine Gain).
  2. Pool Herbal_A into contiguous 4-folio blocks (~320 tokens/block, matching
     Stars/Balneo folio length) and re-measure W2, W3, and W4.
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
from exp777_reverse_collapse_radius_lev1_vs_lev2_saturation_test import run_radius_sweep


def eval_block_metrics(
    docs_lines: list[tuple[str, list[list[str]]]],
    all_cnt: Counter,
    r31_100: set,
    p1_r31: dict,
    label: str,
    seed: int = 789,
) -> dict:
    rng = np.random.default_rng(seed)
    n_docs = len(docs_lines)
    mean_tok = float(np.mean([sum(len(ln) for ln in lns) for _, lns in docs_lines]))

    # W2: Same-doc parent co-occurrence vs doc shuffle
    doc_s2 = [[w for ln in lns for w in ln if w in p1_r31] for _, lns in docs_lines]
    doc_act = [{w for ln in lns for w in ln if w in r31_100} for _, lns in docs_lines]

    def coocc(pm):
        hits = tot = 0
        for i in range(n_docs):
            ap = doc_act[pm[i]]
            for w in doc_s2[i]:
                tot += 1
                if any(p in ap for p in p1_r31[w]):
                    hits += 1
        return 100.0 * hits / max(tot, 1)

    obs_w2 = coocc(list(range(n_docs)))
    nulls = []
    for _ in range(200):
        pm = list(range(n_docs))
        rng.shuffle(pm)
        nulls.append(coocc(pm))
    nulls = np.array(nulls)
    w2_delta = round(obs_w2 - float(nulls.mean()), 2)
    w2_z = round((obs_w2 - float(nulls.mean())) / max(float(nulls.std(ddof=1)), 1e-9), 2)

    # W3: Parent-First temporal order
    pf_obs = pf_tot = 0
    pf_exp = 0.0
    for _, lns in docs_lines:
        ws = [w for ln in lns for w in ln]
        first_pos = {}
        cnt_f = Counter(ws)
        for idx, w in enumerate(ws):
            if w not in first_pos:
                first_pos[w] = idx
        active_p = {w for w in ws if w in r31_100}
        seen_s = set()
        for w in ws:
            if w in p1_r31 and w not in seen_s:
                ps = [p for p in p1_r31[w] if p in active_p]
                if ps:
                    seen_s.add(w)
                    best_p = max(ps, key=lambda x: all_cnt[x])
                    pf_tot += 1
                    if first_pos[best_p] < first_pos[w]:
                        pf_obs += 1
                    cp, cs = cnt_f[best_p], cnt_f[w]
                    pf_exp += cp / (cp + cs)
    pf_delta = round(100.0 * (pf_obs - pf_exp) / max(pf_tot, 1), 2)

    # W4: r0 -> r2 cosine gain
    rad = run_radius_sweep(docs_lines)
    c0, c2 = rad["r0"]["odd_even_cos"], rad["r2"]["odd_even_cos"]
    cos_gain = round(100.0 * (c2 - c0) / max(c0, 1e-6), 1)

    out = {
        "n_blocks": n_docs,
        "mean_tokens": round(mean_tok, 1),
        "w2_coocc_delta_pp": w2_delta,
        "w2_coocc_z": w2_z,
        "w3_parent_first_n": pf_tot,
        "w3_parent_first_delta_pp": pf_delta,
        "w4_r0_cos": c0,
        "w4_r2_cos": c2,
        "w4_r2_cos_gain_pct": cos_gain,
    }
    print(
        f"  [{label:22s}] n={n_docs:3d} ({mean_tok:5.1f} tok) | "
        f"W2={w2_delta:+5.2f}pp (z={w2_z:+5.2f}) | W3 PF={pf_delta:+5.2f}pp (n={pf_tot:3d}) | "
        f"W4 r0->r2 Cos={c0:.4f}->{c2:.4f} ({cos_gain:+5.1f}%)"
    )
    return out


def chunk_lines_to_target(lns: list[list[str]], target_tok: int = 80) -> list[list[list[str]]]:
    chunks, cur, cur_n = [], [], 0
    for ln in lns:
        cur.append(ln)
        cur_n += len(ln)
        if cur_n >= target_tok and len(cur) >= 6:
            chunks.append(cur)
            cur, cur_n = [], 0
    if cur and len(cur) >= 6 and cur_n >= 40:
        chunks.append(cur)
    return chunks


def run_exp789() -> dict:
    print("=== Exp789 (Solid 2): Folio-Length-Controlled Currier B vs Currier A Mutation Engine ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lines = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])

    valid_fols = [f for f in sorted(fol_lines.keys()) if len(fol_lines[f]) >= 6 and sum(len(l) for l in fol_lines[f]) >= 40]
    all_cnt = Counter(w for f in valid_fols for ln in fol_lines[f] for w in ln if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}
    r31_100 = top100 - top30
    p1_r31 = {s: [t for t in r31_100 if lev(s, t) == 1] for s in all_cnt if s not in top100 and len(s) >= 3}
    p1_r31 = {k: v for k, v in p1_r31.items() if v}

    ha_raw = [("Herbal_A", fol_lines[f]) for f in valid_fols if fol_sec[f] == "Herbal_A"]
    sb_raw = [(fol_sec[f], fol_lines[f]) for f in valid_fols if fol_sec[f] in ("Stars", "Balneo")]

    # 1. Short-block scale (~80 tokens): Herbal_A Raw vs Stars+Balneo Downsampled
    sb_short = []
    for sec, lns in sb_raw:
        for ch in chunk_lines_to_target(lns, target_tok=80):
            sb_short.append((sec, ch))

    # 2. Long-block scale (~320 tokens): Herbal_A 4-Folio Pooled vs Stars+Balneo Raw
    ha_long = []
    for i in range(0, len(ha_raw) - 3, 4):
        blk = [ln for _, lns in ha_raw[i : i + 4] for ln in lns]
        ha_long.append(("Herbal_A", blk))

    res_short_ha = eval_block_metrics(ha_raw, all_cnt, r31_100, p1_r31, "Herbal_A (Raw ~80t)", seed=7891)
    res_short_sb = eval_block_metrics(sb_short, all_cnt, r31_100, p1_r31, "Stars+Bal (Chunk ~80t)", seed=7892)
    res_long_ha = eval_block_metrics(ha_long, all_cnt, r31_100, p1_r31, "Herbal_A (4-Fol ~320t)", seed=7893)
    res_long_sb = eval_block_metrics(sb_raw, all_cnt, r31_100, p1_r31, "Stars+Bal (Raw ~320t)", seed=7894)

    res = {
        "experiment": "Exp789_Length_Controlled_CurrierB_vs_CurrierA_Mutation_Engine",
        "short_scale_80tok": {"herbal_A_raw": res_short_ha, "stars_balneo_chunked": res_short_sb},
        "long_scale_320tok": {"herbal_A_4fol_pooled": res_long_ha, "stars_balneo_raw": res_long_sb},
    }
    out_p = ROOT / "results/exp789_length_controlled_currierB_vs_currierA_mutation_engine.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp789()
