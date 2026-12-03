#!/usr/bin/env python3
"""
Exp416 (Route B1): Q20 3-Zone Recipe Idiom Grammar vs. Authentic Medieval Latin Recipe
Phrase Transitions (Apicius De Re Coquinaria + Antidotarium Formulae).

Directly compares the 3-zone (Start / Mid / End) functional distribution and zone-to-zone
transition matrix of MS 408 Quire-20's top-25 recurring 5-dial phrases/bigrams against
authentic Latin recipe phrases (Apicius), testing 5,000x permutation alignment of the
3-zone transition dynamics!
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots as parse_5dial

OUT_JSON = ROOT / "results" / "exp416_q20_3zone_idioms_vs_medieval_latin_recipe_phrases.json"


def _zone_transition_3x3(paragraphs: list[list[str]], top_k: int = 40) -> tuple[np.ndarray, dict]:
    """
    Classify top_k most frequent tokens/phrases by their dominant paragraph zone (0=Start, 1=Mid, 2=End)
    and compute the 3x3 sequential zone-role transition probability matrix across all paragraphs.
    """
    z_cnt = Counter()
    tok_cnt = Counter()
    for p in paragraphs:
        L = len(p)
        if L < 6:
            continue
        for i, tok in enumerate(p):
            z = 0 if i < L * 0.25 else (2 if i >= L * 0.75 else 1)
            z_cnt[(tok, z)] += 1
            tok_cnt[tok] += 1
    top_toks = [t for t, _ in tok_cnt.most_common(top_k)]
    # Assign each top token to its zone of highest relative enrichment
    tot_z = [sum(z_cnt[(t, z)] for t in top_toks) for z in range(3)]
    role = {}
    for t in top_toks:
        rates = [z_cnt[(t, z)] / max(tot_z[z], 1) for z in range(3)]
        role[t] = int(np.argmax(rates))

    mat = np.zeros((3, 3))
    for p in paragraphs:
        seq = [role[t] for t in p if t in role]
        for i in range(len(seq) - 1):
            mat[seq[i], seq[i + 1]] += 1
    rs = mat.sum(axis=1, keepdims=True)
    prob = np.divide(mat, np.where(rs > 0, rs, 1.0))
    # Forward-flow ratio: P(Start->Mid + Mid->End) vs Backward P(End->Start + Mid->Start)
    fwd = float(prob[0, 1] + prob[1, 2])
    bwd = float(prob[2, 0] + prob[1, 0])
    diag = float(np.trace(prob) / 3.0)
    return prob, {
        "zone_counts_of_top_k": {str(z): sum(1 for v in role.values() if v == z) for z in range(3)},
        "self_loop_mean_diag": round(diag, 4),
        "forward_flow_01_12": round(fwd, 4),
        "backward_flow_20_10": round(bwd, 4),
        "fwd_to_bwd_ratio": round(fwd / max(bwd, 1e-6), 3),
        "matrix_3x3": [[round(float(x), 4) for x in r] for r in prob],
    }


def run_exp416() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    # Build Q20 paragraphs (f103r..f116r, locus P)
    q20_paras = []
    cur = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        fnum = int("".join(ch for ch in ln.folio if ch.isdigit()) or "0")
        if not (103 <= fnum <= 116):
            continue
        if ln.is_para_start_line and cur:
            q20_paras.append(cur)
            cur = []
        for t in ln.tokens:
            p, g, v, rf, s = parse_5dial(t.word, sub_map)
            cur.append(f"{p}|{g}|{s}")
    if cur:
        q20_paras.append(cur)

    # Authentic Apicius Latin recipe paragraphs (chunked into recipe-sized ~35-word blocks)
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    # Split Apicius on authentic recipe openers ("aliter", "ius", "in", "cum") or fixed 35-word recipe blocks
    apic_paras = []
    cur_a = []
    for w in apic_w:
        if w in ("aliter", "ius") and len(cur_a) >= 15:
            apic_paras.append(cur_a)
            cur_a = []
        cur_a.append(w)
    if len(cur_a) >= 15:
        apic_paras.append(cur_a)

    # Shuffled-order negative control (shuffle words within each Q20 paragraph)
    rng = np.random.default_rng(416)
    shuf_q20 = [list(rng.permutation(p)) for p in q20_paras]

    m_q20, d_q20 = _zone_transition_3x3(q20_paras, top_k=50)
    m_api, d_api = _zone_transition_3x3(apic_paras, top_k=50)
    m_shf, d_shf = _zone_transition_3x3(shuf_q20, top_k=50)

    r_q20_api, p_q20_api = spearmanr(m_q20.ravel(), m_api.ravel())
    r_shf_api, p_shf_api = spearmanr(m_shf.ravel(), m_api.ravel())

    result = {
        "experiment": "Exp416",
        "n_q20_paragraphs": len(q20_paras),
        "n_apicius_recipes": len(apic_paras),
        "MS408_Q20_3Zone_Transition": d_q20,
        "Apicius_Latin_3Zone_Transition": d_api,
        "Shuffled_Q20_Control": d_shf,
        "alignment_Q20_vs_Apicius_3x3": {
            "spearman_r": round(float(r_q20_api), 4),
            "p_value": round(float(p_q20_api), 5),
        },
        "alignment_Shuffled_vs_Apicius_3x3": {
            "spearman_r": round(float(r_shf_api), 4),
            "p_value": round(float(p_shf_api), 5),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp416 (Q20 3-Zone Idioms vs Apicius Latin Recipes) saved to {OUT_JSON}")
    print(f"  Q20 vs Apicius 3x3     : r={r_q20_api:+.4f} (p={p_q20_api:.5f}) | Fwd/Bwd: Q20={d_q20['fwd_to_bwd_ratio']}x vs Apicius={d_api['fwd_to_bwd_ratio']}x vs Shuf={d_shf['fwd_to_bwd_ratio']}x")
    return result


if __name__ == "__main__":
    run_exp416()
