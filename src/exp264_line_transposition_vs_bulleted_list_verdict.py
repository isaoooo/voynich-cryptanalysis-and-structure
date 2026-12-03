#!/usr/bin/env python3
"""
Exp264: Line-Interior Transposition Cipher vs. Margin-Anchored Bulleted Ingredient List —
Which Writing/Encoding Process Reproduces MS 408's Exact 4-Invariant Paradox?

Exp259–261 established a sharp 4-invariant paradox on MS 408 Stage-2 Roots:
  1. Within-line context EffRank = 3.02 (vs. natural Latin 18.2),
  2. Top-80 NN context cosine = 0.833 (vs. natural Latin 0.591),
  3. Blind K=4 HMM gain = -0.034 bits/tok (flat interior transitions),
  4. Blind K=4 HMM positional slot R^2 = 0.0233 (11x-14x natural languages!).

Exp264 tests 4 calibrated mechanisms built from real Medieval Latin (Celsus) matched to MS 408's
exact line lengths and folio counts:
  - Model A: Natural Latin Prose (baseline),
  - Model B: Line-Interior Transposition Cipher (keep Pos 0 & Pos -1 fixed; shuffle 1..L-2),
  - Model C: Margin-Anchored Bulleted List (fixed opener pool at Pos 0, unordered folio-topic bag
             of words in 1..L-2, fixed closer pool at Pos -1),
  - Model D: Full Line-Shuffle (shuffle 0..L-1 completely).

Measures all 4 invariants identically on each model and ranks them by standardized 4D distance
to MS 408 Stage-2 Roots!
"""
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp259_nn_cosine_symmetry_language_vs_lookup_table import _symmetry_metrics
from exp261_3to4_slot_record_grammar_and_line_decoder import _run_corpus_hmm

OUT_JSON = ROOT / "results" / "exp264_line_transposition_vs_bulleted_list_verdict.json"


def _fnum(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _eval_4invariants(odd_lines: list[list[str]], even_lines: list[list[str]], label: str) -> dict:
    all_lines = odd_lines + even_lines
    sym = _symmetry_metrics(all_lines, label, top_k=80)
    hmm, _ = _run_corpus_hmm(odd_lines, even_lines, label, top_v=120)
    return {
        "label": label,
        "context_eff_rank": sym["context_eff_rank"],
        "nn_context_cosine": sym["mean_top80_nn_cosine"],
        "hmm_gain_bits": hmm["blind_hmm_gain_bits"],
        "hmm_pos_slot_r2": hmm["blind_positional_slot_r2"],
    }


def _gen_interior_transposition(lines: list[list[str]], seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    out = []
    for ln in lines:
        if len(ln) <= 3:
            out.append(ln[:])
        else:
            mid = ln[1:-1]
            rng.shuffle(mid)
            out.append([ln[0]] + mid + [ln[-1]])
    return out


def _gen_full_shuffle(lines: list[list[str]], seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    out = []
    for ln in lines:
        row = ln[:]
        rng.shuffle(row)
        out.append(row)
    return out


def _gen_margin_anchored_bulleted_list(celsus: list[str], lengths: list[int], seed: int) -> list[list[str]]:
    """Opener pool (15 words) at Pos 0, unordered chapter-topic bag in 1..L-2, Closer pool (15 words) at Pos -1."""
    rng = random.Random(seed)
    cnt = Counter(celsus)
    top_all = [w for w, _ in cnt.most_common(400)]
    openers = top_all[:15]
    closers = top_all[15:30]
    body_vocab = top_all[30:350]
    body_w = [cnt[w] for w in body_vocab]
    # Simulate ~100 folios, each with a slightly tilted topic subset
    out = []
    n_lines = len(lengths)
    for idx, L in enumerate(lengths):
        folio_id = idx // 16
        # Deterministic folio-local topic boost for 25 words
        frng = random.Random(seed + 1000 + folio_id)
        boost_idx = set(frng.sample(range(len(body_vocab)), 25))
        fw = [w * (4.0 if bi in boost_idx else 1.0) for bi, w in enumerate(body_w)]
        if L == 2:
            out.append([rng.choice(openers), rng.choice(closers)])
        else:
            mid = rng.choices(body_vocab, weights=fw, k=L - 2)
            out.append([rng.choice(openers)] + mid + [rng.choice(closers)])
    return out


def run_exp264() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ms_odd, ms_even = [], []
    for ln in lines_obj:
        roots = [_stage2_root(t.word, sub_map) for t in ln.tokens]
        if len(roots) < 2:
            continue
        if _fnum(ln.folio) % 2 == 1:
            ms_odd.append(roots)
        else:
            ms_even.append(roots)

    odd_lens = [len(ln) for ln in ms_odd]
    even_lens = [len(ln) for ln in ms_even]

    celsus = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    def _chunk(ws, lens):
        out, i = [], 0
        for L in lens:
            if i + L > len(ws):
                i = 0
            out.append(ws[i:i + L])
            i += L
        return out

    lat_odd = _chunk(celsus[:35000], odd_lens)
    lat_even = _chunk(celsus[35000:70000], even_lens)

    ms_res = _eval_4invariants(ms_odd, ms_even, "MS408_Stage2_Roots")
    models = [
        _eval_4invariants(lat_odd, lat_even, "A_Natural_Latin_Prose"),
        _eval_4invariants(_gen_interior_transposition(lat_odd, 11), _gen_interior_transposition(lat_even, 12), "B_LineInterior_Transposition_Cipher"),
        _eval_4invariants(_gen_margin_anchored_bulleted_list(celsus, odd_lens, 21), _gen_margin_anchored_bulleted_list(celsus, even_lens, 22), "C_MarginAnchored_Bulleted_List"),
        _eval_4invariants(_gen_full_shuffle(lat_odd, 31), _gen_full_shuffle(lat_even, 32), "D_Full_Line_Shuffle"),
    ]

    def _vec(m):
        return np.array([m["context_eff_rank"], m["nn_context_cosine"], m["hmm_gain_bits"], m["hmm_pos_slot_r2"]])

    mat = np.array([_vec(m) for m in models])
    ms_v = _vec(ms_res)
    sd = np.std(mat, axis=0)
    sd[sd == 0] = 1.0
    for i, m in enumerate(models):
        m["std_4d_dist_to_ms408"] = round(float(np.linalg.norm((mat[i] - ms_v) / sd)), 3)
    ranked = sorted(models, key=lambda x: x["std_4d_dist_to_ms408"])

    out = {
        "experiment": "Exp264",
        "title": "Line-Interior Transposition Cipher vs. Margin-Anchored Bulleted List (4-Invariant Showdown)",
        "verdict": f"CLOSEST_MECHANISM_{ranked[0]['label'].upper()}",
        "headline_metrics": {
            "ms408_eff_rank": ms_res["context_eff_rank"],
            "ms408_nn_cos": ms_res["nn_context_cosine"],
            "ms408_hmm_gain": ms_res["hmm_gain_bits"],
            "ms408_pos_r2": ms_res["hmm_pos_slot_r2"],
            "winner_model": ranked[0]["label"],
            "winner_4d_dist": ranked[0]["std_4d_dist_to_ms408"],
            "runner_up_model": ranked[1]["label"],
            "runner_up_4d_dist": ranked[1]["std_4d_dist_to_ms408"],
            "natural_latin_4d_dist": [m["std_4d_dist_to_ms408"] for m in models if m["label"] == "A_Natural_Latin_Prose"][0],
        },
        "ms408_target": ms_res,
        "models_ranked": ranked,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("MS408:", ms_res)
    for m in ranked:
        print(f"  {m['label']}: d4D={m['std_4d_dist_to_ms408']}, rank={m['context_eff_rank']}, nn={m['nn_context_cosine']}, gain={m['hmm_gain_bits']}, posR2={m['hmm_pos_slot_r2']}")
    return out


if __name__ == "__main__":
    run_exp264()
