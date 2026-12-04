#!/usr/bin/env python3
"""
Exp501: Blind DAG-Seam Automatic 2-Block Segmentation Test!

Exp498 proved that MS 408's ~20% backward DAG violations spike 2.41x in longer
core stems (len >= 4, p = 4.36e-139), matching 2-block compound concatenation.
Here we test whether splitting Even-folio long core stems (len >= 4) at the
strictly Odd-learned DAG-violation seam (`pos(c_i) > pos(c_{i+1})`) recovers
REAL standalone core stems (attested >= 2 times in Odd folios!) significantly
better than length-matched random splits of the EXACT same stems!

Controls:
  1. Length-matched Non-Seam / Random Split Control on the exact same MS 408 Even stems.
  2. Positive Control: 2-Syllable Concatenated Mandarin Pinyin Compounds (Half1 -> Half2).
  3. Same-Folio Echo check: do recovered Block A / Block B echo standalone stems on
     the SAME Even folio above cross-folio baseline?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp489_compact_13to25_symbol_encoding_mechanisms_showdown import _load_pinyin
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order

OUT_JSON = ROOT / "results" / "exp501_dag_seam_automatic_2block_segmentation_test.json"


def _eval_seam_split(
    train_ws: list[str],
    test_ws: list[str],
    name: str,
    seed: int = 501,
) -> dict:
    order = _learn_dag_order([list(w) for w in train_ws], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)
    train_cnt = Counter(train_ws)
    attested = {w for w, c in train_cnt.items() if c >= 2}

    rng = np.random.default_rng(seed)
    seam_both, seam_any, seam_tot = 0, 0, 0
    rand_both, rand_any, rand_tot = 0, 0, 0
    sample_splits = Counter()

    for w in test_ws:
        if len(w) < 4:
            continue
        # Find first backward DAG violation seam
        seam_idx = None
        for i in range(len(w) - 1):
            a, b = w[i], w[i + 1]
            if a != b and a in cset and b in cset and pos[a] > pos[b]:
                seam_idx = i + 1
                break
        if seam_idx is None:
            continue

        bA, bB = w[:seam_idx], w[seam_idx:]
        seam_tot += 1
        inA, inB = (bA in attested), (bB in attested)
        if inA and inB:
            seam_both += 1
            sample_splits[f"{w} -> {bA} + {bB}"] += 1
        if inA or inB:
            seam_any += 1

        # Matched random non-seam split of the exact same word
        other_idxs = [k for k in range(1, len(w)) if k != seam_idx]
        if other_idxs:
            r_idx = int(rng.choice(other_idxs))
            rA, rB = w[:r_idx], w[r_idx:]
            rand_tot += 1
            if (rA in attested) and (rB in attested):
                rand_both += 1
            if (rA in attested) or (rB in attested):
                rand_any += 1

    or_both, p_both = fisher_exact([
        [seam_both, seam_tot - seam_both],
        [rand_both, rand_tot - rand_both],
    ]) if (seam_tot > 0 and rand_tot > 0) else (1.0, 1.0)

    return {
        "stream": name,
        "n_long_seam_tokens": int(seam_tot),
        "dag_seam_both_attested_pct": round(seam_both / max(seam_tot, 1) * 100.0, 2),
        "rand_split_both_attested_pct": round(rand_both / max(rand_tot, 1) * 100.0, 2),
        "both_attested_OR": round(float(or_both), 3),
        "fisher_p": float(f"{p_both:.3e}") if p_both < 1e-4 else round(float(p_both), 5),
        "dag_seam_either_attested_pct": round(seam_any / max(seam_tot, 1) * 100.0, 2),
        "rand_split_either_attested_pct": round(rand_any / max(rand_tot, 1) * 100.0, 2),
        "top10_recovered_compounds": [[k, int(v)] for k, v in sample_splits.most_common(10)],
    }


def run_exp501() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    core_odd, core_even = [], []
    raw_odd, raw_even = [], []
    even_folio_stems = defaultdict(list)

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        for t in ln.tokens:
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            if fn % 2 == 1:
                core_odd.append(pl)
                raw_odd.append(t.word)
            else:
                core_even.append(pl)
                raw_even.append(t.word)
                even_folio_stems[ln.folio].append(pl)

    # Positive Control: Mandarin Pinyin 1-syl (train) -> 2-syl compounds (test)
    pin = _load_pinyin(ROOT / "data/corpora_compact/pinyin_mandarin.tsv", 20000)
    pin_train = pin[:10000]
    pin_test_2syl = [pin[i] + pin[i + 1] for i in range(10000, 19998, 2)]

    res_core = _eval_seam_split(core_odd, core_even, "MS408_DualPeeled_Core", seed=501)
    res_raw = _eval_seam_split(raw_odd, raw_even, "MS408_Raw_Words", seed=502)
    res_pin = _eval_seam_split(pin_train, pin_test_2syl, "PosCtrl_Pinyin_2Syl_Compounds", seed=503)

    # Same-folio echo check on MS 408 Even folios: do split Block A/B appear standalone on the SAME folio?
    order = _learn_dag_order([list(w) for w in core_odd], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)
    folios = sorted(even_folio_stems.keys())
    fol_sets = {f: set(even_folio_stems[f]) for f in folios}

    same_hits, diff_hits, n_chk = 0, 0, 0
    rng = np.random.default_rng(504)
    for fi, f in enumerate(folios):
        other_f = folios[(fi + 7) % len(folios)]
        for w in even_folio_stems[f]:
            if len(w) < 4:
                continue
            seam_idx = None
            for i in range(len(w) - 1):
                a, b = w[i], w[i + 1]
                if a != b and a in cset and b in cset and pos[a] > pos[b]:
                    seam_idx = i + 1
                    break
            if seam_idx is None:
                continue
            bA, bB = w[:seam_idx], w[seam_idx:]
            n_chk += 1
            if (bA in fol_sets[f]) or (bB in fol_sets[f]):
                same_hits += 1
            if (bA in fol_sets[other_f]) or (bB in fol_sets[other_f]):
                diff_hits += 1

    or_echo, p_echo = fisher_exact([
        [same_hits, n_chk - same_hits],
        [diff_hits, n_chk - diff_hits],
    ]) if n_chk > 0 else (1.0, 1.0)

    out = {
        "experiment": "Exp501",
        "streams": {
            "MS408_DualPeeled_Core": res_core,
            "MS408_Raw_Words": res_raw,
            "PosCtrl_Pinyin_2Syl_Compounds": res_pin,
        },
        "even_same_folio_standalone_echo": {
            "n_compounds_checked": int(n_chk),
            "same_folio_echo_pct": round(same_hits / max(n_chk, 1) * 100.0, 2),
            "other_folio_echo_pct": round(diff_hits / max(n_chk, 1) * 100.0, 2),
            "odds_ratio": round(float(or_echo), 3),
            "fisher_p": float(f"{p_echo:.3e}") if p_echo < 1e-4 else round(float(p_echo), 5),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp501 (Blind DAG-Seam 2-Block Segmentation) saved to {OUT_JSON}")
    for r in (res_core, res_raw, res_pin):
        print(f"  {r['stream']:30s}: Seam Both={r['dag_seam_both_attested_pct']:5.2f}% vs Rand={r['rand_split_both_attested_pct']:5.2f}% (OR={r['both_attested_OR']:.2f}, p={r['fisher_p']})")
    print(f"  Same-folio standalone echo: {out['even_same_folio_standalone_echo']['same_folio_echo_pct']}% vs other {out['even_same_folio_standalone_echo']['other_folio_echo_pct']}% (OR={or_echo:.2f}, p={p_echo:.2e})")
    return out


if __name__ == "__main__":
    run_exp501()
