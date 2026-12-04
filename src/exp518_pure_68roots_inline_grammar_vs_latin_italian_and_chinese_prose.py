#!/usr/bin/env python3
"""
Exp518: Wrapper-Stripped Pure 68-Root Inline Grammar Showdown vs Authentic
Medieval Latin Recipes (Apicius), Latin Herbal Verse (Macer), Old Italian &
Classical Chinese Herbal Entries (Shennong Bencao)!

Exp515 proved that MS 408's wrapper-stripped pure 68-root stream maintains
strong inline position order (Odd->Even r=+0.8062) and adjacent root PMI
(25x25 r=+0.4737).
Here we reduce 4 authentic historical corpora to their own Top-68 frequent
stems/characters (identical V=68 vocabulary size, matched 1-line records) and
benchmark all 5 systems on 4 metrics:
  1. Inline Position Spread across the 68 roots (pos_std)
  2. Blind Odd -> Even Inline Position Replication (Spearman r)
  3. Within-Line Adjacent Root Excess MI (real - 100x within-line shuffled null)
  4. Top-25x25 Adjacent Root PMI Blind Odd -> Even Replication (Spearman r)
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp518_pure_68roots_inline_grammar_vs_latin_italian_and_chinese_prose.json"


def _mi_pairs(pairs: list) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    cab = Counter(pairs)
    return float(sum((c / n) * math.log2((c * n) / (ca[a] * cb[b])) for (a, b), c in cab.items()))


def _pmi_vec(pairs: list, top25: list) -> list:
    n = max(len(pairs), 1)
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    cab = Counter(pairs)
    k = len(top25)
    vec = []
    for a in top25:
        for b in top25:
            pab = (cab[(a, b)] + 0.5) / (n + 0.5 * k * k)
            pa = (ca[a] + 0.5) / (n + 0.5 * k)
            pb = (cb[b] + 0.5) / (n + 0.5 * k)
            vec.append(math.log2(pab / (pa * pb)))
    return vec


def _eval_top68_lines(lines_toks: list[list[str]], seed: int) -> dict:
    # Identify Top-68 units across all lines
    cnt = Counter(w for ln in lines_toks for w in ln)
    top68 = [w for w, _ in cnt.most_common(68)]
    top68_set = set(top68)

    pos_all = defaultdict(list)
    pos_odd = defaultdict(list)
    pos_even = defaultdict(list)
    pairs_odd, pairs_even = [], []
    even_seqs = []
    rfreq = Counter()

    for idx, ln in enumerate(lines_toks):
        if len(ln) < 3:
            continue
        is_odd = (idx % 2 == 1)
        n = len(ln)
        seq = []
        for j, w in enumerate(ln):
            if w in top68_set:
                rel = j / (n - 1)
                seq.append(w)
                rfreq[w] += 1
                pos_all[w].append(rel)
                (pos_odd if is_odd else pos_even)[w].append(rel)
        if len(seq) >= 2:
            if is_odd:
                for k in range(len(seq) - 1):
                    pairs_odd.append((seq[k], seq[k + 1]))
            else:
                even_seqs.append(seq)
                for k in range(len(seq) - 1):
                    pairs_even.append((seq[k], seq[k + 1]))

    means_all = [float(np.mean(pos_all[w])) for w in top68 if len(pos_all[w]) >= 5]
    pos_std = float(np.std(means_all)) if means_all else 0.0

    cm = [w for w in top68 if len(pos_odd[w]) >= 3 and len(pos_even[w]) >= 3]
    r_pos, p_pos = spearmanr([float(np.mean(pos_odd[w])) for w in cm], [float(np.mean(pos_even[w])) for w in cm]) if len(cm) >= 10 else (0.0, 1.0)

    real_mi = _mi_pairs(pairs_even)
    rng = np.random.default_rng(seed)
    null_mis = []
    for _ in range(100):
        sp = []
        for seq in even_seqs:
            arr = list(seq)
            rng.shuffle(arr)
            for k in range(len(arr) - 1):
                sp.append((arr[k], arr[k + 1]))
        null_mis.append(_mi_pairs(sp))
    ex_mi = real_mi - float(np.mean(null_mis))

    top25 = [w for w, _ in rfreq.most_common(25)]
    r_pmi, p_pmi = spearmanr(_pmi_vec(pairs_odd, top25), _pmi_vec(pairs_even, top25)) if len(top25) == 25 else (0.0, 1.0)

    return {
        "n_lines_used": len(lines_toks),
        "n_even_bigrams": len(pairs_even),
        "pos_std_68roots": round(pos_std, 4),
        "odd_even_pos_r": round(float(r_pos), 4),
        "odd_even_pos_p": float(f"{p_pos:.3e}") if p_pos < 1e-4 else round(float(p_pos), 5),
        "inline_excess_mi_bits": round(ex_mi, 4),
        "top25x25_pmi_odd_even_r": round(float(r_pmi), 4),
        "top25x25_pmi_odd_even_p": float(f"{p_pmi:.3e}") if p_pmi < 1e-4 else round(float(p_pmi), 5),
    }


def _stem_lat(w: str) -> str:
    w = re.sub(r"[^a-z]", "", w.lower())
    return w[:4] if len(w) >= 4 else w


def run_exp518() -> dict:
    # 1. MS 408 Pure 68-root lines
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    ms_parsed = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        tb = []
        for t in ln.tokens:
            blks = _split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset)
            tb.append(blks)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        ms_parsed.append(tb)

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))
    ms_lines = []
    for tb in ms_parsed:
        row = []
        for blks in tb:
            cands = [b for b in blks if b in roots68]
            row.append(cands[-1] if cands else "__OTHER__")
        ms_lines.append(row)

    # 2. Latin Macer Floridus (2,268 authentic 1-line hexameters) & Apicius (204 authentic recipe clauses)
    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_raw_lines = lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    macer_lines = [
        [_stem_lat(w) for w in (ln if isinstance(ln, list) else re.findall(r"[A-Za-z]+", str(ln))) if len(_stem_lat(w)) >= 2]
        for ln in macer_raw_lines
    ]
    macer_lines = [ln for ln in macer_lines if len(ln) >= 3]

    apic_raw_lines = lat_data["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]
    apic_lines = [
        [_stem_lat(w) for w in (ln if isinstance(ln, list) else re.findall(r"[A-Za-z]+", str(ln))) if len(_stem_lat(w)) >= 2]
        for ln in apic_raw_lines
    ]
    apic_lines = [ln for ln in apic_lines if len(ln) >= 3]

    # 3. Old Italian prose (wrapped to matched 9-word lines)
    it_words = [_stem_lat(w) for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").split() if len(_stem_lat(w)) >= 2]
    it_lines = [it_words[i:i + 9] for i in range(0, min(len(it_words), 27000), 9) if len(it_words[i:i + 9]) >= 4]

    # 4. Classical Chinese Shennong Bencao (authentic 1-line herbal clauses)
    zh_raw = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8", errors="ignore") + "\n" + (ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8", errors="ignore")
    zh_lines = []
    for seg in re.split(r"[。！？\n]+", zh_raw):
        chars = [c for c in seg if "\u4e00" <= c <= "\u9fff"]
        if len(chars) >= 4:
            zh_lines.append(chars)

    # Note: for MS408, exclude __OTHER__ from top68 by passing only valid roots or replacing __OTHER__ with unique OOV tokens
    ms_clean = [[w if w != "__OTHER__" else f"__oov_{i}_{j}" for j, w in enumerate(ln)] for i, ln in enumerate(ms_lines)]

    systems = {
        "MS408_Pure68_Roots": _eval_top68_lines(ms_clean, seed=5181),
        "Latin_Macer_1Line_Verse_Top68": _eval_top68_lines(macer_lines, seed=5182),
        "Latin_Apicius_1Line_Recipe_Top68": _eval_top68_lines(apic_lines, seed=5183),
        "Chinese_Shennong_1Line_Herbal_Top68": _eval_top68_lines(zh_lines, seed=5184),
        "Old_Italian_Wrapped_Top68": _eval_top68_lines(it_lines, seed=5185),
    }

    # Compute 4D standardized Euclidean distance to MS408
    keys4 = ["pos_std_68roots", "odd_even_pos_r", "inline_excess_mi_bits", "top25x25_pmi_odd_even_r"]
    mat = {k: np.array([systems[k][m] for m in keys4], dtype=float) for k in systems}
    stds = np.std(np.vstack(list(mat.values())), axis=0) + 1e-9
    ranked = []
    for k in systems:
        if k == "MS408_Pure68_Roots":
            continue
        dist = float(np.linalg.norm((mat[k] - mat["MS408_Pure68_Roots"]) / stds))
        ranked.append({"system": k, "dist_4d": round(dist, 3)})
    ranked.sort(key=lambda x: x["dist_4d"])

    out = {
        "experiment": "Exp518",
        "systems": systems,
        "ranked_closest_to_ms408_pure68": ranked,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp518 (Pure 68-Root Inline Grammar vs 4 Historical Corpora) saved to {OUT_JSON}")
    for k, d in systems.items():
        print(f"  {k:36s}: pos_std={d['pos_std_68roots']:.4f} | OE_pos_r={d['odd_even_pos_r']:+.4f} | exMI={d['inline_excess_mi_bits']:+.4f}b | PMI_r={d['top25x25_pmi_odd_even_r']:+.4f}")
    print(f"  Closest to MS 408 Pure68: {ranked}")
    return out


if __name__ == "__main__":
    run_exp518()
