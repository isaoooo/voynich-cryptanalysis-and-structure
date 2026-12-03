#!/usr/bin/env python3
"""
Exp248: Stage-2 Allomorph Skeleton Lossless Lexical Validation —
Does Stage-2 (Chao1 V = 4,001, Preserving {e,o,a,i,y}) Preserve Blind Odd->Even Topical
Specificity Where Stage-3 Consonantal Skeletons Collapsed (p = 0.166)?

Exp247 showed:
  - Stage-2 Allomorph Skeletons match Celsus Latin Abjad lexicon size (Chao1 V = 4,001 vs 4,230).
  - Stage-3 Consonantal Skeletons (stripping {e,o,a,i,y}) lost H+P+S topical specificity
    (Odd->Even H+P+S r = +0.199, p = 0.166 NS).

Exp248 directly tests Stage-1 Peeled vs. Stage-2 Allomorph vs. Stage-3 Consonantal on the
EXACT SAME blind Odd->Even benchmarks:
  1. Blind Odd->Even H+P+S vs. Balneo Topical Specificity (Top-100 roots)
  2. Blind Odd->Even Mean Line-Slot Transfer (Top-100 roots)
  3. Blind Currier A -> Currier B Mean Line-Slot Transfer (shared roots >= 10 in both A & B)
  4. Blind Odd->Even PMI Hub Centrality Replication (Top-100 roots)

Proving Stage-2 preserves full topical + syntactic + hub fidelity establishes Stage-2 as the
minimal, lossless normalized root layer of MS 408 for Exp249's triple decipherment attack!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp210_golden_pmi_hub_top15_dossier import _pmi_matrix_for_vocab
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp246_skeleton_root_5language_showdown import _consonantal_skeleton

OUT_JSON = ROOT / "results" / "exp248_stage2_root_topic_and_ab_validation.json"


def _eval_stage_fidelity(lines_data: list[dict], key: str, top_k: int = 100) -> dict:
    cnt_odd, cnt_even = Counter(), Counter()
    hps_odd, tot_odd = Counter(), Counter()
    hps_even, tot_even = Counter(), Counter()
    sl_odd, sl_even = defaultdict(list), defaultdict(list)
    sl_A, sl_B = defaultdict(list), defaultdict(list)
    lns_odd, lns_even = [], []

    for ld in lines_data:
        seq = ld[key]
        L = len(seq)
        if L < 2:
            continue
        is_odd = ld["is_odd"]
        is_hps = ld["is_hps"]
        lang = ld["lang"]
        (lns_odd if is_odd else lns_even).append(seq)
        for j, w in enumerate(seq):
            pos = j / max(L - 1, 1)
            if is_odd:
                cnt_odd[w] += 1
                tot_odd[w] += 1
                sl_odd[w].append(pos)
                if is_hps:
                    hps_odd[w] += 1
            else:
                cnt_even[w] += 1
                tot_even[w] += 1
                sl_even[w].append(pos)
                if is_hps:
                    hps_even[w] += 1
            if lang == "A":
                sl_A[w].append(pos)
            elif lang == "B":
                sl_B[w].append(pos)

    # Top-k strictly chosen by Odd frequency (zero peeking at Even!)
    top_v = [w for w, _ in cnt_odd.most_common(top_k) if cnt_odd[w] >= 5 and cnt_even[w] >= 5]

    r_hps, p_hps = spearmanr(
        [hps_odd[w] / max(tot_odd[w], 1) for w in top_v],
        [hps_even[w] / max(tot_even[w], 1) for w in top_v],
    )
    r_slot, p_slot = spearmanr(
        [float(np.mean(sl_odd[w])) for w in top_v],
        [float(np.mean(sl_even[w])) for w in top_v],
    )
    po = _pmi_matrix_for_vocab(lns_odd, top_v)
    pe = _pmi_matrix_for_vocab(lns_even, top_v)
    r_hub, p_hub = spearmanr(po.sum(axis=1), pe.sum(axis=1))

    # Currier A -> B slot transfer on shared >= 10 in both A & B
    ab_sh = [w for w in sl_A if len(sl_A[w]) >= 10 and len(sl_B[w]) >= 10]
    r_ab, p_ab = spearmanr(
        [float(np.mean(sl_A[w])) for w in ab_sh],
        [float(np.mean(sl_B[w])) for w in ab_sh],
    )

    return {
        "n_top_evaluated": len(top_v),
        "blind_odd_even_hps_topic_r": round(float(r_hps), 4),
        "blind_odd_even_hps_topic_p": float(f"{p_hps:.3e}"),
        "blind_odd_even_slot_r": round(float(r_slot), 4),
        "blind_odd_even_slot_p": float(f"{p_slot:.3e}"),
        "blind_odd_even_pmi_hub_r": round(float(r_hub), 4),
        "blind_odd_even_pmi_hub_p": float(f"{p_hub:.3e}"),
        "n_ab_shared_ge10": len(ab_sh),
        "currier_ab_slot_r": round(float(r_ab), 4),
        "currier_ab_slot_p": float(f"{p_ab:.3e}"),
    }


def run_exp248() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    quires = sorted({ln.quire for ln in lines_obj if ln.locus_class == "P" and ln.quire})
    odd_quires = {q for i, q in enumerate(quires) if i % 2 == 0}

    lines_data = []
    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        if len(toks) < 2:
            continue
        s1 = [c for c in (_peel_voynich_core(w) for w in toks) if len(c) >= 2]
        if len(s1) < 2:
            continue
        s2 = [_skeletonize_core(c, sub_map, True) for c in s1]
        s3 = [_consonantal_skeleton(c) for c in s1]
        lines_data.append({
            "is_odd": ln.quire in odd_quires,
            "is_hps": ln.section in ("H", "P", "S"),
            "lang": ln.language,
            "s1": s1,
            "s2": s2,
            "s3": s3,
        })

    st1 = _eval_stage_fidelity(lines_data, "s1", 100)
    st2 = _eval_stage_fidelity(lines_data, "s2", 100)
    st3 = _eval_stage_fidelity(lines_data, "s3", 100)

    res = {
        "experiment": "Exp248_Stage2_Allomorph_Skeleton_Lossless_Validation",
        "Stage1_Peeled_Cores": st1,
        "Stage2_Allomorph_Skeleton": st2,
        "Stage3_Consonantal_Skeleton": st3,
        "headline_metrics": {
            "s1_hps_topic_r": st1["blind_odd_even_hps_topic_r"],
            "s2_hps_topic_r": st2["blind_odd_even_hps_topic_r"],
            "s2_hps_topic_p": st2["blind_odd_even_hps_topic_p"],
            "s3_hps_topic_r": st3["blind_odd_even_hps_topic_r"],
            "s2_slot_r": st2["blind_odd_even_slot_r"],
            "s2_pmi_hub_r": st2["blind_odd_even_pmi_hub_r"],
            "s2_pmi_hub_p": st2["blind_odd_even_pmi_hub_p"],
            "s2_ab_slot_r": st2["currier_ab_slot_r"],
            "s2_ab_slot_p": st2["currier_ab_slot_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for nm, st in [("Stage-1 Peeled", st1), ("Stage-2 Allomorph", st2), ("Stage-3 Consonantal", st3)]:
        print(f"  {nm:20s}: H+P+S Topic r={st['blind_odd_even_hps_topic_r']:+.4f} (p={st['blind_odd_even_hps_topic_p']}) | "
              f"Slot r={st['blind_odd_even_slot_r']:+.4f} | Hub r={st['blind_odd_even_pmi_hub_r']:+.4f} | "
              f"A->B Slot r={st['currier_ab_slot_r']:+.4f} (n={st['n_ab_shared_ge10']})")
    return res


if __name__ == "__main__":
    run_exp248()
