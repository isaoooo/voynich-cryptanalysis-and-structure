#!/usr/bin/env python3
"""
Exp497: Authentic Classical Chinese Herbal Entries (Shennong Bencaojing -> Pinyin)
1-Line Record Test on Exp496's 4-Gate Showdown + Line-Wrap Reset!

In Exp496, randomly wrapped Mandarin Pinyin passed 3/4 gates (DAG=91.4%, KL=9.15b,
Fano=1.266) and ONLY failed Gate 3 (Line-Position Specialization std=0.031).
Here we convert authentic herbal entries from data/corpora_compact/shennong_test.txt
(and bencao_train.txt) into exact Mandarin Pinyin syllables via pinyin_mandarin.tsv,
segmented on authentic Classical Chinese herbal formula boundaries (味...主...久服...生...),
and test BOTH:
  1. Exp496's 4-Gate Showdown (DAG, KL, PosStd, Fano) on authentic 1-line herbal entries!
  2. Mid-paragraph Line-Wrap Reset (InLine Ending->Onset MI vs Across-Line Wrap MI),
     comparing authentic Pinyin 1-line herbal entries directly against MS 408!
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel,
)
from exp496_dag_plus_line_slot_4mechanism_final_showdown import _eval_4gates

OUT_JSON = ROOT / "results" / "exp497_authentic_shennong_bencao_pinyin_1line_herbal_4gate_test.json"


def _load_pinyin_map() -> dict[str, str]:
    mp = {}
    for line in (ROOT / "data/corpora_compact/pinyin_mandarin.tsv").read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            ch = parts[0].strip()
            ini = "" if parts[1].strip() == "0" else parts[1].strip()
            fin = parts[2].strip()
            syl = (ini + fin).lower()
            if ch and syl and ch not in mp:
                mp[ch] = syl
    return mp


def _build_shennong_1line_pinyin(pmap: dict[str, str], n_target: int = 20000) -> list[list[list[str]]]:
    """Segment authentic Shennong Bencaojing herbal entries into structured 1-line Pinyin records."""
    txt = (ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8", errors="ignore")
    # Split on authentic herbal entry markers ("内容" or "味" or "名医曰" or "案说文")
    raw_chunks = re.split(r"(?:目录卷[^\s]{0,12}内容|名医曰|案说文|久服)", txt)
    lines = []
    for ch in raw_chunks:
        syls = [list(pmap[c]) for c in ch if c in pmap]
        # Take authentic herbal clause spans of length 6..14 syllables
        if len(syls) >= 6:
            lines.append(syls[:14])
            # Also slice remaining clauses if very long
            for start in range(14, len(syls) - 5, 10):
                lines.append(syls[start:start + 10])

    out = []
    tot = 0
    while tot < n_target and lines:
        for ln in lines:
            out.append(ln)
            tot += len(ln)
            if tot >= n_target:
                break
    return out


def _ending_onset_mi(lines: list[list[list[str]]]) -> dict:
    """Measure within-line vs across-line-wrap Ending(last char)->Onset(first char) MI in bits."""
    in_pairs, wr_pairs = Counter(), Counter()
    for i, ln in enumerate(lines):
        for j in range(len(ln) - 1):
            in_pairs[(ln[j][-1], ln[j + 1][0])] += 1
        if i + 1 < len(lines) and ln and lines[i + 1]:
            wr_pairs[(ln[-1][-1], lines[i + 1][0][0])] += 1

    def _mi(cnt: Counter) -> float:
        tot = sum(cnt.values())
        if tot == 0:
            return 0.0
        cx, cy = Counter(), Counter()
        for (x, y), c in cnt.items():
            cx[x] += c
            cy[y] += c
        return float(sum((c / tot) * math.log2((c * tot) / (cx[x] * cy[y])) for (x, y), c in cnt.items() if c > 0))

    mi_in = _mi(in_pairs)
    mi_wr = _mi(wr_pairs)
    return {
        "inline_mi_bits": round(mi_in, 4),
        "wrap_mi_bits": round(mi_wr, 4),
        "wrap_retention_pct": round(mi_wr / max(mi_in, 1e-9) * 100.0, 2),
    }


def run_exp497() -> dict:
    pmap = _load_pinyin_map()
    N = 20000

    # Authentic 1-line Shennong Bencao Pinyin
    shen_lines = _build_shennong_1line_pinyin(pmap, N)
    # MS 408 Dual-Peeled Core & Raw
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_core_lines, ms_raw_lines = [], []
    n_tok = 0
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3:
            ms_core_lines.append([list(_peel(t.word, ROT_PREFS, CLOSE_SUFS)) for t in ln.tokens])
            ms_raw_lines.append([list(t.word) for t in ln.tokens])
            n_tok += len(ln.tokens)
            if n_tok >= N:
                break

    g4_shen = _eval_4gates(shen_lines, "Shennong_Bencao_1Line_Pinyin")
    g4_ms_core = _eval_4gates(ms_core_lines, "MS408_DualPeeled_Core")

    mi_shen = _ending_onset_mi(shen_lines)
    mi_ms_raw = _ending_onset_mi(ms_raw_lines)
    mi_ms_core = _ending_onset_mi(ms_core_lines)

    out = {
        "experiment": "Exp497",
        "matched_N_words": N,
        "four_gate_showdown": {
            "Shennong_Bencao_1Line_Pinyin": g4_shen,
            "MS408_DualPeeled_Core": g4_ms_core,
        },
        "ending_to_onset_line_wrap_reset": {
            "Shennong_Bencao_1Line_Pinyin": mi_shen,
            "MS408_Raw_Words": mi_ms_raw,
            "MS408_DualPeeled_Core": mi_ms_core,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp497 (Authentic Shennong Bencao 1-Line Pinyin Test) saved to {OUT_JSON}")
    print(f"  Shennong 1-Line Pinyin: {g4_shen['n_gates_passed_of_4']}/4 | DAG={g4_shen['gate1_blind_dag_pct']:.1f}% | KL={g4_shen['gate2_char_kl_asym_bits']:.2f}b | PosStd={g4_shen['gate3_top50_pos_std']:.4f} | Fano={g4_shen['gate4_med_fano']:.3f}")
    print(f"  MS408 Dual-Peeled Core: {g4_ms_core['n_gates_passed_of_4']}/4 | DAG={g4_ms_core['gate1_blind_dag_pct']:.1f}% | KL={g4_ms_core['gate2_char_kl_asym_bits']:.2f}b | PosStd={g4_ms_core['gate3_top50_pos_std']:.4f} | Fano={g4_ms_core['gate4_med_fano']:.3f}")
    print(f"  Wrap MI: Shennong InLine={mi_shen['inline_mi_bits']:.4f}b -> Wrap={mi_shen['wrap_mi_bits']:.4f}b ({mi_shen['wrap_retention_pct']:.1f}%) vs MS408 Raw InLine={mi_ms_raw['inline_mi_bits']:.4f}b -> Wrap={mi_ms_raw['wrap_mi_bits']:.4f}b ({mi_ms_raw['wrap_retention_pct']:.1f}%)")
    return out


if __name__ == "__main__":
    run_exp497()
