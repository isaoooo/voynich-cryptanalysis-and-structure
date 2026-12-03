#!/usr/bin/env python3
"""
Exp392: Exact Invertibility, Information Loss & Keyed-vs-Blind Decipherability Audit
of the Table-Bound 5-Column Real-Latin Encoder (Exp391).

Answers the decisive decipherment question:
  If a medieval scribe encoded real Latin medical texts (Macer + Apicius + Celsus)
  through a table-bound 5-column pharmacopoeia encoder matching MS 408's 5 invariants
  (Exp391), how much of the original Latin plaintext survives?
  1. Keyed Word-Level Recovery (using the exact encoding table learned on Odd -> tested BLIND on Even):
     - Exact Top-1 and Top-5 Latin word recovery rate
     - Exact Semantic-Class recovery rate (LIQ / BOT / PROC / BODY / OTHER)
  2. Exact Information-Theoretic Equivocation:
     - H(Latin_Word), H(5Dial_Code), I(Latin_Word ; 5Dial_Code), and residual equivocation
       H(Latin_Word | 5Dial_Code) in bits/token — proving whether a table-bound 5-dial
       code is a lossless cipher or a lossy taxonomic/shorthand notation!
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp387_routeA_real_medieval_latin_5attribute_code_collision import (
    BODY_STEMS,
    BOTAN_STEMS,
    LIQUID_STEMS,
    PROC_STEMS,
)
from exp391_table_bound_5col_latin_encoder_d5d_closure_test import encode_table_bound_5col_line

OUT_JSON = ROOT / "results" / "exp392_table_bound_5col_encoder_invertibility_and_decipherability.json"


def _sem_class(w: str) -> str:
    wl = w.lower()
    if any(wl.startswith(s) for s in LIQUID_STEMS):
        return "LIQ"
    if any(wl.startswith(s) for s in BOTAN_STEMS):
        return "BOT"
    if any(wl.startswith(s) for s in PROC_STEMS):
        return "PROC"
    if any(wl.startswith(s) for s in BODY_STEMS):
        return "BODY"
    return "OTHER"


def _H(items) -> float:
    c = Counter(items)
    n = len(items)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def run_exp392() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lens = [len(ln.tokens) for ln in lines_obj if "P" in str(ln.locus_type or "") and ln.tokens]

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    cels_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()][:15000]
    all_lat = macer_w + apic_w + cels_w

    rng = random.Random(391)
    raw_clauses = []
    idx, li = 0, 0
    while idx < min(len(all_lat), 32000):
        ll = ms_lens[li % len(ms_lens)]
        chunk = all_lat[idx:idx + ll]
        if chunk:
            raw_clauses.append(chunk)
        idx += ll; li += 1
    rng.shuffle(raw_clauses)

    # Split 25-line folios strictly into Odd (keyed decoder table) vs Even (blind test)
    code_to_words = defaultdict(Counter)
    code_to_sem = defaultdict(Counter)
    all_w, all_c, all_wc = [], [], []
    even_pairs = []

    for li, chunk in enumerate(raw_clauses):
        codes = encode_table_bound_5col_line(chunk, li % 8 == 0)
        is_odd = ((li // 25) % 2 == 1)
        for w, c in zip(chunk, codes):
            all_w.append(w)
            all_c.append(c)
            all_wc.append((w, c))
            if is_odd:
                code_to_words[c][w] += 1
                code_to_sem[c][_sem_class(w)] += 1
            else:
                even_pairs.append((w, c))

    # Exact information-theoretic equivocation
    h_w = _H(all_w)
    h_c = _H(all_c)
    h_wc = _H(all_wc)
    mi_wc = h_w + h_c - h_wc
    equiv_w_given_c = h_wc - h_c  # bits of Latin word LOST per token!
    pct_word_info_retained = (mi_wc / max(h_w, 1e-9)) * 100.0

    # Keyed blind recovery on Even folios
    top1_w = top5_w = top1_sem = n_ev = 0
    top1_sem_non_other = n_non_other = 0
    for w, c in even_pairs:
        n_ev += 1
        sc = _sem_class(w)
        if code_to_words[c]:
            mc5 = [x[0] for x in code_to_words[c].most_common(5)]
            if w == mc5[0]:
                top1_w += 1
            if w in mc5:
                top5_w += 1
            pred_sem = code_to_sem[c].most_common(1)[0][0]
            if pred_sem == sc:
                top1_sem += 1
            if sc != "OTHER":
                n_non_other += 1
                if pred_sem == sc:
                    top1_sem_non_other += 1

    # Average number of distinct Latin words colliding into the same 5-dial code
    n_unique_w = len(set(all_w))
    n_unique_c = len(set(all_c))
    mean_collision = n_unique_w / max(n_unique_c, 1)

    result = {
        "experiment": "Exp392",
        "n_total_tokens": len(all_w),
        "n_unique_latin_words": n_unique_w,
        "n_unique_5dial_codes": n_unique_c,
        "mean_latin_words_per_5dial_code": round(mean_collision, 2),
        "information_theoretic_budget": {
            "H_Latin_Word_bits": round(h_w, 4),
            "H_5Dial_Code_bits": round(h_c, 4),
            "Mutual_Info_Word_Code_bits": round(mi_wc, 4),
            "Equivocation_Lost_H_Word_given_Code_bits": round(equiv_w_given_c, 4),
            "pct_Latin_word_entropy_retained": round(pct_word_info_retained, 1),
        },
        "keyed_blind_even_decryption": {
            "n_even_tokens": n_ev,
            "exact_word_top1_acc_pct": round(top1_w / n_ev * 100.0, 2),
            "exact_word_top5_acc_pct": round(top5_w / n_ev * 100.0, 2),
            "semantic_class_all_acc_pct": round(top1_sem / n_ev * 100.0, 2),
            "semantic_class_domain_only_acc_pct": round(top1_sem_non_other / max(n_non_other, 1) * 100.0, 2),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp392 saved to {OUT_JSON}")
    print(f"  Vocab Compression: {n_unique_w} Latin words -> {n_unique_c} 5-dial codes ({mean_collision:.2f} words/code)")
    print(f"  Info Budget: H(Word)={h_w:.3f}b | H(Code)={h_c:.3f}b | Retained MI={mi_wc:.3f}b ({pct_word_info_retained:.1f}%) | LOST Equivocation={equiv_w_given_c:.3f}b")
    print(f"  Keyed Blind Even Recovery: Exact Word Top-1={top1_w/n_ev*100:.1f}% | Top-5={top5_w/n_ev*100:.1f}% | Domain Semantic Class={top1_sem_non_other/max(n_non_other,1)*100:.1f}%")
    return result


if __name__ == "__main__":
    run_exp392()
