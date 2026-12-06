#!/usr/bin/env python3
"""
Exp699 (Solid 2): Comma-Fused Vocabulary Validation, Currier A/B Overlap & 5-Section Structure
==============================================================================================
When all 2,127 narrow `,` comma gaps in ZL3b-n.txt are fused back into single words:
  1. Do the newly fused strings (`w1+w2`) match ALREADY-ATTESTED clear `.`-delimited single words
     in ZL3b-n and IT2a-n far above random `.`-separated adjacent pairs? (Direct lexical validation)
  2. How do vocabulary size V, hapax rate, and Currier A vs B vocabulary overlap change?
  3. Does 100% comma fusion sharpen or blur 5-section vocabulary identity (LOFO nearest-centroid
     accuracy & mean pairwise section JSD across Herbal-A, Herbal-B, Balneo, Pharma, Stars)?
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp698_non_comma_seam_coupling_drivers_after_100pct_fusion import fuse_commas


def jsd(p_cnt: Counter, q_cnt: Counter) -> float:
    vocab = set(p_cnt.keys()) | set(q_cnt.keys())
    tp = sum(p_cnt.values())
    tq = sum(q_cnt.values())
    if tp == 0 or tq == 0:
        return 0.0
    out = 0.0
    for w in vocab:
        p = p_cnt[w] / tp
        q = q_cnt[w] / tq
        m = 0.5 * (p + q)
        if p > 0:
            out += 0.5 * p * math.log2(p / m)
        if q > 0:
            out += 0.5 * q * math.log2(q / m)
    return out


def cosine_counters(a: Counter, b: Counter) -> float:
    dot = sum(a[k] * b[k] for k in set(a.keys()) & set(b.keys()))
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def map_section(sec: str, dial: str) -> str:
    if sec == "H":
        return "Herbal_A" if dial == "A" else "Herbal_B"
    if sec == "B":
        return "Balneo"
    if sec == "P":
        return "Pharma"
    if sec == "S":
        return "Stars"
    return "Other"


def run_exp699() -> dict:
    print("=== Exp699: Comma-Fused Vocabulary Validation, Currier A/B & 5-Section Structure ===")
    # Get folio metadata from ivtff_parser
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {}
    fol_sec = {}
    for rec in meta_lines:
        if rec.locus_class != "P":
            continue
        fol_dial[rec.folio] = rec.language
        fol_sec[rec.folio] = map_section(rec.section, rec.language)

    # Also load IT2a-n vocabulary for external attestation check
    it_lines, _, _ = parse_ivtff(str(ROOT / "data/transcriptions/IT2a-n.txt"))
    it_vocab = Counter(t.word for r in it_lines if r.locus_class == "P" for t in r.tokens)

    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")

    # Collect clear-dot-only single words (words bounded by `.` or line boundaries, never touching `,`)
    clear_single_vocab = Counter()
    comma_fused_candidates = []
    dot_adjacent_candidates = []

    raw_by_fol = defaultdict(Counter)
    fused_by_fol = defaultdict(Counter)
    raw_by_dial = defaultdict(Counter)
    fused_by_dial = defaultdict(Counter)
    raw_by_sec = defaultdict(Counter)
    fused_by_sec = defaultdict(Counter)

    for fol, toks, seps in zl_raw:
        d = fol_dial.get(fol, "?")
        s = fol_sec.get(fol, "Other")
        raw_by_fol[fol].update(toks)
        raw_by_dial[d].update(toks)
        raw_by_sec[s].update(toks)

        for idx, w in enumerate(toks):
            left_is_comma = idx > 0 and seps[idx - 1] == ","
            right_is_comma = idx < len(seps) and seps[idx] == ","
            if not left_is_comma and not right_is_comma:
                clear_single_vocab[w] += 1

        for j, sep in enumerate(seps):
            joined = toks[j] + toks[j + 1]
            if sep == ",":
                comma_fused_candidates.append(joined)
            else:
                dot_adjacent_candidates.append(joined)

        fw = fuse_commas(toks, seps)
        fused_by_fol[fol].update(fw)
        fused_by_dial[d].update(fw)
        fused_by_sec[s].update(fw)

    # 1. Direct lexical attestation test: Are fused `,` pairs ALREADY real words in clear `.` prose & IT2a-n?
    c_hit_zl = sum(1 for w in comma_fused_candidates if clear_single_vocab[w] >= 1)
    d_hit_zl = sum(1 for w in dot_adjacent_candidates if clear_single_vocab[w] >= 1)
    or_zl, p_zl = fisher_exact([
        [c_hit_zl, len(comma_fused_candidates) - c_hit_zl],
        [d_hit_zl, len(dot_adjacent_candidates) - d_hit_zl],
    ])

    c_hit_zl2 = sum(1 for w in comma_fused_candidates if clear_single_vocab[w] >= 2)
    d_hit_zl2 = sum(1 for w in dot_adjacent_candidates if clear_single_vocab[w] >= 2)
    or_zl2, p_zl2 = fisher_exact([
        [c_hit_zl2, len(comma_fused_candidates) - c_hit_zl2],
        [d_hit_zl2, len(dot_adjacent_candidates) - d_hit_zl2],
    ])

    c_hit_it = sum(1 for w in comma_fused_candidates if it_vocab[w] >= 1)
    d_hit_it = sum(1 for w in dot_adjacent_candidates if it_vocab[w] >= 1)
    or_it, p_it = fisher_exact([
        [c_hit_it, len(comma_fused_candidates) - c_hit_it],
        [d_hit_it, len(dot_adjacent_candidates) - d_hit_it],
    ])

    # 2. Global vocab & Currier A/B overlap comparison (Raw vs 100% CommaFused)
    def corpus_stats(by_dial, by_sec, by_fol):
        all_c = Counter()
        for c in by_fol.values():
            all_c.update(c)
        n_tok = sum(all_c.values())
        v_typ = len(all_c)
        hap = sum(1 for v in all_c.values() if v == 1)

        cA, cB = by_dial["A"], by_dial["B"]
        top100_A = {w for w, _ in cA.most_common(100)}
        top100_B = {w for w, _ in cB.most_common(100)}
        jacc100 = len(top100_A & top100_B) / len(top100_A | top100_B)
        cos_ab = cosine_counters(cA, cB)
        jsd_ab = jsd(cA, cB)

        # 5-Section LOFO nearest-centroid (cosine on normalized TF)
        secs5 = ["Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"]
        valid_fols = [f for f, c in by_fol.items() if fol_sec.get(f) in secs5 and sum(c.values()) >= 20]
        correct = 0
        for f in valid_fols:
            true_s = fol_sec[f]
            # Build leave-one-out centroids
            best_s, best_sim = None, -1.0
            for s in secs5:
                cent = Counter(by_sec[s])
                if s == true_s:
                    for w, v in by_fol[f].items():
                        cent[w] -= v
                        if cent[w] <= 0:
                            del cent[w]
                sim = cosine_counters(by_fol[f], cent)
                if sim > best_sim:
                    best_sim, best_s = sim, s
            if best_s == true_s:
                correct += 1
        lofo_acc = 100.0 * correct / len(valid_fols)

        pair_jsds = []
        for i in range(len(secs5)):
            for j in range(i + 1, len(secs5)):
                pair_jsds.append(jsd(by_sec[secs5[i]], by_sec[secs5[j]]))

        return {
            "n_tokens": n_tok,
            "vocab_V": v_typ,
            "hapax_pct": round(100.0 * hap / v_typ, 2),
            "currier_ab_top100_jaccard": round(jacc100, 4),
            "currier_ab_cosine": round(cos_ab, 4),
            "currier_ab_jsd_bits": round(jsd_ab, 4),
            "five_section_lofo_acc_pct": round(lofo_acc, 2),
            "five_section_n_folios": len(valid_fols),
            "five_section_mean_pairwise_jsd_bits": round(float(np.mean(pair_jsds)), 4),
        }

    st_raw = corpus_stats(raw_by_dial, raw_by_sec, raw_by_fol)
    st_fused = corpus_stats(fused_by_dial, fused_by_sec, fused_by_fol)

    # Top attested fused words
    attested_fused = Counter(w for w in comma_fused_candidates if clear_single_vocab[w] >= 1)

    out = {
        "experiment": "Exp699_CommaFused_CurrierAB_and_Section_Vocabulary_Audit",
        "lexical_attestation_test": {
            "n_comma_pairs": len(comma_fused_candidates),
            "n_dot_pairs": len(dot_adjacent_candidates),
            "zl_clear_ge1": {
                "comma_hit": c_hit_zl,
                "comma_pct": round(100.0 * c_hit_zl / len(comma_fused_candidates), 2),
                "dot_hit": d_hit_zl,
                "dot_pct": round(100.0 * d_hit_zl / len(dot_adjacent_candidates), 2),
                "fisher_or": round(float(or_zl), 2),
                "fisher_p": float(p_zl),
            },
            "zl_clear_ge2": {
                "comma_hit": c_hit_zl2,
                "comma_pct": round(100.0 * c_hit_zl2 / len(comma_fused_candidates), 2),
                "dot_hit": d_hit_zl2,
                "dot_pct": round(100.0 * d_hit_zl2 / len(dot_adjacent_candidates), 2),
                "fisher_or": round(float(or_zl2), 2),
                "fisher_p": float(p_zl2),
            },
            "it2a_external_ge1": {
                "comma_hit": c_hit_it,
                "comma_pct": round(100.0 * c_hit_it / len(comma_fused_candidates), 2),
                "dot_hit": d_hit_it,
                "dot_pct": round(100.0 * d_hit_it / len(dot_adjacent_candidates), 2),
                "fisher_or": round(float(or_it), 2),
                "fisher_p": float(p_it),
            },
            "top10_attested_fused_words": [{"word": w, "comma_n": n, "clear_dot_n": clear_single_vocab[w]} for w, n in attested_fused.most_common(10)],
        },
        "raw_vs_comma_fused_structure": {
            "Raw_ZL3b": st_raw,
            "CommaFused_ZL3b": st_fused,
            "delta_fused_minus_raw": {
                "vocab_V": st_fused["vocab_V"] - st_raw["vocab_V"],
                "hapax_pct": round(st_fused["hapax_pct"] - st_raw["hapax_pct"], 2),
                "currier_ab_cosine": round(st_fused["currier_ab_cosine"] - st_raw["currier_ab_cosine"], 4),
                "five_section_lofo_acc_pct": round(st_fused["five_section_lofo_acc_pct"] - st_raw["five_section_lofo_acc_pct"], 2),
            },
        },
        "summary": {
            "comma_attested_zl_pct": round(100.0 * c_hit_zl / len(comma_fused_candidates), 2),
            "dot_attested_zl_pct": round(100.0 * d_hit_zl / len(dot_adjacent_candidates), 2),
            "attested_zl_or": round(float(or_zl), 2),
            "comma_attested_it2a_pct": round(100.0 * c_hit_it / len(comma_fused_candidates), 2),
            "attested_it2a_or": round(float(or_it), 2),
            "raw_5sec_lofo_pct": st_raw["five_section_lofo_acc_pct"],
            "fused_5sec_lofo_pct": st_fused["five_section_lofo_acc_pct"],
            "raw_ab_cos": st_raw["currier_ab_cosine"],
            "fused_ab_cos": st_fused["currier_ab_cosine"],
        },
        "historical_plaintext_words_claimed": 0,
    }

    out_path = ROOT / "results/exp699_comma_fused_currier_ab_and_section_vocabulary_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  Fused `,` attested in clear `.` ZL3b: {c_hit_zl}/{len(comma_fused_candidates)} ({out['summary']['comma_attested_zl_pct']}%) vs `.` {out['summary']['dot_attested_zl_pct']}% (OR={or_zl:.2f}, p={p_zl:.2e})")
    print(f"  Fused `,` attested in IT2a-n:         {c_hit_it}/{len(comma_fused_candidates)} ({out['summary']['comma_attested_it2a_pct']}%) vs `.` {round(100.0*d_hit_it/len(dot_adjacent_candidates),2)}% (OR={or_it:.2f}, p={p_it:.2e})")
    print(f"  Raw vs Fused: V={st_raw['vocab_V']}->{st_fused['vocab_V']} | AB_cos={st_raw['currier_ab_cosine']}->{st_fused['currier_ab_cosine']} | 5-Sec LOFO={st_raw['five_section_lofo_acc_pct']}%->{st_fused['five_section_lofo_acc_pct']}%")
    return out


if __name__ == "__main__":
    run_exp699()
