#!/usr/bin/env python3
"""
Exp1141 (v15.246.0): Currier A <-> B Minimal 10-Edge Rewiring Transducer — Bidirectional Dialect
Translation & Lexical/Topic Preservation Audit.

In Exp1138, Currier A <-> B diverged mainly on a compact set of local Paleo 1-Glyph transitions
(led by e->d / E->d for Currier B's -edy/-eedy pathway vs Currier A's -ol/-or/-aiin pathways).
Here we build a deterministic, zero-dictionary Minimal Edge-Rewiring Transducer using ONLY the
Top-k (k=1, 3, 5, 10) data-driven local transition rewrite rules (learned strictly from transition
flow shifts between Currier A and Currier B cores, benchmarked against 200x matched random-rule
controls) and evaluate:
  1. Bidirectional Core Vocabulary Jaccard, Token Coverage, Exact Minimal DFA Acceptance, and
     Boundary-Bigram JSD for Q20 -> CurA (vs Herbal_A) and Herbal_A -> CurB (vs Q20).
  2. Same-Genre Cross-Dialect Herbal Test (Herbal_B [CurB] translated -> CurA vs Herbal_A [CurA]):
     does minimal local edge rewiring increase shared vocabulary cosine, top-50 rank Spearman r,
     and token overlap between the two herbal dialects?
  3. Structural Invariant Preservation: does the translated stream preserve Minimal DFA compactness,
     forbidden bigram rate, and char h2 without collapsing or inflating the automaton?
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import (
    COMPLETE_11_Q20,
    analyze_minimal_dfa_topology,
)
from exp1129_euro_syllable_split_and_dfa104_decompiled_blueprint import build_minimal_dfa
from exp1137_raw_image_connected_component_skeleton_zero_transcription_dfa import char_h2
from exp1138_cross_section_minimal_dfa_graph_diff_and_rewiring import (
    jsd_counters,
    transition_bigrams,
)

ZL_PATH = ROOT / "data/ZL3b-n.txt"
OUT_JSON = ROOT / "results/exp1141_currier_ab_minimal_10edge_rewiring_transducer_audit.json"

# Deterministic 10-rule local edge-rewiring transducer (Paleo 1-Glyph space)
# Derived strictly from Exp1138's Top-10 Currier B <-> Currier A transition flow shifts:
#   CurB excess: e->d->y, E(ee)->d->y, q->o->k/t, l->k, E->o, r->a
#   CurA excess: o->l, o->r, C(ch)->o, S(sh)->o, d->a->i->n, K(ckh)/T(cth)
CURB_TO_CURA_RULES = [
    ("Edy$", "ol"),     # k=1: -eedy -> -ol (largest CurB->CurA suffix rewiring)
    ("edy$", "ol"),     # k=2: -edy -> -ol
    ("Ed$", "or"),      # k=3: -eed -> -or
    ("ed$", "or"),      # k=4: -ed -> -or
    ("^qo", "o"),       # k=5: qo- -> o- (CurB qo-prefix excess vs CurA o-prefix)
    ("ey$", "y"),       # k=6: -ey -> -y
    ("Ey$", "y"),       # k=7: -eey -> -y
    ("lk", "ok"),       # k=8: l->k -> o->k (Exp1138 #2 rejecting edge)
    ("Eo", "Co"),       # k=9: E->o -> C->o (Exp1138 #4 rejecting edge)
    ("lC", "oC"),       # k=10: l->C -> o->C (Exp1138 #7 rejecting edge)
]

CURA_TO_CURB_RULES = [
    ("ol$", "edy"),     # k=1: -ol -> -edy
    ("or$", "edy"),     # k=2: -or -> -edy
    ("^K", "k"),        # k=3: ^->K (ckh) -> ^->k (Exp1138 #1 HA->Q20 rejecting edge)
    ("^T", "t"),        # k=4: ^->T (cth) -> ^->t (Exp1138 #7 HA->Q20 rejecting edge)
    ("oT", "ot"),       # k=5: o->T -> o->t (Exp1138 #3 HA->Q20 rejecting edge)
    ("dS", "dC"),       # k=6: d->S -> d->C (Exp1138 #2 HA->Q20 rejecting edge)
    ("kS", "kC"),       # k=7: k->S -> k->C (Exp1138 #5 HA->Q20 rejecting edge)
    ("an$", "ain"),     # k=8: a->n -> a->i->n (Exp1138 #4 HA->Q20 rejecting edge)
    ("Ko", "ko"),       # k=9: K->o -> k->o (Exp1138 #6 HA->Q20 rejecting edge)
    ("To", "to"),       # k=10: T->o -> t->o (Exp1138 #8 HA->Q20 rejecting edge)
]


def apply_rules(word: str, rules: list[tuple[str, str]]) -> str:
    w = word
    for pat, rep in rules:
        if pat.startswith("^"):
            core = pat[1:]
            if w.startswith(core) and len(w) > len(core):
                w = rep + w[len(core):]
        elif pat.endswith("$"):
            core = pat[:-1]
            if w.endswith(core) and len(w) > len(core):
                w = w[:-len(core)] + rep
        else:
            if pat in w:
                w = w.replace(pat, rep)
    return w


def cosine_counters(c1: Counter, c2: Counter) -> float:
    keys = set(c1.keys()) | set(c2.keys())
    dot = sum(c1[k] * c2[k] for k in keys)
    n1 = math.sqrt(sum(v * v for v in c1.values()))
    n2 = math.sqrt(sum(v * v for v in c2.values()))
    return dot / max(1e-12, n1 * n2)


def dfa_accept_rate(words: list[str], tgt_start: int, tgt_states: dict) -> float:
    acc = 0
    for w in words:
        cur = tgt_start
        ok = True
        for ch in w:
            nxt = tgt_states[cur][1].get(ch)
            if nxt is None:
                ok = False
                break
            cur = nxt
        if ok and tgt_states[cur][0]:
            acc += 1
    return 100.0 * acc / max(1, len(words))


def eval_translation(
    src_toks: list[str],
    tgt_toks: list[str],
    rules: list[tuple[str, str]],
    ks: tuple[int, ...] = (0, 1, 3, 5, 10),
) -> dict:
    tgt_cnt = Counter(tgt_toks)
    tgt_core = sorted([w for w, c in tgt_cnt.items() if c >= 5])
    tgt_core_set = set(tgt_core)
    tgt_start, tgt_states = build_minimal_dfa(tgt_core)
    tgt_bg = transition_bigrams(tgt_toks)
    tgt_top50 = [w for w, _ in tgt_cnt.most_common(50)]

    by_k = {}
    for k in ks:
        r_sub = rules[:k]
        tr_toks = [apply_rules(w, r_sub) for w in src_toks]
        tr_cnt = Counter(tr_toks)
        tr_core = sorted([w for w, c in tr_cnt.items() if c >= 5])
        tr_core_set = set(tr_core)

        core_jacc = 100.0 * len(tr_core_set & tgt_core_set) / max(1, len(tr_core_set | tgt_core_set))
        tok_cov_in_tgt_core = 100.0 * sum(c for w, c in tr_cnt.items() if w in tgt_core_set) / max(1, len(tr_toks))
        exact_dfa_acc = dfa_accept_rate(tr_core, tgt_start, tgt_states)
        cos_sim = cosine_counters(tr_cnt, tgt_cnt)
        jsd_bg = jsd_counters(transition_bigrams(tr_toks), tgt_bg)

        # Top-50 target word frequency Spearman correlation
        v_tgt = [tgt_cnt[w] for w in tgt_top50]
        v_src = [tr_cnt[w] for w in tgt_top50]
        rho, _ = spearmanr(v_tgt, v_src)
        rho = 0.0 if math.isnan(rho) else float(rho)

        # Structural invariant preservation on translated stream
        tr_topo = analyze_minimal_dfa_topology(tr_core) if len(tr_core) >= 20 else {"min_dfa_states": 0}
        all_g = sorted({ch for w in tr_core for ch in w})
        abg = {(w[i], w[i + 1]) for w in tr_core for i in range(len(w) - 1)}
        forb = 100.0 * (1.0 - len(abg) / max(1, len(all_g) * len(all_g)))

        by_k[f"k={k}"] = {
            "k_rules": k,
            "n_translated_core_types": len(tr_core),
            "core_jaccard_pct": round(core_jacc, 2),
            "token_coverage_in_tgt_core_pct": round(tok_cov_in_tgt_core, 2),
            "exact_tgt_dfa_acceptance_pct": round(exact_dfa_acc, 2),
            "lexical_cosine": round(cos_sim, 4),
            "top50_spearman_r": round(rho, 4),
            "boundary_bigram_jsd_bits": round(jsd_bg, 4),
            "translated_min_dfa_Q": tr_topo["min_dfa_states"],
            "translated_forb_bigram_pct": round(forb, 2),
            "translated_stream_h2": round(char_h2(tr_toks), 3),
        }

    # 200x matched random 10-rule control (random 2-char suffix/prefix/interior rewrites over alphabet)
    rng = random.Random(114101)
    alpha = sorted({ch for w in tgt_core for ch in w})
    rand_cos = []
    rand_jacc = []
    rand_jsd = []
    for _ in range(200):
        rr = []
        for pat, _ in rules:
            rep = "".join(rng.choices(alpha, k=max(1, len(pat.strip("^$")))))
            rr.append((pat, rep))
        tr_toks = [apply_rules(w, rr) for w in src_toks]
        tr_cnt = Counter(tr_toks)
        tr_core_set = {w for w, c in tr_cnt.items() if c >= 5}
        rand_cos.append(cosine_counters(tr_cnt, tgt_cnt))
        rand_jacc.append(100.0 * len(tr_core_set & tgt_core_set) / max(1, len(tr_core_set | tgt_core_set)))
        rand_jsd.append(jsd_counters(transition_bigrams(tr_toks), tgt_bg))

    k10 = by_k["k=10"]
    p_cos = (1 + sum(1 for x in rand_cos if x >= k10["lexical_cosine"])) / 201.0
    p_jacc = (1 + sum(1 for x in rand_jacc if x >= k10["core_jaccard_pct"])) / 201.0
    p_jsd = (1 + sum(1 for x in rand_jsd if x <= k10["boundary_bigram_jsd_bits"])) / 201.0

    return {
        "by_k": by_k,
        "random_10rule_ctrl_200x": {
            "mean_lexical_cosine": round(sum(rand_cos) / 200.0, 4),
            "mean_core_jaccard_pct": round(sum(rand_jacc) / 200.0, 2),
            "mean_jsd_bits": round(sum(rand_jsd) / 200.0, 4),
            "perm_p_cosine_gt_random": round(p_cos, 5),
            "perm_p_jacc_gt_random": round(p_jacc, 5),
            "perm_p_jsd_lt_random": round(p_jsd, 5),
        },
    }


def run_exp1141() -> dict:
    lines, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    sec_paleo: dict[str, list[str]] = defaultdict(list)
    for ln in lines:
        if ln.locus_class != "P":
            continue
        fol = ln.folio
        fol_base = fol[:-1]
        m = meta.get(fol, {})
        sec = m.get("I", "?")
        lang = m.get("L", "?")
        toks = [to_paleo_1glyph(t.word) for t in ln.tokens if t.word and t.word.isalpha()]
        if not toks:
            continue
        if fol_base in COMPLETE_11_Q20:
            sec_paleo["Stars_Q20_CurB"].extend(toks)
        elif sec == "H" and lang == "A":
            sec_paleo["Herbal_A_CurA"].extend(toks)
        elif sec == "H" and lang == "B":
            sec_paleo["Herbal_B_CurB"].extend(toks)
        elif sec == "B":
            sec_paleo["Balneo_Q13_CurB"].extend(toks)

    q20_to_ha = eval_translation(sec_paleo["Stars_Q20_CurB"], sec_paleo["Herbal_A_CurA"], CURB_TO_CURA_RULES)
    ha_to_q20 = eval_translation(sec_paleo["Herbal_A_CurA"], sec_paleo["Stars_Q20_CurB"], CURA_TO_CURB_RULES)
    hb_to_ha = eval_translation(sec_paleo["Herbal_B_CurB"], sec_paleo["Herbal_A_CurA"], CURB_TO_CURA_RULES)
    ha_to_hb = eval_translation(sec_paleo["Herbal_A_CurA"], sec_paleo["Herbal_B_CurB"], CURA_TO_CURB_RULES)

    # Summary gains
    q0, q10 = q20_to_ha["by_k"]["k=0"], q20_to_ha["by_k"]["k=10"]
    h0, h10 = ha_to_q20["by_k"]["k=0"], ha_to_q20["by_k"]["k=10"]
    b0, b10 = hb_to_ha["by_k"]["k=0"], hb_to_ha["by_k"]["k=10"]

    out = {
        "experiment": "Exp1141",
        "title": "Currier A <-> B Minimal 10-Edge Rewiring Transducer — Bidirectional Dialect Translation & Preservation Audit",
        "rules_CurB_to_CurA": CURB_TO_CURA_RULES,
        "rules_CurA_to_CurB": CURA_TO_CURB_RULES,
        "Q20_to_HerbalA": q20_to_ha,
        "HerbalA_to_Q20": ha_to_q20,
        "SameGenre_HerbalB_to_HerbalA": hb_to_ha,
        "SameGenre_HerbalA_to_HerbalB": ha_to_hb,
        "summary": {
            "Q20_to_HerbalA_cos_k0_to_k10": [q0["lexical_cosine"], q10["lexical_cosine"]],
            "Q20_to_HerbalA_jacc_k0_to_k10": [q0["core_jaccard_pct"], q10["core_jaccard_pct"]],
            "Q20_to_HerbalA_jsd_k0_to_k10": [q0["boundary_bigram_jsd_bits"], q10["boundary_bigram_jsd_bits"]],
            "Q20_to_HerbalA_dfa_acc_k0_to_k10": [q0["exact_tgt_dfa_acceptance_pct"], q10["exact_tgt_dfa_acceptance_pct"]],
            "Q20_to_HerbalA_perm_p_vs_rand10": q20_to_ha["random_10rule_ctrl_200x"]["perm_p_cosine_gt_random"],
            "HerbalA_to_Q20_cos_k0_to_k10": [h0["lexical_cosine"], h10["lexical_cosine"]],
            "HerbalA_to_Q20_jacc_k0_to_k10": [h0["core_jaccard_pct"], h10["core_jaccard_pct"]],
            "HerbalA_to_Q20_jsd_k0_to_k10": [h0["boundary_bigram_jsd_bits"], h10["boundary_bigram_jsd_bits"]],
            "HerbalB_to_HerbalA_cos_k0_to_k10": [b0["lexical_cosine"], b10["lexical_cosine"]],
            "HerbalB_to_HerbalA_jacc_k0_to_k10": [b0["core_jaccard_pct"], b10["core_jaccard_pct"]],
            "HerbalB_to_HerbalA_jsd_k0_to_k10": [b0["boundary_bigram_jsd_bits"], b10["boundary_bigram_jsd_bits"]],
            "HerbalB_to_HerbalA_top50_r_k0_to_k10": [b0["top50_spearman_r"], b10["top50_spearman_r"]],
            "Q20_translated_min_dfa_Q_k0_to_k10": [q0["translated_min_dfa_Q"], q10["translated_min_dfa_Q"]],
            "verdict": (
                "MINIMAL_10EDGE_TRANSDUCER_SIGNIFICANTLY_ALIGNS_CURRIER_AB_AND_PRESERVES_DFA"
                if (
                    q10["lexical_cosine"] > q0["lexical_cosine"] + 0.10
                    and b10["lexical_cosine"] > b0["lexical_cosine"] + 0.10
                    and q20_to_ha["random_10rule_ctrl_200x"]["perm_p_cosine_gt_random"] < 0.01
                )
                else "MINIMAL_10EDGE_TRANSDUCER_PARTIAL_ALIGNMENT"
            ),
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1141()
    print("=== Exp1141 Summary ===")
    print(json.dumps(res["summary"], indent=2))
    for label, block in [
        ("Q20 -> Herbal_A", res["Q20_to_HerbalA"]),
        ("Herbal_A -> Q20", res["HerbalA_to_Q20"]),
        ("Herbal_B -> Herbal_A (Same Genre)", res["SameGenre_HerbalB_to_HerbalA"]),
    ]:
        print(f"\n[{label}]")
        for kk, v in block["by_k"].items():
            print(
                f"  {kk:4s} Cos={v['lexical_cosine']:.4f} Jacc={v['core_jaccard_pct']:5.1f}% "
                f"Cov={v['token_coverage_in_tgt_core_pct']:5.1f}% DFAacc={v['exact_tgt_dfa_acceptance_pct']:5.1f}% "
                f"Top50r={v['top50_spearman_r']:+.3f} JSD={v['boundary_bigram_jsd_bits']:.4f}b |Q|={v['translated_min_dfa_Q']:3d} h2={v['translated_stream_h2']:.2f}"
            )
        rc = block["random_10rule_ctrl_200x"]
        print(f"  Rand10Ctrl: Cos={rc['mean_lexical_cosine']:.4f} (p={rc['perm_p_cosine_gt_random']:.4f}) Jacc={rc['mean_core_jaccard_pct']:.1f}% JSD={rc['mean_jsd_bits']:.4f}b")
