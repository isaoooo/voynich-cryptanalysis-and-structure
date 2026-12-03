#!/usr/bin/env python3
"""
Exp280 (Pillar B + 280-Experiment Milestone): The Fundamental 3-Way Plaintext Existence Verdict —
Natural Language Cipher vs. A Priori Taxonomic/Philosophical Code (Wilkins/Llull) vs.
Non-Plaintext Structured Generator!

Directly tests the deepest question raised by Exp1–Exp279: does MS 408 encode a natural-language
plaintext at all, OR an a priori taxonomic classification language (Prefix=Category + Root=Item +
Suffix=Property/Slot), OR a non-plaintext structured generator (self-citation / Markov-2)?

Builds 3 calibrated synthetic systems matched to MS 408's exact 224-folio / 3,993-line geometry:
  - Class I (Natural Language Nomenclator Cipher): Real Medieval Latin (Celsus + Macer) encoded
    with opaque Stage-2 roots (preserving real prose syntax & document topics).
  - Class II (A Priori Taxonomic / Philosophical Code, Wilkins/Llull style): Each folio belongs to
    a latent physical section + topic vector; each line draws unordered folio-topic roots wrapped
    in positional/section-dependent margin anchors & functional prefixes/suffixes (meaningful
    categorical content, NO continuous prose syntax!).
  - Class III (Non-Plaintext Structured Generator): Line-bounded Markov-2 / self-citation word
    generator (zero underlying folio-level semantic topics, pure local transition/reuse).

Evaluates all 3 classes + Real MS 408 Stage-2 Roots on 5 orthogonal discriminative invariants:
  1. within_line_context_eff_rank (MS 408 = 3.01),
  2. within_line_nn_context_cosine (MS 408 = 0.833),
  3. folio_level_topic_eff_rank (MS 408 = 38.16),
  4. folio_80x80_odd_even_doc_corr_r (MS 408 = +0.7951),
  5. k4_hmm_positional_slot_r2 (MS 408 = 0.0233).
Ranks the 3 fundamental origin classes by standardized 5D distance to MS 408!
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp259_nn_cosine_symmetry_language_vs_lookup_table import _symmetry_metrics
from exp261_3to4_slot_record_grammar_and_line_decoder import _run_corpus_hmm
from exp263_folio_level_topic_cooccurrence_vs_macer import _doc_cooc_metrics

OUT_JSON = ROOT / "results" / "exp280_plaintext_existence_3way_verdict.json"


def _fnum(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _folio_odd_even_doc_corr_r(folio_docs_odd: list[list[str]], folio_docs_even: list[list[str]], vocab80: list[str]) -> float:
    def _cmat(docs):
        K = len(vocab80)
        v2i = {w: i for i, w in enumerate(vocab80)}
        D = len(docs)
        tf = np.zeros((D, K), dtype=float)
        df = np.zeros(K, dtype=float)
        for di, d in enumerate(docs):
            c = Counter(w for w in d if w in v2i)
            tot = max(len(d), 1)
            for w, cnt in c.items():
                wi = v2i[w]
                tf[di, wi] = math.log1p(cnt) / math.log1p(tot)
                df[wi] += 1.0
        idf = np.log((D + 1.0) / (df + 1.0)) + 1.0
        X = tf * idf[None, :]
        Xc = X - X.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(Xc, axis=0, keepdims=True)
        norms[norms == 0] = 1.0
        Xn = Xc / norms
        return Xn.T @ Xn

    co = _cmat(folio_docs_odd)
    ce = _cmat(folio_docs_even)
    iu = np.triu_indices(len(vocab80), k=1)
    r, _ = spearmanr(co[iu], ce[iu])
    return 0.0 if math.isnan(r) else float(r)


def _eval_5d_profile(folio_lines: list[list[list[str]]], label: str) -> dict:
    """folio_lines: list of folios, each folio is a list of lines (each line is list of tokens)."""
    odd_lines = [ln for fi, fl in enumerate(folio_lines) if fi % 2 == 1 for ln in fl if len(ln) >= 2]
    even_lines = [ln for fi, fl in enumerate(folio_lines) if fi % 2 == 0 for ln in fl if len(ln) >= 2]
    all_lines = odd_lines + even_lines

    sym = _symmetry_metrics(all_lines, label, top_k=80)
    hmm, _ = _run_corpus_hmm(odd_lines, even_lines, label, top_v=120)

    docs_all = [[w for ln in fl for w in ln] for fl in folio_lines if sum(len(ln) for ln in fl) >= 15]
    docs_odd = [d for i, d in enumerate(docs_all) if i % 2 == 1]
    docs_even = [d for i, d in enumerate(docs_all) if i % 2 == 0]
    dm, _, vocab80 = _doc_cooc_metrics(docs_all, label, top_k=80)
    oe_r = _folio_odd_even_doc_corr_r(docs_odd, docs_even, vocab80)

    return {
        "label": label,
        "within_line_eff_rank": sym["context_eff_rank"],
        "within_line_nn_cos": sym["mean_top80_nn_cosine"],
        "folio_topic_eff_rank": dm["doc_topic_eff_rank"],
        "folio_odd_even_doc_corr_r": round(oe_r, 4),
        "hmm_pos_slot_r2": hmm["blind_positional_slot_r2"],
    }


def _gen_class1_natural_latin_cipher(folio_shapes: list[list[int]], celsus: list[str]) -> list[list[list[str]]]:
    """Class I: Real Medieval Latin prose mapped 1:1 to opaque root IDs (preserving prose order & topics)."""
    vocab = sorted(set(celsus[:45000]))
    rng = random.Random(101)
    ids = [f"L{i:04d}" for i in range(len(vocab))]
    rng.shuffle(ids)
    wmap = dict(zip(vocab, ids))
    out = []
    idx = 0
    n = len(celsus)
    for flens in folio_shapes:
        fl = []
        for L in flens:
            if idx + L > n:
                idx = 0
            fl.append([wmap.get(w, w) for w in celsus[idx:idx + L]])
            idx += L
        out.append(fl)
    return out


def _gen_class2_apriori_taxonomic_code(folio_shapes: list[list[int]], seed: int = 202) -> list[list[list[str]]]:
    """Class II (Wilkins/Llull A Priori Taxonomic Code):
    4 major sections + 12 latent sub-topics; unordered folio-topic root bag inside each line
    with dedicated line-start and line-end frame anchors (categorical content, NO continuous prose syntax)."""
    rng = random.Random(seed)
    V = 300
    ranks = np.arange(1, V + 1, dtype=float)
    base_w = 1.0 / (ranks ** 1.15)
    base_w /= base_w.sum()
    vocab = [f"T{i:03d}" for i in range(V)]
    start_anchors = vocab[15:30]
    end_anchors = vocab[30:45]

    # 4 sections x 4 sub-topics = 16 taxonomic profiles
    sec_boosts = [set(rng.sample(range(V), 45)) for _ in range(4)]
    sub_boosts = [set(rng.sample(range(V), 20)) for _ in range(16)]

    out = []
    for fi, flens in enumerate(folio_shapes):
        sec = (fi * 4) // max(len(folio_shapes), 1)
        sub = (fi % 4) + sec * 4
        fw = [
            base_w[i] * (4.0 if i in sec_boosts[sec] else 1.0) * (3.0 if i in sub_boosts[sub] else 1.0)
            for i in range(V)
        ]
        fl = []
        for L in flens:
            if L < 2:
                fl.append(rng.choices(vocab, weights=fw, k=L))
            else:
                # 35% margin-anchored start & end, flat unordered folio-topic interior
                w0 = rng.choice(start_anchors) if rng.random() < 0.35 else rng.choices(vocab, weights=fw, k=1)[0]
                wend = rng.choice(end_anchors) if rng.random() < 0.35 else rng.choices(vocab, weights=fw, k=1)[0]
                mid = rng.choices(vocab, weights=fw, k=max(0, L - 2))
                fl.append([w0] + mid + [wend])
        out.append(fl)
    return out


def _gen_class3_nonplaintext_selfcitation(folio_shapes: list[list[int]], ms_folio_lines: list[list[list[str]]], seed: int = 303) -> list[list[list[str]]]:
    """Class III (Non-Plaintext Structured Generator):
    Line-bounded Markov-1 + local self-citation cache (mimics local MS 408 word statistics & margin bias
    WITHOUT any underlying cross-folio semantic topics!)."""
    rng = random.Random(seed)
    all_lines = [ln for fl in ms_folio_lines for ln in fl if len(ln) >= 2]
    starts = [ln[0] for ln in all_lines]
    trans = defaultdict(list)
    for ln in all_lines:
        for i in range(len(ln) - 1):
            trans[ln[i]].append(ln[i + 1])

    out = []
    for flens in folio_shapes:
        fl = []
        cache = []
        for L in flens:
            ln = [rng.choice(starts)]
            for _ in range(L - 1):
                if cache and rng.random() < 0.25:
                    nxt = rng.choice(cache[-25:])
                else:
                    cands = trans.get(ln[-1])
                    nxt = rng.choice(cands) if cands else rng.choice(starts)
                ln.append(nxt)
            cache.extend(ln)
            fl.append(ln)
        out.append(fl)
    return out


def run_exp280() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    by_folio = defaultdict(list)
    for ln in lines_obj:
        roots = [_stage2_root(t.word, sub_map) for t in ln.tokens]
        if roots:
            by_folio[ln.folio].append(roots)

    folios = sorted([f for f, fl in by_folio.items() if sum(len(ln) for ln in fl) >= 15], key=lambda x: (_fnum(x), x))
    ms_folio_lines = [by_folio[f] for f in folios]
    folio_shapes = [[len(ln) for ln in fl] for fl in ms_folio_lines]

    celsus = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]

    ms_prof = _eval_5d_profile(ms_folio_lines, "MS408_Real_Stage2")
    c1 = _eval_5d_profile(_gen_class1_natural_latin_cipher(folio_shapes, celsus), "Class1_NaturalLang_Nomenclator")
    c2 = _eval_5d_profile(_gen_class2_apriori_taxonomic_code(folio_shapes, seed=202), "Class2_APriori_Taxonomic_Code")
    c3 = _eval_5d_profile(_gen_class3_nonplaintext_selfcitation(folio_shapes, ms_folio_lines, seed=303), "Class3_NonPlaintext_SelfCitation")

    classes = [c1, c2, c3]
    keys = ["within_line_eff_rank", "within_line_nn_cos", "folio_topic_eff_rank", "folio_odd_even_doc_corr_r", "hmm_pos_slot_r2"]
    mat = np.array([[c[k] for k in keys] for c in classes], dtype=float)
    ms_v = np.array([ms_prof[k] for k in keys], dtype=float)
    sd = np.std(mat, axis=0)
    sd[sd < 1e-6] = 1.0
    for i, c in enumerate(classes):
        c["std_5d_dist_to_ms408"] = round(float(np.linalg.norm((mat[i] - ms_v) / sd)), 3)
    ranked = sorted(classes, key=lambda x: x["std_5d_dist_to_ms408"])

    ratio_2_vs_1 = round(ranked[1]["std_5d_dist_to_ms408"] / max(ranked[0]["std_5d_dist_to_ms408"], 1e-6), 2)

    out = {
        "experiment": "Exp280",
        "title": "280-Experiment Milestone: 3-Way Plaintext Existence Verdict (Natural Language vs. A Priori Taxonomic Code vs. Non-Plaintext Generator)",
        "verdict": f"CLOSEST_ORIGIN_CLASS_{ranked[0]['label'].upper()}",
        "headline_metrics": {
            "winner_class": ranked[0]["label"],
            "winner_5d_dist": ranked[0]["std_5d_dist_to_ms408"],
            "runner_up_class": ranked[1]["label"],
            "runner_up_5d_dist": ranked[1]["std_5d_dist_to_ms408"],
            "third_class": ranked[2]["label"],
            "third_5d_dist": ranked[2]["std_5d_dist_to_ms408"],
            "winner_advantage_ratio": ratio_2_vs_1,
            "ms408_folio_odd_even_doc_corr_r": ms_prof["folio_odd_even_doc_corr_r"],
            "class3_nonplaintext_odd_even_doc_corr_r": c3["folio_odd_even_doc_corr_r"],
        },
        "ms408_5d_profile": ms_prof,
        "origin_classes_ranked": ranked,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("MS408:", ms_prof)
    for c in ranked:
        print(f"  {c['label']}: d5D={c['std_5d_dist_to_ms408']} | line_rank={c['within_line_eff_rank']}, nn={c['within_line_nn_cos']}, fol_rank={c['folio_topic_eff_rank']}, fol_r={c['folio_odd_even_doc_corr_r']}, posR2={c['hmm_pos_slot_r2']}")
    return out


if __name__ == "__main__":
    run_exp280()
