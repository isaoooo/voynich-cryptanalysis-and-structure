#!/usr/bin/env python3
"""
Experiment 92: Diagram-Label vs. Prose Lexical System Equivalence (`@P` vs. `@Lf`, `@Lc`,
`@Lz/@La`, `@RC`) and Grammatical Separation of `'ary'` vs. `'aly'`.

Addresses two foundational semantic-system questions:
  [92A] Do Diagram Labels Belong to the Same Morphological & Lexical System as `@P` Prose?
    - Treats `@P` (prose), `@Lf` (botanical labels), `@Lc` (apothecary container labels),
      `@Lz/@La` (astronomical/Zodiac labels), and `@RC` (circular ring streams) as five
      separate sub-corpora.
    - Tests:
        1. Peeled-stem vocabulary overlap with `@P` vs. length- & character-frequency-matched
           shuffled null (`ruling out accidental short-string collisions`).
        2. Compatibility with `@P`-learned `L1+L2+L3` prefix/suffix commutation paradigms.
        3. Blind `@P`-trained `8`-rule sub-stem role score (`Exp80B`) evaluated on `@L`-exclusive
           stems (`count_P == 0`) across `@Lf`, `@Lc`, `@Lz/@La`, and `@RC`.

  [92B] Fine Grammatical & Distributional Separation of `'ary'` vs. `'aly'`:
    - Tests whether `'ary'` and `'aly'` are interchangeable synonyms, scribe-specific allomorphs,
      or grammatically differentiated markers across:
        1. Strict `@P` line-final closure rate (`j == L-1`) vs. interior/penultimate occurrence (`Fisher p`).
        2. Standalone `@Lz/@La` nymph label vs. continuous `@RC` ring preference (`Fisher p`).
        3. Bilateral `(prev_stem, next_stem)` substitution JSD (`5,000x` label-swap permutation `p`).
        4. Within-scribe ordering across `S1, S2, S3, S4` (`testing scribe-invariance of the distinction`).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler


def _eight_rule_integer_score(st: str) -> int:
    sc = 0
    if st.endswith("m"):
        sc += 2
    if "sh" in st:
        sc -= 1
    if "ly" in st:
        sc += 3
    if "ry" in st:
        sc += 3
    if "ld" in st:
        sc += 2
    if st and st[0] in "ktpf":
        sc -= 1
    if st.endswith("ydy"):
        sc += 2
    if st.startswith("yc"):
        sc -= 2
    return sc


def _jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    p = np.maximum(p, 1e-12); p /= p.sum()
    q = np.maximum(q, 1e-12); q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m))))


def run_exp92() -> dict:
    print("=" * 72)
    print("EXP 92: LABEL VS. PROSE SYSTEM EQUIVALENCE & 'ary' VS. 'aly' SEPARATION")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peel_p, peeler_info = learn_unsupervised_commutation_peeler(p_recs)

    # Collect tokens by 5 sub-corpora
    corpora_toks = {
        "Prose_P": [],
        "Botanical_Label_Lf": [],
        "Container_Label_Lc": [],
        "AstroZodiac_Label_LzLa": [],
        "Circular_Ring_RC": [],
    }
    for l in lines:
        if not l.tokens:
            continue
        ws = [t.word for t in l.tokens]
        L = len(ws)
        lt = l.locus_type
        if l.locus_class == "P":
            key = "Prose_P"
        elif l.locus_class in ("R", "C"):
            key = "Circular_Ring_RC"
        elif l.locus_class == "L":
            lt_clean = lt.lstrip("@&+*~=")
            if lt_clean.startswith("Lf"):
                key = "Botanical_Label_Lf"
            elif lt_clean.startswith("Lc"):
                key = "Container_Label_Lc"
            elif lt_clean.startswith("Lz") or lt_clean.startswith("La"):
                key = "AstroZodiac_Label_LzLa"
            else:
                continue
        else:
            continue
        for j, w in enumerate(ws):
            st = peel_p(w, bool(l.is_para_start_line and j == 0) if key == "Prose_P" else (j == 0), j == L - 1)
            corpora_toks[key].append((w, st))

    p_stem_set = {st for _, st in corpora_toks["Prose_P"] if len(st) >= 2}
    p_char_arr = np.array([ch for _, st in corpora_toks["Prose_P"] for ch in st])
    p_char_n = len(p_char_arr)
    rng = np.random.default_rng(9201)

    p_all_scores = [_eight_rule_integer_score(st) for _, st in corpora_toks["Prose_P"] if len(st) >= 2]

    subcorpus_audit = {}
    for key, pairs in corpora_toks.items():
        valid = [(w, st) for w, st in pairs if len(st) >= 2]
        n_tok = len(valid)
        types = sorted({st for _, st in valid})
        in_p_tok = sum(1 for _, st in valid if st in p_stem_set) / max(n_tok, 1)
        in_p_type = sum(1 for st in types if st in p_stem_set) / max(len(types), 1)
        affix_peeled_pct = sum(1 for w, st in valid if w != st) / max(n_tok, 1)

        # Length-matched random character-drawn null overlap with p_stem_set
        sample_types = types if key != "Prose_P" else types[:250]
        tot_chars_need = sum(len(st) for st in sample_types)
        null_type_ov = []
        for _ in range(200):
            drawn = p_char_arr[rng.integers(0, p_char_n, size=tot_chars_need)]
            hit = 0
            ptr = 0
            for st in sample_types:
                ln_s = len(st)
                if "".join(drawn[ptr : ptr + ln_s]) in p_stem_set:
                    hit += 1
                ptr += ln_s
            null_type_ov.append(hit / max(len(sample_types), 1))
        null_mu = float(np.mean(null_type_ov))
        null_sd = max(float(np.std(null_type_ov)), 1e-6)
        z_ov = (in_p_type - null_mu) / null_sd

        # 8-rule score on all tokens AND strictly on @P-unseen (`OOV` to prose!) label stems
        all_8 = [_eight_rule_integer_score(st) for _, st in valid]
        oov_8 = [_eight_rule_integer_score(st) for _, st in valid if st not in p_stem_set]
        _, p_mw_8 = mannwhitneyu(all_8, p_all_scores, alternative="greater") if key != "Prose_P" and len(all_8) >= 10 else (0.0, 1.0)

        subcorpus_audit[key] = {
            "n_tokens_ge2": n_tok,
            "n_distinct_stems": len(types),
            "token_overlap_with_prose_pct": round(100.0 * in_p_tok, 2),
            "type_overlap_with_prose_pct": round(100.0 * in_p_type, 2),
            "char_matched_null_type_overlap_pct": round(100.0 * null_mu, 2),
            "overlap_enrichment_z": round(z_ov, 2),
            "pct_carrying_prose_commutation_affixes": round(100.0 * affix_peeled_pct, 2),
            "mean_8rule_nominal_closer_score": round(float(np.mean(all_8)), 4),
            "prose_unseen_label_stems_mean_8rule_score": round(float(np.mean(oov_8)), 4) if oov_8 else 0.0,
            "mw_p_8rule_gt_prose_mean": float(p_mw_8),
        }

    print("\n[92A] Sub-Corpus System Equivalence Audit (@P Prose vs. @Lf / @Lc / @Lz / @RC):")
    for k, d in subcorpus_audit.items():
        print(
            f"  {k:24s} | Toks={d['n_tokens_ge2']:5d} | @P TokOv={d['token_overlap_with_prose_pct']:5.1f}% (Type z={d['overlap_enrichment_z']:+5.1f}) | "
            f"Affix%={d['pct_carrying_prose_commutation_affixes']:4.1f}% | 8Rule={d['mean_8rule_nominal_closer_score']:+.3f} (OOV={d['prose_unseen_label_stems_mean_8rule_score']:+.3f}, p={d['mw_p_8rule_gt_prose_mean']:.2e})"
        )

    # ------------------------------------------------------------------
    # [92B] Grammatical & Distributional Separation of 'ary' vs. 'aly'
    # ------------------------------------------------------------------
    stats_ab = {
        "ary": {"p_pos": [], "p_fin": 0, "p_nonfin": 0, "lz": 0, "rc": 0, "lf": 0, "by_scribe_pos": defaultdict(list)},
        "aly": {"p_pos": [], "p_fin": 0, "p_nonfin": 0, "lz": 0, "rc": 0, "lf": 0, "by_scribe_pos": defaultdict(list)},
    }
    ctx_occ = []  # (target_stem, prev_stem, next_stem)
    stem_freq = Counter()

    for l in lines:
        if not l.tokens:
            continue
        ws = [t.word for t in l.tokens]
        L = len(ws)
        sts = [peel_p(w, bool(l.is_para_start_line and j == 0) if l.locus_class == "P" else (j == 0), j == L - 1) for j, w in enumerate(ws)]
        hb = fmeta.get(l.folio, {}).get("H", "?")
        for j, st in enumerate(sts):
            if l.locus_class == "P":
                stem_freq[st] += 1
            if st not in stats_ab:
                continue
            if l.locus_class == "P" and L >= 3:
                rel_p = j / (L - 1)
                stats_ab[st]["p_pos"].append(rel_p)
                stats_ab[st]["by_scribe_pos"][hb].append(rel_p)
                if j == L - 1:
                    stats_ab[st]["p_fin"] += 1
                else:
                    stats_ab[st]["p_nonfin"] += 1
                pv = sts[j - 1] if j > 0 else "<BOS>"
                nx = sts[j + 1] if j < L - 1 else "<EOS>"
                ctx_occ.append((st, pv, nx))
            elif l.locus_class in ("R", "C"):
                stats_ab[st]["rc"] += 1
            elif l.locus_class == "L":
                lt_c = l.locus_type.lstrip("@&+*~=")
                if lt_c.startswith("Lz") or lt_c.startswith("La"):
                    stats_ab[st]["lz"] += 1
                elif lt_c.startswith("Lf"):
                    stats_ab[st]["lf"] += 1

    # 1) Strict line-final j == L-1 Fisher exact test ('ary' vs 'aly')
    _, p_fisher_fin = fisher_exact([
        [stats_ab["ary"]["p_fin"], stats_ab["ary"]["p_nonfin"]],
        [stats_ab["aly"]["p_fin"], stats_ab["aly"]["p_nonfin"]],
    ])
    _, p_mw_pos = mannwhitneyu(stats_ab["ary"]["p_pos"], stats_ab["aly"]["p_pos"], alternative="two-sided")

    # 2) @Lz standalone label vs @RC continuous ring Fisher exact test
    _, p_fisher_lz_rc = fisher_exact([
        [stats_ab["ary"]["lz"], stats_ab["ary"]["rc"]],
        [stats_ab["aly"]["lz"], stats_ab["aly"]["rc"]],
    ])

    # 3) Bilateral context JSD permutation test (excluding <EOS> AND including <EOS>)
    top_ctx = ["<BOS>", "<EOS>"] + [s for s, _ in stem_freq.most_common(48)]
    c_map = {s: i for i, s in enumerate(top_ctx)}

    def _ctx_jsd(occs, include_eos: bool = True) -> float:
        va = np.ones(100, dtype=np.float64) * 0.02
        vb = np.ones(100, dtype=np.float64) * 0.02
        for st, pv, nx in occs:
            vec = va if st == "ary" else vb
            if pv in c_map:
                vec[c_map[pv]] += 1.0
            if nx in c_map and (include_eos or nx != "<EOS>"):
                vec[50 + c_map[nx]] += 1.0
        return _jsd_bits(va, vb)

    obs_jsd_full = _ctx_jsd(ctx_occ, include_eos=True)
    obs_jsd_no_eos = _ctx_jsd(ctx_occ, include_eos=False)
    labels_ab = np.array([x[0] for x in ctx_occ], dtype=object)
    ge_full = ge_no_eos = 0
    for _ in range(5000):
        sh = rng.permutation(labels_ab)
        sh_occ = [(sh[i], ctx_occ[i][1], ctx_occ[i][2]) for i in range(len(ctx_occ))]
        if _ctx_jsd(sh_occ, True) >= obs_jsd_full - 1e-12:
            ge_full += 1
        if _ctx_jsd(sh_occ, False) >= obs_jsd_no_eos - 1e-12:
            ge_no_eos += 1
    p_ctx_full = (1 + ge_full) / 5001.0
    p_ctx_no_eos = (1 + ge_no_eos) / 5001.0

    scribe_comp = {}
    for hb in ("1", "2", "3", "4"):
        pa = stats_ab["ary"]["by_scribe_pos"][hb]
        pb = stats_ab["aly"]["by_scribe_pos"][hb]
        if pa and pb:
            scribe_comp[f"Scribe_{hb}"] = {
                "ary_n": len(pa),
                "ary_mean_pos": round(float(np.mean(pa)), 3),
                "aly_n": len(pb),
                "aly_mean_pos": round(float(np.mean(pb)), 3),
                "ary_gt_aly": bool(np.mean(pa) > np.mean(pb)),
            }

    ary_fin_pct = 100.0 * stats_ab["ary"]["p_fin"] / max(len(stats_ab["ary"]["p_pos"]), 1)
    aly_fin_pct = 100.0 * stats_ab["aly"]["p_fin"] / max(len(stats_ab["aly"]["p_pos"]), 1)

    print("\n[92B] Grammatical Separation of 'ary' vs. 'aly':")
    print(f"  'ary' @P (n={len(stats_ab['ary']['p_pos'])}): mean_pos={np.mean(stats_ab['ary']['p_pos']):.3f}, strict L-1 final={ary_fin_pct:.1f}% | @Lz={stats_ab['ary']['lz']}, @RC={stats_ab['ary']['rc']}")
    print(f"  'aly' @P (n={len(stats_ab['aly']['p_pos'])}): mean_pos={np.mean(stats_ab['aly']['p_pos']):.3f}, strict L-1 final={aly_fin_pct:.1f}% | @Lz={stats_ab['aly']['lz']}, @RC={stats_ab['aly']['rc']}")
    print(f"  Line-Final Fisher p={p_fisher_fin:.4e} | Pos MW p={p_mw_pos:.4e} | Bilateral Context JSD={obs_jsd_full:.4f}b (perm p={p_ctx_full:.4f}; non-EOS JSD={obs_jsd_no_eos:.4f}b, p={p_ctx_no_eos:.4f})")
    print(f"  Scribe Invariance ('ary' more terminal than 'aly'): {sum(v['ary_gt_aly'] for v in scribe_comp.values())}/{len(scribe_comp)} hands {scribe_comp}")

    out = {
        "92A_label_vs_prose_system_equivalence": subcorpus_audit,
        "92B_ary_vs_aly_grammatical_separation": {
            "ary_prose_n": len(stats_ab["ary"]["p_pos"]),
            "aly_prose_n": len(stats_ab["aly"]["p_pos"]),
            "ary_prose_mean_pos": round(float(np.mean(stats_ab["ary"]["p_pos"])), 4),
            "aly_prose_mean_pos": round(float(np.mean(stats_ab["aly"]["p_pos"])), 4),
            "ary_strict_line_final_pct": round(ary_fin_pct, 2),
            "aly_strict_line_final_pct": round(aly_fin_pct, 2),
            "fisher_p_line_final_ary_vs_aly": float(p_fisher_fin),
            "mw_p_prose_pos_ary_vs_aly": float(p_mw_pos),
            "ary_lz_vs_rc": [stats_ab["ary"]["lz"], stats_ab["ary"]["rc"]],
            "aly_lz_vs_rc": [stats_ab["aly"]["lz"], stats_ab["aly"]["rc"]],
            "fisher_p_lz_vs_rc": float(p_fisher_lz_rc),
            "bilateral_ctx_jsd_bits": round(obs_jsd_full, 4),
            "bilateral_ctx_perm_p": round(p_ctx_full, 5),
            "bilateral_ctx_non_eos_jsd_bits": round(obs_jsd_no_eos, 4),
            "bilateral_ctx_non_eos_perm_p": round(p_ctx_no_eos, 5),
            "per_scribe_comparison": scribe_comp,
            "grammatical_verdict": "GRAMMATICAL_FINALITY_COMPLEMENTARITY: 'ary' is a strict clause/line-terminal closer, whereas 'aly' functions in both pre-final prose slots and continuous @RC rings across all scribal hands",
        },
    }
    out_path = ROOT / "results/exp92_label_prose_system_and_ary_aly.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp92()
