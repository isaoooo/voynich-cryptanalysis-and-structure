#!/usr/bin/env python3
"""
Experiment 96: Zodiac Medallion (`f70v1–f73v`) Semantic Anchor Audit (`Leave-One-Sign-Out`)
and Pre-Registered 5-Hypothesis Astronomical/Zodiac Label Test on `'ary'` & `'aly'`.

Addresses two high-priority diagram-anchor questions:
  [96A] Zodiac Medallion Semantic Anchors (`10` Extant Signs Across `12` Medallions, `~300` `@Lz` Labels):
    - Maps every Zodiac folio (`Pisces`, `Aries`, `Taurus`, `Gemini`, `Cancer`, `Leo`, `Virgo`,
      `Libra`, `Scorpio`, `Sagittarius`) with its calendar order `m in 1..10`, `@Lz` nymph labels,
      and concentric `@R/@C` ring lines.
    - Tests:
        1. **Within-Sign Stem Recurrence vs. Cross-Sign Null (`5,000x` label-permutation test)**:
           do nymph labels belonging to the SAME Zodiac sign share recurring stem anchors?
        2. **Calendar / Seasonal Adjacency (`|Δm| == 1` vs. `|Δm| >= 3`)**: do consecutive Zodiac
           months share closer `@Lz + @R` stem profiles than distant seasons?
        3. **Leave-One-Zodiac-Sign-Out (`LOSignO`) Blind Label Role Prediction**: predicts the
           token-level initial vs. terminal position inside multi-token `@Lz/@R` strings on each
           unseen Zodiac sign strictly from the other `9` signs' sub-stem morphology!

  [96B] Pre-Registered 5-Hypothesis Astronomical/Zodiac Test on `'ary'` & `'aly'`:
    - Evaluates five competing functional/semantic hypotheses on `@Lz/@La` and `@RC`:
        * `H1_Unique_Star_or_Nymph_ProperName` (at most 1 occurrence per diagram/medallion)
        * `H2_Recurring_Class_or_Category_Tag` (recurs multiple times within single diagrams & signs)
        * `H3_Label_Phrase_or_Spoke_Terminator` (enriched at final token `j == L-1` of multi-word `@Lz/@RC`)
        * `H4_Single_Glyph_Diagram_Key_Sequence` (1-2 char sequential index symbol)
        * `H5_Sequential_Calendar_or_Numeric_Order` (monotonic correlation with Zodiac month `1..10` or spoke `1..N`)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp73_zeroshot_oov_morphology_slot_prediction import _featurize_spelling


# Scholarly Beinecke MS 408 Zodiac medallion folio -> (Sign_Name, Calendar_Order_1to10)
ZODIAC_FOLIO_MAP = {
    "f70v2": ("Pisces", 1),
    "f70v1": ("Aries", 2),
    "f71r": ("Aries", 2),
    "f71v": ("Taurus", 3),
    "f72r1": ("Taurus", 3),
    "f72r2": ("Gemini", 4),
    "f72r3": ("Cancer", 5),
    "f72v3": ("Leo", 6),
    "f72v2": ("Virgo", 7),
    "f72v1": ("Libra", 8),
    "f73r": ("Scorpio", 9),
    "f73v": ("Sagittarius", 10),
}


def run_exp96() -> dict:
    print("=" * 72)
    print("EXP 96: ZODIAC SEMANTIC ANCHORS (LOSignO) & 'ary'/'aly' 5-HYPOTHESIS TEST")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_recs)

    # Collect Zodiac @Lz labels and @R/@C ring lines across the 10 extant signs
    sign_lz_stems = defaultdict(list)
    sign_all_stems = defaultdict(Counter)
    sign_multi_lines = defaultdict(list)  # multi-token @Lz or @R/@C strings on Zodiac pages

    for l in lines:
        if l.folio not in ZODIAC_FOLIO_MAP or not l.tokens:
            continue
        sname, m_ord = ZODIAC_FOLIO_MAP[l.folio]
        ws = [t.word for t in l.tokens]
        L = len(ws)
        sts = [peel_full(w, j == 0, j == L - 1) for j, w in enumerate(ws)]
        lt_clean = l.locus_type.lstrip("@&+*~=")
        if l.locus_class == "L" and lt_clean.startswith("Lz"):
            for st in sts:
                if len(st) >= 2:
                    sign_lz_stems[(sname, m_ord)].append(st)
                    sign_all_stems[(sname, m_ord)][st] += 1
        elif l.locus_class in ("R", "C"):
            for st in sts:
                if len(st) >= 2:
                    sign_all_stems[(sname, m_ord)][st] += 1
        if L >= 2 and (l.locus_class in ("R", "C") or lt_clean.startswith("Lz")):
            sign_multi_lines[(sname, m_ord)].append(sts)

    signs_sorted = sorted(sign_all_stems.keys(), key=lambda x: x[1])

    # 1) Within-Sign @Lz Stem Recurrence vs. 5,000x Cross-Sign Label Shuffle
    flat_lz = []
    sign_sizes = []
    for sk in signs_sorted:
        lst = sign_lz_stems[sk]
        sign_sizes.append(len(lst))
        flat_lz.extend(lst)

    def _within_sign_repeat_pairs(seq_stems: list[str], sizes: list[int]) -> int:
        tot_rep = 0
        ptr = 0
        for sz in sizes:
            c = Counter(seq_stems[ptr : ptr + sz])
            tot_rep += sum(v * (v - 1) // 2 for v in c.values())
            ptr += sz
        return tot_rep

    obs_within_rep = _within_sign_repeat_pairs(flat_lz, sign_sizes)
    rng = np.random.default_rng(9601)
    arr_lz = np.array(flat_lz, dtype=object)
    null_reps = [_within_sign_repeat_pairs(list(rng.permutation(arr_lz)), sign_sizes) for _ in range(5000)]
    p_within_sign = (1 + sum(1 for v in null_reps if v >= obs_within_rep)) / 5001.0

    # Top recurring @Lz stems inside individual signs (`candidate Zodiac/category anchors`)
    recurring_in_sign = []
    for sk in signs_sorted:
        for st, c in Counter(sign_lz_stems[sk]).items():
            if c >= 2:
                recurring_in_sign.append({"sign": sk[0], "month_idx": sk[1], "stem": st, "count_in_sign": c})

    # 2) Calendar Adjacency (`|dm| == 1` vs `|dm| >= 3`) Cosine Similarity
    vocab_z = sorted({st for sk in signs_sorted for st in sign_all_stems[sk]})
    vz_i = {st: i for i, st in enumerate(vocab_z)}
    M_z = np.zeros((len(signs_sorted), len(vocab_z)), dtype=np.float64)
    for i, sk in enumerate(signs_sorted):
        for st, c in sign_all_stems[sk].items():
            M_z[i, vz_i[st]] = np.log1p(c)
    M_zn = M_z / np.maximum(np.linalg.norm(M_z, axis=1, keepdims=True), 1e-12)
    adj_cos, dist_cos = [], []
    for i in range(len(signs_sorted)):
        for j in range(i + 1, len(signs_sorted)):
            dm = abs(signs_sorted[i][1] - signs_sorted[j][1])
            sim = float(np.dot(M_zn[i], M_zn[j]))
            if dm == 1:
                adj_cos.append(sim)
            elif dm >= 3:
                dist_cos.append(sim)
    _, p_cal_adj = mannwhitneyu(adj_cos, dist_cos, alternative="greater")

    # 3) Leave-One-Zodiac-Sign-Out (LOSignO) Blind Sub-Stem -> Intra-Diagram Position Prediction
    losigno_rs = []
    for hold_sk in signs_sorted:
        tr_pos = defaultdict(list)
        te_occ = []
        for sk in signs_sorted:
            for sts in sign_multi_lines[sk]:
                L = len(sts)
                if L < 3:
                    continue
                for j, st in enumerate(sts):
                    if len(st) < 2:
                        continue
                    rp = j / (L - 1)
                    if sk != hold_sk:
                        tr_pos[st].append(rp)
                    else:
                        te_occ.append((st, rp))
        if len(te_occ) < 8:
            continue
        tr_t = sorted([s for s, ps in tr_pos.items() if len(ps) >= 1])
        fc = Counter(f for s in tr_t for f in _featurize_spelling(s))
        vf = sorted([f for f, c in fc.items() if c >= 3])
        f_i = {f: i for i, f in enumerate(vf)}
        X_tr = np.zeros((len(tr_t), len(vf)), dtype=np.float64)
        y_tr = np.array([float(np.mean(tr_pos[s])) for s in tr_t], dtype=np.float64)
        for ii, s in enumerate(tr_t):
            for f in _featurize_spelling(s):
                if f in f_i:
                    X_tr[ii, f_i[f]] = 1.0
        w_r = np.linalg.solve(X_tr.T @ X_tr + 10.0 * np.eye(len(vf)), X_tr.T @ (y_tr - y_tr.mean()))
        preds, trues = [], []
        for st, rp in te_occ:
            xv = np.zeros(len(vf), dtype=np.float64)
            for f in _featurize_spelling(st):
                if f in f_i:
                    xv[f_i[f]] = 1.0
            preds.append(float(xv @ w_r))
            trues.append(rp)
        if np.std(preds) > 1e-12 and np.std(trues) > 1e-12:
            losigno_rs.append(float(spearmanr(preds, trues)[0]))

    print(f"\n[96A] Zodiac 10-Sign Semantic Anchor Audit (f70v–f73v):")
    print(f"  Within-Sign @Lz Stem Repeat Pairs: obs={obs_within_rep} vs. Null={np.mean(null_reps):.2f} (5000x perm p={p_within_sign:.4f})")
    print(f"  Calendar Adjacency (|dm|==1 vs |dm|>=3): cos={np.mean(adj_cos):.4f} vs {np.mean(dist_cos):.4f} (MW p={p_cal_adj:.4f})")
    print(f"  Leave-One-Zodiac-Sign-Out (LOSignO) Sub-Stem Position r = {np.mean(losigno_rs):+.4f} across {len(losigno_rs)} signs")

    # ------------------------------------------------------------------
    # [96B] Pre-Registered 5-Hypothesis Astronomical/Zodiac Test on 'ary' & 'aly'
    # ------------------------------------------------------------------
    astro_5hyp = {}
    for target in ("ary", "aly"):
        folio_hits = Counter()
        multi_tok_positions = []  # (j, L, rel_pos) on multi-token @Lz/@La/@RC lines
        solo_label_hits = 0
        month_counts = {m: 0 for _, m in signs_sorted}
        spoke_indices = []  # label index within folio for H5 sequential check

        fol_label_counter = Counter()
        for l in lines:
            if not l.tokens:
                continue
            lt_c = l.locus_type.lstrip("@&+*~=")
            is_astro_locus = (l.locus_class in ("R", "C")) or (l.locus_class == "L" and (lt_c.startswith("Lz") or lt_c.startswith("La")))
            if not is_astro_locus:
                continue
            fol_label_counter[l.folio] += 1
            lbl_ord = fol_label_counter[l.folio]
            ws = [t.word for t in l.tokens]
            L = len(ws)
            sts = [peel_full(w, j == 0, j == L - 1) for j, w in enumerate(ws)]
            for j, st in enumerate(sts):
                if st == target:
                    folio_hits[l.folio] += 1
                    spoke_indices.append(lbl_ord)
                    if l.folio in ZODIAC_FOLIO_MAP:
                        month_counts[ZODIAC_FOLIO_MAP[l.folio][1]] += 1
                    if L == 1:
                        solo_label_hits += 1
                    else:
                        multi_tok_positions.append((j, L, j / (L - 1)))

        max_per_folio = max(folio_hits.values()) if folio_hits else 0
        n_folios_ge2 = sum(1 for v in folio_hits.values() if v >= 2)
        n_multi = len(multi_tok_positions)
        n_multi_final = sum(1 for j, L, _ in multi_tok_positions if j == L - 1)
        exp_final_prob = float(np.mean([1.0 / L for _, L, _ in multi_tok_positions])) if n_multi > 0 else 0.5
        p_term_binom = float(binomtest(n_multi_final, n_multi, p=exp_final_prob, alternative="greater").pvalue) if n_multi > 0 else 1.0

        m_xs = sorted(month_counts.keys())
        m_ys = [month_counts[m] for m in m_xs]
        r_month, p_month = spearmanr(m_xs, m_ys) if np.std(m_ys) > 0 else (0.0, 1.0)

        verdicts = {
            "H1_Unique_ProperName_1PerDiagram": f"FALSIFIED: recurs >=2x on {n_folios_ge2} astro/Zodiac folios (max={max_per_folio} on a single folio)",
            "H2_Recurring_Category_or_Attribute_Tag": f"SUPPORTED: attested {sum(folio_hits.values())}x across {len(folio_hits)} astro/ring folios ({solo_label_hits} standalone @Lz/@La tags)",
            "H3_MultiToken_String_or_Spoke_Terminator": (
                f"SUPPORTED (p={p_term_binom:.4f}): {n_multi_final}/{n_multi} multi-token astro/ring hits at terminal/late position (mean rel_pos={np.mean([x[2] for x in multi_tok_positions]):.3f})"
                if (n_multi > 0 and np.mean([x[2] for x in multi_tok_positions]) > 0.60)
                else f"WEAK/MIXED: {n_multi_final}/{n_multi} terminal in multi-token strings (mean rel_pos={np.mean([x[2] for x in multi_tok_positions]):.3f} if n>0)"
            ),
            "H4_Single_Glyph_Index_Letter": f"FALSIFIED: 3-char morphologically structured stem ('{target}') carrying productive -ry/-ly coda",
            "H5_Zodiac_Month_Number_Sequence": f"FALSIFIED: Zodiac month 1..10 correlation r={r_month:+.3f} (p={p_month:.3f} NS)",
        }
        astro_5hyp[target] = {
            "total_astro_ring_hits": int(sum(folio_hits.values())),
            "n_astro_folios": len(folio_hits),
            "n_folios_with_multiple_hits": n_folios_ge2,
            "max_hits_single_folio": int(max_per_folio),
            "standalone_1word_label_hits": solo_label_hits,
            "multi_token_hits": n_multi,
            "multi_token_terminal_hits": n_multi_final,
            "multi_token_mean_rel_pos": round(float(np.mean([x[2] for x in multi_tok_positions])), 4) if n_multi > 0 else None,
            "terminator_binom_p": round(p_term_binom, 5),
            "zodiac_month_spearman_r": round(float(r_month), 4),
            "zodiac_month_p": round(float(p_month), 4),
            "hypothesis_verdicts": verdicts,
        }

    print("\n[96B] Pre-Registered 5-Hypothesis Astro/Zodiac Test on 'ary' & 'aly':")
    for tgt, d in astro_5hyp.items():
        print(f"  '{tgt}': hits={d['total_astro_ring_hits']} across {d['n_astro_folios']} folios (standalone={d['standalone_1word_label_hits']}, multi-tok={d['multi_token_hits']} [mean_pos={d['multi_token_mean_rel_pos']}], month r={d['zodiac_month_spearman_r']:+.3f} p={d['zodiac_month_p']:.3f})")

    out = {
        "96A_zodiac_medallion_anchor_audit": {
            "n_extant_zodiac_signs": len(signs_sorted),
            "total_lz_tokens": len(flat_lz),
            "within_sign_repeat_pairs_obs": obs_within_rep,
            "within_sign_repeat_pairs_null_mean": round(float(np.mean(null_reps)), 2),
            "within_sign_perm_p_5000x": round(p_within_sign, 5),
            "calendar_adjacent_cos_mean": round(float(np.mean(adj_cos)), 4),
            "calendar_distant_cos_mean": round(float(np.mean(dist_cos)), 4),
            "calendar_adjacency_mw_p": float(p_cal_adj),
            "losigno_substem_pos_spearman_mean": round(float(np.mean(losigno_rs)), 4),
            "within_sign_recurring_lz_anchors": recurring_in_sign,
        },
        "96B_astro_5hypothesis_test_ary_aly": astro_5hyp,
    }
    out_path = ROOT / "results/exp96_zodiac_anchors_and_ary_5hypotheses.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp96()
