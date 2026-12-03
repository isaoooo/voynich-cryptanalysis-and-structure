#!/usr/bin/env python3
"""
Exp306: Tracking Physical-Object Labels (Lc Jars, Lf Plant Parts, Ln Nymphs, Lt Tubes, Ls Stars, Lz Zodiac)
into Same-Folio Body Prose (@P) and Cross-Section Quire-20 Recipes (S) & Herbal (H).

Tests:
  1. Same-Folio Label -> Prose (@P) Recurrence (with exact folio-pairing permutation null):
     - Do Pharma @Lf (Plant Parts) and @Lc (Jars) reappear in their OWN folio's @P text more than
       in other Pharma folios?
     - Do Balneo @Ln (Nymphs) and @Lt (Tubes) reappear in their OWN folio's @P text more than
       in other Balneo folios?
  2. Cross-Section Flow into Quire-20 Recipes (S), Herbal (H), Pharma Prose (P@P), Balneo Prose (B@P):
     - Which physical label lexicons actually feed into Quire-20 Recipes (S) and Herbal (H)?
  3. Structural / Positional Role inside Quire-20 Recipes (S):
     - Line-initial, line-final, paragraph-initial, and adjacency to 'aiin' / '-edy' process words
       for each physical label class's recurring tokens.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp305_all_label_types_5slot_physical_taxonomy import _classify_label_class, CLASS_NAMES

OUT_JSON = ROOT / "results" / "exp306_physical_label_to_prose_and_recipe_tracking.json"


def _same_folio_recurrence_test(
    folio_labels: dict[str, set[str]],
    folio_prose_sets: dict[str, set[str]],
    n_perm: int = 5000,
    seed: int = 306,
) -> dict:
    """Test whether label types on folio f appear in folio f's @P prose more than on random folios."""
    folios = sorted(f for f in folio_labels if f in folio_prose_sets and len(folio_labels[f]) > 0 and len(folio_prose_sets[f]) > 0)
    if len(folios) < 3:
        return {"n_folios": len(folios), "obs_hits": 0, "total_pairs": 0, "obs_rate": 0.0, "null_mean_rate": 0.0, "fold": 1.0, "z": 0.0, "p": 1.0}

    total_label_types = sum(len(folio_labels[f]) for f in folios)
    obs_hits = sum(len(folio_labels[f] & folio_prose_sets[f]) for f in folios)
    obs_rate = obs_hits / max(1, total_label_types)

    rng = random.Random(seed)
    prose_list = [folio_prose_sets[f] for f in folios]
    null_hits = []
    for _ in range(n_perm):
        perm = list(range(len(folios)))
        rng.shuffle(perm)
        h = sum(len(folio_labels[folios[i]] & prose_list[perm[i]]) for i in range(len(folios)))
        null_hits.append(h)

    null_rates = [h / max(1, total_label_types) for h in null_hits]
    mu = float(np.mean(null_rates))
    sd = float(np.std(null_rates)) + 1e-12
    z = (obs_rate - mu) / sd
    p = (sum(1 for h in null_hits if h >= obs_hits) + 1) / (n_perm + 1)
    fold = obs_rate / max(mu, 1e-9)

    return {
        "n_folios": len(folios),
        "obs_hits": int(obs_hits),
        "total_folio_label_types": int(total_label_types),
        "obs_rate": round(float(obs_rate), 4),
        "null_mean_rate": round(float(mu), 4),
        "fold_enrichment": round(float(fold), 2),
        "perm_z": round(float(z), 2),
        "perm_p": float(p),
    }


def run_exp306() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    classes = ["Lc", "Lf", "Ln", "Lt", "Ls", "Lz"]
    cls_vocab = {c: set() for c in classes}
    cls_tok_cnt = {c: Counter() for c in classes}
    folio_cls_labels = {c: defaultdict(set) for c in classes}

    # Collect prose by section and folio
    sec_prose_vocab = defaultdict(set)
    sec_prose_cnt = defaultdict(Counter)
    folio_prose_sets = defaultdict(set)

    # For Quire-20 Recipes (S) structural position tracking
    s_lines = []  # list of (is_para_start, [words])

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        cls = _classify_label_class(ln.section, lt)
        if cls is not None:
            for t in ln.tokens:
                cls_vocab[cls].add(t.word)
                cls_tok_cnt[cls][t.word] += 1
                folio_cls_labels[cls][ln.folio].add(t.word)
        elif "P" in lt:
            words = [t.word for t in ln.tokens]
            for w in words:
                sec_prose_vocab[ln.section].add(w)
                sec_prose_cnt[ln.section][w] += 1
                folio_prose_sets[ln.folio].add(w)
            if ln.section == "S" and words:
                s_lines.append((bool(ln.is_para_start_line), words))

    # 1. Same-folio Label -> Body Prose (@P) recurrence tests
    same_folio_tests = {
        "Pharma_Lf_PlantParts_to_OwnFolio_Prose": _same_folio_recurrence_test(folio_cls_labels["Lf"], folio_prose_sets, seed=3061),
        "Pharma_Lc_Jars_to_OwnFolio_Prose": _same_folio_recurrence_test(folio_cls_labels["Lc"], folio_prose_sets, seed=3062),
        "Balneo_Ln_Nymphs_to_OwnFolio_Prose": _same_folio_recurrence_test(folio_cls_labels["Ln"], folio_prose_sets, seed=3063),
        "Balneo_Lt_Tubes_to_OwnFolio_Prose": _same_folio_recurrence_test(folio_cls_labels["Lt"], folio_prose_sets, seed=3064),
    }

    # 2. Cross-section flow matrix: % of unique label types in class C that appear in section prose {H, P, B, S}
    target_secs = ["H", "P", "B", "S"]
    flow_matrix = {}
    for c in classes:
        V_c = cls_vocab[c]
        n_v = len(V_c)
        row = {"n_unique_types": n_v, "name": CLASS_NAMES[c]}
        for sec in target_secs:
            hits = V_c & sec_prose_vocab[sec]
            tok_hits = sum(sec_prose_cnt[sec][w] for w in hits)
            row[f"in_{sec}_types"] = len(hits)
            row[f"in_{sec}_rate"] = round(len(hits) / max(1, n_v), 4)
            row[f"in_{sec}_tokens"] = int(tok_hits)
        flow_matrix[c] = row

    # Exact Fisher comparisons for Quire-20 Recipes (S) and Herbal (H) flow:
    # Compare Botanical/Pharma (Lf+Lc) vs Celestial (Ls+Lz) in Recipes (S) & Herbal (H)
    pharma_types = cls_vocab["Lf"] | cls_vocab["Lc"]
    celest_types = cls_vocab["Ls"] | cls_vocab["Lz"]
    balneo_types = cls_vocab["Ln"] | cls_vocab["Lt"]

    def _fisher_flow(set_a: set[str], set_b: set[str], target_vocab: set[str]) -> dict:
        a1 = len(set_a & target_vocab)
        a0 = len(set_a) - a1
        b1 = len(set_b & target_vocab)
        b0 = len(set_b) - b1
        or_val, pv = fisher_exact([[a1, a0], [b1, b0]])
        return {
            "a_hits": a1, "a_total": len(set_a), "a_rate": round(a1 / max(1, len(set_a)), 4),
            "b_hits": b1, "b_total": len(set_b), "b_rate": round(b1 / max(1, len(set_b)), 4),
            "odds_ratio": round(float(or_val), 3) if np.isfinite(or_val) else 999.0,
            "p": float(pv),
        }

    flow_contrasts = {
        "Pharma_vs_Celestial_in_Recipes_S": _fisher_flow(pharma_types, celest_types, sec_prose_vocab["S"]),
        "Pharma_vs_Celestial_in_Herbal_H": _fisher_flow(pharma_types, celest_types, sec_prose_vocab["H"]),
        "Balneo_vs_Celestial_in_Recipes_S": _fisher_flow(balneo_types, celest_types, sec_prose_vocab["S"]),
        "Balneo_vs_Pharma_in_BalneoProse_B": _fisher_flow(balneo_types, pharma_types, sec_prose_vocab["B"]),
        "Lc_Jars_vs_Lf_Plants_in_Recipes_S": _fisher_flow(cls_vocab["Lc"], cls_vocab["Lf"], sec_prose_vocab["S"]),
    }

    # 3. Structural / Positional role inside Quire-20 Recipes (S)
    # Baseline across all tokens in S
    s_tot = 0
    s_line_init = 0
    s_line_fin = 0
    s_next_edy = 0
    s_prev_aiin = 0

    cls_s_stats = {c: Counter() for c in classes}
    for is_ps, words in s_lines:
        L = len(words)
        for i, w in enumerate(words):
            li = (i == 0)
            lf = (i == L - 1)
            next_edy = (i + 1 < L and words[i + 1].endswith("edy"))
            prev_aiin = (i > 0 and words[i - 1].endswith("aiin"))
            s_tot += 1
            s_line_init += int(li)
            s_line_fin += int(lf)
            s_next_edy += int(next_edy)
            s_prev_aiin += int(prev_aiin)
            for c in classes:
                if w in cls_vocab[c]:
                    cls_s_stats[c]["n"] += 1
                    cls_s_stats[c]["line_init"] += int(li)
                    cls_s_stats[c]["line_fin"] += int(lf)
                    cls_s_stats[c]["next_edy"] += int(next_edy)
                    cls_s_stats[c]["prev_aiin"] += int(prev_aiin)

    s_role_summary = {
        "ALL_RECIPES_BASELINE": {
            "n_tokens": s_tot,
            "line_init_rate": round(s_line_init / max(1, s_tot), 4),
            "line_fin_rate": round(s_line_fin / max(1, s_tot), 4),
            "next_edy_rate": round(s_next_edy / max(1, s_tot), 4),
            "prev_aiin_rate": round(s_prev_aiin / max(1, s_tot), 4),
        }
    }
    for c in classes:
        st = cls_s_stats[c]
        n = st["n"]
        s_role_summary[c] = {
            "n_tokens": n,
            "line_init_rate": round(st["line_init"] / max(1, n), 4),
            "line_fin_rate": round(st["line_fin"] / max(1, n), 4),
            "next_edy_rate": round(st["next_edy"] / max(1, n), 4),
            "prev_aiin_rate": round(st["prev_aiin"] / max(1, n), 4),
        }

    # Extract concrete recurring Lc (Jar) & Lf (Plant) examples in Pharma prose and Quire-20 Recipes
    lc_in_s = sorted([(sec_prose_cnt["S"][w], w) for w in (cls_vocab["Lc"] & sec_prose_vocab["S"])], reverse=True)[:10]
    lf_in_s = sorted([(sec_prose_cnt["S"][w], w) for w in (cls_vocab["Lf"] & sec_prose_vocab["S"])], reverse=True)[:10]

    # 4. Word-length profile across all 6 physical label classes + length-matched (len >= 6) Lc vs Lf recurrence control
    cls_lengths = {c: [] for c in classes}
    for c in classes:
        for w, cnt in cls_tok_cnt[c].items():
            cls_lengths[c].extend([len(w)] * cnt)
    len_summary = {
        c: {
            "n_tokens": len(cls_lengths[c]),
            "mean_len": round(float(np.mean(cls_lengths[c])), 2),
            "median_len": round(float(np.median(cls_lengths[c])), 1),
        }
        for c in classes
    }
    _, p_len_lc_lf = mannwhitneyu(cls_lengths["Lc"], cls_lengths["Lf"], alternative="two-sided")
    lc_ge6 = {w for w in cls_vocab["Lc"] if len(w) >= 6}
    lf_ge6 = {w for w in cls_vocab["Lf"] if len(w) >= 6}
    lc_vs_lf_len_ge6_in_S = _fisher_flow(lc_ge6, lf_ge6, sec_prose_vocab["S"])
    lc_vs_lf_len_ge6_in_H = _fisher_flow(lc_ge6, lf_ge6, sec_prose_vocab["H"])

    out = {
        "experiment": "Exp306_Physical_Label_To_Prose_And_Recipe_Tracking",
        "same_folio_label_to_prose_recurrence": same_folio_tests,
        "cross_section_flow_matrix": flow_matrix,
        "cross_section_flow_contrasts": flow_contrasts,
        "word_length_profile": {
            "per_class": len_summary,
            "lc_vs_lf_mannwhitney_p": float(p_len_lc_lf),
            "length_matched_ge6_Lc_vs_Lf_in_S": lc_vs_lf_len_ge6_in_S,
            "length_matched_ge6_Lc_vs_Lf_in_H": lc_vs_lf_len_ge6_in_H,
        },
        "quire20_recipe_positional_roles": s_role_summary,
        "top_recurring_examples": {
            "Lc_Jars_in_Recipes_S": [{"word": w, "count_in_S": cnt} for cnt, w in lc_in_s],
            "Lf_Plants_in_Recipes_S": [{"word": w, "count_in_S": cnt} for cnt, w in lf_in_s],
        },
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp306 DONE -> {OUT_JSON.name}")
    print("  Same-Folio Label -> Own-Folio @P Prose Recurrence:")
    for k, v in same_folio_tests.items():
        print(f"    {k}: {v['obs_hits']}/{v['total_folio_label_types']} ({v['obs_rate']*100:.1f}% vs null {v['null_mean_rate']*100:.1f}%, {v['fold_enrichment']:.2f}x, z={v['perm_z']:+.2f}, p={v['perm_p']:.4f})")
    print("  Cross-Section Flow (% of unique label types appearing in section prose):")
    for c in classes:
        r = flow_matrix[c]
        print(f"    {c} (V={r['n_unique_types']}, len={len_summary[c]['mean_len']:.2f}): H={r['in_H_rate']*100:.1f}%, P={r['in_P_rate']*100:.1f}%, B={r['in_B_rate']*100:.1f}%, S(Recipes)={r['in_S_rate']*100:.1f}%")
    print(f"  Lc vs Lf Length: {len_summary['Lc']['mean_len']:.2f} vs {len_summary['Lf']['mean_len']:.2f} (Mann-Whitney p={p_len_lc_lf:.2e})")
    print(f"  Length-matched (>=6) Lc vs Lf in Recipes S: {lc_vs_lf_len_ge6_in_S['a_rate']*100:.1f}% vs {lc_vs_lf_len_ge6_in_S['b_rate']*100:.1f}% (OR={lc_vs_lf_len_ge6_in_S['odds_ratio']:.2f}, p={lc_vs_lf_len_ge6_in_S['p']:.2e})")
    print("  Key Flow Contrasts:")
    for k, v in flow_contrasts.items():
        print(f"    {k}: {v['a_rate']*100:.1f}% vs {v['b_rate']*100:.1f}% (OR={v['odds_ratio']:.2f}, p={v['p']:.2e})")
    return out


if __name__ == "__main__":
    run_exp306()
