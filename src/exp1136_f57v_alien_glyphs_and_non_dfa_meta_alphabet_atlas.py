#!/usr/bin/env python3
"""
Exp1136 (v15.245.0): f57v Alien Glyphs (v, x, c, g) & Non-DFA-104 Meta-Alphabet Atlas Across All 226 Folios.

In Exp1135, all four concentric rings of f57v contained alien glyphs outside the Q20 Paleo 1-Glyph
DFA-104 alphabet (v, x, bare c, g), proving f57v is a distinct diagrammatic system from DFA-104.
Here we map EVERY non-DFA-104 glyph across all 226 folios and all loci (clean & uncertain-inclusive):
  1. Complete census of non-DFA-104 glyphs by glyph identity, manuscript section, and locus class
     (prose @P vs diagram/ring/label @L/@C/@R/@T), with Fisher exact & 5,000x permutation tests.
  2. f57v meta-alphabet genealogy network across all 226 folios (which folios share {v, x, bare c, g}
     with f57v?) and Scribe-stratified (CMH / within-scribe permutation) test separating scribal
     idiosyncrasy from diagram-specific meta-alphabet usage.
  3. Token-level anatomy: standalone 1-glyph label rate (len==1) and word-position distribution
     of alien glyphs vs standard DFA-104 glyphs.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph

ZL_PATH = ROOT / "data/ZL3b-n.txt"
BP_PATH = ROOT / "results/exp1129_dfa104_decompiled_blueprint.json"
OUT_JSON = ROOT / "results/exp1136_f57v_alien_glyphs_and_non_dfa_meta_alphabet_atlas.json"


def classify_section(folio: str, meta: dict) -> str:
    if folio == "f116v":
        return "Marginalia_f116v"
    if folio == "f57v":
        return "Cosmo_f57v"
    sec = meta.get(folio, {}).get("I", "?")
    lang = meta.get(folio, {}).get("L", "?")
    if sec == "H":
        return "Herbal_A" if lang == "A" else ("Herbal_B" if lang == "B" else "Herbal_Other")
    if sec == "A":
        return "Astro"
    if sec == "Z":
        return "Zodiac"
    if sec == "B":
        return "Balneo_Q13"
    if sec == "C":
        return "Cosmo_Rosettes"
    if sec == "P":
        return "Pharma"
    if sec == "S":
        return "Stars_Q20"
    if sec == "T":
        return "Text_Only"
    return f"Other_{sec}"


def locus_bucket(locus_class: str) -> str:
    if locus_class == "P":
        return "Prose_P"
    if locus_class in ("R", "C"):
        return "Ring_Circle_RC"
    if locus_class == "L":
        return "Label_L"
    if locus_class == "T":
        return "Title_Margin_T"
    return f"Other_{locus_class}"


def run_exp1136() -> dict:
    bp = json.loads(BP_PATH.read_text(encoding="utf-8"))
    dfa104_alpha = set(bp["q20_blueprint"]["alphabet"])
    f57v_aliens = {"v", "x", "c", "g"}

    # Clean parse (exclude_uncertain=True) & full parse (exclude_uncertain=False)
    lines_clean, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    lines_all, _, _ = parse_ivtff(str(ZL_PATH), exclude_uncertain=False)

    def analyze_corpus(lines_in: list, mode_name: str) -> dict:
        total_tokens = 0
        total_glyphs = 0
        alien_glyph_counts: Counter = Counter()
        alien_tok_counts: Counter = Counter()
        sec_total_toks: Counter = Counter()
        sec_alien_toks: Counter = Counter()
        sec_f57v_alien_toks: Counter = Counter()
        locus_total_toks: Counter = Counter()
        locus_alien_toks: Counter = Counter()
        locus_f57v_alien_toks: Counter = Counter()

        folio_alien_glyphs: dict[str, Counter] = defaultdict(Counter)
        folio_total_toks: Counter = Counter()
        folio_alien_toks: Counter = Counter()
        folio_non_p_toks: Counter = Counter()

        # Token-level positional anatomy
        alien_pos = Counter()  # standalone_1g, initial, medial, final
        std_pos = Counter()
        alien_examples: dict[str, list[dict]] = defaultdict(list)

        # Scribe x LocusType contingency for CMH/stratified check
        scribe_locus_counts: dict[str, dict[str, list[int]]] = defaultdict(
            lambda: {"P": [0, 0], "nonP": [0, 0]}  # [alien_toks, total_toks]
        )

        # Line-level records for permutation test
        line_records = []

        for ln in lines_in:
            fol = ln.folio
            sec = classify_section(fol, meta)
            lb = locus_bucket(ln.locus_class)
            is_p = (ln.locus_class == "P")
            scribe = meta.get(fol, {}).get("H", "?")
            ln_tot = 0
            ln_al = 0
            ln_f57 = 0

            for tok in ln.tokens:
                w = tok.word
                if not w:
                    continue
                # Strip any non-alpha characters (e.g. '?' in full mode)
                w_alpha = re.sub(r"[^a-zA-Z]", "", w)
                if not w_alpha:
                    continue
                pw = to_paleo_1glyph(w_alpha.lower())
                if not pw:
                    continue
                total_tokens += 1
                total_glyphs += len(pw)
                ln_tot += 1
                sec_total_toks[sec] += 1
                locus_total_toks[lb] += 1
                folio_total_toks[fol] += 1
                if not is_p:
                    folio_non_p_toks[fol] += 1

                tok_aliens = [g for g in pw if g not in dfa104_alpha]
                has_alien = len(tok_aliens) > 0
                has_f57 = any(g in f57v_aliens for g in tok_aliens)

                for i, g in enumerate(pw):
                    if len(pw) == 1:
                        pos_k = "standalone_1g"
                    elif i == 0:
                        pos_k = "initial"
                    elif i == len(pw) - 1:
                        pos_k = "final"
                    else:
                        pos_k = "medial"
                    if g not in dfa104_alpha:
                        alien_glyph_counts[g] += 1
                        folio_alien_glyphs[fol][g] += 1
                        alien_pos[pos_k] += 1
                        if len(alien_examples[g]) < 8:
                            alien_examples[g].append({
                                "folio": fol,
                                "locus": ln.locus_class,
                                "eva": w_alpha.lower(),
                                "paleo": pw,
                            })
                    else:
                        std_pos[pos_k] += 1

                if has_alien:
                    ln_al += 1
                    sec_alien_toks[sec] += 1
                    locus_alien_toks[lb] += 1
                    folio_alien_toks[fol] += 1
                    for g in set(tok_aliens):
                        alien_tok_counts[g] += 1
                if has_f57:
                    ln_f57 += 1
                    sec_f57v_alien_toks[sec] += 1
                    locus_f57v_alien_toks[lb] += 1

                key_p = "P" if is_p else "nonP"
                scribe_locus_counts[scribe][key_p][1] += 1
                if has_alien:
                    scribe_locus_counts[scribe][key_p][0] += 1

            if ln_tot > 0:
                line_records.append((fol, scribe, is_p, ln_tot, ln_al, ln_f57))

        # Fisher exact test: non-P vs P alien token enrichment
        p_al = locus_alien_toks["Prose_P"]
        p_tot = locus_total_toks["Prose_P"]
        nonp_al = sum(v for k, v in locus_alien_toks.items() if k != "Prose_P")
        nonp_tot = sum(v for k, v in locus_total_toks.items() if k != "Prose_P")
        or_nonp, p_nonp = fisher_exact(
            [[nonp_al, nonp_tot - nonp_al], [p_al, p_tot - p_al]],
            alternative="greater",
        )

        # f57v-specific {v, x, c, g} non-P vs P enrichment
        p_f57 = locus_f57v_alien_toks["Prose_P"]
        nonp_f57 = sum(v for k, v in locus_f57v_alien_toks.items() if k != "Prose_P")
        or_f57, p_f57_val = fisher_exact(
            [[nonp_f57, nonp_tot - nonp_f57], [p_f57, p_tot - p_f57]],
            alternative="greater",
        )

        # Scribe-stratified 5,000x permutation test (controlling for Scribe!)
        # Shuffle is_p labels across lines within each scribe
        rng = random.Random(113601)
        by_scribe = defaultdict(list)
        for rec in line_records:
            by_scribe[rec[1]].append(rec)

        def calc_rate_diff(recs_by_s):
            np_a = np_t = p_a = p_t = 0
            for recs in recs_by_s.values():
                for _, _, isp, t, a, _ in recs:
                    if isp:
                        p_a += a; p_t += t
                    else:
                        np_a += a; np_t += t
            return (np_a / max(1, np_t)) - (p_a / max(1, p_t))

        obs_diff = calc_rate_diff(by_scribe)
        null_diffs = []
        N_PERM = 5000
        # Pre-extract per-scribe arrays for speed
        scribe_arrays = {}
        for sc, recs in by_scribe.items():
            flags = [r[2] for r in recs]
            tots = [r[3] for r in recs]
            als = [r[4] for r in recs]
            # Only permute scribes that have both P and non-P lines
            has_both = (any(flags) and not all(flags))
            scribe_arrays[sc] = (flags, tots, als, has_both)

        for _ in range(N_PERM):
            np_a = np_t = p_a = p_t = 0
            for sc, (flags, tots, als, has_both) in scribe_arrays.items():
                fl = flags[:]
                if has_both:
                    rng.shuffle(fl)
                for isp, t, a in zip(fl, tots, als):
                    if isp:
                        p_a += a; p_t += t
                    else:
                        np_a += a; np_t += t
            null_diffs.append((np_a / max(1, np_t)) - (p_a / max(1, p_t)))

        null_mean = sum(null_diffs) / N_PERM
        null_sd = math.sqrt(sum((x - null_mean) ** 2 for x in null_diffs) / N_PERM)
        perm_z = (obs_diff - null_mean) / max(1e-12, null_sd)
        perm_p = (1 + sum(1 for x in null_diffs if x >= obs_diff)) / (N_PERM + 1)

        # Standalone 1-glyph rate: alien vs standard
        al_tot_g = sum(alien_pos.values())
        st_tot_g = sum(std_pos.values())
        or_1g, p_1g = fisher_exact(
            [
                [alien_pos["standalone_1g"], al_tot_g - alien_pos["standalone_1g"]],
                [std_pos["standalone_1g"], st_tot_g - std_pos["standalone_1g"]],
            ],
            alternative="greater",
        )

        # Per-section breakdown
        section_table = {}
        for sec in sorted(sec_total_toks.keys()):
            tot = sec_total_toks[sec]
            al = sec_alien_toks[sec]
            f57 = sec_f57v_alien_toks[sec]
            section_table[sec] = {
                "total_tokens": tot,
                "alien_tokens": al,
                "alien_rate_per_1k": round(1000.0 * al / max(1, tot), 3),
                "f57v_4glyph_tokens": f57,
                "f57v_4glyph_rate_per_1k": round(1000.0 * f57 / max(1, tot), 3),
            }

        # Per-locus breakdown
        locus_table = {}
        for lb in sorted(locus_total_toks.keys()):
            tot = locus_total_toks[lb]
            al = locus_alien_toks[lb]
            f57 = locus_f57v_alien_toks[lb]
            locus_table[lb] = {
                "total_tokens": tot,
                "alien_tokens": al,
                "alien_rate_per_1k": round(1000.0 * al / max(1, tot), 3),
                "f57v_4glyph_tokens": f57,
                "f57v_4glyph_rate_per_1k": round(1000.0 * f57 / max(1, tot), 3),
            }

        # Top folios sharing alien glyphs / f57v genealogy
        folio_ranking = []
        for fol, gcnt in folio_alien_glyphs.items():
            gset = set(gcnt.keys())
            shared_f57 = sorted(gset & f57v_aliens)
            jacc_f57 = len(shared_f57) / len(gset | f57v_aliens) if (gset | f57v_aliens) else 0.0
            tot_t = folio_total_toks[fol]
            al_t = folio_alien_toks[fol]
            folio_ranking.append({
                "folio": fol,
                "section": classify_section(fol, meta),
                "scribe": meta.get(fol, {}).get("H", "?"),
                "currier": meta.get(fol, {}).get("L", "?"),
                "total_tokens": tot_t,
                "non_p_pct": round(100.0 * folio_non_p_toks[fol] / max(1, tot_t), 1),
                "alien_tokens": al_t,
                "alien_rate_per_1k": round(1000.0 * al_t / max(1, tot_t), 2),
                "n_distinct_aliens": len(gset),
                "shared_f57v_aliens": shared_f57,
                "n_shared_f57v": len(shared_f57),
                "jaccard_with_f57v": round(jacc_f57, 4),
                "alien_glyph_counts": dict(gcnt.most_common()),
            })
        folio_ranking.sort(key=lambda x: (-x["n_shared_f57v"], -x["alien_tokens"], -x["alien_rate_per_1k"]))

        # Per-scribe breakdown
        scribe_table = {}
        for sc in sorted(scribe_locus_counts.keys()):
            pa, pt = scribe_locus_counts[sc]["P"]
            npa, npt = scribe_locus_counts[sc]["nonP"]
            scribe_table[sc] = {
                "prose_P_alien": pa,
                "prose_P_total": pt,
                "prose_P_rate_per_1k": round(1000.0 * pa / max(1, pt), 3),
                "nonP_alien": npa,
                "nonP_total": npt,
                "nonP_rate_per_1k": round(1000.0 * npa / max(1, npt), 3),
            }

        return {
            "mode": mode_name,
            "n_folios_scanned": len(folio_total_toks),
            "n_folios_with_any_alien": len(folio_alien_glyphs),
            "n_folios_sharing_ge2_f57v_aliens": sum(1 for x in folio_ranking if x["n_shared_f57v"] >= 2),
            "n_folios_sharing_ge3_f57v_aliens": sum(1 for x in folio_ranking if x["n_shared_f57v"] >= 3),
            "total_tokens": total_tokens,
            "total_glyphs": total_glyphs,
            "total_alien_glyph_occurrences": al_tot_g,
            "total_alien_tokens": sum(folio_alien_toks.values()),
            "alien_glyph_inventory": dict(alien_glyph_counts.most_common()),
            "alien_token_inventory": dict(alien_tok_counts.most_common()),
            "nonP_vs_P_enrichment": {
                "nonP_alien_tokens": nonp_al,
                "nonP_total_tokens": nonp_tot,
                "nonP_rate_per_1k": round(1000.0 * nonp_al / max(1, nonp_tot), 3),
                "P_alien_tokens": p_al,
                "P_total_tokens": p_tot,
                "P_rate_per_1k": round(1000.0 * p_al / max(1, p_tot), 3),
                "odds_ratio": round(float(or_nonp), 3),
                "fisher_p": float(p_nonp),
                "f57v_4glyph_odds_ratio": round(float(or_f57), 3),
                "f57v_4glyph_fisher_p": float(p_f57_val),
                "scribe_stratified_perm_5000x": {
                    "obs_rate_diff_nonP_minus_P": round(obs_diff, 6),
                    "null_mean": round(null_mean, 6),
                    "z_score": round(perm_z, 3),
                    "perm_p": round(perm_p, 6),
                },
            },
            "positional_anatomy": {
                "alien_glyph_positions": dict(alien_pos),
                "alien_standalone_1g_pct": round(100.0 * alien_pos["standalone_1g"] / max(1, al_tot_g), 2),
                "std_standalone_1g_pct": round(100.0 * std_pos["standalone_1g"] / max(1, st_tot_g), 2),
                "standalone_1g_odds_ratio": round(float(or_1g), 3),
                "standalone_1g_fisher_p": float(p_1g),
            },
            "section_table": section_table,
            "locus_table": locus_table,
            "scribe_table": scribe_table,
            "top25_f57v_genealogy_folios": folio_ranking[:25],
            "alien_examples": dict(alien_examples),
        }

    res_clean = analyze_corpus(lines_clean, "clean_exclude_uncertain")
    res_all = analyze_corpus(lines_all, "full_include_uncertain")

    # Determine verdict
    enr = res_clean["nonP_vs_P_enrichment"]
    pos = res_clean["positional_anatomy"]
    if (
        enr["odds_ratio"] >= 2.0
        and enr["scribe_stratified_perm_5000x"]["perm_p"] < 0.01
        and pos["standalone_1g_odds_ratio"] >= 5.0
    ):
        verdict = "NON_DFA_ALIEN_GLYPHS_ARE_DIAGRAM_AND_STANDALONE_META_ALPHABET_BEYOND_SCRIBE"
    elif enr["odds_ratio"] >= 2.0 and enr["scribe_stratified_perm_5000x"]["perm_p"] < 0.01:
        verdict = "NON_DFA_ALIEN_GLYPHS_CONCENTRATE_IN_DIAGRAM_LOCI_BEYOND_SCRIBE"
    else:
        verdict = "NON_DFA_ALIEN_GLYPHS_DIFFUSE_OR_SCRIBE_CONFOUNDED"

    out = {
        "experiment": "Exp1136",
        "title": "f57v Alien Glyphs (v, x, c, g) & Non-DFA-104 Meta-Alphabet Atlas Across All 226 Folios",
        "dfa104_alphabet_size": len(dfa104_alpha),
        "dfa104_alphabet": sorted(dfa104_alpha),
        "f57v_alien_seed_set": sorted(f57v_aliens),
        "clean_audit": res_clean,
        "full_audit_with_uncertain": res_all,
        "summary": {
            "clean_n_folios_scanned": res_clean["n_folios_scanned"],
            "clean_total_alien_tokens": res_clean["total_alien_tokens"],
            "clean_total_alien_glyphs": res_clean["total_alien_glyph_occurrences"],
            "clean_nonP_rate_per_1k": enr["nonP_rate_per_1k"],
            "clean_P_rate_per_1k": enr["P_rate_per_1k"],
            "clean_nonP_vs_P_OR": enr["odds_ratio"],
            "clean_nonP_vs_P_fisher_p": enr["fisher_p"],
            "clean_f57v_4glyph_OR": enr["f57v_4glyph_odds_ratio"],
            "clean_scribe_stratified_z": enr["scribe_stratified_perm_5000x"]["z_score"],
            "clean_scribe_stratified_p": enr["scribe_stratified_perm_5000x"]["perm_p"],
            "clean_alien_standalone_1g_pct": pos["alien_standalone_1g_pct"],
            "clean_std_standalone_1g_pct": pos["std_standalone_1g_pct"],
            "clean_standalone_1g_OR": pos["standalone_1g_odds_ratio"],
            "clean_n_folios_sharing_ge2_f57v": res_clean["n_folios_sharing_ge2_f57v_aliens"],
            "top5_genealogy_folios": [x["folio"] for x in res_clean["top25_f57v_genealogy_folios"][:5]],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1136()
    print("=== Exp1136 Summary ===")
    print(json.dumps(res["summary"], indent=2))
    print("\n[Alien Glyph Inventory (Clean)]")
    print(res["clean_audit"]["alien_glyph_inventory"])
    print("\n[Section Table (Clean)]")
    for s, v in sorted(res["clean_audit"]["section_table"].items(), key=lambda kv: -kv[1]["alien_rate_per_1k"]):
        print(f"  {s:18s} tot={v['total_tokens']:5d} alien={v['alien_tokens']:3d} ({v['alien_rate_per_1k']:6.2f}/1k) f57v4={v['f57v_4glyph_tokens']:3d} ({v['f57v_4glyph_rate_per_1k']:6.2f}/1k)")
    print("\n[Locus Table (Clean)]")
    for l, v in sorted(res["clean_audit"]["locus_table"].items(), key=lambda kv: -kv[1]["alien_rate_per_1k"]):
        print(f"  {l:18s} tot={v['total_tokens']:5d} alien={v['alien_tokens']:3d} ({v['alien_rate_per_1k']:6.2f}/1k) f57v4={v['f57v_4glyph_tokens']:3d}")
    print("\n[Top-12 f57v Genealogy Folios (Clean)]")
    for x in res["clean_audit"]["top25_f57v_genealogy_folios"][:12]:
        print(f"  {x['folio']:7s} ({x['section']:15s}, H={x['scribe']}, nonP={x['non_p_pct']:5.1f}%) shared={x['shared_f57v_aliens']} J={x['jaccard_with_f57v']:.2f} alienTok={x['alien_tokens']:2d} ({x['alien_rate_per_1k']:5.1f}/1k) {x['alien_glyph_counts']}")
