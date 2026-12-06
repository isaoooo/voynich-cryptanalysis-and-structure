#!/usr/bin/env python3
"""
Exp570 (570-Experiment Milestone): Same-Stem Label-vs-Prose Suffix Switching (`X+y` on Physical Labels vs `X+edy` in Prose).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W3/W4 (connecting physical object labels to prose morphology).
  - Exp568 Part B proved that even strictly WITHIN Balneo (same Currier-B dialect!), physical
    nymph labels (@Ln) surge in `-y` (OR=4.30, p=4.74e-8) and collapse in `-edy` (OR=0.350, p=2.66e-4).

Tests:
  1. Peel the 6 major suffixes (-edy, -ey, -in, -or, -ol, -y) off Balneo `@Ln` labels and Balneo prose.
     Measure what fraction of `-y`-ending `@Ln` labels share their EXACT stem `X` with:
       - `X+edy` in Balneo prose
       - `X+y` in Balneo prose
     and test whether `X+y` on `@Ln` of folio `f` specifically matches `X+edy` in the SAME folio `f`
     above other Balneo folios (within-Balneo permutation test!).
  2. Repeat the exact same-stem label-vs-prose conversion audit on Zodiac `@Lz` (`X+y` vs Currier-B
     `X+edy`/`X+ey`) and Pharma `@Lf` (`X+y` vs Herbal-A/Q20 prose), plus Odd/Even split.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp570_570exp_milestone_balneo_label_vs_prose_same_stem_y_vs_edy_pairs.json"
SUFS6 = ["edy", "ey", "in", "or", "ol", "y"]


def _split_stem_suf(w: str) -> tuple[str, str]:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return w[:-len(s)], (s if s in SUFS6 else "other")
    return w, "other"


def run_exp570() -> dict:
    rng = random.Random(570)
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    bal_prose_stems_by_suf = defaultdict(Counter)
    bal_prose_folio_stems = defaultdict(lambda: defaultdict(set))
    bal_labels = []  # (folio, word, stem, suf)

    cb_prose_stems_by_suf = defaultdict(Counter)
    ca_prose_stems_by_suf = defaultdict(Counter)
    zod_labels = []
    ph_lf_labels = []

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        sec = ln.section
        if "P" in lt and len(ln.tokens) >= 2:
            is_ca = (sec == "H" and str(ln.language) == "A")
            for t in ln.tokens:
                st, sf = _split_stem_suf(t.word)
                if is_ca:
                    ca_prose_stems_by_suf[sf][st] += 1
                else:
                    cb_prose_stems_by_suf[sf][st] += 1
                    if sec == "B":
                        bal_prose_stems_by_suf[sf][st] += 1
                        bal_prose_folio_stems[ln.folio][sf].add(st)
        elif "L" in lt:
            for t in ln.tokens:
                st, sf = _split_stem_suf(t.word)
                if sec == "B":
                    bal_labels.append((ln.folio, t.word, st, sf))
                elif sec == "Z":
                    zod_labels.append((ln.folio, t.word, st, sf))
                elif sec == "P" and ("Lf" in lt or "Lp" in lt):
                    ph_lf_labels.append((ln.folio, t.word, st, sf))

    # 1. Balneo @Ln -y labels vs Balneo prose stems
    bal_y_labs = [x for x in bal_labels if x[3] == "y"]
    bal_edy_labs = [x for x in bal_labels if x[3] == "edy"]
    bal_prose_edy_set = set(bal_prose_stems_by_suf["edy"].keys())
    bal_prose_y_set = set(bal_prose_stems_by_suf["y"].keys())
    bal_prose_any_set = set().union(*[set(c.keys()) for c in bal_prose_stems_by_suf.values()])

    n_by = len(bal_y_labs)
    hit_edy_in_bal = sum(1 for _, _, st, _ in bal_y_labs if st in bal_prose_edy_set)
    hit_y_in_bal = sum(1 for _, _, st, _ in bal_y_labs if st in bal_prose_y_set)
    hit_any_in_bal = sum(1 for _, _, st, _ in bal_y_labs if st in bal_prose_any_set)

    # Compare stem overlap of Balneo @Ln -y labels with Balneo prose X+edy vs non-Balneo-prose stems
    # Wait: compare Balneo @Ln -y labels' stem match to Balneo prose X+edy vs Pharma @Lf -y labels' match to Balneo prose X+edy!
    ph_y_labs = [x for x in ph_lf_labels if x[3] == "y"]
    ph_hit_bal_edy = sum(1 for _, _, st, _ in ph_y_labs if st in bal_prose_edy_set)
    or_bal_vs_ph_edy, p_bal_vs_ph_edy = fisher_exact([
        [hit_edy_in_bal, n_by - hit_edy_in_bal],
        [ph_hit_bal_edy, len(ph_y_labs) - ph_hit_bal_edy],
    ])

    # Same-folio vs cross-folio stem matching inside Balneo:
    # Does a Balneo @Ln `-y` label stem `X` appear as `X+edy` in the SAME folio's prose more than in other Balneo folios?
    bal_folios = sorted(bal_prose_folio_stems.keys())
    same_fol_hits = sum(1 for f, _, st, _ in bal_y_labs if st in bal_prose_folio_stems[f]["edy"])
    # Exact permutation null: shuffle folio labels among Balneo prose folios 1,000x
    perm_hits = []
    for _ in range(1000):
        shuf = list(bal_folios)
        rng.shuffle(shuf)
        fmap = dict(zip(bal_folios, shuf))
        perm_hits.append(sum(1 for f, _, st, _ in bal_y_labs if f in fmap and st in bal_prose_folio_stems[fmap[f]]["edy"]))
    same_fol_p = (sum(1 for h in perm_hits if h >= same_fol_hits) + 1) / 1001.0

    # Same-folio exact word or any-suffix stem match for ALL Balneo @Ln labels
    same_fol_any = sum(
        1 for f, _, st, _ in bal_labels
        if any(st in bal_prose_folio_stems[f][sf] for sf in bal_prose_folio_stems[f])
    )
    perm_any = []
    for _ in range(1000):
        shuf = list(bal_folios)
        rng.shuffle(shuf)
        fmap = dict(zip(bal_folios, shuf))
        perm_any.append(sum(
            1 for f, _, st, _ in bal_labels
            if f in fmap and any(st in bal_prose_folio_stems[fmap[f]][sf] for sf in bal_prose_folio_stems[fmap[f]])
        ))
    same_fol_any_p = (sum(1 for h in perm_any if h >= same_fol_any) + 1) / 1001.0

    # 2. Stem-level -y vs -edy ratio in Balneo Labels vs Balneo Prose for shared stems
    shared_stems = sorted(set(st for _, _, st, _ in bal_labels) & (bal_prose_edy_set | bal_prose_y_set))
    lab_st_cnt = defaultdict(Counter)
    for _, _, st, sf in bal_labels:
        lab_st_cnt[st][sf] += 1
    top_pairs = []
    for st in shared_stems:
        ly = lab_st_cnt[st]["y"]
        le = lab_st_cnt[st]["edy"]
        py = bal_prose_stems_by_suf["y"][st]
        pe = bal_prose_stems_by_suf["edy"][st]
        if ly >= 1 and pe >= 3:
            top_pairs.append({
                "stem": st,
                "label_y": ly, "label_edy": le,
                "prose_y": py, "prose_edy": pe,
                "prose_edy_share_pct": round(100.0 * pe / max(pe + py, 1), 1),
            })
    top_pairs.sort(key=lambda x: -(x["label_y"] * 10 + x["prose_edy"]))

    # Pooled 2x2 strictly on SHARED stems (controlling 100% for stem identity!):
    # On stems that appear in BOTH Balneo labels and Balneo prose, is the suffix shifted from -edy (prose) -> -y (label)?
    sh_lab_y = sum(lab_st_cnt[st]["y"] for st in shared_stems)
    sh_lab_e = sum(lab_st_cnt[st]["edy"] for st in shared_stems)
    sh_pro_y = sum(bal_prose_stems_by_suf["y"][st] for st in shared_stems)
    sh_pro_e = sum(bal_prose_stems_by_suf["edy"][st] for st in shared_stems)
    or_shared, p_shared = fisher_exact([[sh_lab_y, sh_lab_e], [sh_pro_y, sh_pro_e]])

    # Odd vs Even split of shared-stem suffix shift
    odd_lab_y = sum(1 for f, _, st, sf in bal_labels if _fnum(f) % 2 == 1 and st in shared_stems and sf == "y")
    odd_lab_e = sum(1 for f, _, st, sf in bal_labels if _fnum(f) % 2 == 1 and st in shared_stems and sf == "edy")
    evn_lab_y = sum(1 for f, _, st, sf in bal_labels if _fnum(f) % 2 == 0 and st in shared_stems and sf == "y")
    evn_lab_e = sum(1 for f, _, st, sf in bal_labels if _fnum(f) % 2 == 0 and st in shared_stems and sf == "edy")

    # 3. Zodiac @Lz -y labels vs Currier-B prose X+edy
    zod_y_labs = [x for x in zod_labels if x[3] == "y"]
    cb_edy_set = set(cb_prose_stems_by_suf["edy"].keys())
    zod_hit_cb_edy = sum(1 for _, _, st, _ in zod_y_labs if st in cb_edy_set)

    out = {
        "experiment": "Exp570 (570-Experiment Milestone): Same-Stem Label-vs-Prose Suffix Switching (X+y on Labels vs X+edy in Prose)",
        "balneo_y_labels_n": n_by,
        "balneo_y_labels_matching_balneo_prose_X_edy": hit_edy_in_bal,
        "balneo_y_labels_matching_balneo_prose_X_edy_pct": round(100.0 * hit_edy_in_bal / max(n_by, 1), 2),
        "balneo_y_labels_matching_balneo_prose_X_y_pct": round(100.0 * hit_y_in_bal / max(n_by, 1), 2),
        "balneo_y_labels_matching_balneo_prose_any_pct": round(100.0 * hit_any_in_bal / max(n_by, 1), 2),
        "pharma_lf_y_labels_matching_balneo_prose_X_edy_pct": round(100.0 * ph_hit_bal_edy / max(len(ph_y_labs), 1), 2),
        "balneo_vs_pharma_X_edy_overlap_or": round(float(or_bal_vs_ph_edy), 3),
        "balneo_vs_pharma_X_edy_overlap_p": float(f"{p_bal_vs_ph_edy:.3e}"),
        "same_folio_balneo_y_to_prose_edy": {
            "obs_hits": same_fol_hits,
            "null_mean_hits": round(float(np.mean(perm_hits)), 2),
            "perm_p_1000x": round(same_fol_p, 4),
        },
        "same_folio_all_balneo_labels_to_prose_any_stem": {
            "n_labels": len(bal_labels),
            "obs_hits": same_fol_any,
            "null_mean_hits": round(float(np.mean(perm_any)), 2),
            "perm_p_1000x": round(same_fol_any_p, 4),
        },
        "shared_stem_controlled_y_vs_edy_shift": {
            "n_shared_stems": len(shared_stems),
            "label_y_vs_edy": [sh_lab_y, sh_lab_e],
            "prose_y_vs_edy": [sh_pro_y, sh_pro_e],
            "fisher_or_y_over_edy_in_labels": round(float(or_shared), 3),
            "fisher_p": float(f"{p_shared:.3e}"),
            "odd_label_y_vs_edy": [odd_lab_y, odd_lab_e],
            "even_label_y_vs_edy": [evn_lab_y, evn_lab_e],
        },
        "zodiac_y_labels_matching_currierB_X_edy_pct": round(100.0 * zod_hit_cb_edy / max(len(zod_y_labs), 1), 2),
        "top_balneo_same_stem_label_y_vs_prose_edy_pairs": top_pairs[:12],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp570 (570-Exp Milestone): Balneo @Ln -y (n={n_by}) -> Balneo Prose X+edy={hit_edy_in_bal}/{n_by} ({out['balneo_y_labels_matching_balneo_prose_X_edy_pct']}%) "
          f"vs Pharma @Lf -y ({out['pharma_lf_y_labels_matching_balneo_prose_X_edy_pct']}%, OR={or_bal_vs_ph_edy:.2f}, p={p_bal_vs_ph_edy:.2e})")
    print(f"  Strict SHARED-STEM 2x2 (n={len(shared_stems)} stems): Label -y/-edy={sh_lab_y}/{sh_lab_e} vs Prose {sh_pro_y}/{sh_pro_e} -> OR={or_shared:.2f} (p={p_shared:.2e}) | Odd {odd_lab_y}/{odd_lab_e}, Even {evn_lab_y}/{evn_lab_e}")
    print(f"  Same-folio Balneo @Ln -y -> Prose X+edy: {same_fol_hits} vs null {np.mean(perm_hits):.2f} (p={same_fol_p:.4f}) | All-label same-folio stem: {same_fol_any} vs {np.mean(perm_any):.2f} (p={same_fol_any_p:.4f})")
    print("  Top concrete pairs (stem, lab_y, prose_edy):", [(p["stem"], p["label_y"], p["prose_edy"]) for p in top_pairs[:8]])
    return out


if __name__ == "__main__":
    run_exp570()
