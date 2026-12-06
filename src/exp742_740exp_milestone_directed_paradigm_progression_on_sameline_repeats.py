#!/usr/bin/env python3
"""
Exp742 (Core Bet — 740-Experiment Milestone): Directed Affix-Progression Audit on
Same-Line Exact Stem Repeats (MS 408 vs Latin vs Hoax6)
=================================================================================
Exp738 proved 80-89% of MS 408's same-line exact stem repetitions carry DIFFERENT affixes
(e.g., chedy...chey, qokain...okaiin). Are those same-line (Affix_1 -> Affix_2) transitions
DIRECTED (asymmetric grammatical/paradigm progression A->B != B->A that replicates blind
Odd->Even), OR symmetric / order-free? Compared directly against authentic Latin (Macer &
Apicius same-stem pairs) and Hoax6_DiagramAware!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps
from exp724_24_bridge_hubs_vs_medieval_latin_materia_medica_structure import lat_stem
from exp736_1line_structured_latin_record_vs_diagram_aware_hoax_showdown import gen_hoax6_diagram_aware


def ms_coarse_affix(w: str) -> str:
    pr, _, sf = split_morph(w)
    if pr.startswith("qo"):
        return "P_qo"
    if sf in ("edy", "ey", "dy"):
        return "S_edy"
    if sf in ("aiin", "ain", "in", "n"):
        return "S_in"
    if sf in ("al", "ol", "ar", "or", "l", "r"):
        return "S_liq"
    if w.endswith("y"):
        return "S_y"
    return "OTHER"


def lat_coarse_affix(w: str) -> str:
    wl = "".join(c for c in w.lower() if c.isalpha())
    st = lat_stem(wl)
    sf = wl[len(st):]
    if sf in ("us", "a", "um"):
        return "NOM_ACC"
    if sf in ("is", "ae", "i", "orum", "arum"):
        return "GEN_DAT"
    if sf in ("o", "e", "ibus"):
        return "ABL"
    if sf in ("t", "nt", "tur", "tis"):
        return "VERB"
    return "OTHER"


def pipe_coarse_affix(w: str) -> str:
    parts = w.split("|")
    pr, sf = (parts[0], parts[2]) if len(parts) == 3 else ("", "")
    if pr.startswith("qo"):
        return "P_qo"
    if sf in ("edy", "ey", "dy"):
        return "S_edy"
    if sf in ("aiin", "ain", "in", "n"):
        return "S_in"
    if sf in ("al", "ol", "ar", "or", "l", "r"):
        return "S_liq"
    if sf == "y":
        return "S_y"
    return "OTHER"


def eval_directed_sameline_affix(name: str, lines_sa: list[list[tuple[str, str]]], n_shuf: int = 100, seed: int = 742) -> dict:
    rng = np.random.default_rng(seed)

    def asym_score(lns: list[list[tuple[str, str]]]) -> tuple[float, Counter]:
        c = Counter()
        for ln in lns:
            L = len(ln)
            for i in range(L):
                si, ai = ln[i]
                for j in range(i + 1, L):
                    sj, aj = ln[j]
                    if si == sj and ai != aj:
                        c[(ai, aj)] += 1
        # Total L1 asymmetry across unordered affix pairs {a, b}
        pairs = sorted({(min(a, b), max(a, b)) for (a, b) in c})
        tot = sum(c.values())
        if tot == 0:
            return 0.0, c
        num = sum(abs(c[(a, b)] - c[(b, a)]) for a, b in pairs)
        return float(100.0 * num / tot), c

    obs_asym, obs_c = asym_score(lines_sa)
    # Within-line shuffle null (preserves exact multiset of (stem, affix) on every line!)
    nulls = []
    for _ in range(n_shuf):
        sh_lns = []
        for ln in lines_sa:
            cp = list(ln)
            rng.shuffle(cp)
            sh_lns.append(cp)
        a_s, _ = asym_score(sh_lns)
        nulls.append(a_s)

    mu, sd = float(np.mean(nulls)), float(np.std(nulls))
    z = (obs_asym - mu) / sd if sd > 1e-12 else 0.0
    p = (sum(1 for x in nulls if x >= obs_asym) + 1) / (n_shuf + 1)

    # Blind Odd->Even replication of signed skew (N(a->b) - N(b->a)) / (N(a->b) + N(b->a))
    odd_lns = [ln for i, ln in enumerate(lines_sa) if i % 2 == 0]
    evn_lns = [ln for i, ln in enumerate(lines_sa) if i % 2 == 1]
    _, co = asym_score(odd_lns)
    _, ce = asym_score(evn_lns)
    upairs = sorted({(min(a, b), max(a, b)) for (a, b) in (set(co) | set(ce)) if (co[(a, b)] + co[(b, a)] >= 5) and (ce[(a, b)] + ce[(b, a)] >= 5)})
    if len(upairs) >= 4:
        so = [(co[(a, b)] - co[(b, a)]) / (co[(a, b)] + co[(b, a)]) for a, b in upairs]
        se = [(ce[(a, b)] - ce[(b, a)]) / (ce[(a, b)] + ce[(b, a)]) for a, b in upairs]
        oe_r, oe_p = spearmanr(so, se)
    else:
        oe_r, oe_p = 0.0, 1.0

    # Top-3 most asymmetric directed transitions
    up_all = sorted({(min(a, b), max(a, b)) for (a, b) in obs_c if obs_c[(a, b)] + obs_c[(b, a)] >= 15})
    top3 = sorted(
        [
            {
                "dir": f"{a}->{b}" if obs_c[(a, b)] >= obs_c[(b, a)] else f"{b}->{a}",
                "fwd": max(obs_c[(a, b)], obs_c[(b, a)]),
                "rev": min(obs_c[(a, b)], obs_c[(b, a)]),
                "ratio": round(max(obs_c[(a, b)], obs_c[(b, a)]) / max(min(obs_c[(a, b)], obs_c[(b, a)]), 1), 2),
            }
            for a, b in up_all
        ],
        key=lambda x: -x["ratio"],
    )[:3]

    print(
        f"  {name:20s} (n={sum(obs_c.values()):4d} pairs): Asym={obs_asym:5.1f}% vs null {mu:4.1f}% (z={z:+5.2f}, p={p:.4f}) | "
        f"O->E skew r={oe_r:+.3f} (p={oe_p:.2e}, k={len(upairs)}) | top={top3[0]['dir'] if top3 else '-'} ({top3[0]['ratio'] if top3 else 0}x)"
    )
    return {
        "name": name,
        "n_diff_affix_repeat_pairs": int(sum(obs_c.values())),
        "obs_asym_pct": round(obs_asym, 2),
        "null_asym_pct": round(mu, 2),
        "asym_z": round(float(z), 2),
        "asym_p": round(float(p), 4),
        "oe_skew_k": len(upairs),
        "oe_skew_r": round(float(oe_r), 4),
        "oe_skew_p": float(oe_p),
        "top3_directed": top3,
    }


def run_exp742() -> dict:
    print("=== Exp742 (740-Exp Milestone): Directed Affix Progression on Same-Line Stem Repeats ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    msB_sa, msA_sa = [], []
    for _, fol, toks, seps in recs:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) < 5:
            continue
        sa = [(ms_split(w)[0], ms_coarse_affix(w)) for w in ws[1:-1]]
        d = fol_dial.get(fol)
        if d == "B":
            msB_sa.append(sa)
        elif d == "A":
            msA_sa.append(sa)

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    ap_sa = [[(lat_stem(w), lat_coarse_affix(w)) for w in ln[1:-1] if len(lat_stem(w)) >= 2] for ln in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"] if len(ln) >= 5]
    ma_sa = [[(lat_stem(w), lat_coarse_affix(w)) for w in ln[1:-1] if len(lat_stem(w)) >= 2] for ln in lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"] if len(ln) >= 5]

    h6_lns, _, _ = gen_hoax6_diagram_aware(n_lines=1800, seed=7429)
    h6_sa = [[(w.split("|")[1], pipe_coarse_affix(w)) for w in ln[1:-1]] for ln in h6_lns if len(ln) >= 5]

    rB = eval_directed_sameline_affix("MS408_Currier_B", msB_sa, n_shuf=100, seed=7421)
    rA = eval_directed_sameline_affix("MS408_Currier_A", msA_sa, n_shuf=100, seed=7422)
    rAp = eval_directed_sameline_affix("Latin_Apicius", ap_sa, n_shuf=100, seed=7423)
    rMa = eval_directed_sameline_affix("Latin_Macer", ma_sa, n_shuf=100, seed=7424)
    rH6 = eval_directed_sameline_affix("Hoax6_DiagramAware", h6_sa, n_shuf=100, seed=7425)

    out = {
        "experiment": "Exp742_740Exp_Milestone_Directed_Paradigm_Progression_on_SameLine_Repeats",
        "milestone": "740-Experiment Milestone",
        "systems": [rB, rA, rAp, rMa, rH6],
        "summary": {
            "curB_asym_pct": rB["obs_asym_pct"],
            "curB_asym_z": rB["asym_z"],
            "curB_asym_p": rB["asym_p"],
            "curB_oe_skew_r": rB["oe_skew_r"],
            "curB_oe_skew_p": rB["oe_skew_p"],
            "curA_asym_z": rA["asym_z"],
            "hoax6_asym_z": rH6["asym_z"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp742_740exp_milestone_directed_paradigm_progression_on_sameline_repeats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp742()
