#!/usr/bin/env python3
"""
Exp317: Double Dissociation Test — After Throwing Away Residual Spellings Completely, Do PURE
5-Slot Codes and 5-Slot Bigrams Show Within-Folio Paragraph Burstiness Inside Starred Recipes?

Exp316 proved that residual d=1 word variants INSIDE identical 5-slot cells have ZERO paragraph-level
burstiness (+0.15pp all, +0.30pp Quire-20, p=0.38).

Now we test the exact complement: replace every word with its PURE 5-slot signature (zero residual
spelling!) and measure whether pure 5-slot unigrams and 5-slot bigrams burst within individual
paragraphs of the SAME folio, compared against 1,000x within-folio line-to-paragraph permutations!
Benchmarked head-to-head against Real Medieval Latin (Celsus De Medicina).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp316_residual_id_burstiness_and_local_topic_vs_latin import _latin_5slot

OUT_JSON = ROOT / "results" / "exp317_5slot_sequence_phrase_burstiness_within_recipes.json"


def _within_folio_para_burstiness(
    folio_lines: dict[str, list[tuple[int, list]]],
    mode: str = "unigram",
    n_perm: int = 1000,
    seed: int = 317,
) -> dict:
    """folio_lines: folio -> list of (para_id, [slot_codes]).
    Computes mean within-paragraph repeat rate (excluding same-line pairs so line-level artifacts
    cannot inflate it!) across multi-paragraph folios, compared against 1,000x shuffles of
    paragraph labels across lines WITHIN each folio!"""
    # Precompute per-line item Counters
    active_folios = {}
    for f, lines in folio_lines.items():
        pids = {p for p, _ in lines}
        if len(pids) < 2 or len(lines) < 4:
            continue
        line_cnts = []
        for p, seq in lines:
            if mode == "unigram":
                items = seq
            else:
                items = list(zip(seq, seq[1:]))
            line_cnts.append((p, Counter(items), len(items)))
        active_folios[f] = line_cnts

    def _cross_line_same_para_rate(fmap: dict) -> float:
        matches = 0
        pairs = 0
        for line_cnts in fmap.values():
            by_p = defaultdict(list)
            for p, cnt, n in line_cnts:
                by_p[p].append((cnt, n))
            for grp in by_p.values():
                if len(grp) < 2:
                    continue
                # Sum cross-line matches inside this paragraph
                # sum_{i<j} sum_x c_i(x)*c_j(x) = 0.5 * (sum_x (sum_i c_i(x))^2 - sum_i sum_x c_i(x)^2)
                tot_c = Counter()
                tot_n = 0
                sum_sq_n = 0
                sum_sq_c = 0
                for cnt, n in grp:
                    tot_n += n
                    sum_sq_n += n * n
                    for k, v in cnt.items():
                        tot_c[k] += v
                        sum_sq_c += v * v
                pairs += (tot_n * tot_n - sum_sq_n) // 2
                matches += (sum(v * v for v in tot_c.values()) - sum_sq_c) // 2
        return matches / max(1, pairs)

    obs = _cross_line_same_para_rate(active_folios)
    rng = random.Random(seed)
    nulls = []
    for _ in range(n_perm):
        shuf_map = {}
        for f, line_cnts in active_folios.items():
            pids = [p for p, _, _ in line_cnts]
            rng.shuffle(pids)
            shuf_map[f] = [(p2, cnt, n) for p2, (_, cnt, n) in zip(pids, line_cnts)]
        nulls.append(_cross_line_same_para_rate(shuf_map))

    mu = float(np.mean(nulls))
    sd = float(np.std(nulls)) + 1e-12
    z = (obs - mu) / sd
    p = (sum(1 for v in nulls if v >= obs) + 1) / (n_perm + 1)
    return {
        "n_folios": len(active_folios),
        "obs_cross_line_same_para_rate": round(float(obs), 5),
        "null_mean_rate": round(float(mu), 5),
        "fold": round(float(obs / max(mu, 1e-12)), 3),
        "perm_z": round(float(z), 2),
        "perm_p": float(p),
    }


def run_exp317() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect per-folio lines with pure 5-slot signatures
    fl_all, fl_q20, fl_curB, fl_curA = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    # Also collect raw words for direct comparison
    fl_q20_raw = defaultdict(list)

    pid = 0
    prev_f = None
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        if ln.is_para_start_line or ln.folio != prev_f:
            pid += 1
            prev_f = ln.folio
        sigs = [tuple(sorted(_extract_5slots(t.word, sub_map))) for t in ln.tokens]
        raws = [t.word for t in ln.tokens]
        if not sigs:
            continue
        fl_all[ln.folio].append((pid, sigs))
        if ln.language == "A":
            fl_curA[ln.folio].append((pid, sigs))
        elif ln.language == "B":
            fl_curB[ln.folio].append((pid, sigs))
        if ln.section == "S":
            fl_q20[ln.folio].append((pid, sigs))
            fl_q20_raw[ln.folio].append((pid, raws))

    # Real Medieval Latin (Celsus) matched pseudo-folios (320 words/folio, 5 paras/folio, 8 words/line)
    celsus_words = [w.strip().lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if len(w.strip()) >= 3]
    fl_cel = defaultdict(list)
    for l_idx in range(0, min(36000, len(celsus_words)) - 8, 8):
        f = f"CEL_{l_idx // 320:03d}"
        p = l_idx // 64
        fl_cel[f].append((p, [_latin_5slot(w) for w in celsus_words[l_idx:l_idx + 8]]))

    results = {
        "MS408_All_Pure5Slot_Unigram": _within_folio_para_burstiness(fl_all, "unigram", seed=3171),
        "MS408_All_Pure5Slot_Bigram": _within_folio_para_burstiness(fl_all, "bigram", seed=3172),
        "MS408_Quire20_Pure5Slot_Unigram": _within_folio_para_burstiness(fl_q20, "unigram", seed=3173),
        "MS408_Quire20_Pure5Slot_Bigram": _within_folio_para_burstiness(fl_q20, "bigram", seed=3174),
        "MS408_Quire20_RawWord_Unigram": _within_folio_para_burstiness(fl_q20_raw, "unigram", seed=3175),
        "MS408_CurrierA_Pure5Slot_Unigram": _within_folio_para_burstiness(fl_curA, "unigram", seed=3176),
        "MS408_CurrierB_Pure5Slot_Unigram": _within_folio_para_burstiness(fl_curB, "unigram", seed=3177),
        "Real_Latin_Celsus_5Slot_Unigram": _within_folio_para_burstiness(fl_cel, "unigram", seed=3178),
    }

    out = {
        "experiment": "Exp317_5Slot_Sequence_Phrase_Burstiness_Within_Recipes",
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp317 DONE -> {OUT_JSON.name}")
    for k, v in results.items():
        print(f"  {k:34s}: obs={v['obs_cross_line_same_para_rate']:.5f} vs null={v['null_mean_rate']:.5f} ({v['fold']:.3f}x, z={v['perm_z']:+5.2f}, p={v['perm_p']:.4f})")
    return out


if __name__ == "__main__":
    run_exp317()
