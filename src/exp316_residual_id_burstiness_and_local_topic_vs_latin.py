#!/usr/bin/env python3
"""
Exp316: Within-Folio Local Burstiness of the Within-5-Slot Residual ID — MS 408 vs. Real Medieval Latin (Celsus).

Exp314 showed that even within a single scribe, the residual word inside an identical 5-slot
signature locks onto specific folios in Currier B (Scribe 2 z=+7.19, Scribe 3 z=+6.61).

Here we apply the strictest possible locality test: controlling SIMULTANEOUSLY for BOTH exact
folio f AND exact 5-slot signature sig!
  - If two tokens on the SAME folio f share the EXACT SAME 5-slot cell sig, are they MORE likely
    to be the EXACT SAME residual word when they occur in the SAME PARAGRAPH (or within |delta_line|<=1)
    vs. DIFFERENT paragraphs of that SAME folio?
  - Evaluated via 1,000x within-(folio, 5-slot-cell) paragraph-label permutations, and benchmarked
    head-to-head against Real Medieval Latin (Celsus De Medicina) under the identical 5-slot control!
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

OUT_JSON = ROOT / "results" / "exp316_residual_id_burstiness_and_local_topic_vs_latin.json"


def _local_burstiness_within_folio_and_5slot(
    records: list[tuple[str, int, tuple, str]],
    n_perm: int = 1000,
    seed: int = 316,
) -> dict:
    """records: list of (folio, para_id, sig, word).
    Strictly within each (folio, sig) stratum with >=2 distinct words and >=2 paragraphs,
    measure the same-word pair rate within the SAME paragraph vs. 1,000x shuffles of word
    identities across paragraphs of that SAME (folio, sig) stratum!"""
    by_fs = defaultdict(list)  # (folio, sig) -> list of (para_id, word)
    for f, pid, sig, w in records:
        by_fs[(f, sig)].append((pid, w))

    active = {}
    for k, pw_list in by_fs.items():
        if len(pw_list) >= 4 and len({w for _, w in pw_list}) >= 2 and len({p for p, _ in pw_list}) >= 2:
            active[k] = pw_list

    def _same_para_word_rate(amap: dict) -> tuple[int, int]:
        same_w = 0
        tot_p = 0
        for pw_list in amap.values():
            by_p = defaultdict(Counter)
            for p, w in pw_list:
                by_p[p][w] += 1
            for cnts in by_p.values():
                n = sum(cnts.values())
                if n >= 2:
                    tot_p += n * (n - 1) // 2
                    same_w += sum(c * (c - 1) // 2 for c in cnts.values())
        return same_w, tot_p

    obs_same, obs_tot = _same_para_word_rate(active)
    obs_rate = obs_same / max(1, obs_tot)

    rng = random.Random(seed)
    null_rates = []
    fs_paras = {k: [p for p, _ in pw] for k, pw in active.items()}
    fs_words = {k: [w for _, w in pw] for k, pw in active.items()}
    for _ in range(n_perm):
        sh_same = 0
        for k, plist in fs_paras.items():
            wlist = list(fs_words[k])
            rng.shuffle(wlist)
            by_p = defaultdict(Counter)
            for p, w in zip(plist, wlist):
                by_p[p][w] += 1
            for cnts in by_p.values():
                sh_same += sum(c * (c - 1) // 2 for c in cnts.values())
        null_rates.append(sh_same / max(1, obs_tot))

    mu = float(np.mean(null_rates))
    sd = float(np.std(null_rates)) + 1e-12
    z = (obs_rate - mu) / sd
    p = (sum(1 for v in null_rates if v >= obs_rate) + 1) / (n_perm + 1)
    return {
        "n_active_folio_5slot_strata": len(active),
        "n_same_para_pairs": int(obs_tot),
        "obs_same_word_rate": round(float(obs_rate), 4),
        "null_same_word_rate": round(float(mu), 4),
        "excess_pp": round(float((obs_rate - mu) * 100.0), 2),
        "fold": round(float(obs_rate / max(mu, 1e-9)), 3),
        "perm_z": round(float(z), 2),
        "perm_p": float(p),
    }


def _latin_5slot(w: str) -> tuple:
    pref = w[:2]
    suf = w[-2:]
    core = w[2:-2] if len(w) > 4 else w[1:-1]
    h = core[0] if (core and core[0] in "ktpf") else "H0"
    rf = core[-1] if core else w[-1]
    v = next((ch for ch in core if ch in "aeiou"), "NONE")
    return (pref, h, v, rf, suf)


def run_exp316() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. MS 408: Build (folio, para_id, sig, word) for @P prose (All, Currier A, Currier B, Quire-20 S)
    all_recs, curA_recs, curB_recs, q20_recs = [], [], [], []
    para_id = 0
    prev_f = None
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        if ln.is_para_start_line or ln.folio != prev_f:
            para_id += 1
            prev_f = ln.folio
        for t in ln.tokens:
            sig = tuple(sorted(_extract_5slots(t.word, sub_map)))
            rec = (ln.folio, para_id, sig, t.word)
            all_recs.append(rec)
            if ln.language == "A":
                curA_recs.append(rec)
            elif ln.language == "B":
                curB_recs.append(rec)
            if ln.section == "S":
                q20_recs.append(rec)

    res_all = _local_burstiness_within_folio_and_5slot(all_recs, seed=3161)
    res_curA = _local_burstiness_within_folio_and_5slot(curA_recs, seed=3162)
    res_curB = _local_burstiness_within_folio_and_5slot(curB_recs, seed=3163)
    res_q20 = _local_burstiness_within_folio_and_5slot(q20_recs, seed=3164)

    # 2. Real Medieval Latin (Celsus De Medicina) matched pseudo-folios (320 words/folio, 64 words/para = 5 paras/folio)
    celsus_words = [w.strip().lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if len(w.strip()) >= 3]
    celsus_recs = []
    for idx, w in enumerate(celsus_words[:36000]):
        f = f"CEL_{idx // 320:03d}"
        pid = idx // 64
        celsus_recs.append((f, pid, _latin_5slot(w), w))
    res_celsus = _local_burstiness_within_folio_and_5slot(celsus_recs, seed=3165)

    out = {
        "experiment": "Exp316_Residual_ID_Burstiness_And_Local_Topic_Vs_Latin",
        "MS408_All_Prose_WithinFolio_Within5Slot": res_all,
        "MS408_CurrierA_WithinFolio_Within5Slot": res_curA,
        "MS408_CurrierB_WithinFolio_Within5Slot": res_curB,
        "MS408_Quire20_Recipes_WithinFolio_Within5Slot": res_q20,
        "Real_Medieval_Latin_Celsus_WithinFolio_Within5Slot": res_celsus,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp316 DONE -> {OUT_JSON.name}")
    for k in (
        "MS408_All_Prose_WithinFolio_Within5Slot",
        "MS408_CurrierA_WithinFolio_Within5Slot",
        "MS408_CurrierB_WithinFolio_Within5Slot",
        "MS408_Quire20_Recipes_WithinFolio_Within5Slot",
        "Real_Medieval_Latin_Celsus_WithinFolio_Within5Slot",
    ):
        v = out[k]
        print(f"  {k:50s}: obs={v['obs_same_word_rate']*100:5.2f}% vs null={v['null_same_word_rate']*100:5.2f}% ({v['excess_pp']:+5.2f}pp, z={v['perm_z']:+5.2f}, p={v['perm_p']:.4f})")
    return out


if __name__ == "__main__":
    run_exp316()
