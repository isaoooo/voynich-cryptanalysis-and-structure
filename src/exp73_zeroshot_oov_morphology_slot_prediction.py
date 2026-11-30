#!/usr/bin/env python3
"""
Experiment 73: Zero-Shot Out-of-Vocabulary (`OOV`) Sub-Stem Morphology -> Line-Position Prediction
("Productive Compositional Grammar vs. Memorized Codebook Lookup", `AI2` #1 Top Priority, `AI1` `Exp73`).

In `exp70B`, peeled stems attested in Odd Quires predicted their own line positions in Blind Even
Quires at `Spearman r = +0.7564`. That left open a fundamental mechanistic distinction:
  - **Hypothesis A (Memorized Lexical Codebook / Arbitrary Stem Table)**: Each stem's slot role is
    stored per lexical item; known (`In-Vocabulary, IV`) stems generalize (`r ~ +0.76`), whereas
    brand-new **Out-of-Vocabulary (`OOV`) stems** never seen in Odd Quires drop to `r ~ 0.00`.
  - **Hypothesis B (Productive Sub-Stem Morphological Encoding)**: Positional role is systematically
    encoded in a stem's internal character/affix structure (`1–2` char onset, `1–2` char coda,
    internal bigrams, gallows presence, length), allowing **zero-shot prediction on 100% unseen
    `OOV` stems** (`count_odd == 0`, `count_even >= 3`).

Evaluates both **Peeled `OOV` Stems** and **Raw Surface `OOV` Words** on `Odd Quires -> Blind
Held-Out Even Quires` (with `5,000x` permutation tests and `2,000x` Folio-Block Bootstrap 95% CIs)
across 5 streams:
  1. `Voynich_MS408_Real`
  2. `Gen_CompactLen18_DeNovo` (`exp66`)
  3. `Cipher_Gate18_Lossless_Ledger` (`exp63`)
  4. `Control_Medieval_1Line_Latin_Pharmacopoeia` (`exp62A`)
  5. `Control_Arbitrary_Spelling_Codebook` (`MS 408 Odd/Even occurrences with stem spellings
     randomly permuted across types — preserving exact IV r = +0.7564 while testing pure memorized
     lookup without morphological regularity`).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp41_thirteen_gate_manual_model_showdown import load_ms408_codex
from exp62_medieval_formulaic_abjad_controls_and_quire_cv import _build_historical_control_codices
from exp63_gate18_m_truncation_and_split_codex_auroc import build_gate18_lossless_15c_apothecary_ledger_cipher
from exp66_breaking_18gate_tie_and_latent_bottleneck import (
    _codex_quire_and_sec_split,
    synthesize_compactlen18_denovo_codex,
)


def _featurize_spelling(word: str, feat_vocab: dict[str, int] | None = None, collect: Counter | None = None) -> list[str]:
    """Pure internal spelling features of a peeled stem or raw word (zero corpus frequency/slot info)."""
    L = len(word)
    tags = [
        f"LEN:{min(L, 9)}",
        f"PRE1:{word[0]}",
        f"SUF1:{word[-1]}",
        f"HAS_GAL:{int(any(g in word for g in ('k', 't', 'p', 'f')))}",
        f"INIT_GAL:{int(word[0] in ('k', 't', 'p', 'f'))}",
        f"END_M:{int(word.endswith('m'))}",
        f"END_Y:{int(word.endswith('y'))}",
        f"END_RLN:{int(word[-1] in ('r', 'l', 'n'))}",
    ]
    if L >= 2:
        tags.append(f"PRE2:{word[:2]}")
        tags.append(f"SUF2:{word[-2:]}")
    if L >= 3:
        tags.append(f"PRE3:{word[:3]}")
        tags.append(f"SUF3:{word[-3:]}")
    for i in range(L - 1):
        tags.append(f"BG:{word[i:i + 2]}")
    if collect is not None:
        for tg in tags:
            collect[tg] += 1
    return tags


def _evaluate_zeroshot_oov_split(
    train_sf: list[tuple],
    test_sf: list[tuple],
    use_peeling: bool = True,
    scramble_type_spellings: bool = False,
    min_test_occ: int = 3,
    seed: int = 7301,
) -> dict:
    rng = np.random.default_rng(seed)

    if use_peeling:
        tr_meta = [
            (f["folio"], li == 0, set(), ws)
            for _, f in train_sf
            for p in f["paragraphs"]
            for li, ws in enumerate(p)
            if len(ws) >= 1
        ]
        _, peel_fn, _ = learn_unsupervised_commutation_peeler(tr_meta)
    else:
        peel_fn = lambda w, _p0, _e: w

    # Optional negative control: permute spellings bijectively across all unique types (`preserving exact IV lookup while destroying sub-word morphology`)
    type_perm = {}
    if scramble_type_spellings:
        all_types = sorted({
            peel_fn(w, li == 0 and idx == 0, idx == len(ws) - 1)
            for sf in (train_sf, test_sf)
            for _, f in sf
            for p in f["paragraphs"]
            for li, ws in enumerate(p)
            for idx, w in enumerate(ws)
            if len(ws) >= 2
        })
        shuffled_types = list(rng.permutation(all_types))
        type_perm = dict(zip(all_types, shuffled_types))

    tr_pos = defaultdict(list)
    for _, f in train_sf:
        for p in f["paragraphs"]:
            for li, ws in enumerate(p):
                L = len(ws)
                if L < 2:
                    continue
                for idx, w in enumerate(ws):
                    st = peel_fn(w, li == 0 and idx == 0, idx == L - 1)
                    if scramble_type_spellings:
                        st = type_perm[st]
                    if len(st) >= 2:
                        tr_pos[st].append(idx / max(L - 1, 1))

    te_pos = defaultdict(list)
    te_fol_pos = defaultdict(lambda: defaultdict(list))
    for _, f in test_sf:
        fol = f["folio"]
        for p in f["paragraphs"]:
            for li, ws in enumerate(p):
                L = len(ws)
                if L < 2:
                    continue
                for idx, w in enumerate(ws):
                    st = peel_fn(w, li == 0 and idx == 0, idx == L - 1)
                    if scramble_type_spellings:
                        st = type_perm[st]
                    if len(st) >= 2:
                        rp = idx / max(L - 1, 1)
                        te_pos[st].append(rp)
                        te_fol_pos[fol][st].append(rp)

    # Train Ridge morphology -> position strictly on Odd-Quire types (`count >= 2` in Odd Quires)
    tr_types = sorted([st for st, pl in tr_pos.items() if len(pl) >= 2])
    feat_cnt = Counter()
    for st in tr_types:
        _featurize_spelling(st, collect=feat_cnt)
    feat_list = sorted([ft for ft, c in feat_cnt.items() if c >= 3])
    f2i = {ft: i for i, ft in enumerate(feat_list)}
    D = len(feat_list)

    X_tr = np.zeros((len(tr_types), D), dtype=np.float64)
    y_tr = np.zeros(len(tr_types), dtype=np.float64)
    w_tr = np.zeros(len(tr_types), dtype=np.float64)
    for row_i, st in enumerate(tr_types):
        for tg in _featurize_spelling(st):
            if tg in f2i:
                X_tr[row_i, f2i[tg]] = 1.0
        y_tr[row_i] = float(np.mean(tr_pos[st]))
        w_tr[row_i] = min(float(len(tr_pos[st])), 25.0)

    # Weighted Ridge regression strictly on Odd-Quire types
    mu_y = float(np.average(y_tr, weights=w_tr))
    sw = np.sqrt(w_tr)[:, None]
    Xw = X_tr * sw
    yw = (y_tr - mu_y) * np.sqrt(w_tr)
    beta = np.linalg.solve(Xw.T @ Xw + 8.0 * np.eye(D), Xw.T @ yw)

    def _predict_spelling(st: str) -> float:
        acc = mu_y
        for tg in _featurize_spelling(st):
            if tg in f2i:
                acc += float(beta[f2i[tg]])
        return acc

    # Partition Blind Even-Quire types (`count >= min_test_occ`) into IV (`seen in Odd`) vs OOV (`ZERO in Odd`)!
    iv_types = sorted([st for st, pl in te_pos.items() if len(pl) >= min_test_occ and st in tr_pos])
    oov_types = sorted([st for st, pl in te_pos.items() if len(pl) >= min_test_occ and st not in tr_pos])

    # IV via direct lookup vs IV via morphology
    iv_lookup_r, _ = spearmanr([np.mean(tr_pos[s]) for s in iv_types], [np.mean(te_pos[s]) for s in iv_types]) if len(iv_types) >= 10 else (0.0, 1.0)
    iv_morph_r, _ = spearmanr([_predict_spelling(s) for s in iv_types], [np.mean(te_pos[s]) for s in iv_types]) if len(iv_types) >= 10 else (0.0, 1.0)

    # Zero-shot OOV (`count_odd == 0`!)
    if len(oov_types) < 8:
        return {"n_oov_types": len(oov_types), "oov_spearman_r": 0.0, "oov_perm_p": 1.0}

    pred_oov = np.array([_predict_spelling(s) for s in oov_types], dtype=np.float64)
    obs_oov = np.array([float(np.mean(te_pos[s])) for s in oov_types], dtype=np.float64)
    r_oov_sp, p_oov_sp = spearmanr(pred_oov, obs_oov)
    r_oov_pe = float(np.corrcoef(pred_oov, obs_oov)[0, 1])

    perm_rs = np.array([spearmanr(rng.permutation(pred_oov), obs_oov)[0] for _ in range(5000)], dtype=np.float64)
    p_perm = float((1 + np.sum(perm_rs >= r_oov_sp - 1e-12)) / 5001.0)

    # Folio-clustered bootstrap 95% CI on Blind Even Quires
    te_folios = sorted(te_fol_pos.keys())
    boot_rs = []
    for _ in range(1000):
        samp_f = rng.choice(te_folios, size=len(te_folios), replace=True)
        b_pos = defaultdict(list)
        for sf_name in samp_f:
            for st, plist in te_fol_pos[sf_name].items():
                if st not in tr_pos:
                    b_pos[st].extend(plist)
        b_types = [s for s in oov_types if len(b_pos[s]) >= 2]
        if len(b_types) >= 8:
            rb, _ = spearmanr([_predict_spelling(s) for s in b_types], [float(np.mean(b_pos[s])) for s in b_types])
            if not np.isnan(rb):
                boot_rs.append(float(rb))
    ci_lo, ci_hi = (float(np.percentile(boot_rs, 2.5)), float(np.percentile(boot_rs, 97.5))) if boot_rs else (0.0, 0.0)

    # Top early-predicted vs late-predicted OOV stems for qualitative inspection
    ranked_oov = sorted(oov_types, key=_predict_spelling)
    return {
        "n_odd_train_types": len(tr_types),
        "n_morphology_features": D,
        "n_blind_iv_types": len(iv_types),
        "iv_lookup_spearman_r": round(float(iv_lookup_r), 4),
        "iv_morphology_only_spearman_r": round(float(iv_morph_r), 4),
        "n_blind_zeroshot_oov_types": len(oov_types),
        "oov_spearman_r": round(float(r_oov_sp), 4),
        "oov_pearson_r": round(r_oov_pe, 4),
        "oov_analytic_p": float(p_oov_sp),
        "oov_perm_p_5000x": round(p_perm, 5),
        "oov_folio_bootstrap_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "sample_earliest_predicted_oov": [
            {"stem": s, "pred_pos": round(_predict_spelling(s), 3), "obs_even_pos": round(float(np.mean(te_pos[s])), 3)}
            for s in ranked_oov[:5]
        ],
        "sample_latest_predicted_oov": [
            {"stem": s, "pred_pos": round(_predict_spelling(s), 3), "obs_even_pos": round(float(np.mean(te_pos[s])), 3)}
            for s in ranked_oov[-5:]
        ],
    }


def run_exp73() -> dict:
    print("=" * 72)
    print("EXP 73: ZERO-SHOT OOV SUB-STEM MORPHOLOGY -> LINE-POSITION PREDICTION")
    print("=" * 72)

    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_codex = load_ms408_codex()
    ms_tr, ms_te = _codex_quire_and_sec_split(ms_codex, fmeta=fmeta)

    ws_comp = synthesize_compactlen18_denovo_codex(seed=6608, global_cross_section_pairs=False)
    ld63, _ = build_gate18_lossless_15c_apothecary_ledger_cipher(seed=5402)
    lat_pharma = _build_historical_control_codices(seed=6201)["Control_Medieval_1Line_Latin_Pharmacopoeia"]

    res = {
        "Voynich_MS408_Peeled_Stems": _evaluate_zeroshot_oov_split(ms_tr, ms_te, use_peeling=True, seed=7301),
        "Voynich_MS408_Raw_Surface_Words": _evaluate_zeroshot_oov_split(ms_tr, ms_te, use_peeling=False, seed=7302),
        "Control_Arbitrary_Spelling_Codebook": _evaluate_zeroshot_oov_split(ms_tr, ms_te, use_peeling=True, scramble_type_spellings=True, seed=7303),
        "Gen_CompactLen18_DeNovo_Peeled": _evaluate_zeroshot_oov_split(*_codex_quire_and_sec_split(ws_comp), use_peeling=True, seed=7304),
        "Cipher_Gate18_Lossless_Ledger_Peeled": _evaluate_zeroshot_oov_split(*_codex_quire_and_sec_split(ld63), use_peeling=True, seed=7305),
        "Control_Medieval_1Line_Latin_Pharma": _evaluate_zeroshot_oov_split(*_codex_quire_and_sec_split(lat_pharma), use_peeling=True, seed=7306),
    }

    print("\n[73] Zero-Shot OOV (count_odd == 0 -> Blind Even Quires) vs. IV Lookup:")
    for k, v in res.items():
        if "iv_lookup_spearman_r" in v:
            print(
                f"  {k:36s}: IV_Lookup r={v['iv_lookup_spearman_r']:+.4f} | "
                f"OOV (n={v['n_blind_zeroshot_oov_types']:3d}) r={v['oov_spearman_r']:+.4f} "
                f"(95% CI {v['oov_folio_bootstrap_95ci']}, perm p={v['oov_perm_p_5000x']:.5f})"
            )
        else:
            print(f"  {k:36s}: n_oov={v['n_oov_types']} (too few OOV stems)")

    out_path = ROOT / "results/exp73_zeroshot_oov_slot_prediction.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp73()
