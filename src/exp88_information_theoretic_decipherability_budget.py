#!/usr/bin/env python3
"""
Experiment 88: Information-Theoretic Decipherability & Multi-Cue Mutual Information Budget.

Quantifies — strictly out-of-sample on held-out text (`Odd -> Blind Even split`, eliminating
finite-sample plug-in entropy inflation) — how many **bits per token** of functional/semantic
class uncertainty are resolved by four distinct structural cues:
  1. `Cue1_Position`: line-slot bin (`0..4`) + paragraph-initial & line-final flags
  2. `Cue2_Affix_Frame`: detached prefix + suffix paradigm (without seeing the stem!)
  3. `Cue3_Bilateral_Context`: immediate `(prev_stem, next_stem)` neighbors (without seeing target token!)
  4. `Cue4_SubStem_Spelling`: internal character onset/coda/vowel-skeleton features (without stem ID lookup!)
  5. `Cue5_Joint_All_Four`: calibrated log-linear Naive Bayes fusion of Cues 1–4

Compared side-by-side across four corpora:
  - `Voynich_MS408_Real` (`5 Functional Roles R0..R4` AND `K=9 Fine Stem Clusters`)
  - `Celsus_DeMedicina_Latin` (`5 Procedural Medical Categories`)
  - `Macer_Floridus_11c_Herbal` (`5 Procedural Herbal Categories`)
  - `Cipher_Gate19_Productive_Ledger` (`5 Ground-Truth Roles`, `15 Sub-Guilds`, AND `300 Exact Concepts` —
    explicitly measuring the **unrecovered lexical residual in bits** absent bilingual cribs!).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp82_preregistered_relational_and_one_root_challenge import _classify_celsus_pharma_token
from exp87_blind_folio_structural_content_prediction import _fit_training_roles_and_k9


def _substem_tags(st: str) -> list[str]:
    if not st:
        return ["LEN_0"]
    tags = [f"ON1_{st[0]}", f"CD1_{st[-1]}", f"LEN_{min(len(st), 6)}"]
    if len(st) >= 2:
        tags.append(f"ON2_{st[:2]}")
        tags.append(f"CD2_{st[-2:]}")
    has_g = any(c in st for c in "ktpf")
    tags.append("GAL_1" if has_g else "GAL_0")
    return tags


def _cross_validated_mi_budget(
    train_seqs: list[list[tuple[str, str, str, int]]],
    test_seqs: list[list[tuple[str, str, str, int]]],
    n_classes: int,
    alpha: float = 1.5,
) -> dict:
    """
    Each item in a line sequence is `(raw_word, stem, affix_key, class_id)` where `0 <= class_id < n_classes`.
    Evaluates cross-validated `I_cv(Class ; Cue) = H_cross(Prior, Test) - CE(Model, Test)` in bits/token.
    Note: Cue4 (`SubStem_Spelling`) is evaluated without stem-identity lookup so it generalizes to OOV stems!
    """
    prior_cnt = np.ones(n_classes, dtype=np.float64) * alpha
    pos_cnt = defaultdict(lambda: np.ones(n_classes, dtype=np.float64) * alpha)
    aff_cnt = defaultdict(lambda: np.ones(n_classes, dtype=np.float64) * alpha)
    prev_cnt = defaultdict(lambda: np.ones(n_classes, dtype=np.float64) * alpha)
    next_cnt = defaultdict(lambda: np.ones(n_classes, dtype=np.float64) * alpha)
    sub_cnt = defaultdict(lambda: np.ones(n_classes, dtype=np.float64) * alpha)

    for seq in train_seqs:
        L = len(seq)
        for i, (_, st, aff, y) in enumerate(seq):
            if y < 0 or y >= n_classes:
                continue
            prior_cnt[y] += 1.0
            pbin = f"B{min(int(5 * i / max(L, 1)), 4)}_{int(i==0)}_{int(i==L-1)}"
            pos_cnt[pbin][y] += 1.0
            aff_cnt[aff][y] += 1.0
            pv = seq[i - 1][1] if i > 0 else "<BOS>"
            nx = seq[i + 1][1] if i < L - 1 else "<EOS>"
            prev_cnt[pv][y] += 1.0
            next_cnt[nx][y] += 1.0
            for tg in _substem_tags(st):
                sub_cnt[tg][y] += 1.0

    log_prior = np.log2(prior_cnt / prior_cnt.sum())

    def _log_cond(table, key):
        if key not in table:
            return log_prior
        v = table[key]
        return np.log2(v / v.sum())

    def _norm_logp(lp: np.ndarray) -> np.ndarray:
        m = np.max(lp)
        p = np.exp2(lp - m)
        return (lp - m) - np.log2(np.sum(p))

    ce_prior = 0.0
    ce_pos = 0.0
    ce_aff = 0.0
    ce_ctx = 0.0
    ce_sub = 0.0
    ce_joint = 0.0
    acc_joint = 0
    n_eval = 0

    # Fit 4 scalar cue weights on last 15% of training sequences (including single-cue corners -> guarantees monotonicity!)
    val_cut = max(int(0.85 * len(train_seqs)), 1)
    cand_grid = [
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 0.65, 0.0),
        (0.0, 0.0, 0.0, 0.65),
    ]
    for wp in (0.4, 0.8):
        for wa in (0.4, 0.9):
            for wc in (0.2, 0.5):
                for ws in (0.3, 0.7):
                    cand_grid.append((wp, wa, wc, ws))
    best_w = (0.8, 0.9, 0.4, 0.6)
    best_val_ce = 1e9
    for wp, wa, wc, ws in cand_grid:
        v_ce = 0.0
        v_n = 0
        for seq in train_seqs[val_cut:]:
            L = len(seq)
            for i, (_, st, aff, y) in enumerate(seq):
                if y < 0 or y >= n_classes:
                    continue
                pbin = f"B{min(int(5 * i / max(L, 1)), 4)}_{int(i==0)}_{int(i==L-1)}"
                pv = seq[i - 1][1] if i > 0 else "<BOS>"
                nx = seq[i + 1][1] if i < L - 1 else "<EOS>"
                lp_pos = _log_cond(pos_cnt, pbin) - log_prior
                lp_aff = _log_cond(aff_cnt, aff) - log_prior
                lp_ctx = (_log_cond(prev_cnt, pv) - log_prior) + (_log_cond(next_cnt, nx) - log_prior)
                tgs = _substem_tags(st)
                lp_sub = np.mean([_log_cond(sub_cnt, tg) - log_prior for tg in tgs], axis=0)
                lp_j = _norm_logp(log_prior + wp * lp_pos + wa * lp_aff + wc * lp_ctx + ws * lp_sub)
                v_ce -= float(lp_j[y])
                v_n += 1
        if v_n > 0 and v_ce / v_n < best_val_ce:
            best_val_ce = v_ce / v_n
            best_w = (wp, wa, wc, ws)

    wp_opt, wa_opt, wc_opt, ws_opt = best_w

    for seq in test_seqs:
        L = len(seq)
        for i, (_, st, aff, y) in enumerate(seq):
            if y < 0 or y >= n_classes:
                continue
            n_eval += 1
            pbin = f"B{min(int(5 * i / max(L, 1)), 4)}_{int(i==0)}_{int(i==L-1)}"
            pv = seq[i - 1][1] if i > 0 else "<BOS>"
            nx = seq[i + 1][1] if i < L - 1 else "<EOS>"

            lp_pos_only = _norm_logp(_log_cond(pos_cnt, pbin))
            lp_aff_only = _norm_logp(_log_cond(aff_cnt, aff))
            lp_ctx_only = _norm_logp(log_prior + 0.65 * ((_log_cond(prev_cnt, pv) - log_prior) + (_log_cond(next_cnt, nx) - log_prior)))
            tgs = _substem_tags(st)
            lp_sub_only = _norm_logp(log_prior + 0.65 * np.mean([_log_cond(sub_cnt, tg) - log_prior for tg in tgs], axis=0))

            lp_joint = _norm_logp(
                log_prior
                + wp_opt * (_log_cond(pos_cnt, pbin) - log_prior)
                + wa_opt * (_log_cond(aff_cnt, aff) - log_prior)
                + wc_opt * ((_log_cond(prev_cnt, pv) - log_prior) + (_log_cond(next_cnt, nx) - log_prior))
                + ws_opt * np.mean([_log_cond(sub_cnt, tg) - log_prior for tg in tgs], axis=0)
            )

            ce_prior -= float(log_prior[y])
            ce_pos -= float(lp_pos_only[y])
            ce_aff -= float(lp_aff_only[y])
            ce_ctx -= float(lp_ctx_only[y])
            ce_sub -= float(lp_sub_only[y])
            ce_joint -= float(lp_joint[y])
            if int(np.argmax(lp_joint)) == y:
                acc_joint += 1

    h0 = ce_prior / max(n_eval, 1)
    mi_pos = max(0.0, h0 - ce_pos / max(n_eval, 1))
    mi_aff = max(0.0, h0 - ce_aff / max(n_eval, 1))
    mi_ctx = max(0.0, h0 - ce_ctx / max(n_eval, 1))
    mi_sub = max(0.0, h0 - ce_sub / max(n_eval, 1))
    mi_jnt = max(0.0, h0 - ce_joint / max(n_eval, 1))
    resid_bits = ce_joint / max(n_eval, 1)

    return {
        "n_classes": n_classes,
        "n_blind_eval_tokens": n_eval,
        "prior_entropy_bits": round(h0, 4),
        "mi_position_bits": round(mi_pos, 4),
        "mi_affix_frame_bits": round(mi_aff, 4),
        "mi_bilateral_context_bits": round(mi_ctx, 4),
        "mi_substem_spelling_bits": round(mi_sub, 4),
        "mi_joint_all4_bits": round(mi_jnt, 4),
        "pct_class_entropy_resolved": round(100.0 * mi_jnt / max(h0, 1e-6), 2),
        "unrecovered_residual_bits": round(resid_bits, 4),
        "cue_redundancy_bits": round((mi_pos + mi_aff + mi_ctx + mi_sub) - mi_jnt, 4),
        "blind_top1_accuracy": round(acc_joint / max(n_eval, 1), 4),
    }


def _build_latin_tagged_seqs(words: list[str]) -> list[list[tuple[str, str, str, int]]]:
    seqs = []
    for i in range(0, len(words) - 9, 9):
        chunk = words[i : i + 9]
        row = []
        for j, w in enumerate(chunk):
            c = _classify_celsus_pharma_token(w)
            st = w[:-2] if len(w) >= 5 else w
            aff = (w[:2] if len(w) >= 4 else "_") + "+" + (w[-2:] if len(w) >= 3 else w)
            row.append((w, st, aff, c if c is not None else -1))
        seqs.append(row)
    return seqs


def run_exp88() -> dict:
    print("=" * 72)
    print("EXP 88: INFORMATION-THEORETIC DECIPHERABILITY & MULTI-CUE MI BUDGET")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}

    odd_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q") in odd_q]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_recs)
    odd_p = [(f, ps, ws) for f, ps, _, ws in odd_recs]
    role_map, k9_map, _ = _fit_training_roles_and_k9(odd_p, peel_odd)

    def _ms_seqs(is_odd: bool, target_dict: dict[str, int]):
        out = []
        for l in lines:
            if l.locus_class != "P" or len(l.tokens) < 3:
                continue
            q = fmeta.get(l.folio, {}).get("Q", "?")
            if q == "?" or ((q in odd_q) != is_odd):
                continue
            ws = [t.word for t in l.tokens]
            L = len(ws)
            row = []
            for j, w in enumerate(ws):
                st = peel_odd(w, bool(l.is_para_start_line and j == 0), j == L - 1)
                idx = w.find(st)
                aff = (w[:idx] + "+" + w[idx + len(st) :]) if idx >= 0 else "_"
                row.append((w, st, aff, target_dict.get(st, -1)))
            out.append(row)
        return out

    ms_r5_budget = _cross_validated_mi_budget(_ms_seqs(True, role_map), _ms_seqs(False, role_map), 5)
    ms_k9_budget = _cross_validated_mi_budget(_ms_seqs(True, k9_map), _ms_seqs(False, k9_map), 9)

    # Medieval Latin benchmarks (Celsus Book VI & Macer Floridus 11c)
    cel_ws = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split()[40000:68000]]
    cel_seqs = _build_latin_tagged_seqs(cel_ws)
    cel_budget = _cross_validated_mi_budget(cel_seqs[::2], cel_seqs[1::2], 5)

    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    mac_ws = med_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"]
    mac_seqs = _build_latin_tagged_seqs(mac_ws)
    mac_budget = _cross_validated_mi_budget(mac_seqs[::2], mac_seqs[1::2], 5)

    # Ground-truth Decipherability Hierarchy on Productive Gate-19 Slot-Ledger (`Role [5]` vs `Sub-Guild [20]` vs `Exact Concept`)
    from exp79_holdout_19gate_perplexity_and_productive_cipher import build_gate19_productive_lossless_slot_ledger
    cip_cdx, _, decode_fn = build_gate19_productive_lossless_slot_ledger(seed=5402, return_decoder=True)

    role_names = ("RUBRIC", "SUBSTANCE", "PREP", "QUALITY", "ORGAN")
    mod_names = ("I", "II", "III", "IV")
    # Build ground-truth concept vocabulary on non-particle content tokens
    all_cnames = Counter()
    for fol in cip_cdx:
        for p in fol["paragraphs"]:
            for ws in p:
                for pt in decode_fn(ws):
                    base_pt = pt.split("::")[0]
                    if any(rn in base_pt for rn in role_names):
                        all_cnames[base_pt] += 1
    top_concepts = [c for c, _ in all_cnames.most_common(300)]
    c_to_id = {c: i for i, c in enumerate(top_concepts)}

    cip_r5_tr, cip_r5_te = [], []
    cip_g20_tr, cip_g20_te = [], []
    cip_c300_tr, cip_c300_te = [], []

    for fi, fol in enumerate(cip_cdx):
        is_tr = (fi % 2 == 0)
        for p in fol["paragraphs"]:
            for ws in p:
                if len(ws) < 3:
                    continue
                pts = decode_fn(ws)
                r_row, g_row, c_row = [], [], []
                for w, pt in zip(ws, pts):
                    base_pt = pt.split("::")[0]
                    r_id = next((ri for ri, rn in enumerate(role_names) if rn in base_pt), -1)
                    m_tag = base_pt.split("_")[-1] if "_" in base_pt else ""
                    m_id = mod_names.index(m_tag) if m_tag in mod_names else 0
                    g_id = (r_id * 4 + m_id) if r_id >= 0 else -1
                    c_id = c_to_id.get(base_pt, -1)
                    st = w[1:-2] if len(w) >= 5 else w
                    aff = (w[:1] + "+" + w[-2:]) if len(w) >= 4 else "_"
                    r_row.append((w, st, aff, r_id))
                    g_row.append((w, st, aff, g_id))
                    c_row.append((w, st, aff, c_id))
                if is_tr:
                    cip_r5_tr.append(r_row); cip_g20_tr.append(g_row); cip_c300_tr.append(c_row)
                else:
                    cip_r5_te.append(r_row); cip_g20_te.append(g_row); cip_c300_te.append(c_row)

    cip_role_budget = _cross_validated_mi_budget(cip_r5_tr, cip_r5_te, 5)
    cip_guild_budget = _cross_validated_mi_budget(cip_g20_tr, cip_g20_te, 20)
    cip_concept_budget = _cross_validated_mi_budget(cip_c300_tr, cip_c300_te, len(top_concepts), alpha=0.2)

    budgets = {
        "Voynich_MS408_5Roles": ms_r5_budget,
        "Voynich_MS408_K9Clusters": ms_k9_budget,
        "Celsus_Latin_5Categories": cel_budget,
        "Macer_Floridus_11c_5Categories": mac_budget,
        "Gate19_Ledger_5Roles_GroundTruth": cip_role_budget,
        "Gate19_Ledger_20SubGuilds_GroundTruth": cip_guild_budget,
        "Gate19_Ledger_300ExactConcepts_GroundTruth": cip_concept_budget,
    }

    print("\n[88A] Out-of-Sample Multi-Cue Mutual Information Budget (bits/token):")
    for k, b in budgets.items():
        print(
            f"  {k:42s} | H0={b['prior_entropy_bits']:.2f}b | Pos={b['mi_position_bits']:.3f} Aff={b['mi_affix_frame_bits']:.3f} "
            f"Ctx={b['mi_bilateral_context_bits']:.3f} Sub={b['mi_substem_spelling_bits']:.3f} | "
            f"Joint={b['mi_joint_all4_bits']:.3f}b ({b['pct_class_entropy_resolved']:5.1f}%) | Resid={b['unrecovered_residual_bits']:.2f}b"
        )

    out_path = ROOT / "results/exp88_decipherability_information_budget.json"
    out_path.write_text(json.dumps({"budgets": budgets}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return {"budgets": budgets}


if __name__ == "__main__":
    run_exp88()
